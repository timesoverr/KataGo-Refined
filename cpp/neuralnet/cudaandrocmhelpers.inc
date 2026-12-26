// Shared GPU kernel implementations for the CUDA and ROCm backends.
//
// This file is not compiled directly. It is #included by exactly one of
//   cudahelpers.cu   (CUDA backend, compiled by nvcc)
//   rocmhelpers.hip  (ROCm backend, compiled by hip clang)
// HIP is deliberately CUDA-syntax-compatible, so nearly everything here (chevron kernel launches,
// dim3, __half/half2 intrinsics, shared memory, libm device functions) compiles identically for
// both. The wrapper that includes this file must define:
//   KATAGO_GPU_CUDA or KATAGO_GPU_HIP - which platform is being compiled, used to gate the few
//     kernels that cannot be shared.
//   KATAGO_GPU_SUPPORTS_FP16 - defined iff the half-precision kernel bodies should be compiled.
//     On CUDA it is defined per-device-arch from __CUDA_ARCH__. On ROCm it comes from the build
//     system's HIP_SUPPORTS_FP16 for all archs at once, and its absence is queryable at runtime
//     via customCudaFp16KernelsCompiled() so the backend can refuse FP16 loudly instead of
//     silently running the empty kernel bodies.
//   KATAGO_GPU_SINCOSF - device sincosf used by the RoPE kernels. CUDA maps it to the fast
//     approximate __sincosf and ROCm to the precise sincosf, a deliberate precision/speed
//     divergence that preserves each backend's existing numerics even though HIP also provides
//     __sincosf. __expf exists on both platforms and is used directly below without a macro.
// The function names retain the historical customCuda* prefix on both platforms, which is
// unambiguous because only one backend is ever compiled into a build.
//
// When editing: anything outside a KATAGO_GPU_* ifdef must remain valid for BOTH compilers - in
// particular avoid warp-size assumptions (__shfl*_sync with 32-bit masks, hardcoded 32-lane
// reductions) outside KATAGO_GPU_CUDA regions. AMD wavefronts are 64 lanes on CDNA and either 32
// or 64 on RDNA, and one ROCm binary can target both, so warp width is not a compile-time constant
// there. Use warpReduceSumFloat below rather than open-coding a shuffle reduction.

#ifdef KATAGO_HELPERS_INC_INCLUDED
#error "cudaandrocmhelpers.inc may only be included once"
#endif
#define KATAGO_HELPERS_INC_INCLUDED 1

#include <stdexcept>
#include <type_traits>
#include <string>

#include "../neuralnet/tensorlimits.h"


//TODO maybe tune this number, it varies by GPU
static const int targetNumThreads = 512;

// The custom kernels below compute flattened element indices in 32-bit int (e.g.
// (n*cSize+c)*xySize+xy). For every board/batch/channel size KataGo actually runs this stays well
// under INT_MAX, but an extreme size would silently overflow into out-of-bounds memory access rather
// than fail cleanly. Guard the launchers: throw loudly if the total element count exceeds
// TensorLimits::MAX_ELEMENTS_INT32_INDEXED, the same limit the backend checks at load. Takes the
// dimensions as int64 so the product itself can't overflow during the check.
static void checkBufferIndexFitsInt(int64_t a, int64_t b, int64_t c, const char* whatKernel) {
  int64_t total = a * b * c;
  if(total > TensorLimits::MAX_ELEMENTS_INT32_INDEXED)
    throw std::runtime_error(
      std::string(whatKernel) + ": total element count " + std::to_string(total) +
      " exceeds the 32-bit index limit used by this kernel");
}

static void splitThreadsAcrossDim01(int dim0Size, int dim1Size, int& threads0, int& blocks0, int& threads1, int& blocks1) {
  if(dim0Size <= 0 || dim1Size <= 0)
    throw std::runtime_error("Cannot split an empty or negative kernel dimension");
  if(dim0Size > targetNumThreads) {
    threads0 = targetNumThreads/2;
    blocks0 = 1 + (dim0Size - 1) / threads0;
    threads1 = 1;
    blocks1 = dim1Size;
  }
  else if(dim0Size > targetNumThreads/2) {
    threads0 = dim0Size;
    blocks0 = 1;
    threads1 = 1;
    blocks1 = dim1Size;
  }
  else {
    threads0 = dim0Size;
    blocks0 = 1;
    threads1 = targetNumThreads / dim0Size;
    blocks1 = 1 + (dim1Size - 1) / threads1;
  }
}

//Mish is x * tanh(softplus(x)). Writing u = exp(x), tanh(log1p(u)) is exactly
//(u*u + 2u) / (u*u + 2u + 2), so one exp and one divide replace exp, log1p, and tanh. The
//elementwise activation kernels are the largest non-GEMM cost of a convnet forward and are
//dominated by those three library calls, so this roughly halves them.
//Above the cutoffs tanh is 1.0 to within float precision and x passes through unchanged. Below
//them the same cutoffs keep u*u five orders of magnitude away from overflowing.
//This is an exact identity evaluated in ordinary float, not a fast-math substitution, but it is
//not bit-for-bit equal: over all 65536 half inputs it differs from the three-call form on a few
//of them (1 to 4, depending on the platform's libm), by one half ulp each.
__forceinline__ __device__ float mishTanhSoftplus(float u) {
  float t = u * u + 2.0f * u;
  return t / (t + 2.0f);
}
__forceinline__ __device__ float mishf(float a) {
  return a < 20.0f ? a * mishTanhSoftplus(expf(a)) : a;
}
__forceinline__ __device__ float mishf_scale8(float a) {
  return a < 2.5f ? a * mishTanhSoftplus(expf(a*8.0f)) : a;
}

#ifdef KATAGO_GPU_SUPPORTS_FP16
__forceinline__ __device__ half mishh(half h) {
  return __float2half(mishf(__half2float(h)));
}
__forceinline__ __device__ half mishh_scale8(half h) {
  return __float2half(mishf_scale8(__half2float(h)));
}
__forceinline__ __device__ half siluh(half h) {
  float a = __half2float(h);
  return __float2half(a / (1.0f + expf(-a)));
}
#endif

__forceinline__ __device__ float siluf(float x) {
  return x / (1.0f + expf(-x));
}

//--------------------------------------------------------------------------------------------------------------

template <typename T>
__global__
void channelConcatKernel(
  const T* inA,
  const T* inB,
  T* out,
  int chwA,
  int chwB,
  int numBlocksA,
  int numBlocksB,
  int n
) {
  if(blockIdx.x < numBlocksA) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index < chwA) {
      int nchwA = n*chwA;
      int chwOut = (chwA+chwB);

      int aIdx = index;
      int outIdx = index;
      while(aIdx < nchwA) {
        out[outIdx] = inA[aIdx];
        aIdx += chwA;
        outIdx += chwOut;
      }
    }
  }
  else {
    int index = (blockIdx.x - numBlocksA) * blockDim.x + threadIdx.x;
    if(index < chwB) {
      int nchwB = n*chwB;
      int chwOut = (chwA+chwB);

      int bIdx = index;
      int outIdx = chwA+index;
      while(bIdx < nchwB) {
        out[outIdx] = inB[bIdx];
        bIdx += chwB;
        outIdx += chwOut;
      }
    }
  }
}

template <typename T>
void customCudaChannelConcatTemplate(const T* inA, const T* inB, T* out, int chwA, int chwB, int n, cudaStream_t stream) {
  //The kernel forms indices up to n*(chwA+chwB) in 32-bit int.
  checkBufferIndexFitsInt(n, (int64_t)chwA + chwB, 1, "customCudaChannelConcat");
  int blockSize = targetNumThreads;
  int numBlocksA = (chwA + blockSize-1) / blockSize;
  int numBlocksB = (chwB + blockSize-1) / blockSize;
  int numBlocks = numBlocksA + numBlocksB;
  channelConcatKernel<<<numBlocks, blockSize, 0, stream>>>(inA,inB,out,chwA,chwB,numBlocksA,numBlocksB,n);
}
template void customCudaChannelConcatTemplate<float>(const float* inA, const float* inB, float* out, int chwA, int chwB, int n, cudaStream_t stream);
template void customCudaChannelConcatTemplate<half>(const half* inA, const half* inB, half* out, int chwA, int chwB, int n, cudaStream_t stream);

void customCudaChannelConcat(const float* inA, const float* inB, float* out, int chwA, int chwB, int n, cudaStream_t stream) {
  customCudaChannelConcatTemplate<float>(inA,inB,out,chwA,chwB,n,stream);
}
void customCudaChannelConcat(const half* inA, const half* inB, half* out, int chwA, int chwB, int n, cudaStream_t stream) {
  customCudaChannelConcatTemplate<half>(inA,inB,out,chwA,chwB,n,stream);
}

//--------------------------------------------------------------------------------------------------------------

template <typename T>
__global__
void extractChannel0KernelNHWC(const T *in, T* out, int nhwSize, int cSize)
{
  int nhwIdx = blockIdx.x * blockDim.x + threadIdx.x;
  if(nhwIdx < nhwSize) {
    out[nhwIdx] = in[nhwIdx*cSize];
  }
}
template <typename T>
void customCudaChannel0ExtractNHWCTemplate(const T *in, T* out, int n, int hw, int c, cudaStream_t stream) {
  int nhw = n*hw;
  int blockSize = targetNumThreads;
  int numBlocks = (nhw+blockSize-1)/blockSize;
  extractChannel0KernelNHWC<<<numBlocks,blockSize,0,stream>>>(in,out,nhw,c);
}

template <typename T>
__global__
void extractChannel0KernelNCHW(const T *in, T* out, int nSize, int cSize, int hwSize)
{
  int hwIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(hwIdx < hwSize && nIdx < nSize) {
    out[nIdx * hwSize + hwIdx] = in[nIdx * cSize * hwSize + hwIdx];
  }
}
template <typename T>
void customCudaChannel0ExtractNCHWTemplate(const T *in, T* out, int nSize, int cSize, int hwSize, cudaStream_t stream) {
  int hwThreads;
  int hwBlocks;
  int nThreads;
  int nBlocks;
  splitThreadsAcrossDim01(hwSize, nSize, hwThreads, hwBlocks, nThreads, nBlocks);

  if(nBlocks > 65535)
    throw std::runtime_error("customCudaChannel0ExtractNCHW: nSize too large given hwSize");

  dim3 grid(hwBlocks,nBlocks,1);
  dim3 threads(hwThreads,nThreads,1);
  extractChannel0KernelNCHW<<<grid,threads,0,stream>>>(in,out,nSize,cSize,hwSize);
}

void customCudaChannel0ExtractNCHW(const float* in, float* out, int n, int c, int hw, cudaStream_t stream) {
  customCudaChannel0ExtractNCHWTemplate<float>(in,out,n,c,hw,stream);
}
void customCudaChannel0ExtractNCHW(const half* in, half* out, int n, int c, int hw, cudaStream_t stream) {
  customCudaChannel0ExtractNCHWTemplate<half>(in,out,n,c,hw,stream);
}
void customCudaChannel0ExtractNHWC(const float* in, float* out, int n, int hw, int c, cudaStream_t stream) {
  customCudaChannel0ExtractNHWCTemplate<float>(in,out,n,hw,c,stream);
}
void customCudaChannel0ExtractNHWC(const half* in, half* out, int n, int hw, int c, cudaStream_t stream) {
  customCudaChannel0ExtractNHWCTemplate<half>(in,out,n,hw,c,stream);
}

//--------------------------------------------------------------------------------------------------------------

// Float accumulation is used for both data types. A build without FP16
// kernels still exports the half launchers, but never executes their bodies.
__device__ __forceinline__ float loadAsFloat(const float& x) { return x; }
__device__ __forceinline__ void storeFromFloat(float& dst, float x) { dst = x; }
#ifdef KATAGO_GPU_SUPPORTS_FP16
__device__ __forceinline__ float loadAsFloat(const half& x) { return __half2float(x); }
__device__ __forceinline__ void storeFromFloat(half& dst, float x) { dst = __float2half(x); }
#else
__device__ __forceinline__ float loadAsFloat(const half&) { return 0.0f; }
__device__ __forceinline__ void storeFromFloat(half&, float) {}
#endif

enum class PoolMode { Sum, ValueHead, Global };

template<PoolMode Mode, bool NHWC, bool Masked, class T>
__global__ void poolChannels(
  const T* in, T* out, int channels, int spatial, float scaleSum, const T* mask, const float* maskSum
) {
#ifndef KATAGO_GPU_SUPPORTS_FP16
  if(std::is_same<T,half>::value)
    return;
#endif
  extern __shared__ float poolScratch[];
  float* sums = poolScratch;
  float* maxima = poolScratch + blockDim.x * blockDim.y;

  const int cId = NHWC ? threadIdx.x : threadIdx.y;
  const int cThreads = NHWC ? blockDim.x : blockDim.y;
  const int c = (NHWC ? blockIdx.x : blockIdx.y) * cThreads + cId;
  const int xyId = NHWC ? threadIdx.y : threadIdx.x;
  const int xyThreads = NHWC ? blockDim.y : blockDim.x;
  const int n = blockIdx.z;
  const int slot = threadIdx.x + blockDim.x * threadIdx.y;
  const int stride = NHWC ? cThreads : 1;
  float sum = 0.0f;
  float maximum = -1.0f;

  if(c < channels) {
    for(int xy = xyId; xy < spatial; xy += xyThreads) {
      const int i = NHWC ? (n*spatial + xy)*channels + c : (n*channels + c)*spatial + xy;
      const float a = loadAsFloat(in[i]);
      sum += a;
      if(Mode == PoolMode::Global) {
        // A masked BN+activation has already zeroed the padded positions.
        // For the max only, lower them to -1, below the valid activations.
        float b = Masked ? a + (loadAsFloat(mask[n*spatial+xy]) - 1.0f) : a;
        maximum = fmaxf(maximum,b);
      }
    }
  }

  // Initialize even the inactive channels of a partial block before the
  // first barrier. Preserve the per-layout tree and order of additions.
  sums[slot] = sum;
  if(Mode == PoolMode::Global)
    maxima[slot] = maximum;
  __syncthreads();
  for(int step = xyThreads >> 1; step > 0; step >>= 1) {
    if(xyId < step) {
      const int other = slot + stride * step;
      sums[slot] += sums[other];
      if(Mode == PoolMode::Global)
        maxima[slot] = fmaxf(maxima[slot],maxima[other]);
    }
    __syncthreads();
  }
  if(xyId != 0 || c >= channels)
    return;

  if(Mode == PoolMode::Sum) {
    storeFromFloat(out[c+n*channels],sums[slot]*scaleSum);
    return;
  }
  const float div = maskSum[n];
  const float sqrtdiv = sqrt(div);
  const float mean = sums[slot]/div;
  const int i = c + n*channels*3;
  storeFromFloat(out[i],mean);
  storeFromFloat(out[i+channels],mean * (sqrtdiv - 14.0f) * 0.1f);
  if(Mode == PoolMode::Global)
    storeFromFloat(out[i+channels*2],maxima[slot]);
  else
    storeFromFloat(out[i+channels*2],mean * ((sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f));
}

template<PoolMode Mode, bool NHWC, class T>
static void launchPool(
  const char* name, const T* in, T* out, int n, int c, int s,
  float scale, const T* mask, const float* maskSum, cudaStream_t stream
) {
  if(n <= 0 || c <= 0 || s <= 0)
    throw std::runtime_error(std::string(name) + ": nonpositive dimension");
  if(n > 65535)
    throw std::runtime_error(std::string(name) + ": nSize too large");
  if(c > 65535)
    throw std::runtime_error(std::string(name) + ": cSize too large");
  checkBufferIndexFitsInt(n,c,s,name);
  if(Mode != PoolMode::Sum)
    checkBufferIndexFitsInt(n,c,3,name);

  // Use the contiguous dimension first. In NHWC use up to 64 threads for
  // channels. In NCHW use up to a full block for the spatial dimension.
  int contiguous = 1;
  const int limit = NHWC ? 64 : targetNumThreads;
  const int size = NHWC ? c : s;
  while(contiguous < limit && contiguous < size/2)
    contiguous *= 2;
  const int other = targetNumThreads / contiguous;
  const int cThreads = NHWC ? contiguous : other;
  const int cBlocks = 1 + (c-1)/cThreads;
  const dim3 blocks(NHWC ? cBlocks : 1,NHWC ? 1 : cBlocks,n);
  const dim3 threads(contiguous,other);
  const size_t bytes = sizeof(float) * contiguous * other * (Mode == PoolMode::Global ? 2 : 1);
  if(Mode == PoolMode::Global && mask != nullptr)
    poolChannels<Mode,NHWC,true><<<blocks,threads,bytes,stream>>>(in,out,c,s,scale,mask,maskSum);
  else
    poolChannels<Mode,NHWC,false><<<blocks,threads,bytes,stream>>>(in,out,c,s,scale,mask,maskSum);
}


void customCudaPoolRowsSumNCHW(
  const float* in, float* out, int nSize, int cSize, int xySize, float scaleSum, cudaStream_t stream
) {
  launchPool<PoolMode::Sum,false,float>(
    "customCudaPoolRowsSumNCHW",in,out,nSize,cSize,xySize,scaleSum,nullptr,nullptr,stream);
}

void customCudaValueHeadPoolNCHW(
  const float* in, float* out, int nSize, int cSize, int xySize,
  const float* maskSum, cudaStream_t stream
) {
  launchPool<PoolMode::ValueHead,false,float>(
    "customCudaValueHeadPoolNCHW",in,out,nSize,cSize,xySize,1.0f,nullptr,maskSum,stream);
}

void customCudaPoolRowsGPoolNCHW(
  const float* in, float* out, int nSize, int cSize, int xySize,
  const float* mask, const float* maskSum, cudaStream_t stream
) {
  launchPool<PoolMode::Global,false,float>(
    "customCudaPoolRowsGPoolNCHW",in,out,nSize,cSize,xySize,1.0f,mask,maskSum,stream);
}

void customCudaPoolRowsGPoolNCHW(
  const half* in, half* out, int nSize, int cSize, int xySize,
  const half* mask, const float* maskSum, cudaStream_t stream
) {
  launchPool<PoolMode::Global,false,half>(
    "customCudaPoolRowsGPoolNCHW",in,out,nSize,cSize,xySize,1.0f,mask,maskSum,stream);
}

void customCudaPoolRowsSumNHWC(
  const float* in, float* out, int nSize, int xySize, int cSize, float scaleSum, cudaStream_t stream
) {
  launchPool<PoolMode::Sum,true,float>(
    "customCudaPoolRowsSumNHWC",in,out,nSize,cSize,xySize,scaleSum,nullptr,nullptr,stream);
}

void customCudaValueHeadPoolNHWC(
  const float* in, float* out, int nSize, int xySize, int cSize, const float* maskSum, cudaStream_t stream
) {
  launchPool<PoolMode::ValueHead,true,float>(
    "customCudaValueHeadPoolNHWC",in,out,nSize,cSize,xySize,1.0f,nullptr,maskSum,stream);
}

void customCudaPoolRowsGPoolNHWC(
  const float* in, float* out, int nSize, int xySize, int cSize, const float* mask, const float* maskSum, cudaStream_t stream
) {
  launchPool<PoolMode::Global,true,float>(
    "customCudaPoolRowsGPoolNHWC",in,out,nSize,cSize,xySize,1.0f,mask,maskSum,stream);
}

void customCudaPoolRowsGPoolNHWC(
  const half* in, half* out, int nSize, int xySize, int cSize, const half* mask, const float* maskSum, cudaStream_t stream
) {
  launchPool<PoolMode::Global,true,half>(
    "customCudaPoolRowsGPoolNHWC",in,out,nSize,cSize,xySize,1.0f,mask,maskSum,stream);
}

//--------------------------------------------------------------------------------------------------------------

__global__
void copyToHalfKernel(const float *in, half* out, int n)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < n) {
    out[idx] = __float2half(in[idx]);
  }
}
__global__
void copyFromHalfKernel(const half *in, float* out, int n)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < n) {
    out[idx] = __half2float(in[idx]);
  }
}

void customCudaCopyToHalf(const float* in, half* out, int n, cudaStream_t stream) {
  int blockSize = targetNumThreads;
  int numBlocks = (n+blockSize-1)/blockSize;
  copyToHalfKernel<<<numBlocks, blockSize, 0, stream>>>(in,out,n);
}
void customCudaCopyFromHalf(const half* in, float* out, int n, cudaStream_t stream) {
  int blockSize = targetNumThreads;
  int numBlocks = (n+blockSize-1)/blockSize;
  copyFromHalfKernel<<<numBlocks, blockSize, 0, stream>>>(in,out,n);
}

//--------------------------------------------------------------------------------------------------------------


__global__
void addTensorInplaceHalfKernel(half *buf, const half* biases, int nSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < nSize) {
    buf[idx] = __hadd(buf[idx],biases[idx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
void customCudaAddTensorInplace(half* buf, const half* biases, int nSize, cudaStream_t stream) {
  int blockSize = targetNumThreads;
  int numBlocks = (nSize+blockSize-1)/blockSize;
  addTensorInplaceHalfKernel<<<numBlocks, blockSize, 0, stream>>>(buf,biases,nSize);
}

__global__
void addTensorInplaceKernel(float *buf, const float* biases, int nSize)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < nSize) {
    buf[idx] += biases[idx];
  }
}
void customCudaAddTensorInplace(float* buf, const float* biases, int nSize, cudaStream_t stream) {
  int blockSize = targetNumThreads;
  int numBlocks = (nSize+blockSize-1)/blockSize;
  addTensorInplaceKernel<<<numBlocks, blockSize, 0, stream>>>(buf,biases,nSize);
}

#ifdef KATAGO_GPU_HIP
//--------------------------------------------------------------------------------------------------------------
// ROCm-only: batched 2D transpose between NCHW and NHWC layouts.
//
// cuDNN convolutions accept different layouts for the input and output tensors, so the CUDA
// backend can feed its NCHW-laid-out input buffer directly to an NHWC-mode initial convolution.
// MIOpen requires all tensors of a convolution to share one layout, so the ROCm backend instead
// converts the uploaded input tensor on-device to the model's layout before the initial
// convolution when the two differ. Only the initial convolution's input ever needs this.
//
// out[n][b][a] = in[n][a][b]. For NCHW->NHWC call with (a=C, b=HW), for NHWC->NCHW with (a=HW, b=C).
// Besides the input planes, this also transposes the output of a conv re-expressed as NCHW (see
// ConvLayer::useNchwFallback), e.g. a 512-channel trunk, so it is tiled through shared memory to
// keep both the reads and the writes coalesced: one 32x32 tile per block, 32x8 threads.

template<typename T>
__global__
void batchedTranspose2DKernel(const T* in, T* out, int aSize, int bSize)
{
  __shared__ T tile[32][33];
  const int b0 = blockIdx.x * 32;
  const int a0 = blockIdx.y * 32;
  const int n = blockIdx.z;
  const T* inN = in + (size_t)n * aSize * bSize;
  T* outN = out + (size_t)n * aSize * bSize;
  for(int i = threadIdx.y; i < 32; i += 8) {
    int a = a0 + i;
    int b = b0 + threadIdx.x;
    if(a < aSize && b < bSize)
      tile[i][threadIdx.x] = inN[(size_t)a * bSize + b];
  }
  __syncthreads();
  for(int i = threadIdx.y; i < 32; i += 8) {
    int b = b0 + i;
    int a = a0 + threadIdx.x;
    if(a < aSize && b < bSize)
      outN[(size_t)b * aSize + a] = tile[threadIdx.x][i];
  }
}

template<typename T>
static void applyBatchedTranspose2D(const T* in, T* out, int nSize, int aSize, int bSize, const char* name, cudaStream_t stream) {
  checkBufferIndexFitsInt(nSize, aSize, bSize, name);
  if(nSize > 65535 || (aSize + 31) / 32 > 65535)
    throw std::runtime_error(std::string(name) + ": dimension exceeds the grid y/z size limit");
  dim3 grid((bSize + 31) / 32, (aSize + 31) / 32, nSize);
  dim3 threads(32, 8);
  batchedTranspose2DKernel<<<grid, threads, 0, stream>>>(in, out, aSize, bSize);
}

void customCudaCopyNCHWtoNHWC(const float* in, float* out, int nSize, int cSize, int xySize, cudaStream_t stream) {
  applyBatchedTranspose2D(in, out, nSize, cSize, xySize, "customCudaCopyNCHWtoNHWC", stream);
}
void customCudaCopyNCHWtoNHWC(const half* in, half* out, int nSize, int cSize, int xySize, cudaStream_t stream) {
  applyBatchedTranspose2D(in, out, nSize, cSize, xySize, "customCudaCopyNCHWtoNHWC", stream);
}
void customCudaCopyNHWCtoNCHW(const float* in, float* out, int nSize, int cSize, int xySize, cudaStream_t stream) {
  applyBatchedTranspose2D(in, out, nSize, xySize, cSize, "customCudaCopyNHWCtoNCHW", stream);
}
void customCudaCopyNHWCtoNCHW(const half* in, half* out, int nSize, int cSize, int xySize, cudaStream_t stream) {
  applyBatchedTranspose2D(in, out, nSize, xySize, cSize, "customCudaCopyNHWCtoNCHW", stream);
}

#endif  // KATAGO_GPU_HIP

//--------------------------------------------------------------------------------------------------------------
// Whether the half-precision kernel bodies in this file were compiled with real implementations.
// On ROCm, KATAGO_GPU_SUPPORTS_FP16 comes from the build system uniformly for all target archs
// (see the file header comment), so if it is absent every half kernel above is an empty stub.
// On CUDA this is always true: KATAGO_GPU_SUPPORTS_FP16 is evaluated per-arch from __CUDA_ARCH__
// during nvcc's device compilation passes (and is undefined during the host pass, so it cannot
// be tested here), and the backend separately refuses FP16 at runtime on pre-5.3 compute
// capability devices before any half kernel could run.

bool customCudaFp16KernelsCompiled() {
#ifdef KATAGO_GPU_CUDA
  return true;
#elif defined(KATAGO_GPU_SUPPORTS_FP16)
  return true;
#else
  return false;
#endif
}

//--------------------------------------------------------------------------------------------------------------


// Specialize activation, layout and masking at launch time. Keep the exact
// float and half operation order, including where the mask is applied.
template<class Launch>
static void dispatchBiasActivation(int activation, const char* name, Launch launch) {
  switch(activation) {
    case ACTIVATION_IDENTITY: return launch(std::integral_constant<int,ACTIVATION_IDENTITY>{});
    case ACTIVATION_RELU: return launch(std::integral_constant<int,ACTIVATION_RELU>{});
    case ACTIVATION_MISH: return launch(std::integral_constant<int,ACTIVATION_MISH>{});
    case ACTIVATION_MISH_SCALE8: return launch(std::integral_constant<int,ACTIVATION_MISH_SCALE8>{});
    case ACTIVATION_SILU: return launch(std::integral_constant<int,ACTIVATION_SILU>{});
    default: throw std::runtime_error(std::string(name) + ": unsupported activation");
  }
}

template<int Activation>
__device__ __forceinline__ float applyActivationFloat(float x) {
  if(Activation == ACTIVATION_RELU)
    return fmaxf(x,0.0f);
  if(Activation == ACTIVATION_MISH)
    return mishf(x);
  if(Activation == ACTIVATION_MISH_SCALE8)
    return mishf_scale8(x);
  if(Activation == ACTIVATION_SILU)
    return siluf(x);
  return x;
}

#ifdef KATAGO_GPU_SUPPORTS_FP16
template<int ACTIVATION>
__device__ __forceinline__ half applyActivationHalf(half a) {
  if(ACTIVATION == ACTIVATION_RELU) {
    const half halfzero = __float2half(0.0f);
    return __hgt(a,halfzero) ? a : halfzero;
  }
  else if(ACTIVATION == ACTIVATION_MISH)
    return mishh(a);
  else if(ACTIVATION == ACTIVATION_MISH_SCALE8)
    return mishh_scale8(a);
  else if(ACTIVATION == ACTIVATION_SILU)
    return siluh(a);
  else
    return a;
}
#endif

template<int Activation>
__device__ __forceinline__ void addBiasAt(float& dst, const float& bias) {
  dst = applyActivationFloat<Activation>(dst + bias);
}
template<int Activation>
__device__ __forceinline__ void addBiasAt(half& dst, const half& bias) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  dst = applyActivationHalf<Activation>(__hadd(dst,bias));
#endif
}

template<int Activation, class T>
__global__ void addChannelBiasNC(T* buf, const T* biases, int nSize, int cSize) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = blockIdx.y * blockDim.y + threadIdx.y;
  if(c < cSize && n < nSize)
    addBiasAt<Activation>(buf[n*cSize+c],biases[c]);
}

template<class T>
static void addBiasNC(T* buf, const T* biases, int n, int c, int activation, cudaStream_t stream) {
  int ct, cb, nt, nb;
  splitThreadsAcrossDim01(c,n,ct,cb,nt,nb);
  if(nb > 65535)
    throw std::runtime_error("customCudaAddCBiasInplaceNC: nSize too large given cSize");
  checkBufferIndexFitsInt(n,c,1,"customCudaAddCBiasInplaceNC");
  dispatchBiasActivation(activation,"customCudaAddCBiasInplaceNC",[&](auto tag) {
    addChannelBiasNC<decltype(tag)::value><<<dim3(cb,nb),dim3(ct,nt),0,stream>>>(buf,biases,n,c);
  });
}

void customCudaAddCBiasInplaceNC(float* buf, const float* biases, int n, int c, int activation, cudaStream_t stream) {
  addBiasNC(buf,biases,n,c,activation,stream);
}
void customCudaAddCBiasInplaceNC(half* buf, const half* biases, int n, int c, int activation, cudaStream_t stream) {
  addBiasNC(buf,biases,n,c,activation,stream);
}

// X always walks the contiguous dimension. Keep the original block geometry
// and bounds checks for each layout.
struct BiasGrid {
  dim3 blocks;
  dim3 threads;
  BiasGrid(bool nhwc, int n, int c, int s, const char* name) {
    const int x = nhwc ? c : s;
    const int y = nhwc ? s : c;
    if(n <= 0 || c <= 0 || s <= 0)
      throw std::runtime_error(std::string(name) + ": nonpositive dimension");
    if(n > 65535)
      throw std::runtime_error(std::string(name) + ": nSize too large");
    if(y > 65535)
      throw std::runtime_error(std::string(name) + (nhwc ? ": xySize too large" : ": cSize too large"));
    checkBufferIndexFitsInt(n,y,x,name);
    int tx, bx, ty, by;
    splitThreadsAcrossDim01(x,y,tx,bx,ty,by);
    blocks = dim3(bx,by,n);
    threads = dim3(tx,ty);
  }
};

template<bool NHWC>
__device__ __forceinline__ int biasOffset(int n, int c, int s, int channels, int spatial) {
  return NHWC ? (n*spatial+s)*channels+c : (n*channels+c)*spatial+s;
}

template<bool NHWC, class T>
__global__ void addSpatialBias(T* buf, const T* biases, int channels, int spatial) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int c = NHWC ? x : y;
  const int s = NHWC ? y : x;
  const int n = blockIdx.z;
  if(c < channels && s < spatial)
    addBiasAt<ACTIVATION_IDENTITY>(buf[biasOffset<NHWC>(n,c,s,channels,spatial)],biases[n*channels+c]);
}

template<bool NHWC, class T>
static void addNCBias(T* buf, const T* biases, int n, int c, int s, cudaStream_t stream) {
  const BiasGrid grid(NHWC,n,c,s,NHWC ? "customCudaAddNCBiasInplaceNHWC" : "customCudaAddNCBiasInplaceNCHW");
  addSpatialBias<NHWC><<<grid.blocks,grid.threads,0,stream>>>(buf,biases,c,s);
}

void customCudaAddNCBiasInplaceNCHW(float* buf, const float* biases, int n, int c, int s, cudaStream_t stream) {
  addNCBias<false>(buf,biases,n,c,s,stream);
}
void customCudaAddNCBiasInplaceNCHW(half* buf, const half* biases, int n, int c, int s, cudaStream_t stream) {
  addNCBias<false>(buf,biases,n,c,s,stream);
}
void customCudaAddNCBiasInplaceNHWC(float* buf, const float* biases, int n, int s, int c, cudaStream_t stream) {
  addNCBias<true>(buf,biases,n,c,s,stream);
}
void customCudaAddNCBiasInplaceNHWC(half* buf, const half* biases, int n, int s, int c, cudaStream_t stream) {
  addNCBias<true>(buf,biases,n,c,s,stream);
}

template<int Activation, bool Masked>
__device__ __forceinline__ void scaleBiasAt(
  float& dst, const float& x, const float& scale, const float& bias, const float* mask, int m
) {
  const float activated = applyActivationFloat<Activation>(x*scale + bias);
  dst = Masked ? activated * mask[m] : activated;
}

template<int Activation, bool Masked>
__device__ __forceinline__ void scaleBiasAt(
  half& dst, const half& x, const half& scale, const half& bias, const half* mask, int m
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  // FP16 masks the fused result BEFORE the activation, unlike FP32.
  const half a = __hfma(x,scale,bias);
  dst = applyActivationHalf<Activation>(Masked ? __hmul(a,mask[m]) : a);
#endif
}

template<int Activation, bool Masked, bool NHWC, class T>
__global__ void scaleBiasSpatial(
  const T* in, T* out, const T* scale, const T* biases, const T* mask, int channels, int spatial
) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int c = NHWC ? x : y;
  const int s = NHWC ? y : x;
  const int n = blockIdx.z;
  if(c < channels && s < spatial) {
    const int i = biasOffset<NHWC>(n,c,s,channels,spatial);
    scaleBiasAt<Activation,Masked>(out[i],in[i],scale[c],biases[c],mask,n*spatial+s);
  }
}


//==============================================================================================
// Vectorized elementwise kernels, CUDA only except where marked (ROCm has its own versions of the
// others further down). Same per-element math as the scalar kernels they
// replace, but each thread moves 8 halfs per memory op and RMSNorm uses one warp per position
// with shuffle-only reductions instead of one block per position. These ops are memory/latency
// bound, and on a mid-size GPU running two NN server threads they take a large share of SM time.
//==============================================================================================
#ifdef KATAGO_GPU_CUDA
// out = act((in*scale + bias) [* mask]), NHWC, cSize % 8 == 0. ACT is one of the ACTIVATION_
// constants handled below. Each element goes through the same operations as in the scalar kernels.
template<int ACT, bool MASK>
__global__ void applyCScaleBiasNHWCHalfVec8Kernel(
  const half* __restrict__ in, half* __restrict__ out, const half* __restrict__ scale, const half* __restrict__ biases,
  const half* __restrict__ mask, int cSize, int totalVec8
) {
  static_assert(
    ACT == ACTIVATION_IDENTITY || ACT == ACTIVATION_RELU || ACT == ACTIVATION_MISH ||
    ACT == ACTIVATION_MISH_SCALE8 || ACT == ACTIVATION_SILU,
    "applyCScaleBiasNHWCHalfVec8Kernel: unhandled activation");
#ifdef KATAGO_GPU_SUPPORTS_FP16
  for(int v = blockIdx.x * blockDim.x + threadIdx.x; v < totalVec8; v += gridDim.x * blockDim.x) {
    const int e0 = v * 8;
    const int c0 = e0 % cSize;
    uint4 x = reinterpret_cast<const uint4*>(in)[v];
    uint4 sc = *reinterpret_cast<const uint4*>(scale + c0);
    uint4 bi = *reinterpret_cast<const uint4*>(biases + c0);
    const half* xh = reinterpret_cast<const half*>(&x);
    const half* sh = reinterpret_cast<const half*>(&sc);
    const half* bh = reinterpret_cast<const half*>(&bi);
    half m = MASK ? mask[e0 / cSize] : __float2half(1.0f);
    uint4 o;
    half* oh = reinterpret_cast<half*>(&o);
    #pragma unroll
    for(int j = 0; j < 8; j++) {
      half a = __hfma(xh[j], sh[j], bh[j]);
      if(MASK) a = __hmul(a, m);
      if(ACT == ACTIVATION_RELU) {
        const half halfzero = __float2half(0.0f);
        a = __hgt(a, halfzero) ? a : halfzero;
      }
      else if(ACT == ACTIVATION_MISH) a = mishh(a);
      else if(ACT == ACTIVATION_MISH_SCALE8) a = mishh_scale8(a);
      else if(ACT == ACTIVATION_SILU) a = siluh(a);
      oh[j] = a;
    }
    reinterpret_cast<uint4*>(out)[v] = o;
  }
#endif
}

#endif  // KATAGO_GPU_CUDA

// The two helpers below are shared with the ROCm vectorized kernel further down. HIP counts a CU
// as a multiprocessor on CDNA, and a WGP (two CUs) on RDNA.
// Number of streaming multiprocessors of the calling thread's current device, or 0 if unknown.
static int currentDeviceNumSMs() {
  thread_local int cachedDevice = -1;
  thread_local int cachedNumSMs = 0;
  int device = 0;
#ifdef KATAGO_GPU_HIP
  if(hipGetDevice(&device) != hipSuccess)
    return 0;
  if(device != cachedDevice) {
    hipDeviceProp_t prop;
    if(hipGetDeviceProperties(&prop, device) != hipSuccess)
      return 0;
#else
  if(cudaGetDevice(&device) != cudaSuccess)
    return 0;
  if(device != cachedDevice) {
    cudaDeviceProp prop;
    if(cudaGetDeviceProperties(&prop, device) != cudaSuccess)
      return 0;
#endif
    cachedDevice = device;
    cachedNumSMs = prop.multiProcessorCount;
  }
  return cachedNumSMs;
}

// Returns whether a call that covers totalElements values should use
// applyCScaleBiasNHWCHalfVec8Kernel. In that kernel each thread computes 8 values one after
// another, so it uses an eighth as many threads as the scalar kernels. Mish is expensive to
// compute. When a mish call is small, the vectorized kernel leaves much of a large GPU idle and
// the scalar kernel is faster. In measurements on NVIDIA GPUs with 68 to 170 multiprocessors, the
// two kernels were equally fast for mish at 4000 to 7000 values per multiprocessor, and the same
// threshold held on a 304-CU MI300X.
static bool useVec8ForCScaleBias(int activation, int64_t totalElements) {
  if(activation != ACTIVATION_MISH && activation != ACTIVATION_MISH_SCALE8)
    return true;
  const int numSMs = currentDeviceNumSMs();
  const int64_t minElements = numSMs > 0 ? (int64_t)6000 * numSMs : (int64_t)800000;
  return totalElements >= minElements;
}

#ifdef KATAGO_GPU_CUDA
template<int ACT>
static void launchApplyCScaleBiasNHWCHalfVec8(
  const half* in, half* out, const half* scale, const half* biases, const half* mask,
  int cSize, int totalVec8, int nBlocks, int nThreads, cudaStream_t stream
) {
  if(mask == NULL)
    applyCScaleBiasNHWCHalfVec8Kernel<ACT, false><<<nBlocks, nThreads, 0, stream>>>(in, out, scale, biases, mask, cSize, totalVec8);
  else
    applyCScaleBiasNHWCHalfVec8Kernel<ACT, true><<<nBlocks, nThreads, 0, stream>>>(in, out, scale, biases, mask, cSize, totalVec8);
}

// RMSNorm over C channels, one warp per (n, xy) position. C must be a multiple of 128, so that
// each of the 32 lanes takes a whole number of 4-half groups. Same math as
// rmsNormGammaBetaNHWCHalfVecKernel: v = in*mask, rms = rsqrt(mean(v^2) + eps),
// o = act(v*rms*gamma + beta) * mask.
template<int C>
__global__ void __launch_bounds__(256) rmsNormWarpNHWCHalfKernel(
  const half* __restrict__ in, half* __restrict__ out, const half* __restrict__ gamma, const half* __restrict__ beta,
  const half* __restrict__ mask, int totalPositions, float epsilon, int activation
) {
  static_assert(C > 0 && C % 128 == 0, "rmsNormWarpNHWCHalfKernel needs a channel count that is a multiple of 128");
#ifdef KATAGO_GPU_SUPPORTS_FP16
  constexpr int PER = C / 128;  // uint2 (4 halfs) per lane
  const int pos = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if(pos >= totalPositions)
    return;
  const float maskVal = (mask != NULL) ? __half2float(mask[pos]) : 1.0f;
  const uint2* row = reinterpret_cast<const uint2*>(in + (size_t)pos * C);
  float v[PER * 4];
  float acc = 0.0f;
  #pragma unroll
  for(int j = 0; j < PER; j++) {
    uint2 u = row[j * 32 + lane];
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[4*j+0] = a.x * maskVal; v[4*j+1] = a.y * maskVal; v[4*j+2] = b.x * maskVal; v[4*j+3] = b.y * maskVal;
    acc += v[4*j+0] * v[4*j+0] + v[4*j+1] * v[4*j+1];
    acc += v[4*j+2] * v[4*j+2] + v[4*j+3] * v[4*j+3];
  }
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  const float rms = rsqrtf(acc / (float)C + epsilon);
  uint2* orow = reinterpret_cast<uint2*>(out + (size_t)pos * C);
  #pragma unroll
  for(int j = 0; j < PER; j++) {
    const int idx = j * 32 + lane;
    uint2 g = reinterpret_cast<const uint2*>(gamma)[idx];
    uint2 bb = reinterpret_cast<const uint2*>(beta)[idx];
    float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&g.x));
    float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&g.y));
    float2 b01 = __half22float2(*reinterpret_cast<const half2*>(&bb.x));
    float2 b23 = __half22float2(*reinterpret_cast<const half2*>(&bb.y));
    float o[4] = {v[4*j+0] * rms * g01.x + b01.x, v[4*j+1] * rms * g01.y + b01.y,
                  v[4*j+2] * rms * g23.x + b23.x, v[4*j+3] * rms * g23.y + b23.y};
    #pragma unroll
    for(int t = 0; t < 4; t++) {
      if(activation == ACTIVATION_RELU) o[t] = fmaxf(o[t], 0.0f);
      else if(activation == ACTIVATION_MISH) o[t] = mishf(o[t]);
      else if(activation == ACTIVATION_SILU) o[t] = siluf(o[t]);
      o[t] *= maskVal;
    }
    half2 lo = __halves2half2(__float2half(o[0]), __float2half(o[1]));
    half2 hi = __halves2half2(__float2half(o[2]), __float2half(o[3]));
    uint2 w;
    w.x = *reinterpret_cast<uint32_t*>(&lo);
    w.y = *reinterpret_cast<uint32_t*>(&hi);
    orow[idx] = w;
  }
#endif
}

#endif  // KATAGO_GPU_CUDA

// Shared with ROCm.
// Learnable 2D RoPE on Q and K, one thread per (token, kv head, group of 4 pairs). Same math as
// rotateHeads using RotaryFrequencies, with each cos/sin computed once and applied to K and
// to every query head sharing that kv head. Requires numPairs % 4 == 0 and 16-byte aligned rows.
__global__ void applyRoPEQKLearnableRecomputeHalfVecKernel(
  half* qBuf, half* kBuf, const float* __restrict__ freqs,
  int totalTokens, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int nnXLen
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int groupsPerHead = numPairs / 4;
  const int perToken = numKVHeads * groupsPerHead;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= totalTokens * perToken)
    return;
  const int tok = t / perToken;
  const int r = t % perToken;
  const int kvh = r / groupsPerHead;
  const int p0 = (r % groupsPerHead) * 4;
  const int xy = tok % seqLen;
  const int x = xy % nnXLen;
  const int y = xy / nnXLen;
  float cs[4], sn[4];
  #pragma unroll
  for(int j = 0; j < 4; j++) {
    float freqX = freqs[(kvh * numPairs + p0 + j) * 2 + 0];
    float freqY = freqs[(kvh * numPairs + p0 + j) * 2 + 1];
    float angle = (float)x * freqX + (float)y * freqY;
    KATAGO_GPU_SINCOSF(angle, &sn[j], &cs[j]);
  }
  auto rot = [&](half* p) {
    uint4 u = *reinterpret_cast<uint4*>(p);
    half2* h = reinterpret_cast<half2*>(&u);
    #pragma unroll
    for(int j = 0; j < 4; j++) {
      float q0 = __low2float(h[j]);
      float q1 = __high2float(h[j]);
      h[j] = __halves2half2(__float2half(q0 * cs[j] - q1 * sn[j]), __float2half(q0 * sn[j] + q1 * cs[j]));
    }
    *reinterpret_cast<uint4*>(p) = u;
  };
  rot(kBuf + (size_t)tok * kTotalDim + kvh * qHeadDim + 2 * p0);
  const int qPerKV = numHeads / numKVHeads;
  for(int i = 0; i < qPerKV; i++) {
    int h = kvh * qPerKV + i;
    rot(qBuf + (size_t)tok * qTotalDim + h * qHeadDim + 2 * p0);
  }
#endif
}

#ifdef KATAGO_GPU_HIP
// ROCm only so far: these vectorized FP16 kernels (here and the masked residual add, wave-per-row
// RMSNorm, and SwiGLU ones below) were measured on ROCm (gfx1030) only, so the CUDA backend keeps
// the kernels they bypass.
//
// Vectorized FP16 NHWC variant of the kernels above: one thread per 8 consecutive channels of one
// position, with 16-byte loads and stores, used whenever cSize is a multiple of 8 and the buffers
// are 16-byte aligned. The scalar kernels move 2 bytes per thread and reach only a fraction of
// memory bandwidth, which made them a visible cost next to the GEMMs. Per-element arithmetic is
// exactly that of the scalar half kernels (half fma, then half mask multiply, then the activation),
// so results are bit-identical.
template<int ACTIVATION, bool HAS_MASK>
__global__
void applyCScaleBiasNHWCHalfVec8Kernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int numPositions, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int c8Size = cSize / 8;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= numPositions * c8Size)
    return;
  const int pos = t / c8Size;
  const int c8 = t - pos * c8Size;
  uint4 v = ((const uint4*)in)[t];
  const uint4 s = ((const uint4*)scale)[c8];
  const uint4 b = ((const uint4*)biases)[c8];
  half* hv = (half*)&v;
  const half* hs = (const half*)&s;
  const half* hb = (const half*)&b;
  const half m = HAS_MASK ? mask[pos] : __float2half(1.0f);
  #pragma unroll
  for(int k = 0; k < 8; k++) {
    half a = __hfma(hv[k],hs[k],hb[k]);
    if(HAS_MASK)
      a = __hmul(a,m);
    hv[k] = applyActivationHalf<ACTIVATION>(a);
  }
  ((uint4*)out)[t] = v;
#else
  //Do nothing, FP16 not supported
#endif
}

template<bool HAS_MASK>
static void launchApplyCScaleBiasNHWCHalfVec8(const half* in, half* out, const half* scale, const half* biases, const half* mask, int numPositions, int cSize, int activation, cudaStream_t stream) {
  const int total = numPositions * (cSize / 8);
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  if(activation == ACTIVATION_IDENTITY)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_IDENTITY,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else if(activation == ACTIVATION_RELU)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_RELU,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else if(activation == ACTIVATION_MISH)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_MISH,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else if(activation == ACTIVATION_SILU)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_SILU,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else if(activation == ACTIVATION_MISH_SCALE8)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_MISH_SCALE8,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else
    throw std::runtime_error("customCudaApplyCScaleBiasNHWC: unsupported activation");
}

static bool isAligned16(const void* p) {
  return ((uintptr_t)p & 15) == 0;
}
#endif  // KATAGO_GPU_HIP

template<bool NHWC, class T>
static void launchScalarScaleBias(
  const BiasGrid& grid, const T* in, T* out, const T* scale, const T* biases, const T* mask,
  int c, int s, int activation, cudaStream_t stream
) {
  const char* name = NHWC ? "customCudaApplyCScaleBiasNHWC" : "customCudaApplyCScaleBiasNCHW";
  dispatchBiasActivation(activation,name,[&](auto tag) {
    constexpr int act = decltype(tag)::value;
    if(mask)
      scaleBiasSpatial<act,true,NHWC><<<grid.blocks,grid.threads,0,stream>>>(in,out,scale,biases,mask,c,s);
    else
      scaleBiasSpatial<act,false,NHWC><<<grid.blocks,grid.threads,0,stream>>>(in,out,scale,biases,mask,c,s);
  });
}

void customCudaApplyCScaleBiasNCHW(
  const float* in, float* out, const float* scale, const float* biases, const float* mask,
  int n, int c, int s, int activation, cudaStream_t stream
) {
  const BiasGrid grid(false,n,c,s,"customCudaApplyCScaleBiasNCHW");
  launchScalarScaleBias<false>(grid,in,out,scale,biases,mask,c,s,activation,stream);
}
void customCudaApplyCScaleBiasNCHW(
  const half* in, half* out, const half* scale, const half* biases, const half* mask,
  int n, int c, int s, int activation, cudaStream_t stream
) {
  const BiasGrid grid(false,n,c,s,"customCudaApplyCScaleBiasNCHW");
  launchScalarScaleBias<false>(grid,in,out,scale,biases,mask,c,s,activation,stream);
}
void customCudaApplyCScaleBiasNHWC(
  const float* in, float* out, const float* scale, const float* biases, const float* mask,
  int n, int s, int c, int activation, cudaStream_t stream
) {
  const BiasGrid grid(true,n,c,s,"customCudaApplyCScaleBiasNHWC");
  launchScalarScaleBias<true>(grid,in,out,scale,biases,mask,c,s,activation,stream);
}
void customCudaApplyCScaleBiasNHWC(
  const half* in, half* out, const half* scale, const half* biases, const half* mask,
  int n, int s, int c, int activation, cudaStream_t stream
) {
  const BiasGrid grid(true,n,c,s,"customCudaApplyCScaleBiasNHWC");
  const bool aligned = (((uintptr_t)in | (uintptr_t)out | (uintptr_t)scale | (uintptr_t)biases) & 15) == 0;
  if(c % 8 == 0 && aligned && useVec8ForCScaleBias(activation,(int64_t)n*s*c)) {
#ifdef KATAGO_GPU_HIP
    if(mask)
      launchApplyCScaleBiasNHWCHalfVec8<true>(in,out,scale,biases,mask,n*s,c,activation,stream);
    else
      launchApplyCScaleBiasNHWCHalfVec8<false>(in,out,scale,biases,nullptr,n*s,c,activation,stream);
#elif defined(KATAGO_GPU_CUDA)
    const int total = n*s*c/8;
    const int threads = 256;
    const int blocks = std::min((total+threads-1)/threads,65535);
    dispatchBiasActivation(activation,"customCudaApplyCScaleBiasNHWC",[&](auto tag) {
      launchApplyCScaleBiasNHWCHalfVec8<decltype(tag)::value>(in,out,scale,biases,mask,c,total,blocks,threads,stream);
    });
#endif
    return;
  }
  launchScalarScaleBias<true>(grid,in,out,scale,biases,mask,c,s,activation,stream);
}


//==============================================================================================
// Transformer support kernels
//==============================================================================================

//--------------------------------------------------------------------------------------------------------------
//--------------------------------------------------------------------------------------------------------------
// RoPE: Apply rotary position embeddings in-place.
// buf: [totalDim, seqLen*batchSize] column-major (totalDim = numBufHeads*qHeadDim, fast-moving).
// Each thread handles one (pair, xy, n, h) combination.

// Adjacent threads process consecutive pairs within one [batch,position]
// row. Keep both coordinates in float until each result is stored.
template<class T>
__device__ __forceinline__ void rotatePair(T* pair, float cosine, float sine) {
  const float x = loadAsFloat(pair[0]);
  const float y = loadAsFloat(pair[1]);
  storeFromFloat(pair[0],x*cosine - y*sine);
  storeFromFloat(pair[1],x*sine + y*cosine);
}

template<class T>
struct RotaryTables {
  const T* cosines;
  const T* sines;
  bool perHead;

  __device__ __forceinline__ void get(
    int kvHead, int pair, int pairs, int xy, int length, float& cosine, float& sine
  ) const {
    const int i = ((perHead ? kvHead*pairs : 0) + pair) * length + xy;
    cosine = loadAsFloat(cosines[i]);
    sine = loadAsFloat(sines[i]);
  }
};

// For learned frequencies, compute the angle on the device to avoid reading
// the much larger per-head table. CUDA and ROCm intentionally use different
// sincos implementations (see the contract at the top of this file).
struct RotaryFrequencies {
  const float* freqs;
  int width;

  __device__ __forceinline__ void get(
    int kvHead, int pair, int pairs, int xy, int, float& cosine, float& sine
  ) const {
    const int i = (kvHead*pairs + pair)*2;
    const float angle = (float)(xy % width) * freqs[i] + (float)(xy / width) * freqs[i+1];
    KATAGO_GPU_SINCOSF(angle,&sine,&cosine);
  }
};

template<bool Fused, class T, class Angles>
__global__ void rotateHeads(
  T* q, T* k, Angles angles, int length, int heads, int kvHeads, int dim, int qStride, int kStride, int pairs
) {
#ifndef KATAGO_GPU_SUPPORTS_FP16
  if(std::is_same<T,half>::value)
    return;
#endif
  const int hp = threadIdx.x;
  if(hp >= heads*pairs)
    return;
  const int xy = blockIdx.x;
  const int h = hp/pairs;
  const int p = hp%pairs;
  const int kv = h*kvHeads/heads;
  const size_t row = (size_t)blockIdx.y * length + xy;
  float cosine, sine;
  angles.get(kv,p,pairs,xy,length,cosine,sine);
  rotatePair(q + row*qStride + h*dim + 2*p,cosine,sine);
  // Only the first query sharing each key may write to it.
  if(Fused && h == kv*heads/kvHeads)
    rotatePair(k + row*kStride + kv*dim + 2*p,cosine,sine);
}

static int rotaryThreads(const char* name, bool fused, int heads, int kvHeads, int pairs, int dim) {
  if(fused && (kvHeads <= 0 || heads % kvHeads != 0))
    throw std::runtime_error("fused RoPE QK launchers require numHeads divisible by numKVHeads");
  // There is one block per token and no grid-stride loop. Never silently
  // truncate a large head count, including when the product exceeds int.
  const int64_t count = (int64_t)heads*pairs;
  if(count > 1024)
    throw std::runtime_error(
      std::string(name) + (fused ? ": numHeads*numPairs (" : ": numBufHeads*numPairs (") +
      std::to_string(count) + ") exceeds the 1024 threads/block limit");
  if(heads <= 0 || pairs <= 0 || dim < 2*pairs)
    throw std::runtime_error(std::string(name) + ": invalid rotary dimensions");
  return ((int)count + 31) / 32 * 32;
}

template<class T, class Angles>
static void launchRoPE(
  const char* name, T* buf, Angles angles, int batch, int length, int heads, int kvHeads,
  int dim, int pairs, cudaStream_t stream
) {
  const int threads = rotaryThreads(name,false,heads,kvHeads,pairs,dim);
  rotateHeads<false><<<dim3(length,batch),threads,0,stream>>>(
    buf,static_cast<T*>(nullptr),angles,length,heads,kvHeads,dim,heads*dim,0,pairs);
}

template<class T, class Angles>
static void launchRoPEQK(
  const char* name, T* q, T* k, Angles angles, int batch, int length, int heads, int kvHeads,
  int dim, int qStride, int kStride, int pairs, cudaStream_t stream
) {
  const int threads = rotaryThreads(name,true,heads,kvHeads,pairs,dim);
  rotateHeads<true><<<dim3(length,batch),threads,0,stream>>>(
    q,k,angles,length,heads,kvHeads,dim,qStride,kStride,pairs);
}


void customCudaApplyRoPE(
  float* buf, const float* cosTable, const float* sinTable,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int numPairs, bool learnableRope, cudaStream_t stream
) {
  launchRoPE(
    "customCudaApplyRoPE",buf,RotaryTables<float>{cosTable,sinTable,learnableRope},
    batchSize,seqLen,numBufHeads,numKVHeads,qHeadDim,numPairs,stream);
}

void customCudaApplyRoPE(
  half* buf, const half* cosTable, const half* sinTable,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int numPairs, bool learnableRope, cudaStream_t stream
) {
  launchRoPE(
    "customCudaApplyRoPE",buf,RotaryTables<half>{cosTable,sinTable,learnableRope},
    batchSize,seqLen,numBufHeads,numKVHeads,qHeadDim,numPairs,stream);
}

void customCudaApplyRoPELearnableRecompute(
  float* buf, const float* freqs,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int numPairs, int nnXLen, cudaStream_t stream
) {
  if(nnXLen <= 0)
    throw std::runtime_error("RoPE requires a positive board width");
  launchRoPE(
    "customCudaApplyRoPELearnableRecompute",buf,RotaryFrequencies{freqs,nnXLen},
    batchSize,seqLen,numBufHeads,numKVHeads,qHeadDim,numPairs,stream);
}

void customCudaApplyRoPELearnableRecompute(
  half* buf, const float* freqs,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int numPairs, int nnXLen, cudaStream_t stream
) {
  if(nnXLen <= 0)
    throw std::runtime_error("RoPE requires a positive board width");
  launchRoPE(
    "customCudaApplyRoPELearnableRecompute",buf,RotaryFrequencies{freqs,nnXLen},
    batchSize,seqLen,numBufHeads,numKVHeads,qHeadDim,numPairs,stream);
}

void customCudaApplyRoPEQK(
  float* qBuf, float* kBuf, const float* cosTable, const float* sinTable,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qStride, int kvStride, int numPairs, bool learnableRope, cudaStream_t stream
) {
  launchRoPEQK(
    "customCudaApplyRoPEQK",qBuf,kBuf,RotaryTables<float>{cosTable,sinTable,learnableRope},
    batchSize,seqLen,numHeads,numKVHeads,qHeadDim,qStride,kvStride,numPairs,stream);
}

void customCudaApplyRoPEQK(
  half* qBuf, half* kBuf, const half* cosTable, const half* sinTable,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qStride, int kvStride, int numPairs, bool learnableRope, cudaStream_t stream
) {
  launchRoPEQK(
    "customCudaApplyRoPEQK",qBuf,kBuf,RotaryTables<half>{cosTable,sinTable,learnableRope},
    batchSize,seqLen,numHeads,numKVHeads,qHeadDim,qStride,kvStride,numPairs,stream);
}

void customCudaApplyRoPEQKLearnableRecompute(
  float* qBuf, float* kBuf, const float* freqs,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qStride, int kvStride, int numPairs, int nnXLen, cudaStream_t stream
) {
  if(nnXLen <= 0)
    throw std::runtime_error("RoPE requires a positive board width");
  launchRoPEQK(
    "customCudaApplyRoPEQKLearnableRecompute",qBuf,kBuf,RotaryFrequencies{freqs,nnXLen},
    batchSize,seqLen,numHeads,numKVHeads,qHeadDim,qStride,kvStride,numPairs,stream);
}

void customCudaApplyRoPEQKLearnableRecompute(
  half* qBuf, half* kBuf, const float* freqs,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qStride, int kvStride, int numPairs, int nnXLen, cudaStream_t stream
) {
  if(nnXLen <= 0)
    throw std::runtime_error("RoPE requires a positive board width");
  // Retain the aligned half-vector fast path and the same admission checks.
  rotaryThreads("customCudaApplyRoPEQKLearnableRecompute",true,numHeads,numKVHeads,numPairs,qHeadDim);
  if(numPairs % 4 == 0 && qHeadDim % 8 == 0 && qStride % 8 == 0 && kvStride % 8 == 0 &&
     ((((uintptr_t)qBuf) | ((uintptr_t)kBuf)) & 15) == 0) {
    int totalTokens = batchSize * seqLen;
    int totalThreads = totalTokens * numKVHeads * (numPairs / 4);
    int nThreads = 256;
    applyRoPEQKLearnableRecomputeHalfVecKernel<<<(totalThreads + nThreads - 1) / nThreads, nThreads, 0, stream>>>(
      qBuf, kBuf, freqs, totalTokens, seqLen, numHeads, numKVHeads, qHeadDim, qStride, kvStride, numPairs, nnXLen);
    return;
  }
  launchRoPEQK(
    "customCudaApplyRoPEQKLearnableRecompute",qBuf,kBuf,RotaryFrequencies{freqs,nnXLen},
    batchSize,seqLen,numHeads,numKVHeads,qHeadDim,qStride,kvStride,numPairs,stream);
}

//Wrapper for the CUDA-only tensor-core flash attention (see cudaflashmma.cuh). On builds
//without it (ROCm), always reports unsupported so the caller falls back.
bool customCudaFlashAttentionMma(
  const half* Q, const half* K, const half* V, const half* mask, half* output,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int vHeadDim,
  int qStride, int kvStride, bool fp16Accum, cudaStream_t stream
) {
#ifdef KATAGO_HAS_FLASH_MMA
  return launchFlashAttentionMma(
    Q, K, V, mask, output, batchSize, seqLen, numHeads, numKVHeads, qHeadDim, vHeadDim,
    qStride, kvStride, fp16Accum, stream);
#else
  (void)Q; (void)K; (void)V; (void)mask; (void)output;
  (void)batchSize; (void)seqLen; (void)numHeads; (void)numKVHeads; (void)qHeadDim; (void)vHeadDim;
  (void)qStride; (void)kvStride; (void)fp16Accum; (void)stream;
  return false;
#endif
}

bool customCudaFlashAttentionMmaSupportsShape(int numHeads, int numKVHeads, int qHeadDim, int vHeadDim) {
#ifdef KATAGO_HAS_FLASH_MMA
  return flashAttentionMmaSupportsShape(numHeads, numKVHeads, qHeadDim, vHeadDim);
#else
  (void)numHeads; (void)numKVHeads; (void)qHeadDim; (void)vHeadDim;
  return false;
#endif
}

bool customCudaFlashAttentionMmaSupported() {
#ifdef KATAGO_HAS_FLASH_MMA
  return flashAttentionMmaSupportedOnCurrentDevice();
#else
  return false;
#endif
}

//--------------------------------------------------------------------------------------------------------------
// FlashAttention-style scaled dot product attention with online softmax (tiled).
// Grid: (numQGroups, numHeads, batchSize), block: BLOCK_Q threads.
// Each thread handles Q_PER_THREAD query positions, separated by BLOCK_Q within a workgroup.
// BLOCK_KV K/V rows are loaded into shared memory and reused across BLOCK_Q*Q_PER_THREAD queries.
// Layout: BSHD row-major (see header). Templated on qHeadDim/vHeadDim so inner loops unroll.
//
// Coalescing notes: K/V row stride in memory is qHeadDim/vHeadDim (== inner D dim of BSHD), so the
// cooperative tile-load loop reads consecutive D values across the warp -> fully coalesced if
// qHeadDim is a multiple of 32 (or BLOCK_Q divides qHeadDim cleanly).

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD, typename T>
__device__ __forceinline__
void flashAttentionTiledImpl(
  const T* Q, const T* K, const T* V, const T* mask, T* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
  const int tid = threadIdx.x;
  const int qBlockStart = blockIdx.x * (BLOCK_Q * Q_PER_THREAD);
  const int n = blockIdx.z;
  const int h = blockIdx.y;
  const int kvh = h * numKVHeads / numHeads;

  const int qTotalDim = numHeads * qHeadDim;
  const int kTotalDim = numKVHeads * qHeadDim;
  const int vTotalDim = numKVHeads * vHeadDim;
  const int oTotalDim = numHeads * vHeadDim;

  constexpr int K_TILE_STRIDE = qHeadDim;
  constexpr int V_TILE_STRIDE = vHeadDim;
  __shared__ float kTile[BLOCK_KV * K_TILE_STRIDE];
  __shared__ float vTile[BLOCK_KV * V_TILE_STRIDE];
  __shared__ float kMaskTile[BLOCK_KV];

  float qReg[Q_PER_THREAD * qHeadDim];
  float qMask[Q_PER_THREAD];
  float runningMax[Q_PER_THREAD];
  float runningSum[Q_PER_THREAD];
  float acc[Q_PER_THREAD * vHeadDim];

  // Load Q for the Q_PER_THREAD positions this thread owns.
  #pragma unroll
  for(int qi = 0; qi < Q_PER_THREAD; qi++) {
    int qPos = qBlockStart + qi * BLOCK_Q + tid;
    qMask[qi] = 0.0f;
    if(qPos < seqLen) {
      if(mask != NULL) {
        qMask[qi] = (float)mask[n * seqLen + qPos];
      } else {
        qMask[qi] = 1.0f;
      }
      if(qMask[qi] != 0.0f) {
        const T* qPtr = Q + ((size_t)n * seqLen + qPos) * qTotalDim + h * qHeadDim;
        #pragma unroll
        for(int d = 0; d < qHeadDim; d++) qReg[qi * qHeadDim + d] = (float)qPtr[d];
      }
    }
    runningMax[qi] = -1e30f;
    runningSum[qi] = 0.0f;
    #pragma unroll
    for(int d = 0; d < vHeadDim; d++) acc[qi * vHeadDim + d] = 0.0f;
  }

  // Iterate over K/V in BLOCK_KV-row tiles.
  for(int kvStart = 0; kvStart < seqLen; kvStart += BLOCK_KV) {
    // Cooperatively load K tile: BLOCK_KV rows of qHeadDim values (stride K_TILE_STRIDE).
    #pragma unroll
    for(int t = tid; t < BLOCK_KV * qHeadDim; t += BLOCK_Q) {
      int tileKPos = t / qHeadDim;
      int tileD = t % qHeadDim;
      int globalKPos = kvStart + tileKPos;
      float v = 0.0f;
      if(globalKPos < seqLen) {
        const T* kPtr = K + ((size_t)n * seqLen + globalKPos) * kTotalDim + kvh * qHeadDim;
        v = (float)kPtr[tileD];
      }
      kTile[tileKPos * K_TILE_STRIDE + tileD] = v;
    }
    // Cooperatively load V tile: BLOCK_KV rows of vHeadDim values (stride V_TILE_STRIDE).
    #pragma unroll
    for(int t = tid; t < BLOCK_KV * vHeadDim; t += BLOCK_Q) {
      int tileKPos = t / vHeadDim;
      int tileD = t % vHeadDim;
      int globalKPos = kvStart + tileKPos;
      float v = 0.0f;
      if(globalKPos < seqLen) {
        const T* vPtr = V + ((size_t)n * seqLen + globalKPos) * vTotalDim + kvh * vHeadDim;
        v = (float)vPtr[tileD];
      }
      vTile[tileKPos * V_TILE_STRIDE + tileD] = v;
    }
    // Cooperatively load mask tile.
    for(int t = tid; t < BLOCK_KV; t += BLOCK_Q) {
      int globalKPos = kvStart + t;
      float m = 0.0f;
      if(globalKPos < seqLen) {
        m = (mask != NULL) ? (float)mask[n * seqLen + globalKPos] : 1.0f;
      }
      kMaskTile[t] = m;
    }
    __syncthreads();

    int kvEnd = min(BLOCK_KV, seqLen - kvStart);

    // Each thread updates its Q_PER_THREAD queries against the shared K/V tile.
    #pragma unroll
    for(int qi = 0; qi < Q_PER_THREAD; qi++) {
      int qPos = qBlockStart + qi * BLOCK_Q + tid;
      if(qPos >= seqLen || qMask[qi] == 0.0f) continue;

      for(int tk = 0; tk < kvEnd; tk++) {
        if(kMaskTile[tk] == 0.0f) continue;

        float dot = 0.0f;
        #pragma unroll
        for(int d = 0; d < qHeadDim; d++) {
          dot += qReg[qi * qHeadDim + d] * kTile[tk * K_TILE_STRIDE + d];
        }
        dot *= scale;

        float newMax = fmaxf(runningMax[qi], dot);
        float expOldMax = __expf(runningMax[qi] - newMax);
        float expCur = __expf(dot - newMax);

        #pragma unroll
        for(int d = 0; d < vHeadDim; d++) {
          acc[qi * vHeadDim + d] = acc[qi * vHeadDim + d] * expOldMax + expCur * vTile[tk * V_TILE_STRIDE + d];
        }
        runningSum[qi] = runningSum[qi] * expOldMax + expCur;
        runningMax[qi] = newMax;
      }
    }
    __syncthreads();
  }

  // Write outputs.
  #pragma unroll
  for(int qi = 0; qi < Q_PER_THREAD; qi++) {
    int qPos = qBlockStart + qi * BLOCK_Q + tid;
    if(qPos >= seqLen) continue;
    T* outRow = output + ((size_t)n * seqLen + qPos) * oTotalDim + h * vHeadDim;
    if(qMask[qi] == 0.0f) {
      #pragma unroll
      for(int d = 0; d < vHeadDim; d++) outRow[d] = (T)0.0f;
    } else {
      float invSum = (runningSum[qi] > 0.0f) ? (1.0f / runningSum[qi]) : 0.0f;
      #pragma unroll
      for(int d = 0; d < vHeadDim; d++) outRow[d] = (T)(acc[qi * vHeadDim + d] * invSum);
    }
  }
}

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD>
__global__
void flashAttentionKernelFloat(
  const float* Q, const float* K, const float* V, const float* mask, float* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
  flashAttentionTiledImpl<qHeadDim, vHeadDim, BLOCK_Q, BLOCK_KV, Q_PER_THREAD, float>(
    Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);
}

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD>
__global__
void flashAttentionKernelHalf(
  const half* Q, const half* K, const half* V, const half* mask, half* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  flashAttentionTiledImpl<qHeadDim, vHeadDim, BLOCK_Q, BLOCK_KV, Q_PER_THREAD, half>(
    Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);
#endif
}

// Dispatch: pick template instantiation by (qHeadDim, vHeadDim). Add more shapes as needed.

#define FA_LAUNCH_FLOAT(QD, VD, BQ, BKV, QPT)                                   \
  do {                                                                          \
    int totalQPerBlock = (BQ) * (QPT);                                          \
    dim3 grid((seqLen + totalQPerBlock - 1) / totalQPerBlock, numHeads, batchSize); \
    flashAttentionKernelFloat<(QD), (VD), (BQ), (BKV), (QPT)><<<grid, (BQ), 0, stream>>>( \
      Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);              \
  } while(0)

#define FA_LAUNCH_HALF(QD, VD, BQ, BKV, QPT)                                    \
  do {                                                                          \
    int totalQPerBlock = (BQ) * (QPT);                                          \
    dim3 grid((seqLen + totalQPerBlock - 1) / totalQPerBlock, numHeads, batchSize); \
    flashAttentionKernelHalf<(QD), (VD), (BQ), (BKV), (QPT)><<<grid, (BQ), 0, stream>>>(  \
      Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);              \
  } while(0)

void customCudaFlashAttention(
  const float* Q, const float* K, const float* V, const float* mask, float* output,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int vHeadDim, cudaStream_t stream
) {
  if(batchSize > 65535 || numHeads > 65535)
    throw std::runtime_error("customCudaFlashAttention: batchSize or numHeads too large");
  float scale = 1.0f / sqrtf((float)qHeadDim);
  // Only (qHeadDim,vHeadDim) pairs that stay comfortably under the 255-register-per-thread cap on
  // EVERY target arch are instantiated. The per-thread qReg[qHeadDim]+acc[vHeadDim] arrays (at
  // Q_PER_THREAD=1) dominate register use, and ptxas allocation varies by arch: pairs with a head dim
  // >= 96 measure ~226-254 regs on sm_80 (clean) but spill on sm_120 (Blackwell), a perf cliff. So
  // 96/64, 64/96, 96/96, 128/64, 64/128 and 128/128 are deliberately left unsupported until the
  // kernel is restructured (e.g. accumulator/Q tiles in shared memory) to fit large dims under the
  // cap on all archs. BLOCK_Q/BLOCK_KV tuning can't fix this (the spill is from the per-thread arrays).
  if(qHeadDim == 32 && vHeadDim == 32) FA_LAUNCH_FLOAT(32, 32, 128, 32, 1);
  else if(qHeadDim == 32 && vHeadDim == 16) FA_LAUNCH_FLOAT(32, 16, 128, 32, 1);
  else if(qHeadDim == 64 && vHeadDim == 64) FA_LAUNCH_FLOAT(64, 64, 128, 32, 1);
  else if(qHeadDim == 64 && vHeadDim == 32) FA_LAUNCH_FLOAT(64, 32, 128, 32, 1);
  else if(qHeadDim == 32 && vHeadDim == 64) FA_LAUNCH_FLOAT(32, 64, 128, 32, 1);
  else throw std::runtime_error("customCudaFlashAttention: unsupported (qHeadDim,vHeadDim) combination");
}
void customCudaFlashAttention(
  const half* Q, const half* K, const half* V, const half* mask, half* output,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int vHeadDim, cudaStream_t stream
) {
  if(batchSize > 65535 || numHeads > 65535)
    throw std::runtime_error("customCudaFlashAttention: batchSize or numHeads too large");
  float scale = 1.0f / sqrtf((float)qHeadDim);
  // See the float overload above for why only these small pairs are instantiated (255-register cap,
  // arch-dependent spills for head dims >= 96).
  if(qHeadDim == 32 && vHeadDim == 32) FA_LAUNCH_HALF(32, 32, 128, 32, 1);
  else if(qHeadDim == 32 && vHeadDim == 16) FA_LAUNCH_HALF(32, 16, 128, 32, 1);
  else if(qHeadDim == 64 && vHeadDim == 64) FA_LAUNCH_HALF(64, 64, 128, 32, 1);
  else if(qHeadDim == 64 && vHeadDim == 32) FA_LAUNCH_HALF(64, 32, 128, 32, 1);
  else if(qHeadDim == 32 && vHeadDim == 64) FA_LAUNCH_HALF(32, 64, 128, 32, 1);
  else throw std::runtime_error("customCudaFlashAttention: unsupported (qHeadDim,vHeadDim) combination");
}

#undef FA_LAUNCH_FLOAT
#undef FA_LAUNCH_HALF

bool customCudaFlashAttentionSupportsShape(int qHeadDim, int vHeadDim) {
  // Must match the instantiated pairs in the two launchers above.
  return
    (qHeadDim == 32 && vHeadDim == 32) ||
    (qHeadDim == 32 && vHeadDim == 16) ||
    (qHeadDim == 64 && vHeadDim == 64) ||
    (qHeadDim == 64 && vHeadDim == 32) ||
    (qHeadDim == 32 && vHeadDim == 64);
}

//--------------------------------------------------------------------------------------------------------------
// Convert mask [batchSize, seqLen] (0/1) into a fully-materialized additive attention bias of shape
// [batchSize, seqLen, seqLen] suitable for cuDNN SDPA's `[B, 1, S, S]` bias input.
//   bias[b, q, k] = (mask[b, k] != 0 ? 0 : -3e4).
// Note: the q dim is fully replicated since the mask only depends on k.
//
// The constant must be a large finite negative to avoid any chance of misbehavior in
// cuDNN's softmax, and it must fit in fp16 (max ~65504) since the bias tensor's dtype must match
// Q/K/V's. We use -3e4, the largest round value that leaves fp16 headroom for the model's own
// logits on top. Measured logit magnitudes on real models as of mid-2026 are < ~500.
//
// Threading: one thread per (b, q, k). Inner-most (warp) axis = k so we write contiguous bytes per
// (b, q) row. Each thread broadcast-reads mask[b, k], so within a warp all 32 lanes read consecutive
// halfs from mask[b, k..k+32) - fully coalesced.

__global__
void maskToAttnBiasFullKernel(const float* mask, float* outBias, int seqLen) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int q = blockIdx.y;
  int b = blockIdx.z;
  if(k >= seqLen)
    return;
  float m = mask[b * seqLen + k];
  outBias[((size_t)b * seqLen + q) * seqLen + k] = (m != 0.0f) ? 0.0f : -3e4f;
}

__global__
void maskToAttnBiasFullHalfKernel(const half* mask, half* outBias, int seqLen) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int q = blockIdx.y;
  int b = blockIdx.z;
  if(k >= seqLen)
    return;
  float m = __half2float(mask[b * seqLen + k]);
  outBias[((size_t)b * seqLen + q) * seqLen + k] = __float2half((m != 0.0f) ? 0.0f : -3e4f);
#endif
}

void customCudaMaskToAttnBiasFull(const float* mask, float* outBias, int batchSize, int seqLen, cudaStream_t stream) {
  if(batchSize <= 0 || seqLen <= 0)
    return;
  int threads = 128;
  dim3 blocks((seqLen + threads - 1) / threads, seqLen, batchSize);
  maskToAttnBiasFullKernel<<<blocks, threads, 0, stream>>>(mask, outBias, seqLen);
}
void customCudaMaskToAttnBiasFull(const half* mask, half* outBias, int batchSize, int seqLen, cudaStream_t stream) {
  if(batchSize <= 0 || seqLen <= 0)
    return;
  int threads = 128;
  dim3 blocks((seqLen + threads - 1) / threads, seqLen, batchSize);
  maskToAttnBiasFullHalfKernel<<<blocks, threads, 0, stream>>>(mask, outBias, seqLen);
}

//--------------------------------------------------------------------------------------------------------------
// SwiGLU: out[i] = SiLU(a[i]) * b[i]

__global__
void swiGLUKernel(const float* a, const float* b, float* out, int size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < size) {
    out[idx] = siluf(a[idx]) * b[idx];
  }
}

// Grid-stride pattern (mirrors OpenCL transformerSwiGLU): each thread handles ELTS_PER_THREAD
// half2 pairs separated by blockDim.x. swiGLU is purely memory-bound, so the win is issuing wide
// (32-bit half2) loads/stores instead of scalar 16-bit ones to better use memory bandwidth.
// Operates on pairCount = size/2 half2 elements; a scalar tail handles an odd final element.
template<int ELTS_PER_THREAD>
__global__
void swiGLUHalfStrideKernel(const half* a, const half* b, half* out, int size)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const half2* a2 = reinterpret_cast<const half2*>(a);
  const half2* b2 = reinterpret_cast<const half2*>(b);
  half2* out2 = reinterpret_cast<half2*>(out);
  int pairCount = size >> 1;
  int tileStart = blockIdx.x * blockDim.x * ELTS_PER_THREAD;
  int lid = threadIdx.x;
  #pragma unroll
  for(int d = 0; d < ELTS_PER_THREAD; d++) {
    int p = tileStart + d * blockDim.x + lid;
    if(p < pairCount) {
      half2 av = a2[p];
      half2 bv = b2[p];
      float a0 = __half2float(__low2half(av));
      float a1 = __half2float(__high2half(av));
      float b0 = __half2float(__low2half(bv));
      float b1 = __half2float(__high2half(bv));
      out2[p] = __halves2half2(__float2half(siluf(a0) * b0), __float2half(siluf(a1) * b1));
    }
  }
  // Tail: if size is odd, the last element isn't covered by any half2 pair. Handle it once.
  if((size & 1) != 0) {
    int last = size - 1;
    if(blockIdx.x == 0 && lid == 0) {
      float av = __half2float(a[last]);
      float bv = __half2float(b[last]);
      out[last] = __float2half(siluf(av) * bv);
    }
  }
#else
  (void)a; (void)b; (void)out; (void)size;
#endif
}

void customCudaSwiGLU(const float* a, const float* b, float* out, int size, cudaStream_t stream) {
  if(size <= 0)
    return;
  int threads = targetNumThreads;
  int blocks = (size + threads - 1) / threads;
  swiGLUKernel<<<blocks, threads, 0, stream>>>(a, b, out, size);
}
#ifdef KATAGO_GPU_HIP
// Vectorized variant (ROCm only, see applyCScaleBiasNHWCHalfVec8Kernel): one thread per 8
// consecutive elements with 16-byte accesses. Same per-element arithmetic as the kernel above.
__global__
void swiGLUHalfVec8Kernel(const half* a, const half* b, half* out, int size8)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= size8)
    return;
  const size_t offset = (size_t)t * 8;
  uint4 av = *(const uint4*)(a + offset);
  const uint4 bv = *(const uint4*)(b + offset);
  half* ha = (half*)&av;
  const half* hb = (const half*)&bv;
  #pragma unroll
  for(int e = 0; e < 8; e++)
    ha[e] = __float2half(siluf(__half2float(ha[e])) * __half2float(hb[e]));
  *(uint4*)(out + offset) = av;
#else
  (void)a; (void)b; (void)out; (void)size8;
#endif
}
#endif  // KATAGO_GPU_HIP

void customCudaSwiGLU(const half* a, const half* b, half* out, int size, cudaStream_t stream) {
  if(size <= 0)
    return;
#ifdef KATAGO_GPU_HIP
  // About 1.5x faster at the transformer FFN sizes of small batches.
  if(size % 8 == 0 && isAligned16(a) && isAligned16(b) && isAligned16(out)) {
    const int size8 = size / 8;
    const int threads = 256;
    swiGLUHalfVec8Kernel<<<(size8 + threads - 1) / threads, threads, 0, stream>>>(a, b, out, size8);
    return;
  }
#endif
  constexpr int ELTS_PER_THREAD = 4;  // half2 pairs per thread
  int threads = 256;
  int pairCount = size >> 1;
  int blocks = (pairCount + threads * ELTS_PER_THREAD - 1) / (threads * ELTS_PER_THREAD);
  if(blocks < 1) blocks = 1;  // ensure the odd-size tail still gets a block
  swiGLUHalfStrideKernel<ELTS_PER_THREAD><<<blocks, threads, 0, stream>>>(a, b, out, size);
}

//--------------------------------------------------------------------------------------------------------------
// Masked residual add: trunk[i] += residual[i] * mask[spatial_idx]
// NCHW: trunk/residual [n, c, xy], mask [n, xy]
// NHWC: trunk/residual [n, xy, c], mask [n, xy]

template<bool NHWC, class T>
__global__ void maskedResidualAdd(T* trunk, const T* residual, const T* mask, int cSize, int xySize) {
#ifndef KATAGO_GPU_SUPPORTS_FP16
  if(std::is_same<T,half>::value)
    return;
#endif
  const int x = blockIdx.x*blockDim.x + threadIdx.x;
  const int y = blockIdx.y*blockDim.y + threadIdx.y;
  const int c = NHWC ? x : y;
  const int xy = NHWC ? y : x;
  if(c >= cSize || xy >= xySize)
    return;
  const int n = blockIdx.z;
  const int i = biasOffset<NHWC>(n,c,xy,cSize,xySize);
  const float m = mask != nullptr ? loadAsFloat(mask[n*xySize+xy]) : 1.0f;
  storeFromFloat(trunk[i],loadAsFloat(trunk[i]) + loadAsFloat(residual[i])*m);
}

template<bool NHWC, class T>
static void launchMaskedAdd(T* trunk, const T* residual, const T* mask, int n, int c, int xy, cudaStream_t stream) {
  const char* name = NHWC ? "customCudaMaskedResidualAddNHWC" : "customCudaMaskedResidualAddNCHW";
  if(n > 65535)
    throw std::runtime_error(std::string(name) + ": nSize too large");
  checkBufferIndexFitsInt(n,c,xy,name);
  int tx,bx,ty,by;
  splitThreadsAcrossDim01(NHWC ? c : xy,NHWC ? xy : c,tx,bx,ty,by);
  maskedResidualAdd<NHWC><<<dim3(bx,by,n),dim3(tx,ty),0,stream>>>(trunk,residual,mask,c,xy);
}

void customCudaMaskedResidualAddNCHW(float* trunk, const float* residual, const float* mask, int n, int c, int xy, cudaStream_t stream) {
  launchMaskedAdd<false>(trunk,residual,mask,n,c,xy,stream);
}
void customCudaMaskedResidualAddNCHW(half* trunk, const half* residual, const half* mask, int n, int c, int xy, cudaStream_t stream) {
  launchMaskedAdd<false>(trunk,residual,mask,n,c,xy,stream);
}
void customCudaMaskedResidualAddNHWC(float* trunk, const float* residual, const float* mask, int n, int xy, int c, cudaStream_t stream) {
  launchMaskedAdd<true>(trunk,residual,mask,n,c,xy,stream);
}

#ifdef KATAGO_GPU_HIP
// Vectorized variant (ROCm only, see applyCScaleBiasNHWCHalfVec8Kernel): one thread per 8
// consecutive channels (16-byte accesses), same arithmetic.
__global__
void maskedResidualAddNHWCHalfVec8Kernel(half* trunk, const half* residual, const half* mask, int numPositions, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int c8Size = cSize / 8;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= numPositions * c8Size)
    return;
  const int pos = t / c8Size;
  const float m = (mask != NULL) ? __half2float(mask[pos]) : 1.0f;
  uint4 tv = ((const uint4*)trunk)[t];
  const uint4 rv = ((const uint4*)residual)[t];
  half* ht = (half*)&tv;
  const half* hr = (const half*)&rv;
  #pragma unroll
  for(int e = 0; e < 8; e++)
    ht[e] = __float2half(__half2float(ht[e]) + __half2float(hr[e]) * m);
  ((uint4*)trunk)[t] = tv;
#else
  //Do nothing, FP16 not supported
#endif
}
#endif

void customCudaMaskedResidualAddNHWC(half* trunk, const half* residual, const half* mask, int nSize, int xySize, int cSize, cudaStream_t stream) {
#ifdef KATAGO_GPU_HIP
  if(cSize % 8 == 0 && isAligned16(trunk) && isAligned16(residual)) {
    if(nSize > 65535)
      throw std::runtime_error("customCudaMaskedResidualAddNHWC: nSize too large");
    checkBufferIndexFitsInt(nSize,xySize,cSize,"customCudaMaskedResidualAddNHWC");
    const int total = nSize * xySize * (cSize / 8);
    maskedResidualAddNHWCHalfVec8Kernel<<<(total + 255) / 256, 256, 0, stream>>>(trunk, residual, mask, nSize * xySize, cSize);
    return;
  }
#endif
  launchMaskedAdd<true>(trunk,residual,mask,nSize,cSize,xySize,stream);
}

//--------------------------------------------------------------------------------------------------------------
// RMSNorm with gamma/beta/activation (for trunk tip, non-spatial mode).
// NHWC: input/output [n, xy, c], gamma/beta [c], mask [n, xy]
// Each block handles one (n, xy) position.

// The fallback also handles NCHW [n,c,xy]. A fused residual update uses
// input as the delta and stores back to the trunk before normalization.
__device__ __forceinline__ float rmsActivation(float value, int activation) {
  if(activation == ACTIVATION_RELU) return fmaxf(value,0.0f);
  if(activation == ACTIVATION_MISH) return mishf(value);
  if(activation == ACTIVATION_SILU) return siluf(value);
  return value;
}

template<bool NHWC, bool Residual, class T>
__global__ void rowRMSNorm(
  T* trunk, const T* input, T* out, const T* gamma, const T* beta, const T* mask,
  int xySize, int cSize, float epsilon, int activation
) {
#ifndef KATAGO_GPU_SUPPORTS_FP16
  if(std::is_same<T,half>::value)
    return;
#endif
  extern __shared__ float rmsShared[];
  const int tid = threadIdx.x;
  const int pos = blockIdx.x;
  const int n = pos / xySize;
  const int xy = pos % xySize;
  const size_t start = NHWC ? (size_t)pos*cSize : (size_t)n*cSize*xySize + xy;
  const int stride = NHWC ? 1 : xySize;
  const float m = mask != nullptr ? loadAsFloat(mask[pos]) : 1.0f;
  const T* values = Residual ? trunk : input;

  float acc = 0.0f;
  for(int c = tid; c<cSize; c += blockDim.x) {
    const size_t i = start + c*stride;
    // Storing and reloading preserves the rounding of the unfused FP16 path.
    if(Residual)
      storeFromFloat(trunk[i],loadAsFloat(trunk[i]) + loadAsFloat(input[i])*m);
    const float v = loadAsFloat(values[i])*m;
    acc += v*v;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int step = blockDim.x/2; step>0; step >>= 1) {
    if(tid < step)
      rmsShared[tid] += rmsShared[tid+step];
    __syncthreads();
  }
  const float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);
  for(int c = tid; c<cSize; c += blockDim.x) {
    const size_t i = start + c*stride;
    const float v = loadAsFloat(values[i]) * m * rms * loadAsFloat(gamma[c]) + loadAsFloat(beta[c]);
    storeFromFloat(out[i],rmsActivation(v,activation)*m);
  }
}

template<bool NHWC, bool Residual, class T>
static void launchRowRMSNorm(
  T* trunk, const T* input, T* out, const T* gamma, const T* beta, const T* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  int threads = 1;
  while(threads < cSize && threads < targetNumThreads)
    threads *= 2;
  rowRMSNorm<NHWC,Residual><<<nSize*xySize,threads,threads*sizeof(float),stream>>>(
    trunk,input,out,gamma,beta,mask,xySize,cSize,epsilon,activation);
}


// Lane count of a warp (CUDA) / wavefront (ROCm), for device code. On CUDA this is a literal so
// the reduction unrolls and the warp-id arithmetic stays a shift. On ROCm it has to be the runtime
// warpSize: wavefronts are 64 lanes on CDNA and either width on RDNA, and one binary can target
// both, so there is no compile-time answer.
#ifdef KATAGO_GPU_CUDA
#define KATAGO_WARP_LANES 32
#else
#define KATAGO_WARP_LANES warpSize
#endif

// Sum one value per lane across a warp/wavefront.
__device__ __forceinline__ float warpReduceSumFloat(float acc) {
#ifdef KATAGO_GPU_CUDA
  #pragma unroll
  for(int off = KATAGO_WARP_LANES / 2; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
#else
  for(int off = KATAGO_WARP_LANES / 2; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off);
#endif
  return acc;
}

// Thread-block sizes for the shuffle-reducing kernels below must be a whole number of warps. This
// is the host-side multiple to round to: 64 on ROCm regardless of the actual wavefront width,
// which is a multiple of 32 and so is warp-aligned on wave32 RDNA as well.
#ifdef KATAGO_GPU_CUDA
static constexpr int gpuWarpBlockMultiple = 32;
#else
static constexpr int gpuWarpBlockMultiple = 64;
#endif

// Vectorized half2 path: each thread loads ELTS_PER_THREAD half2 values (= 2*ELTS_PER_THREAD halfs).
// Block size = cSize / (2 * ELTS_PER_THREAD), which the launcher only picks when it is a whole
// number of warps. In-row values are kept in registers across the two passes so the kernel reads
// `in` only once. Per-warp shuffle reduction, then one inter-warp reduction in shared memory.
//
// Requires cSize % (2 * ELTS_PER_THREAD) == 0.

template<int ELTS_PER_THREAD, bool Residual>
__global__
void rmsNormGammaBetaNHWCHalfVecKernel(
  half* trunk, const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  constexpr int VALS_PER_THREAD = 2 * ELTS_PER_THREAD;
  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  const half2* inRow2 = reinterpret_cast<const half2*>(in + (size_t)pos * cSize);
  half2* trunkRow = Residual ? reinterpret_cast<half2*>(trunk + (size_t)pos*cSize) : nullptr;
  const half2* gamma2 = reinterpret_cast<const half2*>(gamma);
  const half2* beta2  = reinterpret_cast<const half2*>(beta);
  half2* outRow2 = reinterpret_cast<half2*>(out + (size_t)pos * cSize);

  // Stage 1: load all of this thread's values into registers, compute sum of squares.
  float vals[VALS_PER_THREAD];
  float acc = 0.0f;
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;       // half2-pair index
    half2 v2 = inRow2[idx2];
    if(Residual) {
      const half2 prev = trunkRow[idx2];
      const half lo = __float2half(__half2float(__low2half(prev)) + __half2float(__low2half(v2))*maskVal);
      const half hi = __float2half(__half2float(__high2half(prev)) + __half2float(__high2half(v2))*maskVal);
      v2 = __halves2half2(lo,hi);
      trunkRow[idx2] = v2;
    }
    float v0 = __half2float(__low2half(v2)) * maskVal;
    float v1 = __half2float(__high2half(v2)) * maskVal;
    vals[2*e]     = v0;
    vals[2*e + 1] = v1;
    acc += v0 * v0 + v1 * v1;
  }

  // Stage 2: warp reduce, then inter-warp reduce via shared memory.
  acc = warpReduceSumFloat(acc);
  __shared__ float warpSums[32];  // blockDim is capped at 512, so at most 16 warps are used.
  int warpId = tid / KATAGO_WARP_LANES;
  int laneId = tid % KATAGO_WARP_LANES;
  if(laneId == 0) warpSums[warpId] = acc;
  __syncthreads();

  // First warp combines per-warp sums. blockDim is at most 512 and a warp is at least 32 lanes,
  // so numWarps is at most 16 and always fits in one warp.
  int numWarps = ((int)blockDim.x + KATAGO_WARP_LANES - 1) / KATAGO_WARP_LANES;
  float total = 0.0f;
  if(tid < numWarps) total = warpSums[tid];
  if(tid < KATAGO_WARP_LANES) {
    total = warpReduceSumFloat(total);
    if(tid == 0) warpSums[0] = total;
  }
  __syncthreads();
  float rms = rsqrtf(warpSums[0] / (float)cSize + epsilon);

  // Stage 3: compute output, reusing `vals` from registers.
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;
    half2 g2 = gamma2[idx2];
    half2 b2 = beta2[idx2];
    float g0 = __half2float(__low2half(g2));
    float g1 = __half2float(__high2half(g2));
    float b0 = __half2float(__low2half(b2));
    float b1 = __half2float(__high2half(b2));
    float o0 = vals[2*e]     * rms * g0 + b0;
    float o1 = vals[2*e + 1] * rms * g1 + b1;
    if(activation == ACTIVATION_RELU) {
      o0 = fmaxf(o0, 0.0f);
      o1 = fmaxf(o1, 0.0f);
    } else if(activation == ACTIVATION_MISH) {
      o0 = mishf(o0);
      o1 = mishf(o1);
    } else if(activation == ACTIVATION_SILU) {
      o0 = siluf(o0);
      o1 = siluf(o1);
    }
    o0 *= maskVal;
    o1 *= maskVal;
    outRow2[idx2] = __halves2half2(__float2half(o0), __float2half(o1));
  }
#else
  (void)trunk; (void)in; (void)out; (void)gamma; (void)beta; (void)mask;
  (void)nSize; (void)xySize; (void)cSize; (void)epsilon; (void)activation;
#endif
}

#ifdef KATAGO_GPU_HIP
// Wave-per-row variants (ROCm only, see applyCScaleBiasNHWCHalfVec8Kernel) of the two vectorized
// kernels above (RMSNorm, optionally fused with the masked residual add), for cSize a multiple of 8
// and at most 8 * MAX_CHUNKS * 32. One warp / wavefront handles one position with 16-byte accesses
// and a pure shuffle reduction, instead of one block per position with a two-level shared memory
// reduction: at the trunk widths of transformer blocks (256-768 channels) the per-block overhead
// dominated those kernels. Positions are walked with a grid-stride loop over warps, so the launch
// does not depend on the warp width. Arithmetic per element matches the kernels above; only the
// order of the float sum of squares differs.
template<bool RESIDUAL, int MAX_CHUNKS>
__global__
void rmsNormGammaBetaNHWCHalfWaveRowKernel(
  half* trunk, const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int totalPositions, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int lanes = KATAGO_WARP_LANES;
  const int lane = threadIdx.x % lanes;
  const int wavesPerBlock = blockDim.x / lanes;
  const int numChunks = cSize / 8;
  for(int pos = blockIdx.x * wavesPerBlock + threadIdx.x / lanes; pos < totalPositions; pos += gridDim.x * wavesPerBlock) {
    const float maskVal = (mask != NULL) ? __half2float(mask[pos]) : 1.0f;
    const uint4* inRow = (const uint4*)(in + (size_t)pos * cSize);
    uint4* trunkRow = RESIDUAL ? (uint4*)(trunk + (size_t)pos * cSize) : NULL;
    float vals[MAX_CHUNKS][8];
    float acc = 0.0f;
    #pragma unroll
    for(int j = 0; j < MAX_CHUNKS; j++) {
      const int k = lane + j * lanes;
      if(k < numChunks) {
        uint4 v = inRow[k];
        const half* hv = (const half*)&v;
        if(RESIDUAL) {
          // in is the delta: trunk += delta * mask, rounded through half, then normalize trunk.
          uint4 t = trunkRow[k];
          half* ht = (half*)&t;
          #pragma unroll
          for(int e = 0; e < 8; e++)
            ht[e] = __float2half(__half2float(ht[e]) + __half2float(hv[e]) * maskVal);
          trunkRow[k] = t;
          #pragma unroll
          for(int e = 0; e < 8; e++)
            vals[j][e] = __half2float(ht[e]) * maskVal;
        }
        else {
          #pragma unroll
          for(int e = 0; e < 8; e++)
            vals[j][e] = __half2float(hv[e]) * maskVal;
        }
        #pragma unroll
        for(int e = 0; e < 8; e++)
          acc += vals[j][e] * vals[j][e];
      }
    }
    acc = warpReduceSumFloat(acc);
    const float rms = rsqrtf(acc / (float)cSize + epsilon);
    #pragma unroll
    for(int j = 0; j < MAX_CHUNKS; j++) {
      const int k = lane + j * lanes;
      if(k < numChunks) {
        const uint4 g = ((const uint4*)gamma)[k];
        const uint4 b = ((const uint4*)beta)[k];
        const half* hg = (const half*)&g;
        const half* hb = (const half*)&b;
        uint4 o;
        half* ho = (half*)&o;
        #pragma unroll
        for(int e = 0; e < 8; e++) {
          float x = vals[j][e] * rms * __half2float(hg[e]) + __half2float(hb[e]);
          if(activation == ACTIVATION_RELU)
            x = fmaxf(x, 0.0f);
          else if(activation == ACTIVATION_MISH)
            x = mishf(x);
          else if(activation == ACTIVATION_SILU)
            x = siluf(x);
          ho[e] = __float2half(x * maskVal);
        }
        ((uint4*)(out + (size_t)pos * cSize))[k] = o;
      }
    }
  }
#else
  (void)trunk; (void)in; (void)out; (void)gamma; (void)beta; (void)mask;
  (void)totalPositions; (void)cSize; (void)epsilon; (void)activation;
#endif
}

// Launches the wave-per-row kernel if the shape and alignment allow it, returning whether it did.
template<bool RESIDUAL>
static bool tryLaunchRmsNormWaveRow(
  half* trunk, const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int totalPositions, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  constexpr int MAX_CHUNKS = 4;
  if(cSize % 8 != 0 || cSize / 8 > MAX_CHUNKS * 32)
    return false;
  if(!isAligned16(in) || !isAligned16(out) || !isAligned16(gamma) || !isAligned16(beta) || (RESIDUAL && !isAligned16(trunk)))
    return false;
  // 8 positions per 256-thread block at a warp width of 32 (64-wide wavefronts loop twice).
  const int threads = 256;
  const int blocks = (totalPositions + 7) / 8;
  rmsNormGammaBetaNHWCHalfWaveRowKernel<RESIDUAL, MAX_CHUNKS><<<blocks, threads, 0, stream>>>(
    trunk, in, out, gamma, beta, mask, totalPositions, cSize, epsilon, activation);
  return true;
}
#endif  // KATAGO_GPU_HIP

// Vectorize whole pairs only. Each block must be a whole number of
// CUDA warps or AMD wavefronts, with at most 512 threads.
template<bool Residual>
static void launchHalfRMSNormNHWC(
  half* trunk, const half* input, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  const int positions = nSize*xySize;
#ifdef KATAGO_GPU_HIP
  if(tryLaunchRmsNormWaveRow<Residual>(trunk,input,out,gamma,beta,mask,positions,cSize,epsilon,activation,stream))
    return;
#endif
  if(cSize % 2 == 0) {
    const int pairs = cSize/2;
    auto tryPairs = [&](auto count) {
      constexpr int elements = decltype(count)::value;
      if(pairs % (elements*gpuWarpBlockMultiple) != 0 || pairs/elements > 512)
        return false;
      rmsNormGammaBetaNHWCHalfVecKernel<elements,Residual><<<positions,pairs/elements,0,stream>>>(
        trunk,input,out,gamma,beta,mask,nSize,xySize,cSize,epsilon,activation);
      return true;
    };
    if(tryPairs(std::integral_constant<int,1>{}) || tryPairs(std::integral_constant<int,2>{}) ||
       tryPairs(std::integral_constant<int,4>{}))
      return;
  }
  launchRowRMSNorm<true,Residual>(trunk,input,out,gamma,beta,mask,nSize,xySize,cSize,epsilon,activation,stream);
}


void customCudaMaskedResidualAddRMSNormNHWC(
  float* trunk, const float* delta, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaMaskedResidualAddRMSNormNHWC");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  launchRowRMSNorm<true,true,float>(trunk,delta,out,gamma,beta,mask,nSize,xySize,cSize,epsilon,activation,stream);
}
void customCudaMaskedResidualAddRMSNormNHWC(
  half* trunk, const half* delta, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaMaskedResidualAddRMSNormNHWC");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  launchHalfRMSNormNHWC<true>(trunk,delta,out,gamma,beta,mask,nSize,xySize,cSize,epsilon,activation,stream);
}

void customCudaRMSNormGammaBetaNHWC(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaRMSNormGammaBetaNHWC");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  launchRowRMSNorm<true,false,float>(nullptr,in,out,gamma,beta,mask,nSize,xySize,cSize,epsilon,activation,stream);
}
void customCudaRMSNormGammaBetaNHWC(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaRMSNormGammaBetaNHWC");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
#ifdef KATAGO_GPU_CUDA
  // The warp kernel needs the channel count as a template parameter and takes any multiple of 128.
  // Other channel counts use the kernels below.
  if(cSize % 128 == 0 && cSize <= 1024 &&
     ((((uintptr_t)in) | ((uintptr_t)out) | ((uintptr_t)gamma) | ((uintptr_t)beta)) & 7) == 0) {
    const int warpsPerBlock = 8;
    const int blocks = (totalPositions + warpsPerBlock - 1) / warpsPerBlock;
    const int threads = warpsPerBlock * 32;
    switch(cSize) {
      case 128: rmsNormWarpNHWCHalfKernel<128><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 256: rmsNormWarpNHWCHalfKernel<256><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 384: rmsNormWarpNHWCHalfKernel<384><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 512: rmsNormWarpNHWCHalfKernel<512><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 640: rmsNormWarpNHWCHalfKernel<640><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 768: rmsNormWarpNHWCHalfKernel<768><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 896: rmsNormWarpNHWCHalfKernel<896><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 1024: rmsNormWarpNHWCHalfKernel<1024><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      default: break;
    }
  }
#endif
  launchHalfRMSNormNHWC<false>(nullptr,in,out,gamma,beta,mask,nSize,xySize,cSize,epsilon,activation,stream);
}

void customCudaRMSNormGammaBetaNCHW(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int cSize, int xySize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaRMSNormGammaBetaNCHW");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  launchRowRMSNorm<false,false,float>(nullptr,in,out,gamma,beta,mask,nSize,xySize,cSize,epsilon,activation,stream);
}
void customCudaRMSNormGammaBetaNCHW(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int cSize, int xySize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaRMSNormGammaBetaNCHW");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  launchRowRMSNorm<false,false,half>(nullptr,in,out,gamma,beta,mask,nSize,xySize,cSize,epsilon,activation,stream);
}

//--------------------------------------------------------------------------------------------------------------
// Spatial RMSNorm: normalize over all C*H*W per batch element.
// NHWC: input/output [n, xy, c], gamma/beta [c], mask [n, xy], maskSum [n]
// NCHW: input/output [n, c, xy], gamma/beta [c], mask [n, xy], maskSum [n]
//
// Three-pass, deterministic:
//   Pass 1 (SumSq):  grid (numBlocksPerBatch, nSize). Many blocks per batch element grid-stride over
//                    the flat C*xy range, reduce in-block, write one partial per block into partialBuf.
//   Pass 2 (Reduce): grid (nSize). One block per batch element sums its numBlocksPerBatch partials
//                    (fixed order) into sumSqBuf[n].
//   Pass 3 (Apply):  grid (numApplyBlocks, nSize). Normalize + activation + remask, vectorized.
//
// The reduction in pass 1 is layout-agnostic: the value array is flat [n, C*xy] in both NHWC and NCHW,
// so we load it flat (half2-vectorized). Only the mask's xy derivation differs by layout.
//
// sumSqBuf layout: [nSize * (SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1)] floats.
//   [n * stride + 0 .. + numBlocksPerBatch-1] = pass-1 partials, written by pass 1, read by pass 2.
//   [n * stride + numBlocksPerBatch]          = final sum of squares, written by pass 2, read by pass 3.

static const int SPATIAL_RMSNORM_BLOCKS_PER_BATCH = 8;
// partialStride is always CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE; keep them in sync with the backend's alloc.
static_assert(CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE == SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1,
  "CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE must equal SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1");

// Choose how many blocks per batch element to launch for pass 1. Capped so each block gets enough
// work to amortize launch/reduction, and so pass 2 can reduce the partials within a single block.
static int spatialRMSNormBlocksPerBatch(int totalElems) {
  int maxUseful = (totalElems + targetNumThreads - 1) / targetNumThreads;
  if(maxUseful < 1) maxUseful = 1;
  int b = SPATIAL_RMSNORM_BLOCKS_PER_BATCH;
  if(b > maxUseful) b = maxUseful;
  return b;
}

// Pass 1: partial sum of squares. One block computes one partial over a strided slice of the flat range.
template<bool IS_NHWC>
__global__
void spatialRMSNormSumSqKernel(
  const float* in, const float* mask, float* partialBuf,
  int totalElems, int cSize, int xySize, int numBlocksPerBatch, int partialStride
) {
  extern __shared__ float srmsShared[];
  int n = blockIdx.y;
  int blk = blockIdx.x;
  int tid = threadIdx.x;

  const float* inRow = in + (size_t)n * totalElems;

  float acc = 0.0f;
  // Grid-stride over the flat range, this block covers indices blk, blk+numBlocksPerBatch, ... in tiles.
  for(int i = blk * blockDim.x + tid; i < totalElems; i += blockDim.x * numBlocksPerBatch) {
    int xy = IS_NHWC ? (i / cSize) : (i % xySize);
    float m = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;
    float val = inRow[i] * m;
    acc += val * val;
  }
  srmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) srmsShared[tid] += srmsShared[tid + s];
    __syncthreads();
  }
  if(tid == 0) partialBuf[n * partialStride + blk] = srmsShared[0];
}

template<bool IS_NHWC>
__global__
void spatialRMSNormSumSqKernel(
  const half* in, const half* mask, float* partialBuf,
  int totalElems, int cSize, int xySize, int numBlocksPerBatch, int partialStride
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float srmsShared[];
  int n = blockIdx.y;
  int blk = blockIdx.x;
  int tid = threadIdx.x;

  const half* inRow = in + (size_t)n * totalElems;

  float acc = 0.0f;
  // For NHWC, two consecutive flat elements share the same xy (same mask), so vectorize with half2.
  if(IS_NHWC && (cSize & 1) == 0) {
    int totalPairs = totalElems >> 1;
    const half2* inRow2 = reinterpret_cast<const half2*>(inRow);
    int cPairs = cSize >> 1;
    for(int p = blk * blockDim.x + tid; p < totalPairs; p += blockDim.x * numBlocksPerBatch) {
      int xy = p / cPairs;
      float m = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      half2 v2 = inRow2[p];
      float v0 = __half2float(__low2half(v2)) * m;
      float v1 = __half2float(__high2half(v2)) * m;
      acc += v0 * v0 + v1 * v1;
    }
  }
  else {
    for(int i = blk * blockDim.x + tid; i < totalElems; i += blockDim.x * numBlocksPerBatch) {
      int xy = IS_NHWC ? (i / cSize) : (i % xySize);
      float m = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      float val = __half2float(inRow[i]) * m;
      acc += val * val;
    }
  }
  srmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) srmsShared[tid] += srmsShared[tid + s];
    __syncthreads();
  }
  if(tid == 0) partialBuf[n * partialStride + blk] = srmsShared[0];
#else
  //Do nothing, FP16 not supported
#endif
}

// Pass 2: reduce numBlocksPerBatch partials per batch element to a single value, in fixed order.
__global__
void spatialRMSNormReduceKernel(
  const float* partialBuf, float* sumSqBuf, int numBlocksPerBatch, int partialStride
) {
  int n = blockIdx.x;
  // numBlocksPerBatch is small (<= SPATIAL_RMSNORM_BLOCKS_PER_BATCH); a single thread sums in fixed order.
  if(threadIdx.x != 0)
    return;
  float total = 0.0f;
  const float* row = partialBuf + (size_t)n * partialStride;
  for(int b = 0; b < numBlocksPerBatch; b++)
    total += row[b];
  sumSqBuf[n * partialStride + numBlocksPerBatch] = total;
}

// Pass 3. The scalar path differs only in the mapping of a flat index to
// (channel,xy). With even channels the NHWC half2 path shares a mask across
// the two channels and keeps the original vectorized memory accesses.
template<bool NHWC, class T>
__global__ void applySpatialRMSNorm(
  const T* in, T* out, const T* gamma, const T* beta, const T* mask,
  const float* maskSum, const float* sumSq, int total, int channels, int spatial,
  float epsilon, int activation, int partials, int partialStride
) {
#ifndef KATAGO_GPU_SUPPORTS_FP16
  if(std::is_same<T,half>::value)
    return;
#endif
  const int n = blockIdx.y;
  const float denominator = maskSum[n] * (float)channels;
  const float rms = rsqrtf(sumSq[n*partialStride + partials] / denominator + epsilon);
  const T* src = in + (size_t)n * total;
  T* dst = out + (size_t)n * total;
  const int start = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
#ifdef KATAGO_GPU_SUPPORTS_FP16
  if(NHWC && std::is_same<T,half>::value && channels%2 == 0) {
    const int pairs = channels/2;
    for(int i = start; i < total/2; i += stride) {
      const int xy = i / pairs;
      const int pair = i - xy*pairs;
      const float m = mask != nullptr ? loadAsFloat(mask[n*spatial+xy]) : 1.0f;
      const half2 v = reinterpret_cast<const half2*>(src)[i];
      const half2 g = reinterpret_cast<const half2*>(gamma)[pair];
      const half2 b = reinterpret_cast<const half2*>(beta)[pair];
      const float lo = __half2float(__low2half(v)) * m * rms * __half2float(__low2half(g)) + __half2float(__low2half(b));
      const float hi = __half2float(__high2half(v)) * m * rms * __half2float(__high2half(g)) + __half2float(__high2half(b));
      reinterpret_cast<half2*>(dst)[i] = __halves2half2(
        __float2half(rmsActivation(lo,activation)*m),__float2half(rmsActivation(hi,activation)*m));
    }
    return;
  }
#endif
  for(int i = start; i < total; i += stride) {
    const int xy = NHWC ? i / channels : i % spatial;
    const int c = NHWC ? i % channels : i / spatial;
    const float m = mask != nullptr ? loadAsFloat(mask[n*spatial+xy]) : 1.0f;
    const float v = loadAsFloat(src[i]) * m * rms * loadAsFloat(gamma[c]) + loadAsFloat(beta[c]);
    storeFromFloat(dst[i],rmsActivation(v,activation)*m);
  }
}


//-- Host launchers ----------------------------------------------------------------------------------

static int spatialRMSNormApplyBlocks(int totalElems, int threads) {
  int blocks = (totalElems + threads - 1) / threads;
  if(blocks < 1) blocks = 1;
  if(blocks > 256) blocks = 256;  // grid-stride caps the block count; this saturates the GPU
  return blocks;
}

template<bool NHWC, class T>
static void launchSpatialRMSNorm(
  const T* in, T* out, const T* gamma, const T* beta, const T* mask, const float* maskSum,
  int n, int c, int xy, float epsilon, int activation, float* scratch, cudaStream_t stream
) {
  if(n <= 0)
    return;
  const char* name = NHWC ? "customCudaSpatialRMSNormNHWC" : "customCudaSpatialRMSNormNCHW";
  if(n > 65535)
    throw std::runtime_error(std::string(name) + ": nSize too large");
  checkBufferIndexFitsInt(n,c,xy,name);

  const int total = xy*c;
  const int partials = spatialRMSNormBlocksPerBatch(total);
  constexpr int stride = CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE;
  const int threads = targetNumThreads;
  spatialRMSNormSumSqKernel<NHWC><<<dim3(partials,n),threads,threads*sizeof(float),stream>>>(
    in,mask,scratch,total,c,xy,partials,stride);
  spatialRMSNormReduceKernel<<<n,1,0,stream>>>(scratch,scratch,partials,stride);
  // As before, count pairs for the common half NHWC shape. The grid-stride
  // loop covers any remaining values when the channel count is odd.
  const int work = NHWC && std::is_same<T,half>::value ? total/2 : total;
  const int blocks = spatialRMSNormApplyBlocks(work,threads);
  applySpatialRMSNorm<NHWC><<<dim3(blocks,n),threads,0,stream>>>(
    in,out,gamma,beta,mask,maskSum,scratch,total,c,xy,epsilon,activation,partials,stride);
}


void customCudaSpatialRMSNormNHWC(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask, const float* maskSum,
  int nSize, int xySize, int cSize, float epsilon, int activation, float* sumSqBuf, cudaStream_t stream
) {
  launchSpatialRMSNorm<true>(
    in,out,gamma,beta,mask,maskSum,nSize,cSize,xySize,epsilon,activation,sumSqBuf,stream);
}

void customCudaSpatialRMSNormNHWC(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask, const float* maskSum,
  int nSize, int xySize, int cSize, float epsilon, int activation, float* sumSqBuf, cudaStream_t stream
) {
  launchSpatialRMSNorm<true>(
    in,out,gamma,beta,mask,maskSum,nSize,cSize,xySize,epsilon,activation,sumSqBuf,stream);
}

void customCudaSpatialRMSNormNCHW(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask, const float* maskSum,
  int nSize, int cSize, int xySize, float epsilon, int activation, float* sumSqBuf, cudaStream_t stream
) {
  launchSpatialRMSNorm<false>(
    in,out,gamma,beta,mask,maskSum,nSize,cSize,xySize,epsilon,activation,sumSqBuf,stream);
}

void customCudaSpatialRMSNormNCHW(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask, const float* maskSum,
  int nSize, int cSize, int xySize, float epsilon, int activation, float* sumSqBuf, cudaStream_t stream
) {
  launchSpatialRMSNorm<false>(
    in,out,gamma,beta,mask,maskSum,nSize,cSize,xySize,epsilon,activation,sumSqBuf,stream);
}
