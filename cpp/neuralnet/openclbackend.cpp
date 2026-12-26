#ifdef USE_OPENCL_BACKEND

#include "../neuralnet/nninterface.h"
#include "../neuralnet/openclincludes.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nnoutputbatch.h"
#include "../neuralnet/winogradweights.h"
#include "../neuralnet/backendblocks.h"
#include <type_traits>
#include "../neuralnet/modelversion.h"
#include "../neuralnet/openclkernels.h"
#include "../neuralnet/opencltuner.h"
#include "../neuralnet/activations.h"

#include "../neuralnet/openclhelpers.h"
#include "../neuralnet/openclhandles.h"
#include <array>
#include <atomic>
#include <deque>

#include "../core/simpleallocator.h"
#include "../core/test.h"
#include "../neuralnet/debugprint.h"

//------------------------
#include "../core/using.h"
//------------------------

using namespace OpenCLHelpers;

using half_t = half_float::half;

//======================================================================================================
/*
  FP16 CONVENTIONS.

  When using FP16...
  - Every "spatial" tensor is in FP16.
  -- So, the NCHW tensors for the trunk, and the NHW tensor for the mask are FP16.
  - Additionally, batch norm scales and biases are in FP16.
  - But everything else is NOT in FP16. In particular:
  -- The initial matmul for the global features are FP32
  -- Global pooling an FP16 tensor produces FP32 pooled values
  -- Value head and policy head's global pooling produce FP32 pooled values.
  -- This means that every MatMul layer and MatBias layer is operating in FP32.
  -- Basically, everything non-spatial (except for batch norm) is FP32.

*/

//Define this to print out some of the intermediate values of the neural net
//#define DEBUG_INTERMEDIATE_VALUES

//Define this to try profiling some kernels
//#define PROFILE_KERNELS

// Profiling is optional. Each pending command owns one event until the batch
// completes, including if a later command throws. Preserve first-seen order.
struct KernelProfile {
#ifdef PROFILE_KERNELS
  struct Timing {
    string name;
    uint64_t count;
    double seconds;
  };
  struct Pending {
    cl_event handle = nullptr;
    size_t index = 0;
    ~Pending() { if(handle != nullptr) clReleaseEvent(handle); }
    Pending() = default;
    KATAGO_DISABLE_COPY(Pending);
  };
  std::vector<Timing> times;
  std::deque<Pending> pending;

  cl_event* event(const char* name) {
    size_t i = 0;
    while(i < times.size() && times[i].name != name)
      i++;
    if(i == times.size())
      times.push_back({name,0,0.0});
    pending.emplace_back();
    pending.back().index = i;
    return &pending.back().handle;
  }

  void finish() {
    for(const auto& op: pending) {
      if(op.handle == nullptr)
        continue;
      CHECK_ERR(clWaitForEvents(1,&op.handle));
      cl_ulong start, end;
      CHECK_ERR(clGetEventProfilingInfo(op.handle,CL_PROFILING_COMMAND_START,sizeof(start),&start,nullptr));
      CHECK_ERR(clGetEventProfilingInfo(op.handle,CL_PROFILING_COMMAND_END,sizeof(end),&end,nullptr));
      auto& t = times[op.index];
      t.seconds += (end-start)*1e-9;
      t.count++;
    }
    pending.clear();
    static std::atomic<uint64_t> batches{0};
    if((batches.fetch_add(1,std::memory_order_relaxed)+1)%100 == 0) {
      for(const auto& t: times) {
        if(t.count > 0)
          cout << "PROFILE " << t.name << " " << t.count << " " << t.seconds/t.count << " " << t.seconds << "\n";
      }
    }
  }
#else
  cl_event* event(const char*) const { return nullptr; }
  void finish() const {}
#endif
};


template<typename T>
static size_t byteSizeofVectorContents(const typename std::vector<T>& vec) {
    return sizeof(T) * vec.size();
}

static void checkBufferSize(int batchSize, int nnXLen, int nnYLen, int channels) {
  if((int64_t)batchSize * nnXLen * nnYLen * channels >= (int64_t)1 << 31)
    throw StringError("Batch size too large, resulting GPU buffers might exceed 2^31 entries which is not currently supported");
}

//---------------------------------------------------------------------------------------------------------

void NeuralNet::globalInitialize() {
  // If int is only 2 bytes, this implementation won't work right now.
  static_assert(sizeof(int) >= 4, "");
}

void NeuralNet::globalCleanup() {
}

//------------------------------------------------------------------------------

#include "../neuralnet/nativemodel.inc"

//---------------------------------------------------------------------------------------------------------

namespace {
struct ActivationSpec {
  int activation;
  const char* suffix;
  const string* options;
};
const ActivationSpec activations[] = {
  {ACTIVATION_IDENTITY, "",          &OpenCLKernels::actIdenDefine},
  {ACTIVATION_RELU,     "Relu",      &OpenCLKernels::actReluDefine},
  {ACTIVATION_MISH,     "Mish",      &OpenCLKernels::actMishDefine},
  {ACTIVATION_MISH_SCALE8, "MishScale8", &OpenCLKernels::actMishScale8Define},
  {ACTIVATION_SILU,     "Silu",      &OpenCLKernels::actSiluDefine},
};

// The activation constants are sparse. Group only the five compiled variants,
// in the same order for programs and for per-thread kernels.
template<class Handle>
using ActivationVariants = std::array<Handle,sizeof(activations)/sizeof(activations[0])>;
using ProgramVariants = ActivationVariants<OwnedProgram>;
using KernelVariants = ActivationVariants<OwnedKernel>;

static cl_kernel findActivation(const KernelVariants& kernels, int activation) {
  for(size_t i = 0; i<kernels.size(); i++) {
    if(activation == activations[i].activation)
      return kernels[i];
  }
  return nullptr;
}

static OwnedKernel makeKernel(cl_program program, const char* name) {
  cl_int err;
  OwnedKernel kernel(clCreateKernel(program,name,&err));
  CHECK_ERR(err);
  return kernel;
}

static void makeKernels(KernelVariants& kernels, const ProgramVariants& programs, const char* name) {
  for(size_t i = 0; i<programs.size(); i++) {
    if(programs[i])
      kernels[i] = makeKernel(programs[i],name);
  }
}
}

struct CompiledPrograms {
  const OpenCLTuneParams tuneParams;

  const bool usingFP16Storage;
  const bool usingFP16Compute;
  const bool usingFP16TensorCores;
  const bool usingFP16TensorCoresFor1x1;

  OwnedProgram conv2dNCHWProgram;
  OwnedProgram winogradConv3x3NCHWTransformProgram;
  ProgramVariants winogradBN3Programs;
  OwnedProgram winogradConv3x3NCHWUntransformProgram;
  OwnedProgram winogradConv5x5NCHWTransformProgram;
  ProgramVariants winogradBN5Programs;
  OwnedProgram winogradConv5x5NCHWUntransformProgram;
  ProgramVariants scaleBiasMaskPrograms;
  OwnedProgram transformerRMSNormProgram;
  OwnedProgram transformerSpatialRMSNormSumSqProgram;
  OwnedProgram transformerSpatialRMSNormReduceProgram;
  OwnedProgram transformerSpatialRMSNormApplyProgram;
  OwnedProgram transformerApplyRoPEProgram;
  OwnedProgram transformerSwiGLUProgram;
  OwnedProgram addPointWiseProgram;
  OwnedProgram sumChannelsNCHWProgram;
  OwnedProgram gPoolChannelsNCHWMaskProgram;
  OwnedProgram valueHeadPoolChannelsNCHWProgram;
  OwnedProgram addChannelBiasesNCHWProgram;
  ProgramVariants addCBiasesPrograms;
  OwnedProgram extractChannel0NCHWProgram;
  OwnedProgram xgemmDirectProgram;
  OwnedProgram xgemmDirectProgramAlwaysFP32;
  OwnedProgram xgemmProgram;
  OwnedProgram hgemmWmmaNCHWProgram;

  CompiledPrograms(
    const cl_context& context,
    const vector<cl_device_id>& deviceIdsToUse,
    const OpenCLTuneParams& tParams,
    bool useFP16Storage,
    bool useFP16Compute,
    bool useFP16TensorCores,
    bool useFP16TensorCoresFor1x1
  ) :
    tuneParams(tParams),
    usingFP16Storage(useFP16Storage),
    usingFP16Compute(useFP16Compute),
    usingFP16TensorCores(useFP16TensorCores),
    usingFP16TensorCoresFor1x1(useFP16TensorCoresFor1x1)
  {
    string maybeFP16CompileOptions = "";
    if(useFP16Storage)
      maybeFP16CompileOptions += OpenCLKernels::fp16StorageDefine;
    if(useFP16Compute)
      maybeFP16CompileOptions += OpenCLKernels::fp16ComputeDefine;

    auto compileVariants = [&](ProgramVariants& programs, const char* prefix, const char* suffix,
                               const string& source, const string& options, bool includeIdentity) {
      for(size_t i = 0; i<programs.size(); i++) {
        const auto& spec = activations[i];
        if(spec.activation == ACTIVATION_IDENTITY && !includeIdentity)
          continue;
        const string name = string(prefix) + spec.suffix + suffix;
        programs[i] = compileProgram(name,context,deviceIdsToUse,source,options + *spec.options);
      }
    };

    conv2dNCHWProgram = compileProgram(
      "conv2dNCHWProgram", context, deviceIdsToUse, OpenCLKernels::conv2dNCHW,
      maybeFP16CompileOptions
    );
    winogradConv3x3NCHWTransformProgram = compileProgram(
      "winogradConv3x3NCHWTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradTransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions
    );
    compileVariants(
      winogradBN3Programs,"winogradConv3x3NCHWBN","TransformProgram",OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions,/*includeIdentity=*/false);
    winogradConv3x3NCHWUntransformProgram = compileProgram(
      "winogradConv3x3NCHWUntransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradUntransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions
    );
    winogradConv5x5NCHWTransformProgram = compileProgram(
      "winogradConv5x5NCHWTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradTransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions
    );
    compileVariants(
      winogradBN5Programs,"winogradConv5x5NCHWBN","TransformProgram",OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions,/*includeIdentity=*/false);
    winogradConv5x5NCHWUntransformProgram = compileProgram(
      "winogradConv5x5NCHWUntransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradUntransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions
    );

    compileVariants(
      scaleBiasMaskPrograms,"scaleBiasMask","NCHWProgram",OpenCLKernels::scaleBiasMaskActNCHW,
      maybeFP16CompileOptions,/*includeIdentity=*/true);
    transformerRMSNormProgram = compileProgram(
      "transformerRMSNormProgram", context, deviceIdsToUse, OpenCLKernels::transformerRMSNorm,
      tuneParams.transformerRMSNorm.compileOptions() + " " + maybeFP16CompileOptions
    );
    transformerSpatialRMSNormSumSqProgram = compileProgram(
      "transformerSpatialRMSNormSumSqProgram", context, deviceIdsToUse, OpenCLKernels::transformerSpatialRMSNormSumSq,
      tuneParams.spatialRMSNorm.reduceCompileOptions() + maybeFP16CompileOptions
    );
    transformerSpatialRMSNormReduceProgram = compileProgram(
      "transformerSpatialRMSNormReduceProgram", context, deviceIdsToUse, OpenCLKernels::transformerSpatialRMSNormReduce,
      tuneParams.spatialRMSNorm.reduceCompileOptions()
    );
    transformerSpatialRMSNormApplyProgram = compileProgram(
      "transformerSpatialRMSNormApplyProgram", context, deviceIdsToUse, OpenCLKernels::transformerSpatialRMSNormApply,
      tuneParams.spatialRMSNorm.applyCompileOptions() + maybeFP16CompileOptions
    );
    transformerApplyRoPEProgram = compileProgram(
      "transformerApplyRoPEProgram", context, deviceIdsToUse, OpenCLKernels::transformerApplyRoPE,
      maybeFP16CompileOptions
    );
    transformerSwiGLUProgram = compileProgram(
      "transformerSwiGLUProgram", context, deviceIdsToUse, OpenCLKernels::transformerSwiGLU,
      tuneParams.pointWise.compileOptions() + " " + maybeFP16CompileOptions
    );
    addPointWiseProgram = compileProgram(
      "addPointWiseProgram", context, deviceIdsToUse, OpenCLKernels::addPointWise,
      tuneParams.pointWise.compileOptions() + " " + maybeFP16CompileOptions
    );
    sumChannelsNCHWProgram = compileProgram(
      "sumChannelsNCHWProgram", context, deviceIdsToUse, OpenCLKernels::sumChannelsNCHW,
      tuneParams.gPool.compileOptions() + maybeFP16CompileOptions
    );
    gPoolChannelsNCHWMaskProgram = compileProgram(
      "gPoolChannelsNCHWMaskProgram", context, deviceIdsToUse, OpenCLKernels::gPoolChannelsNCHWMask,
      tuneParams.gPool.compileOptions() + maybeFP16CompileOptions
    );
    valueHeadPoolChannelsNCHWProgram = compileProgram(
      "valueHeadPoolChannelsNCHWProgram", context, deviceIdsToUse, OpenCLKernels::valueHeadPoolChannelsNCHW,
      tuneParams.gPool.compileOptions() + maybeFP16CompileOptions
    );
    addChannelBiasesNCHWProgram = compileProgram(
      "addChannelBiasesNCHWProgram", context, deviceIdsToUse, OpenCLKernels::addChannelBiasesNCHW,
      tuneParams.addChannelBiasesNCHW.compileOptions() + " " + maybeFP16CompileOptions
    );
    compileVariants(
      addCBiasesPrograms,"addCBiasesNC","Program",OpenCLKernels::addCBiasesNCAct,
      maybeFP16CompileOptions,/*includeIdentity=*/true);
    extractChannel0NCHWProgram = compileProgram(
      "extractChannel0NCHWProgram", context, deviceIdsToUse, OpenCLKernels::extractChannel0NCHW,
      maybeFP16CompileOptions
    );
    xgemmDirectProgram = compileProgram(
      "xgemmDirectProgram", context, deviceIdsToUse, OpenCLKernels::xgemmDirect,
      tuneParams.xGemmDirect.compileOptions() + maybeFP16CompileOptions + " -DROUTINE_GEMMSTRIDEDBATCHED"
    );
    xgemmDirectProgramAlwaysFP32 = compileProgram(
      "xgemmDirectProgramAlwaysFP32", context, deviceIdsToUse, OpenCLKernels::xgemmDirect,
      tuneParams.xGemmDirect.compileOptions() + " -DROUTINE_GEMMBATCHED"
    );
    if(usingFP16TensorCores) {
      xgemmProgram = compileProgram(
        "hgemmWmmaProgram", context, deviceIdsToUse, OpenCLKernels::hgemmWmma,
        tuneParams.hGemmWmma.compileOptions() + maybeFP16CompileOptions
      );
      if(usingFP16TensorCoresFor1x1) {
        hgemmWmmaNCHWProgram = compileProgram(
          "hgemmWmmaNCHWProgram", context, deviceIdsToUse, OpenCLKernels::hgemmWmmaNCHW,
          tuneParams.hGemmWmmaNCHW.compileOptions() + maybeFP16CompileOptions
        );
      }
    }
    else if(usingFP16Compute) {
      xgemmProgram = compileProgram(
        "xgemmProgram", context, deviceIdsToUse, OpenCLKernels::xgemm,
        tuneParams.xGemm16.compileOptions() + maybeFP16CompileOptions
      );
    }
    else {
      xgemmProgram = compileProgram(
        "xgemmProgram", context, deviceIdsToUse, OpenCLKernels::xgemm,
        tuneParams.xGemm.compileOptions() + maybeFP16CompileOptions
      );
    }
  }

  KATAGO_DISABLE_COPY(CompiledPrograms);
};

//---------------------------------------------------------------------------------------------------------

struct ComputeContext {
  const int nnXLen;
  const int nnYLen;
  const enabled_t usingFP16Mode;

  std::unique_ptr<DevicesContext> devicesContext;
  std::map<cl_device_id,std::unique_ptr<CompiledPrograms>> compiledProgramsByDeviceId;

#ifdef PROFILE_KERNELS
  static constexpr bool liveProfilingKernels = true;
#else
  static constexpr bool liveProfilingKernels = false;
#endif

  ComputeContext(
    const vector<int>& gIdxs,
    Logger* logger,
    int nnX,
    int nnY,
    enabled_t useFP16Mode,
    const std::function<OpenCLTuneParams(const string&,int)>& getParamsForDeviceName
  ) :
    nnXLen(nnX),
    nnYLen(nnY),
    usingFP16Mode(useFP16Mode)
  {
    vector<DeviceInfo> allDeviceInfos = DeviceInfo::getAllDeviceInfosOnSystem(logger);
    devicesContext = std::make_unique<DevicesContext>(allDeviceInfos,gIdxs,logger,liveProfilingKernels);

    for(const InitializedDevice* device: devicesContext->devicesToUse) {
      const string& name = device->info.name;
      vector<cl_device_id> deviceIds = { device->info.deviceId };

      OpenCLTuneParams tuneParams = getParamsForDeviceName(name, device->info.gpuIdx);

      bool useFP16Storage = false;
      bool useFP16Compute = false;
      bool useFP16TensorCores = false;
      bool useFP16TensorCoresFor1x1 = false;

      if(useFP16Mode == enabled_t::True) {
        if(!tuneParams.canUseFP16Storage && !tuneParams.canUseFP16Compute && !tuneParams.canUseFP16TensorCores && !tuneParams.canUseFP16TensorCoresFor1x1) {
          if(logger)
            logger->write("Warning: No FP16 support found at all on this device during tuning, but useFP16 is true, trying fp16 storage");
          useFP16Storage = true;
        }
        else {
          useFP16Storage = tuneParams.canUseFP16Storage;
          useFP16Compute = tuneParams.canUseFP16Compute && (tuneParams.shouldUseFP16Compute || (tuneParams.canUseFP16Storage && !tuneParams.canUseFP16TensorCores));
          useFP16TensorCores = tuneParams.canUseFP16TensorCores;
          useFP16TensorCoresFor1x1 = tuneParams.canUseFP16TensorCoresFor1x1;
        }
      }
      else if(useFP16Mode == enabled_t::Auto) {
        useFP16Storage = tuneParams.shouldUseFP16Storage;
        useFP16Compute = tuneParams.shouldUseFP16Compute;
        useFP16TensorCores = tuneParams.shouldUseFP16TensorCores;
        useFP16TensorCoresFor1x1 = tuneParams.shouldUseFP16TensorCoresFor1x1;
      }
      // FP16 tensor cores for 1x1 convolutions (the hgemmWmmaNCHW kernel) are only used when FP16
      // tensor cores are also used for the batched matrix multiplies (hgemmWmma, which the 3x3
      // convolutions use). The tuner only recommends that combination, and CompiledPrograms only
      // compiles the 1x1 kernel in that case.
      if(!useFP16TensorCores)
        useFP16TensorCoresFor1x1 = false;

      compiledProgramsByDeviceId[device->info.deviceId] = std::make_unique<CompiledPrograms>(
        device->context, deviceIds, tuneParams,
        useFP16Storage, useFP16Compute, useFP16TensorCores, useFP16TensorCoresFor1x1
      );
    }
  }

  KATAGO_DISABLE_COPY(ComputeContext);

};

static ComputeContext* createComputeContextForTesting(
  const std::vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  bool useFP16
) {
  enabled_t useFP16Mode = useFP16 ? enabled_t::True : enabled_t::False;

  std::function<OpenCLTuneParams(const string&,int)> getParamsForDeviceName =
    [](const string& /*name*/, int /*gpuIdxForTuning*/) noexcept {
    //Just use default values
    OpenCLTuneParams params = OpenCLTuneParams();
    //params.shouldUseFP16TensorCores = true;
    return params;
  };
  return new ComputeContext(gpuIdxs,logger,nnXLen,nnYLen,useFP16Mode,getParamsForDeviceName);
}

ComputeContext* NeuralNet::createComputeContext(
  const std::vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  const string& homeDataDirOverride,
  enabled_t useFP16Mode,
  const LoadedModel* loadedModel,
  ConfigParser& cfg
) {
  StringError::raiseIf(gpuIdxs.size() <= 0, "NeuralNet::createComputeContext - specified no gpus to use");

  // OpenCL-specific options, read directly off of the config.
  string openCLTunerFile;
  if(cfg.contains("openclTunerFile"))
    openCLTunerFile = cfg.getString("openclTunerFile");
  bool openCLReTunePerBoardSize = false;
  if(cfg.contains("openclReTunePerBoardSize"))
    openCLReTunePerBoardSize = cfg.getBool("openclReTunePerBoardSize");

  std::function<OpenCLTuneParams(const string&,int)> getParamsForDeviceName =
    [&openCLTunerFile,&homeDataDirOverride,openCLReTunePerBoardSize,logger,nnXLen,nnYLen,useFP16Mode,loadedModel](const string& name, int gpuIdxForTuning) {
    bool full = false;
    // Always PROBE fp16 capabilities (Auto), regardless of the requested precision. The tuning file
    // records hardware capabilities (canUseFP16*), which must not depend on whether this particular
    // run wants fp16: otherwise a first-ever tune under useFP16=false would cache "no FP16 support"
    // and a later fp16 run would silently inherit it (no tensor cores). Whether fp16 is actually USED
    // is decided separately by the backend from the requested useFP16Mode (see ComputeContext ctor),
    // so an fp32 run still runs fp32 even though the file now records fp16 as available.
    enabled_t testFP16Mode = enabled_t::Auto;
    enabled_t testFP16StorageMode = enabled_t::Auto;
    enabled_t testFP16ComputeMode = enabled_t::Auto;
    enabled_t testFP16TensorCoresMode = enabled_t::Auto;

    return OpenCLTuner::loadOrAutoTune(
      openCLTunerFile,homeDataDirOverride,name,gpuIdxForTuning,logger,openCLReTunePerBoardSize,
      nnXLen,nnYLen,
      testFP16Mode,testFP16StorageMode,testFP16ComputeMode,testFP16TensorCoresMode,
      OpenCLTuner::ModelInfoForTuning::ofDesc(&(loadedModel->modelDesc)),
      full
    );
  };
  return new ComputeContext(gpuIdxs,logger,nnXLen,nnYLen,useFP16Mode,getParamsForDeviceName);
}

//--------------------------------------------------------------

struct TransformerAttentionKernelSet;

struct ComputeHandleInternal {
  ComputeContext* computeContext;
  cl_context clContext;
  OwnedCL<cl_command_queue,clReleaseCommandQueue> commandQueue;
  cl_device_id deviceId;
  OpenCLTuneParams tuneParams;

  int nnXLen;
  int nnYLen;
  int paddedNNXYLen; // nnXLen*nnYLen rounded up for spatial alignment

  bool usingFP16Storage;
  bool usingFP16Compute;
  bool usingFP16TensorCores;
  bool usingFP16TensorCoresFor1x1;

  OwnedKernel conv2dNCHWKernel;
  OwnedKernel winogradConv3x3NCHWTransformKernel;
  KernelVariants winogradBN3Kernels;
  OwnedKernel winogradConv3x3NCHWUntransformKernel;
  OwnedKernel winogradConv5x5NCHWTransformKernel;
  KernelVariants winogradBN5Kernels;
  OwnedKernel winogradConv5x5NCHWUntransformKernel;
  KernelVariants scaleBiasMaskKernels;
  OwnedKernel transformerRMSNormKernel;
  OwnedKernel transformerSpatialRMSNormSumSqKernel;
  OwnedKernel transformerSpatialRMSNormReduceKernel;
  OwnedKernel transformerSpatialRMSNormApplyKernel;
  OwnedKernel transformerApplyRoPEKernel;
  OwnedKernel transformerSwiGLUKernel;
  OwnedKernel addPointWiseKernel;
  OwnedKernel sumChannelsNCHWKernel;
  OwnedKernel gPoolChannelsNCHWMaskKernel;
  OwnedKernel valueHeadPoolChannelsNCHWKernel;
  OwnedKernel addChannelBiasesNCHWKernel;
  KernelVariants addCBiasesKernels;
  OwnedKernel extractChannel0NCHWKernel;
  OwnedKernel xgemmDirectBatchedTTKernelAlwaysFP32;
  OwnedKernel xgemmDirectStridedBatchedNNKernel;
  OwnedKernel xgemmBatchedNNKernel;
  OwnedKernel hgemmWmmaNCHWKernel;

  // Shared transformer attention kernel set (lazily created)
  std::unique_ptr<TransformerAttentionKernelSet> attnKernelSet;

  KernelProfile profile;

  ComputeHandleInternal(ComputeContext* ctx, int gpuIdx, bool inputsUseNHWC) {
    computeContext = ctx;
    attnKernelSet = nullptr;

    const InitializedDevice* device = computeContext->devicesContext->findGpuExn(gpuIdx);
    clContext = device->context;
    deviceId = device->info.deviceId;
    // Each handle gets its own queue so that multiple server threads on one device do not serialize each other.
    // Handles share no buffers or kernels, so no other synchronization is needed.
    {
      cl_int queueErr;
      cl_command_queue_properties queueProps =
        ComputeContext::liveProfilingKernels ? CL_QUEUE_PROFILING_ENABLE : 0;
      commandQueue = clCreateCommandQueue(clContext, deviceId, queueProps, &queueErr);
      CHECK_ERR(queueErr);
    }
    const auto* progs = computeContext->compiledProgramsByDeviceId.at(device->info.deviceId).get();
    testAssert(progs != NULL);
    tuneParams = progs->tuneParams;

    nnXLen = ctx->nnXLen;
    nnYLen = ctx->nnYLen;

    if(inputsUseNHWC != false)
      throw StringError("OpenCL backend: inputsUseNHWC = false required, other configurations not supported");

    usingFP16Storage = progs->usingFP16Storage;
    usingFP16Compute = progs->usingFP16Compute;
    usingFP16TensorCores = progs->usingFP16TensorCores;
    usingFP16TensorCoresFor1x1 = progs->usingFP16TensorCoresFor1x1;

    paddedNNXYLen = tuneParams.getPaddedNNXYLen(nnXLen, nnYLen, usingFP16TensorCoresFor1x1);

    conv2dNCHWKernel = makeKernel(progs->conv2dNCHWProgram, "conv2dNCHW");

    winogradConv3x3NCHWTransformKernel = makeKernel(progs->winogradConv3x3NCHWTransformProgram, "transform");
    makeKernels(winogradBN3Kernels,progs->winogradBN3Programs,"bnActTransform");
    winogradConv3x3NCHWUntransformKernel = makeKernel(progs->winogradConv3x3NCHWUntransformProgram, "untransform");

    winogradConv5x5NCHWTransformKernel = makeKernel(progs->winogradConv5x5NCHWTransformProgram, "transform");
    makeKernels(winogradBN5Kernels,progs->winogradBN5Programs,"bnActTransform");
    winogradConv5x5NCHWUntransformKernel = makeKernel(progs->winogradConv5x5NCHWUntransformProgram, "untransform");

    makeKernels(scaleBiasMaskKernels,progs->scaleBiasMaskPrograms,"scaleBiasMaskActNCHW");
    transformerRMSNormKernel = makeKernel(progs->transformerRMSNormProgram, "transformerRMSNorm");
    transformerSpatialRMSNormSumSqKernel = makeKernel(progs->transformerSpatialRMSNormSumSqProgram, "transformerSpatialRMSNormSumSq");
    transformerSpatialRMSNormReduceKernel = makeKernel(progs->transformerSpatialRMSNormReduceProgram, "transformerSpatialRMSNormReduce");
    transformerSpatialRMSNormApplyKernel = makeKernel(progs->transformerSpatialRMSNormApplyProgram, "transformerSpatialRMSNormApply");
    transformerApplyRoPEKernel = makeKernel(progs->transformerApplyRoPEProgram, "transformerApplyRoPE");
    transformerSwiGLUKernel = makeKernel(progs->transformerSwiGLUProgram, "transformerSwiGLU");
    addPointWiseKernel = makeKernel(progs->addPointWiseProgram, "addPointWise");
    sumChannelsNCHWKernel = makeKernel(progs->sumChannelsNCHWProgram, "sumChannelsNCHW");
    gPoolChannelsNCHWMaskKernel = makeKernel(progs->gPoolChannelsNCHWMaskProgram, "gPoolChannelsNCHWMask");
    valueHeadPoolChannelsNCHWKernel = makeKernel(progs->valueHeadPoolChannelsNCHWProgram, "valueHeadPoolChannelsNCHW");
    addChannelBiasesNCHWKernel = makeKernel(progs->addChannelBiasesNCHWProgram, "addChannelBiasesNCHW");
    makeKernels(addCBiasesKernels,progs->addCBiasesPrograms,"addCBiasesNCAct");
    extractChannel0NCHWKernel = makeKernel(progs->extractChannel0NCHWProgram, "extractChannel0NCHW");
    xgemmDirectBatchedTTKernelAlwaysFP32 = makeKernel(progs->xgemmDirectProgramAlwaysFP32, "XgemmDirectBatchedTT");
    xgemmDirectStridedBatchedNNKernel = makeKernel(progs->xgemmDirectProgram, "XgemmDirectStridedBatchedNN");
    if(usingFP16TensorCores)
      xgemmBatchedNNKernel = makeKernel(progs->xgemmProgram, "hgemmWmmaBatched");
    else
      xgemmBatchedNNKernel = makeKernel(progs->xgemmProgram, "XgemmBatched");
    if(usingFP16TensorCoresFor1x1) {
      hgemmWmmaNCHWKernel = makeKernel(progs->hgemmWmmaNCHWProgram, "hgemmWmmaNCHW");
    }
  }

  ~ComputeHandleInternal();

  KATAGO_DISABLE_COPY(ComputeHandleInternal);

  const TransformerAttentionKernelSet* getOrCreateAttnKernels(int qHeadDim, int vHeadDim);

  int getXGemmMPaddingMult() const {
    return tuneParams.getXGemmMPaddingMult(usingFP16Compute,usingFP16TensorCores);
  }
  int getXGemmNPaddingMult() const {
    return tuneParams.getXGemmNPaddingMult(usingFP16Compute,usingFP16TensorCores);
  }
  int getXGemmKPaddingMult() const {
    return tuneParams.getXGemmKPaddingMult(usingFP16Compute,usingFP16TensorCores);
  }
  int getHGemmWmmaNCHWRequiredCDivisor() const {
    return tuneParams.hGemmWmmaNCHW.getRequiredCDivisor();
  }

  string getFP16CompileOptions() const {
    string opts;
    if(usingFP16Storage)
      opts += OpenCLKernels::fp16StorageDefine;
    if(usingFP16Compute)
      opts += OpenCLKernels::fp16ComputeDefine;
    return opts;
  }
};

static cl_mem createReadOnlyBuffer(ComputeHandleInternal* handle, vector<float>& data, bool useFP16) {
  if(useFP16) {
    vector<half_t> dataHalf(data.size());
    for(size_t i = 0; i<data.size(); i++)
      dataHalf[i] = half_float::half_cast<half_t>(data[i]);
    return createReadOnlyBuffer(handle->clContext,dataHalf);
  }
  else
    return createReadOnlyBuffer(handle->clContext,data);
}
static cl_mem createReadWriteBuffer(ComputeHandleInternal* handle, vector<float>& data, bool useFP16) {
  if(useFP16) {
    vector<half_t> dataHalf(data.size());
    for(size_t i = 0; i<data.size(); i++)
      dataHalf[i] = half_float::half_cast<half_t>(data[i]);
    return createReadWriteBuffer(handle->clContext,dataHalf);
  }
  else
    return createReadWriteBuffer(handle->clContext,data);
}
static cl_mem createReadWriteBuffer(ComputeHandleInternal* handle, size_t numElts, bool useFP16) {
  if(useFP16)
    return createReadWriteBufferHalf(handle->clContext,numElts);
  else
    return createReadWriteBufferFloat(handle->clContext,numElts);
}

static void addChannelBiases(ComputeHandleInternal* handle, cl_mem src, cl_mem bias, int ncSize, int nnXYLen) {
  int xyEltsPerThread = handle->tuneParams.addChannelBiasesNCHW.XY_ELTS_PER_THREAD;
  int ncEltsPerThread = handle->tuneParams.addChannelBiasesNCHW.NC_ELTS_PER_THREAD;
  size_t xyThreads = ((size_t)nnXYLen + xyEltsPerThread - 1) / xyEltsPerThread;
  size_t ncThreads = ((size_t)ncSize + ncEltsPerThread - 1) / ncEltsPerThread;

  size_t globalSizes[2] = {roundUpToMultiple(xyThreads, (size_t)32), ncThreads};
  size_t localSizes[2] = {32, 1};

  cl_kernel kernel = handle->addChannelBiasesNCHWKernel;
  CHECK_ERR(setKernelArgs(kernel,src,bias,ncSize,nnXYLen));

  CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event("AddChannelBiases")));
}

// The elementwise/transformer OpenCL kernels index buffers with 32-bit int. For every size KataGo
// runs the total element count fits comfortably, but guard the product so an extreme size fails
// loudly rather than silently overflowing into out-of-bounds access. Computes in int64, throws if it
// would not fit in a positive int, and returns it as int for the kernel arg.
static int checkedTotalElts(int64_t a, int64_t b, int64_t c, const char* whatKernel) {
  int64_t total = a * b * c;
  if(total > TensorLimits::MAX_ELEMENTS_INT32_INDEXED)
    throw StringError(
      std::string(whatKernel) + ": total element count " + Global::int64ToString(total) +
      " exceeds the 32-bit index limit used by this kernel");
  return (int)total;
}

static void addPointWise(ComputeHandleInternal* handle, cl_mem acc, cl_mem value, int totalSize) {
  CHECK_ERR(OpenCLHelpers::doAddPointWise(handle->addPointWiseKernel, handle->commandQueue, handle->tuneParams, acc, value, totalSize, handle->profile.event("AddPointWise")));
}

static void performGPoolMask(ComputeHandleInternal* handle, int batchSize, int gpoolChannels, int nnXYLen, cl_mem gpoolConvOut, cl_mem gpoolConcat, cl_mem mask, cl_mem maskSum) {
  CHECK_ERR(OpenCLHelpers::performGPoolMask(
    handle->gPoolChannelsNCHWMaskKernel,
    handle->commandQueue,
    handle->tuneParams,
    batchSize, gpoolChannels, nnXYLen,
    gpoolConvOut, gpoolConcat, mask, maskSum,
    handle->profile.event("PerformGPoolMask")
  ));
}

static void performValueHeadPool(ComputeHandleInternal* handle, int batchSize, int gpoolChannels, int nnXYLen, cl_mem gpoolConvOut, cl_mem gpoolConcat, cl_mem maskSum) {
  CHECK_ERR(OpenCLHelpers::performValueHeadPool(
    handle->valueHeadPoolChannelsNCHWKernel,
    handle->commandQueue,
    handle->tuneParams,
    batchSize, gpoolChannels, nnXYLen,
    gpoolConvOut, gpoolConcat, maskSum,
    handle->profile.event("PerformVHPool")
  ));
}

#ifdef DEBUG_INTERMEDIATE_VALUES
static void debugPrint2D(const string& name, ComputeHandleInternal* handle, cl_mem deviceBuf, int batchSize, int cSize) {
  vector<float> values;
  blockingReadBuffer(handle->commandQueue, deviceBuf, batchSize * cSize, values);
  DebugPrint::print2DSummary(name, values.data(), batchSize, cSize);
#ifdef DEBUG_INTERMEDIATE_VALUES_VERBOSE
  DebugPrint::print2DVerbose(name, values.data(), batchSize, cSize);
#endif
}

// Print spatial NCHW tensor with padded spatial dimension.
// If maskBuf is provided, reads it from device for stats. Otherwise builds mask from valid region.
static void debugPrint3D(const string& name, ComputeHandleInternal* handle, cl_mem deviceBuf, int batchSize, int cSize, cl_mem maskBuf = NULL) {
  int paddedNNXYLen = handle->paddedNNXYLen;
  bool useFP16 = handle->usingFP16Storage;
  vector<float> values;
  blockingReadBuffer(handle->commandQueue, deviceBuf, batchSize * cSize * paddedNNXYLen, values, useFP16);

  vector<float> mask;
  if(maskBuf != NULL) {
    blockingReadBuffer(handle->commandQueue, maskBuf, batchSize * paddedNNXYLen, mask, useFP16);
  }
  else {
    // Build mask from valid region
    int nnXLen = handle->nnXLen;
    int nnYLen = handle->nnYLen;
    mask.resize(batchSize * paddedNNXYLen, 0.0f);
    for(int n = 0; n < batchSize; n++)
      for(int y = 0; y < nnYLen; y++)
        for(int x = 0; x < nnXLen; x++)
          mask[n * paddedNNXYLen + y * nnXLen + x] = 1.0f;
  }

  DebugPrint::print3DSummary(name, values.data(), batchSize, cSize, paddedNNXYLen, "NCS", batchSize, paddedNNXYLen, mask.data());
#ifdef DEBUG_INTERMEDIATE_VALUES_VERBOSE
  DebugPrint::print3DVerbose(name, values.data(), batchSize, cSize, paddedNNXYLen, "NCS");
#endif
}
#endif

//--------------------------------------------------------------

struct ScratchBuffers {

  const size_t batchXYFloatBytes;
  const size_t batchFloatBytes;
  const size_t batchXYBytes;
  const size_t batchBytes;

  SimpleAllocator<cl_mem> allocator;

  KATAGO_DISABLE_COPY(ScratchBuffers);

  ScratchBuffers(ComputeHandleInternal* handle_, int maxBatchSize)
    : batchXYFloatBytes((size_t)maxBatchSize * handle_->paddedNNXYLen * sizeof(float)),
      batchFloatBytes((size_t)maxBatchSize * sizeof(float)),
      batchXYBytes((size_t)maxBatchSize * handle_->paddedNNXYLen * (handle_->usingFP16Storage ? sizeof(half_t) : sizeof(float))),
      batchBytes((size_t)maxBatchSize * (handle_->usingFP16Storage ? sizeof(half_t) : sizeof(float))),
      allocator(
        [handle_](size_t size) { return createReadWriteBufferBytes(handle_->clContext,size); },
        [](cl_mem buf) { clReleaseMemObject(buf); }
      )
  {}

  size_t getBufSizeXY(int channels) const {
    return channels * batchXYBytes;
  }
  size_t getBufSizeXYFloat(int channels) const {
    return channels * batchXYFloatBytes;
  }
  size_t getBufSizeFloat(int channels) const {
    return channels * batchFloatBytes;
  }
  size_t getBufSize(int channels) const {
    return channels * batchBytes;
  }

};

//--------------------------------------------------------------

struct ConvWorkspaceEltsNeeded {
  size_t size1;
  size_t size2;
  ConvWorkspaceEltsNeeded()
    :size1(0),size2(0)
  {}
  ConvWorkspaceEltsNeeded(size_t s1, size_t s2)
    :size1(s1),size2(s2)
  {}
  static ConvWorkspaceEltsNeeded getMax(ConvWorkspaceEltsNeeded a, ConvWorkspaceEltsNeeded b) {
    return ConvWorkspaceEltsNeeded(std::max(a.size1,b.size1),std::max(a.size2,b.size2));
  }
};

//--------------------------------------------------------------

struct BatchNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const int activation;

  const int paddedNNXYLen;
  OwnedBuffer mergedScaleBuf;
  OwnedBuffer mergedBiasBuf;

  size_t globalSizes[2];

  BatchNormLayer(
    ComputeHandleInternal* handle,
    const BatchNormLayerDesc* desc,
    const ActivationLayerDesc* actDesc,
    bool useFP16
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    epsilon(desc->epsilon),
    activation(actDesc->activation),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
    testAssert(desc->mean.size() == numChannels);
    testAssert(desc->variance.size() == numChannels);
    testAssert(desc->scale.size() == numChannels);
    testAssert(desc->bias.size() == numChannels);
    testAssert(desc->mergedScale.size() == numChannels);
    testAssert(desc->mergedBias.size() == numChannels);

    std::vector<float> mergedScale = desc->mergedScale;
    std::vector<float> mergedBias = desc->mergedBias;
    mergedScaleBuf = createReadOnlyBuffer(handle,mergedScale,useFP16);
    mergedBiasBuf = createReadOnlyBuffer(handle,mergedBias,useFP16);

    globalSizes[0] = powerOf2ify(paddedNNXYLen);
    globalSizes[1] = powerOf2ify(numChannels);
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem mask) const {
    cl_kernel kernel = findActivation(handle->scaleBiasMaskKernels,activation);
    if(kernel == nullptr)
      Global::fatalError("bad activation");

    CHECK_ERR(setKernelArgs(
      kernel,input,output,mergedScaleBuf,mergedBiasBuf,mask,batchSize,numChannels,paddedNNXYLen
    ));

    size_t* localSizes = NULL; //TODO actually pick these with tuning? Or fuse with conv untransform?
    CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event("BatchNorm")));
  }

  KATAGO_DISABLE_COPY(BatchNormLayer);
};

//--------------------------------------------------------------

struct ConvLayer {
  const string name;
  const int convYSize;
  const int convXSize;
  const int convYRadius;
  const int convXRadius;
  const int inChannels;
  const int outChannels;
  const int dilationY;
  const int dilationX;

  const int nnXLen;
  const int nnYLen;
  const int paddedNNXYLen;

  bool usingHGemmWmmaNCHW; // For 1x1 convs

  int numTilesX;
  int numTilesY;
  int inTileXYSize;
  int outTileXYSize;

  OwnedBuffer filter;


  ConvLayer(
    ComputeHandleInternal* handle,
    const ConvLayerDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    convYSize(desc->convYSize),
    convXSize(desc->convXSize),
    convYRadius(desc->convYSize / 2),
    convXRadius(desc->convXSize / 2),
    inChannels(desc->inChannels),
    outChannels(desc->outChannels),
    dilationY(desc->dilationY),
    dilationX(desc->dilationX),
    nnXLen(nnX),
    nnYLen(nnY),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
    testAssert(convXSize % 2 == 1);
    testAssert(convYSize % 2 == 1);
    if(dilationX != 1 || dilationY != 1)
      throw StringError("OpenCL backend: Encountered convolution dilation factors other than 1, not supported");

    //Initial values unless overrided below
    usingHGemmWmmaNCHW = false;
    numTilesX = 0;
    numTilesY = 0;
    inTileXYSize = 0;
    outTileXYSize = 0;

    if(convXSize == 1 && convYSize == 1) {
      //ic,oc
      vector<float> transWeights(inChannels * outChannels);
      for(int oc = 0; oc < outChannels; oc++) {
        for(int ic = 0; ic < inChannels; ic++) {
          transWeights[ic * outChannels + oc] = desc->weights[oc * inChannels + ic];
        }
      }
      filter = createReadOnlyBuffer(handle,transWeights,useFP16);
      if(handle->usingFP16TensorCoresFor1x1) {
        if(inChannels % handle->getHGemmWmmaNCHWRequiredCDivisor() == 0 && outChannels % handle->getHGemmWmmaNCHWRequiredCDivisor() == 0) {
          usingHGemmWmmaNCHW = true;
        }
      }
    }
    else if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      int inTileXSize = convXSize == 3 ? handle->tuneParams.conv3x3.INTILE_XSIZE : handle->tuneParams.conv5x5.INTILE_XSIZE;
      int inTileYSize = convYSize == 3 ? handle->tuneParams.conv3x3.INTILE_YSIZE : handle->tuneParams.conv5x5.INTILE_YSIZE;
      int outTileXSize = convXSize == 3 ? handle->tuneParams.conv3x3.OUTTILE_XSIZE : handle->tuneParams.conv5x5.OUTTILE_XSIZE;
      int outTileYSize = convYSize == 3 ? handle->tuneParams.conv3x3.OUTTILE_YSIZE : handle->tuneParams.conv5x5.OUTTILE_YSIZE;

      int outChannelsPadded = roundUpToMultipleInt(outChannels, handle->getXGemmNPaddingMult());
      int inChannelsPadded = roundUpToMultipleInt(inChannels, handle->getXGemmKPaddingMult());

      numTilesX = (nnXLen + outTileXSize - 1) / outTileXSize;
      numTilesY = (nnYLen + outTileYSize - 1) / outTileYSize;
      inTileXYSize = inTileXSize * inTileYSize;
      outTileXYSize = outTileXSize * outTileYSize;

      testAssert((convXSize == 3 && convYSize == 3) ? (inTileXSize == 4 && outTileXSize == 2) || (inTileXSize == 6 && outTileXSize == 4) : true);
      testAssert((convXSize == 5 && convYSize == 5) ? (inTileYSize == 6 && outTileYSize == 2) : true);

      auto transWeights = WinogradWeights::pack(*desc,inTileXSize,inTileYSize,inChannelsPadded,outChannelsPadded);

      filter = createReadOnlyBuffer(handle,transWeights,useFP16);
    }
    else {
      vector<float> weights = desc->weights;
      filter = createReadOnlyBuffer(handle,weights,useFP16);
    }
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded elts;
    // Winograd workspace for 3x3/5x5 convolutions
    int numTilesTotalPadded = roundUpToMultipleInt(maxBatchSize * numTilesX * numTilesY, handle->getXGemmMPaddingMult());
    int outChannelsPadded = roundUpToMultipleInt(outChannels, handle->getXGemmNPaddingMult());
    int inChannelsPadded = roundUpToMultipleInt(inChannels, handle->getXGemmKPaddingMult());
    elts = ConvWorkspaceEltsNeeded(
      (size_t)numTilesTotalPadded * inChannelsPadded * inTileXYSize,
      (size_t)numTilesTotalPadded * outChannelsPadded * inTileXYSize
    );
    // No separate pad buffer needed for WMMA 1x1 - input is pre-padded to paddedNNXYLen
    return elts;
  }

  void finishWinograd(
    ComputeHandleInternal* handle, int batchSize, cl_mem output,
    cl_mem convWorkspace, cl_mem convWorkspace2, bool fusedBN
  ) const {
    (void)fusedBN;
    {
      int numTilesTotalPadded = roundUpToMultipleInt(batchSize * numTilesX * numTilesY, handle->getXGemmMPaddingMult());
      int outChannelsPadded = roundUpToMultipleInt(outChannels, handle->getXGemmNPaddingMult());
      int inChannelsPadded = roundUpToMultipleInt(inChannels, handle->getXGemmKPaddingMult());

      const char* profileName = convXSize == 3 && convYSize == 3 ? (fusedBN ? "MATMULCONV3x3BNACT" : "MATMULCONV3x3") : (fusedBN ? "MATMULCONV5x5BNACT" : "MATMULCONV5x5");
      if(handle->usingFP16TensorCores) {
        CHECK_ERR(doBatchedHGemmWmma_KM_KN_NM(
          handle->xgemmBatchedNNKernel,
          handle->commandQueue,
          handle->tuneParams,
          numTilesTotalPadded, outChannelsPadded, inChannelsPadded,
          convWorkspace, filter, convWorkspace2,
          inTileXYSize,
          handle->profile.event(profileName)
        ));
      }
      else {
        CHECK_ERR(doBatchedXGemm_KM_KN_NM(
          handle->xgemmBatchedNNKernel,
          handle->commandQueue,
          handle->usingFP16Compute ? handle->tuneParams.xGemm16 : handle->tuneParams.xGemm,
          numTilesTotalPadded, outChannelsPadded, inChannelsPadded,
          convWorkspace, filter, convWorkspace2,
          inTileXYSize,
          handle->profile.event(profileName)
        ));
      }
    }

    {
      const char* profileName = convXSize == 3 && convYSize == 3 ? (fusedBN ? "3x3UNTRANSFORMBNACT" : "3x3UNTRANSFORM") : (fusedBN ? "5x5UNTRANSFORMBNACT" : "5x5UNTRANSFORM");
      CHECK_ERR(doWinogradUntransform(
        (convXSize == 3 && convYSize == 3) ?
        handle->winogradConv3x3NCHWUntransformKernel :
        handle->winogradConv5x5NCHWUntransformKernel,
        handle->commandQueue,
        handle->tuneParams,
        convWorkspace2,output,
        nnXLen,nnYLen,paddedNNXYLen,
        batchSize,numTilesX,numTilesY,handle->getXGemmMPaddingMult(), //M in gemm
        outChannels,handle->getXGemmNPaddingMult(),                   //N in gemm
        convXSize,
        handle->profile.event(profileName)
      ));
    }
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem convWorkspace, cl_mem convWorkspace2) const {
    if(convXSize == 1 && convYSize == 1) {
      if(!usingHGemmWmmaNCHW) {
        int filterStride = 0; //Reuse same filter for all matrices in batch
        int inputStride = paddedNNXYLen * inChannels;
        int outputStride = paddedNNXYLen * outChannels;
        CHECK_ERR(doStridedBatchedXGemmDirect_KM_KN_NM(
          handle->xgemmDirectStridedBatchedNNKernel,
          handle->commandQueue,
          handle->tuneParams,
          paddedNNXYLen, outChannels, inChannels,
          inputStride, filterStride, outputStride,
          input, filter, output,
          batchSize,
          handle->profile.event("MATMULCONV1x1")
        ));
      }
      else {
        // Input is already padded to paddedNNXYLen which satisfies WMMA alignment
        CHECK_ERR(doHGemmWmma_NCHW_ICOC(
          handle->hgemmWmmaNCHWKernel,
          handle->commandQueue,
          handle->tuneParams,
          batchSize, inChannels, paddedNNXYLen, outChannels,
          input, filter, output,
          handle->profile.event("HGEMM1x1")
        ));
      }
    }
    else if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {

      {
        const char* profileName = convXSize == 3 && convYSize == 3 ? ("3x3TRANSFORM") : ("5x5TRANSFORM");
        CHECK_ERR(doWinogradTransform(
          (convXSize == 3 && convYSize == 3) ?
          handle->winogradConv3x3NCHWTransformKernel :
          handle->winogradConv5x5NCHWTransformKernel,
          handle->commandQueue,
          handle->tuneParams,
          input,convWorkspace,
          nnXLen,nnYLen,paddedNNXYLen,
          batchSize,numTilesX,numTilesY,handle->getXGemmMPaddingMult(), //M in gemm
          inChannels,handle->getXGemmKPaddingMult(),                    //K in gemm
          convXSize,
          handle->profile.event(profileName)
        ));
      }

      finishWinograd(handle,batchSize,output,convWorkspace,convWorkspace2,false);

    }

    else {
      cl_kernel kernel = handle->conv2dNCHWKernel;

      //TODO throw this all away and just use winograd entirely
      static const size_t TILE_XSIZE = 32;
      static const size_t TILE_YSIZE = 4;
      static const size_t TILE_CHANNELS = 4;
      const size_t inputTileXSize = TILE_XSIZE + 2*convXRadius;
      const size_t inputTileYSize = TILE_YSIZE + 2*convYRadius;
      CHECK_ERR(setKernelArgs(
        kernel,input,filter,output,
        LocalBytes{sizeof(float) * TILE_CHANNELS * inputTileXSize * inputTileYSize},
        LocalBytes{sizeof(float) * TILE_XSIZE * TILE_YSIZE},batchSize,nnXLen,nnYLen,outChannels,inChannels,
        convXRadius,convYRadius,paddedNNXYLen
      ));

      static const int workPerThreadX = 1;
      static const int workPerThreadY = 1;
      size_t localSizes[3];
      localSizes[0] = TILE_XSIZE / workPerThreadX;
      localSizes[1] = TILE_YSIZE / workPerThreadY;
      localSizes[2] = 1;

      size_t globalSizes[3];
      globalSizes[0] = roundUpToMultiple(nnXLen,TILE_XSIZE);
      globalSizes[1] = roundUpToMultiple(nnYLen,TILE_YSIZE);
      globalSizes[2] = outChannels;

      const char* profileName = convXRadius == 2 && convYRadius == 2 ? "CONV5" : "CONV";
      CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event(profileName)));
    }
  }

  bool canApplyWithBNAct() const {
    return (convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5);
  }

  void applyWithBNAct(
    ComputeHandleInternal* handle, const BatchNormLayer* bnLayer, int batchSize,
    cl_mem input, cl_mem output, cl_mem mask, cl_mem convWorkspace, cl_mem convWorkspace2
  ) const {
    if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      {
        const bool small = convXSize == 3 && convYSize == 3;
        const auto& kernels = small ? handle->winogradBN3Kernels : handle->winogradBN5Kernels;
        cl_kernel bnActKernel = findActivation(kernels,bnLayer->activation);
        if(bnActKernel == nullptr)
          throw StringError(
            string("ConvLayer::applyWithBNAct: Unsupported activation for ") + (small ? "3x3" : "5x5") +
            " conv: " + Global::intToString(bnLayer->activation));
        const char* profileName = convXSize == 3 && convYSize == 3 ? ("3x3TRANSFORMBNACT") : ("5x5TRANSFORMBNACT");
        CHECK_ERR(doWinogradTransformWithBNAct(
          bnActKernel,
          handle->commandQueue,
          handle->tuneParams,
          input,convWorkspace,
          bnLayer->mergedScaleBuf,
          bnLayer->mergedBiasBuf,
          mask,
          nnXLen,nnYLen,paddedNNXYLen,
          batchSize,numTilesX,numTilesY,handle->getXGemmMPaddingMult(), //M in gemm
          inChannels,handle->getXGemmKPaddingMult(),                    //K in gemm
          convXSize,
          handle->profile.event(profileName)
        ));
      }

      finishWinograd(handle,batchSize,output,convWorkspace,convWorkspace2,true);

    }
    else {
      throw StringError("Attempted ConvLayer::applyWithBNAct on non-3x3 or non-5x5 conv, implementation dues not currently support this");
    }
  }

  KATAGO_DISABLE_COPY(ConvLayer);
};

//--------------------------------------------------------------

struct MatMulLayer {
  const string name;
  const int inChannels;
  const int outChannels;

  OwnedBuffer matBuf;

  MatMulLayer(ComputeHandleInternal* handle, const MatMulLayerDesc* desc)
    : name(desc->name),
      inChannels(desc->inChannels),
      outChannels(desc->outChannels)
  {
    if(inChannels > 0 && outChannels > 0) {
      testAssert(desc->weights.size() == inChannels * outChannels);
      vector<float> weights(desc->weights.size());
      //Transpose weights, we implemented the opencl kernel to expect oc,ic
      for(int oc = 0; oc < outChannels; oc++) {
        for(int ic = 0; ic < inChannels; ic++) {
          weights[oc * inChannels + ic] = desc->weights[ic * outChannels + oc];
        }
      }
      //See notes about FP16 conventions at the top of file
      matBuf = createReadOnlyBuffer(handle,weights,/*useFP16=*/false);
    }
    else {
      matBuf = (cl_mem)(NULL);
    }
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output) const {
    CHECK_ERR(doBatchedXGemmDirect_MK_NK_MN(
      handle->xgemmDirectBatchedTTKernelAlwaysFP32,
      handle->commandQueue,
      handle->tuneParams,
      batchSize, outChannels, inChannels,
      input, matBuf, output,
      1,
      handle->profile.event("PLAINMATMUL")

    ));
  }

  KATAGO_DISABLE_COPY(MatMulLayer);
};

//--------------------------------------------------------------

struct MatBiasLayer {
  const string name;
  const int numChannels;
  const int activation;

  OwnedBuffer biasBuf;

  MatBiasLayer(ComputeHandleInternal* handle, const MatBiasLayerDesc* desc, int activation_)
    : name(desc->name),
      numChannels(desc->numChannels),
      activation(activation_)
  {
    if(numChannels > 0) {
      testAssert(desc->weights.size() == numChannels);
      vector<float> weights = desc->weights;
      //See notes about FP16 conventions at the top of file
      biasBuf = createReadOnlyBuffer(handle,weights,/*useFP16=*/false);
    }
    else {
      biasBuf = (cl_mem)(NULL);
    }
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input) const {
    cl_kernel kernel = findActivation(handle->addCBiasesKernels,activation);
    if(kernel == nullptr)
      Global::fatalError("bad activation");

    CHECK_ERR(setKernelArgs(kernel,input,biasBuf,batchSize,numChannels));

    size_t globalSizes[2] = {powerOf2ify((size_t)numChannels), powerOf2ify((size_t)batchSize)};
    size_t* localSizes = NULL;
    CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event("MatBias")));
  }

  KATAGO_DISABLE_COPY(MatBiasLayer);
};

//--------------------------------------------------------------

struct NormActConv {
  const BatchNormLayer norm;
  const ConvLayer conv;
  const int inChannels;
  const int outChannels;

  NormActConv(
    ComputeHandleInternal* handle,
    const BatchNormLayerDesc* normDesc,
    const ActivationLayerDesc* actDesc,
    const ConvLayerDesc* convDesc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    norm(handle,normDesc,actDesc,useFP16),
    conv(handle,convDesc,nnX,nnY,useFP16),
    inChannels(norm.numChannels),
    outChannels(conv.outChannels)
  {
    testAssert(norm.numChannels == conv.inChannels);
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    return conv.requiredConvWorkspaceElts(handle,maxBatchSize);
  }

  void apply(
    ComputeHandleInternal* handle,
    int batchSize,
    cl_mem input,
    cl_mem inputScratchOrInput, //It's okay if this is the same as input, if it's okay to mutate input.
    cl_mem output,
    cl_mem mask,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    if(conv.canApplyWithBNAct())
      conv.applyWithBNAct(handle,&norm,batchSize,input,output,mask,convWorkspace,convWorkspace2);
    else {
      norm.apply(handle,batchSize,input,inputScratchOrInput,mask);
      conv.apply(handle,batchSize,inputScratchOrInput,output,convWorkspace,convWorkspace2);
    }
  }

  KATAGO_DISABLE_COPY(NormActConv);

};

//--------------------------------------------------------------

struct ResidualBlock {
  const string name;
  const NormActConv normActConv1;
  const NormActConv normActConv2;
  const int paddedNNXYLen;

  ResidualBlock(
    ComputeHandleInternal* handle,
    const ResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    normActConv1(handle,&desc->preBN,&desc->preActivation,&desc->regularConv,nnX,nnY,useFP16),
    normActConv2(handle,&desc->midBN,&desc->midActivation,&desc->finalConv,nnX,nnY,useFP16),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    return ConvWorkspaceEltsNeeded::getMax(
      normActConv1.requiredConvWorkspaceElts(handle,maxBatchSize),
      normActConv2.requiredConvWorkspaceElts(handle,maxBatchSize)
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,
    cl_mem trunkScratch,
    cl_mem mask,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> mid(&scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    normActConv1.apply(handle,batchSize,trunk,trunkScratch,mid.buf,mask,convWorkspace,convWorkspace2);
    normActConv2.apply(handle,batchSize,mid.buf,mid.buf,trunkScratch,mask,convWorkspace,convWorkspace2);
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, normActConv2.outChannels, paddedNNXYLen, "OpenCL addPointWise"));
  }

  KATAGO_DISABLE_COPY(ResidualBlock);

};

//--------------------------------------------------------------

struct GlobalPoolingResidualBlock {
  const string name;
  const BatchNormLayer preBN;
  const ConvLayer regularConv;
  const ConvLayer gpoolConv;
  const BatchNormLayer gpoolBN;
  const MatMulLayer gpoolToBiasMul;
  const NormActConv normActConv2;

  const int paddedNNXYLen;
  const int regularChannels;
  const int gpoolChannels;

  GlobalPoolingResidualBlock(
    ComputeHandleInternal* handle,
    const GlobalPoolingResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    preBN(handle,&desc->preBN,&desc->preActivation,useFP16),
    regularConv(handle,&desc->regularConv,nnX,nnY,useFP16),
    gpoolConv(handle,&desc->gpoolConv,nnX,nnY,useFP16),
    gpoolBN(handle,&desc->gpoolBN,&desc->gpoolActivation,useFP16),
    gpoolToBiasMul(handle,&desc->gpoolToBiasMul),
    normActConv2(handle,&desc->midBN,&desc->midActivation,&desc->finalConv,nnX,nnY,useFP16),
    paddedNNXYLen(handle->paddedNNXYLen),
    regularChannels(desc->regularConv.outChannels),
    gpoolChannels(desc->gpoolConv.outChannels)
  {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,regularConv.requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,gpoolConv.requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,normActConv2.requiredConvWorkspaceElts(handle,maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,
    cl_mem trunkScratch,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> regularOut(&scratch->allocator, scratch->getBufSizeXY(regularChannels));
    SizedBuf<cl_mem> gpoolOut(&scratch->allocator, scratch->getBufSizeXY(gpoolChannels));
    SizedBuf<cl_mem> gpoolConcat(&scratch->allocator, scratch->getBufSizeFloat(gpoolChannels*3));
    SizedBuf<cl_mem> gpoolBias(&scratch->allocator, scratch->getBufSizeFloat(regularChannels));

    preBN.apply(handle,batchSize,trunk,trunkScratch,mask);
    regularConv.apply(handle,batchSize,trunkScratch,regularOut.buf,convWorkspace,convWorkspace2);
    gpoolConv.apply(handle,batchSize,trunkScratch,gpoolOut.buf,convWorkspace,convWorkspace2);
    gpoolBN.apply(handle,batchSize,gpoolOut.buf,gpoolOut.buf,mask);

    performGPoolMask(handle, batchSize, gpoolChannels, paddedNNXYLen, gpoolOut.buf, gpoolConcat.buf, mask, maskSum);

    gpoolToBiasMul.apply(handle,batchSize,gpoolConcat.buf,gpoolBias.buf);
    addChannelBiases(handle, regularOut.buf, gpoolBias.buf, batchSize * regularChannels, paddedNNXYLen);

    // vector<float> tmp(batchSize*regularChannels);
    // clEnqueueReadBuffer(handle->commandQueue, gpoolBias, CL_TRUE, 0, byteSizeofVectorContents(tmp), tmp.data(), 0, NULL, NULL);
    // cout << "TEST" << endl;
    // for(int i = 0; i<tmp.size(); i++)
    //   cout << tmp[i] << endl;

    normActConv2.apply(handle,batchSize,regularOut.buf,regularOut.buf,trunkScratch,mask,convWorkspace,convWorkspace2);
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, normActConv2.outChannels, paddedNNXYLen, "OpenCL addPointWise"));
  }

  KATAGO_DISABLE_COPY(GlobalPoolingResidualBlock);

};

//--------------------------------------------------------------

struct BlockStack {
  const int numBlocks;
  const int trunkNumChannels;
  const int nnXLen;
  const int nnYLen;
  vector<pair<int,unique_ptr_void>> blocks;

  KATAGO_DISABLE_COPY(BlockStack);

  BlockStack(
    ComputeHandleInternal* handle,
    const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
    int nBlocks,
    int trunkChannels,
    int nnX,
    int nnY,
    bool useFP16
  );
  ~BlockStack();

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const;

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,
    cl_mem trunkScratch,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const;

};

//--------------------------------------------------------------

struct NestedBottleneckResidualBlock {
  const string name;
  const NormActConv normActConv1;
  const BlockStack blocks;
  const NormActConv normActConv2;
  const int paddedNNXYLen;

  NestedBottleneckResidualBlock(
    ComputeHandleInternal* handle,
    const NestedBottleneckResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    normActConv1(handle,&desc->preBN,&desc->preActivation,&desc->preConv,nnX,nnY,useFP16),
    blocks(handle,desc->blocks,desc->numBlocks,desc->preConv.outChannels,nnX,nnY,useFP16),
    normActConv2(handle,&desc->postBN,&desc->postActivation,&desc->postConv,nnX,nnY,useFP16),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    return ConvWorkspaceEltsNeeded::getMax(
      normActConv1.requiredConvWorkspaceElts(handle,maxBatchSize),
      ConvWorkspaceEltsNeeded::getMax(
        blocks.requiredConvWorkspaceElts(handle,maxBatchSize),
        normActConv2.requiredConvWorkspaceElts(handle,maxBatchSize)
      )
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,
    cl_mem trunkScratch,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> mid(&scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    SizedBuf<cl_mem> midScratch(&scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    normActConv1.apply(handle,batchSize,trunk,trunkScratch,mid.buf,mask,convWorkspace,convWorkspace2);
    blocks.apply(handle,scratch,batchSize,mid.buf,midScratch.buf,mask,maskSum,convWorkspace,convWorkspace2);
    normActConv2.apply(handle,batchSize,mid.buf,mid.buf,trunkScratch,mask,convWorkspace,convWorkspace2);
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, normActConv2.outChannels, paddedNNXYLen, "OpenCL addPointWise"));
  }

  KATAGO_DISABLE_COPY(NestedBottleneckResidualBlock);

};

//--------------------------------------------------------------

struct TransformerRMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const int paddedNNXYLen;
  OwnedBuffer weightBuf;
  OwnedBuffer zeroBetaBuf;  // TransformerRMSNorm has no bias; the shared kernel takes a per-channel beta, so pass zeros.

  TransformerRMSNormLayer(
    ComputeHandleInternal* handle,
    const TransformerRMSNormDesc* desc
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    epsilon(desc->epsilon),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
    testAssert(desc->weight.size() == numChannels);
    vector<float> weight = desc->weight;
    bool useFP16 = false;  // Keep weights in FP32
    weightBuf = createReadOnlyBuffer(handle, weight, useFP16);
    vector<float> zeroBeta(numChannels, 0.0f);
    zeroBetaBuf = createReadOnlyBuffer(handle, zeroBeta, useFP16);
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem mask) const {
    cl_kernel kernel = handle->transformerRMSNormKernel;

    CHECK_ERR(setKernelArgs(
      kernel,input,output,weightBuf,zeroBetaBuf,mask,batchSize,numChannels,paddedNNXYLen,epsilon
    ));

    int wgCSize = handle->tuneParams.transformerRMSNorm.WG_C_SIZE;
    int wgXYSize = handle->tuneParams.transformerRMSNorm.WG_XY_SIZE;
    int numXYGroups = (paddedNNXYLen + wgXYSize - 1) / wgXYSize;
    size_t globalSizes[2] = {(size_t)(wgCSize * wgXYSize) * (size_t)numXYGroups, (size_t)batchSize};
    size_t localSizes[2] = {(size_t)(wgCSize * wgXYSize), 1};
    CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event("TransformerRMSNorm")));
  }

  KATAGO_DISABLE_COPY(TransformerRMSNormLayer);
};

//--------------------------------------------------------------

struct RMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const bool spatial;
  const int paddedNNXYLen;
  const int activation;
  OwnedBuffer gammaBuf;
  OwnedBuffer betaBuf;
  OwnedBuffer actOnesBuf;
  OwnedBuffer actZerosBuf;

  // Spatial RMSNorm precomputed sizing
  OpenCLHelpers::SpatialRMSNormSizing sizing;

  RMSNormLayer(
    ComputeHandleInternal* handle,
    const RMSNormLayerDesc* desc,
    int activation_
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    epsilon(desc->epsilon),
    spatial(desc->spatial),
    paddedNNXYLen(handle->paddedNNXYLen),
    activation(activation_),
    actOnesBuf(NULL),
    actZerosBuf(NULL)
  {
    testAssert(desc->gamma.size() == numChannels);
    testAssert(desc->beta.size() == numChannels);
    vector<float> gamma = desc->gamma;
    vector<float> beta = desc->beta;
    bool useFP16 = false;
    gammaBuf = createReadOnlyBuffer(handle, gamma, useFP16);
    betaBuf = createReadOnlyBuffer(handle, beta, useFP16);

    if(spatial) {
      int tileSize = handle->tuneParams.spatialRMSNorm.TILE_SIZE;
      int chwSize = numChannels * paddedNNXYLen;
      sizing = OpenCLHelpers::computeSpatialRMSNormSizing(tileSize, chwSize);
    }

    if(activation != ACTIVATION_IDENTITY) {
      if(activation != ACTIVATION_SILU)
        throw StringError("RMSNormLayer: Unsupported activation: " + Global::intToString(activation));
      vector<float> ones(numChannels, 1.0f);
      vector<float> zeros(numChannels, 0.0f);
      bool useFP16Act = handle->usingFP16Storage;
      actOnesBuf = createReadOnlyBuffer(handle, ones, useFP16Act);
      actZerosBuf = createReadOnlyBuffer(handle, zeros, useFP16Act);
    }
  }

  // Report scratch space needed for spatial RMSNorm reduction buffers.
  // Uses convWorkspace for partial sums and convWorkspace2 for final sums.
  // Both are float buffers reinterpreted from the (possibly FP16) workspace,
  // so element counts are scaled by 2 when FP16 storage is in use.
  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    if(!spatial)
      return ConvWorkspaceEltsNeeded();
    size_t floatToEltScale = handle->usingFP16Storage ? 2 : 1;
    size_t partialSumsFloats = maxBatchSize * (size_t)sizing.numCHWWorkgroups;
    size_t finalSumFloats = maxBatchSize;
    return ConvWorkspaceEltsNeeded(partialSumsFloats * floatToEltScale, finalSumFloats * floatToEltScale);
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem mask, cl_mem maskSum, cl_mem convWorkspace, cl_mem convWorkspace2) const {
    if(!spatial) {
      // Non-spatial per-channel RMSNorm: normalize per position across channels, then apply gamma+beta.
      // Gamma and beta are both per-channel; the kernel applies both, indexing by channel so
      // it stays correct for every batch element (NOT batchSize*numChannels, which would read
      // past the end of the per-channel beta buffer for batch elements beyond the first).
      cl_kernel kernel = handle->transformerRMSNormKernel;
      CHECK_ERR(setKernelArgs(kernel,input,output,gammaBuf,betaBuf,mask,batchSize,numChannels,paddedNNXYLen,epsilon));

      int wgCSize = handle->tuneParams.transformerRMSNorm.WG_C_SIZE;
      int wgXYSize = handle->tuneParams.transformerRMSNorm.WG_XY_SIZE;
      int numXYGroups = (paddedNNXYLen + wgXYSize - 1) / wgXYSize;
      size_t globalSizes[2] = {(size_t)(wgCSize * wgXYSize) * (size_t)numXYGroups, (size_t)batchSize};
      size_t localSizes[2] = {(size_t)(wgCSize * wgXYSize), 1};
      CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event("RMSNorm")));
    }
    else {
      // Spatial RMSNorm: deterministic three-kernel approach
      // convWorkspace = partial sums buffer, convWorkspace2 = final sum buffer
      int tileSize = handle->tuneParams.spatialRMSNorm.TILE_SIZE;

      // Pass 1: SumSq
      {
        CHECK_ERR(OpenCLHelpers::doSpatialRMSNormSumSq(
          handle->transformerSpatialRMSNormSumSqKernel,
          handle->commandQueue,
          batchSize, numChannels, paddedNNXYLen,
          tileSize, sizing.tilesPerGroupPass1, sizing.numCHWWorkgroups,
          input, mask, convWorkspace,
          handle->profile.event("SpatialRMSNormSumSq")
        ));
      }

      // Pass 2: Reduce partial sums to final sum
      {
        CHECK_ERR(OpenCLHelpers::doSpatialRMSNormReduce(
          handle->transformerSpatialRMSNormReduceKernel,
          handle->commandQueue,
          batchSize, sizing.numCHWWorkgroups,
          tileSize, sizing.tilesPerGroupPass2,
          convWorkspace, convWorkspace2,
          handle->profile.event("SpatialRMSNormReduce")
        ));
      }

      // Apply normalization
      {
        CHECK_ERR(OpenCLHelpers::doSpatialRMSNormApply(
          handle->transformerSpatialRMSNormApplyKernel,
          handle->commandQueue,
          handle->tuneParams,
          batchSize, numChannels, paddedNNXYLen,
          epsilon,
          input, output,
          gammaBuf, betaBuf,
          mask, maskSum, convWorkspace2,
          handle->profile.event("SpatialRMSNormApply")
        ));
      }
    }

    // Apply activation in-place on output if needed
    if(activation == ACTIVATION_SILU) {
      cl_kernel actKernel = findActivation(handle->scaleBiasMaskKernels,ACTIVATION_SILU);
      CHECK_ERR(setKernelArgs(
        actKernel,output,output,actOnesBuf,actZerosBuf,mask,batchSize,numChannels,paddedNNXYLen
      ));

      size_t actGlobalSizes[2] = {powerOf2ify((size_t)paddedNNXYLen), powerOf2ify((size_t)numChannels)};
      size_t* actLocalSizes = NULL;
      CHECK_ERR(enqueueKernel(handle->commandQueue,actKernel,actGlobalSizes,actLocalSizes,handle->profile.event("RMSNormSiLU")));
    }
  }

  KATAGO_DISABLE_COPY(RMSNormLayer);
};

//--------------------------------------------------------------

struct TransformerMatMulLayer {
  const string name;
  const int inChannels;
  const int outChannels;
  const int paddedNNXYLen;
  bool usingHGemmWmmaNCHW;

  OwnedBuffer filter;

  TransformerMatMulLayer(
    ComputeHandleInternal* handle,
    const MatMulLayerDesc* desc
  ) :
    name(desc->name),
    inChannels(desc->inChannels),
    outChannels(desc->outChannels),
    paddedNNXYLen(handle->paddedNNXYLen),
    usingHGemmWmmaNCHW(false)
  {
    testAssert(desc->weights.size() == (size_t)(inChannels * outChannels));
    // MatMulLayerDesc weights are (inC, outC): weights[ic * outC + oc]
    // This is already the correct layout for XGemmDirect (K * N col-major with K=inC, N=outC)
    vector<float> weights = desc->weights;
    bool useFP16 = handle->usingFP16Storage;
    filter = createReadOnlyBuffer(handle, weights, useFP16);

    if(handle->usingFP16TensorCoresFor1x1) {
      if(inChannels % handle->getHGemmWmmaNCHWRequiredCDivisor() == 0 && outChannels % handle->getHGemmWmmaNCHWRequiredCDivisor() == 0) {
        usingHGemmWmmaNCHW = true;
      }
    }
  }

  // Apply per-position linear projection: input NCHW -> output NCHW
  // This is identical to a 1x1 convolution: output[n,oc,xy] = sum_ic input[n,ic,xy] * weight[ic,oc]
  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem /*mask*/, cl_mem convWorkspace) const {
    if(!usingHGemmWmmaNCHW) {
      (void)convWorkspace;
      int filterStride = 0; // Reuse same filter for all batch elements
      int inputStride = paddedNNXYLen * inChannels;
      int outputStride = paddedNNXYLen * outChannels;
      CHECK_ERR(doStridedBatchedXGemmDirect_KM_KN_NM(
        handle->xgemmDirectStridedBatchedNNKernel,
        handle->commandQueue,
        handle->tuneParams,
        paddedNNXYLen, outChannels, inChannels,
        inputStride, filterStride, outputStride,
        input, filter, output,
        batchSize,
        handle->profile.event("TransformerMatMul")
      ));
    }
    else {
      // Input is already padded to paddedNNXYLen which satisfies WMMA alignment
      (void)convWorkspace;
      CHECK_ERR(doHGemmWmma_NCHW_ICOC(
        handle->hgemmWmmaNCHWKernel,
        handle->commandQueue,
        handle->tuneParams,
        batchSize, inChannels, paddedNNXYLen, outChannels,
        input, filter, output,
        handle->profile.event("TransformerMatMulHGemm")
      ));
    }
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* /*handle*/, size_t /*maxBatchSize*/) const {
    // No separate pad buffer needed - input is pre-padded to paddedNNXYLen
    return ConvWorkspaceEltsNeeded();
  }

  KATAGO_DISABLE_COPY(TransformerMatMulLayer);
};

//--------------------------------------------------------------

// Shared attention kernel program, compiled once per unique (headDim, vHeadDim) tuple.
// Owned by ComputeHandleInternal, lazily created on first use.
// Supports both tiled and naive approaches based on tuned parameters.
struct TransformerAttentionKernelSet {
  OwnedProgram program;
  OwnedKernel kernel;
  int attnBlockQ;   // workgroup size for dim 0 (tiled mode), or 0 if naive
  bool useTiled;
  int headDim;
  int vHeadDim;

  TransformerAttentionKernelSet(
    ComputeHandleInternal* handle,
    int qHeadDim_,
    int vHeadDim_
  ) :
    program(NULL),
    kernel(NULL),
    attnBlockQ(handle->tuneParams.transformer.ATTN_BLOCK_Q),
    useTiled(handle->tuneParams.transformer.USE_TILED_ATTN != 0),
    headDim(qHeadDim_),
    vHeadDim(vHeadDim_)
  {
    string compileOpts = handle->getFP16CompileOptions();
    compileOpts += " -DATTN_HEAD_DIM=" + Global::intToString(headDim);
    compileOpts += " -DATTN_V_HEAD_DIM=" + Global::intToString(vHeadDim);

    vector<cl_device_id> deviceIdsToUse = {handle->deviceId};

    if(useTiled)
      compileOpts += " " + handle->tuneParams.transformer.compileOptions();
    program = OpenCLHelpers::compileProgram(
      useTiled ? "transformerAttentionProgram" : "transformerAttentionNaiveProgram",
      handle->clContext,deviceIdsToUse,
      useTiled ? OpenCLKernels::transformerScaledDotProductAttention : OpenCLKernels::transformerScaledDotProductAttentionNaive,
      compileOpts);
    kernel = makeKernel(program,useTiled ? "scaledDotProductAttention" : "scaledDotProductAttentionNaive");
  }

  KATAGO_DISABLE_COPY(TransformerAttentionKernelSet);
};

ComputeHandleInternal::~ComputeHandleInternal() {
  attnKernelSet.reset();
  clFinish(commandQueue);
}

const TransformerAttentionKernelSet* ComputeHandleInternal::getOrCreateAttnKernels(int qHeadDim, int vHeadDim) {
  if(attnKernelSet == nullptr) {
    attnKernelSet = std::make_unique<TransformerAttentionKernelSet>(this,qHeadDim,vHeadDim);
  }
  else {
    testAssert(attnKernelSet->headDim == qHeadDim);
    testAssert(attnKernelSet->vHeadDim == vHeadDim);
  }
  return attnKernelSet.get();
}

struct TransformerAttentionBlock {
  const string name;
  const int numHeads;
  const int numKVHeads;
  const int qHeadDim;
  const int vHeadDim;
  const bool useRope;
  const bool learnableRope;

  const int nnXLen;
  const int nnYLen;
  const int paddedNNXYLen;

  const int inChannels;  // = numHeads * qHeadDim (or whatever c_main is)

  const TransformerRMSNormLayer preLN;
  const TransformerMatMulLayer qProj;
  const TransformerMatMulLayer kProj;
  const TransformerMatMulLayer vProj;
  const TransformerMatMulLayer outProj;

  // RoPE data
  OwnedBuffer ropeCosTable;
  OwnedBuffer ropeSinTable;
  int ropeNumPairs;

  // Shared attention kernel (not owned by this block)
  const TransformerAttentionKernelSet* attnKernels;

  TransformerAttentionBlock(
    ComputeHandleInternal* handle,
    const TransformerAttentionDesc* desc,
    int nnX,
    int nnY
  ) :
    name(desc->name),
    numHeads(desc->numHeads),
    numKVHeads(desc->numKVHeads),
    qHeadDim(desc->qHeadDim),
    vHeadDim(desc->vHeadDim),
    useRope(desc->useRope),
    learnableRope(desc->learnableRope),
    nnXLen(nnX),
    nnYLen(nnY),
    paddedNNXYLen(handle->paddedNNXYLen),
    inChannels(desc->qProj.inChannels),
    preLN(handle, &desc->preLN),
    qProj(handle, &desc->qProj),
    kProj(handle, &desc->kProj),
    vProj(handle, &desc->vProj),
    outProj(handle, &desc->outProj),
    ropeCosTable(NULL),
    ropeSinTable(NULL),
    ropeNumPairs(0),
    attnKernels(handle->getOrCreateAttnKernels(desc->qHeadDim, desc->vHeadDim))
  {

    if(useRope) {
      ropeNumPairs = qHeadDim / 2;

      vector<float> cosTableData;
      vector<float> sinTableData;
      desc->computeRopeCosSin(nnXLen, nnYLen, paddedNNXYLen, cosTableData, sinTableData);

      bool useFP16 = false;
      ropeCosTable = createReadOnlyBuffer(handle, cosTableData, useFP16);
      ropeSinTable = createReadOnlyBuffer(handle, sinTableData, useFP16);
    }
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,       // (N, C, H, W) - both input and where residual is added
    cl_mem trunkScratch, // temp of same size as trunk
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace
  ) const {
    (void)maskSum;
    int seqLen = paddedNNXYLen;
    int qTotalDim = numHeads * qHeadDim;
    int kTotalDim = numKVHeads * qHeadDim;
    int vTotalDim = numKVHeads * vHeadDim;

    // Step 1: RMSNorm
    // preLN: trunk -> trunkScratch (normalized)
    preLN.apply(handle, batchSize, trunk, trunkScratch, mask);

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Attn RMSNorm out", handle, trunkScratch, batchSize, inChannels, mask);
#endif

    // Step 2: Q/K/V projections using tuned xgemm (same as 1x1 conv)
    SizedBuf<cl_mem> qBuf(&scratch->allocator, scratch->getBufSizeXY(qTotalDim));
    SizedBuf<cl_mem> kBuf(&scratch->allocator, scratch->getBufSizeXY(kTotalDim));
    SizedBuf<cl_mem> vBuf(&scratch->allocator, scratch->getBufSizeXY(vTotalDim));

    qProj.apply(handle, batchSize, trunkScratch, qBuf.buf, mask, convWorkspace);
    kProj.apply(handle, batchSize, trunkScratch, kBuf.buf, mask, convWorkspace);
    vProj.apply(handle, batchSize, trunkScratch, vBuf.buf, mask, convWorkspace);

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Attn Q", handle, qBuf.buf, batchSize, qTotalDim, mask);
#endif

    // Step 3: Apply RoPE to Q and K
    if(useRope) {
      cl_kernel ropeKernel = handle->transformerApplyRoPEKernel;
      int learnableInt = learnableRope ? 1 : 0;

      // Apply to Q - Q is (N, numHeads*qHeadDim, HW), reshape as (N*numHeads, qHeadDim, HW)
      CHECK_ERR(setKernelArgs(
        ropeKernel,qBuf.buf,ropeCosTable,ropeSinTable,batchSize,numHeads,numKVHeads,qHeadDim,seqLen,
        ropeNumPairs,learnableInt
      ));

      size_t* localSizes = NULL;
      {
        size_t globalSizes[3] = {
          powerOf2ify((size_t)seqLen),
          powerOf2ify((size_t)ropeNumPairs),
          powerOf2ify((size_t)(batchSize * numHeads))
        };
        CHECK_ERR(enqueueKernel(handle->commandQueue,ropeKernel,globalSizes,localSizes,handle->profile.event("RoPE_Q")));
      }

      // Apply to K
      CHECK_ERR(setArg(ropeKernel,0,kBuf.buf));
      CHECK_ERR(setArg(ropeKernel,4,numKVHeads));
      CHECK_ERR(setArg(ropeKernel,5,numKVHeads));

      {
        size_t globalSizesK[3] = {
          powerOf2ify((size_t)seqLen),
          powerOf2ify((size_t)ropeNumPairs),
          powerOf2ify((size_t)(batchSize * numKVHeads))
        };
        CHECK_ERR(enqueueKernel(handle->commandQueue,ropeKernel,globalSizesK,localSizes,handle->profile.event("RoPE_K")));
      }
    }

    // Step 4: Scaled dot product attention
    // Q: (N*numHeads, qHeadDim, seqLen), K: (N*numKVHeads, qHeadDim, seqLen), V: (N*numKVHeads, vHeadDim, seqLen)
    // Output: (N*numHeads, vHeadDim, seqLen)
    SizedBuf<cl_mem> attnOut(&scratch->allocator, scratch->getBufSizeXY(numHeads * vHeadDim));
    {
      cl_kernel kernel = attnKernels->kernel;
      float scale = 1.0f / sqrtf((float)qHeadDim);

      CHECK_ERR(setKernelArgs(kernel,qBuf.buf,kBuf.buf,vBuf.buf,attnOut.buf,mask,seqLen,numHeads,numKVHeads,scale));

      if(attnKernels->useTiled) {
        int blockQ = attnKernels->attnBlockQ;
        int qPerThread = handle->tuneParams.transformer.Q_PER_THREAD;
        int totalQPerWG = blockQ * qPerThread;
        size_t numQGroups = ((size_t)seqLen + totalQPerWG - 1) / totalQPerWG;
        size_t globalSizes[2] = {
          numQGroups * (size_t)blockQ,
          (size_t)(batchSize * numHeads)
        };
        size_t localSizes[2] = {(size_t)blockQ, 1};
        CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event("Attention")));
      }
      else {
        size_t globalSizes[2] = {
          powerOf2ify((size_t)seqLen),
          (size_t)(batchSize * numHeads)
        };
        size_t* localSizes = NULL;
        CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event("Attention")));
      }
    }

    // Step 5: Output projection: attnOut (N, numHeads*vHeadDim, H, W) -> trunkScratch (N, C, H, W)
    outProj.apply(handle, batchSize, attnOut.buf, trunkScratch, mask, convWorkspace);

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Attn outProj", handle, trunkScratch, batchSize, inChannels, mask);
#endif

    // Step 6: Add residual: trunk += trunkScratch
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, inChannels, paddedNNXYLen, "OpenCL addPointWise"));

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Attn residual", handle, trunk, batchSize, inChannels, mask);
#endif
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, qProj.requiredConvWorkspaceElts(handle, maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, kProj.requiredConvWorkspaceElts(handle, maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, vProj.requiredConvWorkspaceElts(handle, maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, outProj.requiredConvWorkspaceElts(handle, maxBatchSize));
    return maxElts;
  }

  KATAGO_DISABLE_COPY(TransformerAttentionBlock);
};

//--------------------------------------------------------------

struct TransformerFFNBlock {
  const string name;
  const int numChannels;
  const int ffnChannels;
  const bool useSwiGLU;

  const int paddedNNXYLen;

  const TransformerRMSNormLayer preLN;
  const TransformerMatMulLayer linear1;
  std::unique_ptr<TransformerMatMulLayer> linearGate; // only if useSwiGLU
  const TransformerMatMulLayer linear2;

  TransformerFFNBlock(
    ComputeHandleInternal* handle,
    const TransformerFFNDesc* desc
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    ffnChannels(desc->ffnChannels),
    useSwiGLU(desc->useSwiGLU),
    paddedNNXYLen(handle->paddedNNXYLen),
    preLN(handle, &desc->preLN),
    linear1(handle, &desc->linear1),
    linear2(handle, &desc->linear2)
  {
    StringError::raiseIf(!useSwiGLU, "Non-SwiGLU transformer FFN is not yet supported in OpenCL backend");
    linearGate = std::make_unique<TransformerMatMulLayer>(handle, &desc->linearGate);
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,        // (N, C, H, W) - input and residual target
    cl_mem trunkScratch, // temp
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace
  ) const {
    (void)maskSum;

    // Step 1: RMSNorm
    preLN.apply(handle, batchSize, trunk, trunkScratch, mask);

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL FFN RMSNorm out", handle, trunkScratch, batchSize, numChannels, mask);
#endif

    // Step 2: linear1 projection -> ffn buffer
    SizedBuf<cl_mem> ffnBuf(&scratch->allocator, scratch->getBufSizeXY(ffnChannels));
    linear1.apply(handle, batchSize, trunkScratch, ffnBuf.buf, mask, convWorkspace);

    // Non-SwiGLU FFN is rejected at construction, so useSwiGLU is guaranteed true here.
    // Step 2b: gate projection
    SizedBuf<cl_mem> gateBuf(&scratch->allocator, scratch->getBufSizeXY(ffnChannels));
    linearGate->apply(handle, batchSize, trunkScratch, gateBuf.buf, mask, convWorkspace);

    // Step 3: SwiGLU: output = SiLU(linear1) * gate (no mask needed, inputs already masked)
    int totalSize = checkedTotalElts(batchSize, ffnChannels, paddedNNXYLen, "OpenCL SwiGLU");
    CHECK_ERR(OpenCLHelpers::doSwiGLU(
      handle->transformerSwiGLUKernel, handle->commandQueue, handle->tuneParams,
      ffnBuf.buf, gateBuf.buf, ffnBuf.buf, totalSize, handle->profile.event("SwiGLU")
    ));

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL FFN SwiGLU", handle, ffnBuf.buf, batchSize, ffnChannels, mask);
#endif

    // Step 4: linear2 projection: ffnBuf (N, ffnC, H, W) -> trunkScratch (N, C, H, W)
    linear2.apply(handle, batchSize, ffnBuf.buf, trunkScratch, mask, convWorkspace);

    // Step 5: Add residual
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, numChannels, paddedNNXYLen, "OpenCL addPointWise"));

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL FFN residual", handle, trunk, batchSize, numChannels, mask);
#endif
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, linear1.requiredConvWorkspaceElts(handle, maxBatchSize));
    if(linearGate)
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, linearGate->requiredConvWorkspaceElts(handle, maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, linear2.requiredConvWorkspaceElts(handle, maxBatchSize));
    return maxElts;
  }

  KATAGO_DISABLE_COPY(TransformerFFNBlock);
};

//--------------------------------------------------------------

using RuntimeBlocks = BackendBlocks<
  ResidualBlock,GlobalPoolingResidualBlock,NestedBottleneckResidualBlock,TransformerAttentionBlock,TransformerFFNBlock
>;

BlockStack::BlockStack(
  ComputeHandleInternal* handle,
  const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
  int nBlocks,
  int trunkChannels,
  int nnX,
  int nnY,
  bool useFP16
) :
  numBlocks(nBlocks),
  trunkNumChannels(trunkChannels),
  nnXLen(nnX),
  nnYLen(nnY)
{
  testAssert(descBlocks.size() == (size_t)numBlocks);
  RuntimeBlocks::build(descBlocks,blocks,[&](auto types, const auto* desc) {
    using Layer = typename decltype(types)::Layer;
    if constexpr(std::is_same_v<Layer,TransformerFFNBlock>)
      return make_unique_void(new Layer(handle,desc));
    else if constexpr(decltype(types)::transformer)
      return make_unique_void(new Layer(handle,desc,nnXLen,nnYLen));
    else
      return make_unique_void(new Layer(handle,desc,nnXLen,nnYLen,useFP16));
  });
}

BlockStack::~BlockStack() = default;

ConvWorkspaceEltsNeeded BlockStack::requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
  ConvWorkspaceEltsNeeded result;
  for(const auto& block: blocks) {
    RuntimeBlocks::visit(block,[&](auto* layer) {
      result = ConvWorkspaceEltsNeeded::getMax(result,layer->requiredConvWorkspaceElts(handle,maxBatchSize));
    });
  }
  return result;
}

void BlockStack::apply(
  ComputeHandleInternal* handle,
  ScratchBuffers* scratch,
  int batchSize,
  cl_mem trunk,
  cl_mem trunkScratch,
  cl_mem mask,
  cl_mem maskSum,
  cl_mem convWorkspace,
  cl_mem convWorkspace2
) const {
  for(int i = 0; i<blocks.size(); i++) {
#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Blockstack block " + Global::intToString(i), handle, trunk, batchSize, trunkNumChannels, mask);
#endif

    RuntimeBlocks::visit(blocks[i],[&](auto* block) {
      using Layer = std::remove_pointer_t<decltype(block)>;
      if constexpr(std::is_same_v<Layer,ResidualBlock>)
        block->apply(handle,scratch,batchSize,trunk,trunkScratch,mask,convWorkspace,convWorkspace2);
      else if constexpr(std::is_same_v<Layer,GlobalPoolingResidualBlock> || std::is_same_v<Layer,NestedBottleneckResidualBlock>)
        block->apply(handle,scratch,batchSize,trunk,trunkScratch,mask,maskSum,convWorkspace,convWorkspace2);
      else
        block->apply(handle,scratch,batchSize,trunk,trunkScratch,mask,maskSum,convWorkspace);
    });

  }
}

//--------------------------------------------------------------

struct SGFMetadataEncoder {
  const string name;

  const MatMulLayer mul1;
  const MatBiasLayer bias1;
  const MatMulLayer mul2;
  const MatBiasLayer bias2;
  const MatMulLayer mul3;

  SGFMetadataEncoder(
    ComputeHandleInternal* handle,
    const SGFMetadataEncoderDesc* desc
  ) :
    name(desc->name),
    mul1(handle,&desc->mul1),
    bias1(handle,&desc->bias1,desc->act1.activation),
    mul2(handle,&desc->mul2),
    bias2(handle,&desc->bias2,desc->act2.activation),
    mul3(handle,&desc->mul3)
  {
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem input,
    cl_mem output
  ) const {
    SizedBuf<cl_mem> internalBuf1(&scratch->allocator, scratch->getBufSizeFloat(std::max(mul1.outChannels,mul2.outChannels)));
    SizedBuf<cl_mem> internalBuf2(&scratch->allocator, scratch->getBufSizeFloat(std::max(mul1.outChannels,mul2.outChannels)));
    mul1.apply(handle,batchSize,input,internalBuf1.buf);
    bias1.apply(handle,batchSize,internalBuf1.buf);
    mul2.apply(handle,batchSize,internalBuf1.buf,internalBuf2.buf);
    bias2.apply(handle,batchSize,internalBuf2.buf);
    mul3.apply(handle,batchSize,internalBuf2.buf,output);
  }

  KATAGO_DISABLE_COPY(SGFMetadataEncoder);

};

//--------------------------------------------------------------

struct Trunk {
  const string name;
  const int modelVersion;
  const int trunkNumChannels;
  const int midNumChannels;
  const int regularNumChannels;
  const int gpoolNumChannels;
  const int trunkNormKind;

  const int nnXLen;
  const int nnYLen;
  const int paddedNNXYLen;

  std::unique_ptr<ConvLayer> initialConv;
  std::unique_ptr<MatMulLayer> initialMatMul;
  std::unique_ptr<SGFMetadataEncoder> sgfMetadataEncoder;
  const BlockStack blocks;
  std::unique_ptr<BatchNormLayer> trunkTipBN;
  std::unique_ptr<RMSNormLayer> trunkTipRMSNorm;

  KATAGO_DISABLE_COPY(Trunk);

  Trunk(
    ComputeHandleInternal* handle,
    const TrunkDesc* desc,
    int maxBatchSize,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    modelVersion(desc->modelVersion),
    trunkNumChannels(desc->trunkNumChannels),
    midNumChannels(desc->midNumChannels),
    regularNumChannels(desc->regularNumChannels),
    gpoolNumChannels(desc->gpoolNumChannels),
    trunkNormKind(desc->trunkNormKind),
    nnXLen(nnX),
    nnYLen(nnY),
    paddedNNXYLen(handle->paddedNNXYLen),
    blocks(handle,desc->blocks,desc->numBlocks,desc->trunkNumChannels,nnX,nnY,useFP16)
  {
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,trunkNumChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,midNumChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,regularNumChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,gpoolNumChannels);

    initialConv = std::make_unique<ConvLayer>(handle,&desc->initialConv,nnXLen,nnYLen,useFP16);
    initialMatMul = std::make_unique<MatMulLayer>(handle,&desc->initialMatMul);
    if(desc->metaEncoderVersion > 0) {
      sgfMetadataEncoder = std::make_unique<SGFMetadataEncoder>(handle,&desc->sgfMetadataEncoder);
      testAssert(sgfMetadataEncoder->mul3.outChannels == initialMatMul->outChannels);
    }
    if(desc->trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN = std::make_unique<BatchNormLayer>(handle,&desc->trunkTipBN,&desc->trunkTipActivation,useFP16);
    }
    else {
      trunkTipRMSNorm = std::make_unique<RMSNormLayer>(handle,&desc->trunkTipRMSNorm,desc->trunkTipActivation.activation);
    }
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts = ConvWorkspaceEltsNeeded::getMax(
      initialConv->requiredConvWorkspaceElts(handle,maxBatchSize),
      blocks.requiredConvWorkspaceElts(handle,maxBatchSize)
    );
    if(trunkTipRMSNorm)
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, trunkTipRMSNorm->requiredConvWorkspaceElts(handle,maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem input,
    cl_mem inputGlobal,
    cl_mem inputMeta,
    cl_mem trunk,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {

    SizedBuf<cl_mem> trunkScratch(&scratch->allocator, scratch->getBufSizeXY(trunkNumChannels));

    initialConv->apply(handle,batchSize,input,trunk,convWorkspace,convWorkspace2);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("Initial bin features"), handle, input, batchSize, initialConv->inChannels);
    debugPrint3D(string("After initial conv"), handle, trunk, batchSize, trunkNumChannels);
    #endif

    //The matmul and metadata encoder outputs are FP32 per batch and channel, so they get their own buffer.
    //Writing them into trunkScratch would leave FP32 bit patterns in its spatial padding, which no later kernel
    //overwrites, and the residual adds would carry them into the trunk as arbitrary FP16 values, including inf/NaN.
    SizedBuf<cl_mem> channelBiases(&scratch->allocator, scratch->getBufSizeFloat(trunkNumChannels));
    initialMatMul->apply(handle,batchSize,inputGlobal,channelBiases.buf);
    //Then accumulate it into trunk, broadcasting during the process
    addChannelBiases(handle, trunk, channelBiases.buf, batchSize * trunkNumChannels, paddedNNXYLen);

    if(sgfMetadataEncoder != nullptr) {
      testAssert(inputMeta != NULL);
      sgfMetadataEncoder->apply(handle,scratch,batchSize,inputMeta,channelBiases.buf);
      //Then accumulate it into trunk, broadcasting during the process
      addChannelBiases(handle, trunk, channelBiases.buf, batchSize * trunkNumChannels, paddedNNXYLen);
    }
    else {
      testAssert(inputMeta == NULL);
    }

    blocks.apply(handle,scratch,batchSize,trunk,trunkScratch.buf,mask,maskSum,convWorkspace,convWorkspace2);

    if(trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN->apply(handle,batchSize,trunk,trunk,mask);
    }
    else {
      // RMSNorm (spatial or non-spatial or grouped) for trunk tip, with fused activation
      trunkTipRMSNorm->apply(handle,batchSize,trunk,trunk,mask,maskSum,convWorkspace,convWorkspace2);
    }

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("Trunk tip"), handle, trunk, batchSize, trunkNumChannels);
    #endif
  }

};

//--------------------------------------------------------------

struct PolicyHead {
  const string name;
  const int modelVersion;
  const int nnXLen;
  const int nnYLen;
  const int paddedNNXYLen;
  const int p1Channels;
  const int g1Channels;
  const int p2Channels;

  std::unique_ptr<ConvLayer> p1Conv;
  std::unique_ptr<ConvLayer> g1Conv;
  std::unique_ptr<BatchNormLayer> g1BN;
  std::unique_ptr<MatMulLayer> gpoolToBiasMul;
  std::unique_ptr<BatchNormLayer> p1BN;
  std::unique_ptr<ConvLayer> p2Conv;
  std::unique_ptr<MatMulLayer> gpoolToPassMul;
  std::unique_ptr<MatBiasLayer> gpoolToPassBias;
  std::unique_ptr<MatMulLayer> gpoolToPassMul2;

  KATAGO_DISABLE_COPY(PolicyHead);

  PolicyHead(
    ComputeHandleInternal* handle,
    const PolicyHeadDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    modelVersion(desc->modelVersion),
    nnXLen(nnX),
    nnYLen(nnY),
    paddedNNXYLen(handle->paddedNNXYLen),
    p1Channels(desc->p1Conv.outChannels),
    g1Channels(desc->g1Conv.outChannels),
    p2Channels(desc->p2Conv.outChannels)
  {
    p1Conv = std::make_unique<ConvLayer>(handle,&desc->p1Conv,nnXLen,nnYLen,useFP16);
    g1Conv = std::make_unique<ConvLayer>(handle,&desc->g1Conv,nnXLen,nnYLen,useFP16);
    g1BN = std::make_unique<BatchNormLayer>(handle,&desc->g1BN,&desc->g1Activation,useFP16);
    gpoolToBiasMul = std::make_unique<MatMulLayer>(handle,&desc->gpoolToBiasMul);
    p1BN = std::make_unique<BatchNormLayer>(handle,&desc->p1BN,&desc->p1Activation,useFP16);
    p2Conv = std::make_unique<ConvLayer>(handle,&desc->p2Conv,nnXLen,nnYLen,useFP16);
    gpoolToPassMul = std::make_unique<MatMulLayer>(handle,&desc->gpoolToPassMul);
    gpoolToPassBias = std::make_unique<MatBiasLayer>(handle,&desc->gpoolToPassBias,desc->passActivation.activation);
    gpoolToPassMul2 = std::make_unique<MatMulLayer>(handle,&desc->gpoolToPassMul2);
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,p1Conv->requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,g1Conv->requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,p2Conv->requiredConvWorkspaceElts(handle,maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem trunk,
    cl_mem policyPass,
    cl_mem policy,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> p1Out(&scratch->allocator, scratch->getBufSizeXY(p1Channels));
    SizedBuf<cl_mem> gpoolOut(&scratch->allocator, scratch->getBufSizeXY(g1Channels));
    SizedBuf<cl_mem> gpoolConcat(&scratch->allocator, scratch->getBufSizeFloat(g1Channels*3));
    SizedBuf<cl_mem> gpoolBias(&scratch->allocator, scratch->getBufSizeFloat(p1Channels));
    SizedBuf<cl_mem> p1Pass(&scratch->allocator, scratch->getBufSizeFloat(p1Channels));

    p1Conv->apply(handle,batchSize,trunk,p1Out.buf,convWorkspace,convWorkspace2);

    g1Conv->apply(handle,batchSize,trunk,gpoolOut.buf,convWorkspace,convWorkspace2);
    g1BN->apply(handle,batchSize,gpoolOut.buf,gpoolOut.buf,mask);

    performGPoolMask(handle, batchSize, g1Channels, paddedNNXYLen, gpoolOut.buf, gpoolConcat.buf, mask, maskSum);

    gpoolToBiasMul->apply(handle,batchSize,gpoolConcat.buf,gpoolBias.buf);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("p1 pre-gpool-sum"), handle, p1Out.buf, batchSize, p1Channels);
    debugPrint3D(string("g1 pre-gpool"), handle, gpoolOut.buf, batchSize, g1Channels);
    debugPrint2D(string("g1 pooled"), handle, gpoolConcat.buf, batchSize, g1Channels*3);
    debugPrint2D(string("g1 biases"), handle, gpoolBias.buf, batchSize, p1Channels);
    #endif

    addChannelBiases(handle, p1Out.buf, gpoolBias.buf, batchSize * p1Channels, paddedNNXYLen);

    p1BN->apply(handle,batchSize,p1Out.buf,p1Out.buf,mask);

    p2Conv->apply(handle,batchSize,p1Out.buf,policy,convWorkspace,convWorkspace2);
    if(modelVersion >= 15) {
      gpoolToPassMul->apply(handle,batchSize,gpoolConcat.buf,p1Pass.buf);
      gpoolToPassBias->apply(handle,batchSize,p1Pass.buf);
      gpoolToPassMul2->apply(handle,batchSize,p1Pass.buf,policyPass);
    }
    else {
      gpoolToPassMul->apply(handle,batchSize,gpoolConcat.buf,policyPass);
    }

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("p1 after-gpool-sum"), handle, p1Out.buf, batchSize, p1Channels);
    debugPrint3D(string("p2"), handle, policy, batchSize, p2Channels);
    debugPrint2D(string("p2pass"), handle, policyPass, batchSize, 1);
    #endif
  }

};

//--------------------------------------------------------------

struct ValueHead {
  string name;
  int modelVersion;
  int nnXLen;
  int nnYLen;
  int paddedNNXYLen;
  int v1Channels;
  int v2Channels;
  int valueChannels;
  int scoreValueChannels;
  int ownershipChannels;

  std::unique_ptr<ConvLayer> v1Conv;
  std::unique_ptr<BatchNormLayer> v1BN;
  std::unique_ptr<MatMulLayer> v2Mul;
  std::unique_ptr<MatBiasLayer> v2Bias;
  std::unique_ptr<MatMulLayer> v3Mul;
  std::unique_ptr<MatBiasLayer> v3Bias;
  std::unique_ptr<MatMulLayer> sv3Mul;
  std::unique_ptr<MatBiasLayer> sv3Bias;
  std::unique_ptr<ConvLayer> vOwnershipConv;

  KATAGO_DISABLE_COPY(ValueHead);

  ValueHead(
    ComputeHandleInternal* handle,
    const ValueHeadDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) {
    name = desc->name;
    modelVersion = desc->modelVersion;
    nnXLen = nnX;
    nnYLen = nnY;
    paddedNNXYLen = handle->paddedNNXYLen;
    v1Channels = desc->v1Conv.outChannels;
    v2Channels = desc->v2Mul.outChannels;
    valueChannels = desc->v3Mul.outChannels;
    scoreValueChannels = desc->sv3Mul.outChannels;
    ownershipChannels = desc->vOwnershipConv.outChannels;

    v1Conv = std::make_unique<ConvLayer>(handle,&desc->v1Conv,nnXLen,nnYLen,useFP16);
    v1BN = std::make_unique<BatchNormLayer>(handle,&desc->v1BN,&desc->v1Activation,useFP16);
    v2Mul = std::make_unique<MatMulLayer>(handle,&desc->v2Mul);
    v2Bias = std::make_unique<MatBiasLayer>(handle,&desc->v2Bias,desc->v2Activation.activation);
    v3Mul = std::make_unique<MatMulLayer>(handle,&desc->v3Mul);
    v3Bias = std::make_unique<MatBiasLayer>(handle,&desc->v3Bias,ACTIVATION_IDENTITY);
    sv3Mul = std::make_unique<MatMulLayer>(handle,&desc->sv3Mul);
    sv3Bias = std::make_unique<MatBiasLayer>(handle,&desc->sv3Bias,ACTIVATION_IDENTITY);
    vOwnershipConv = std::make_unique<ConvLayer>(handle,&desc->vOwnershipConv,nnXLen,nnYLen,useFP16);
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,v1Conv->requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,vOwnershipConv->requiredConvWorkspaceElts(handle,maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem trunk,
    cl_mem value,
    cl_mem scoreValue,
    cl_mem ownership,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> v1Out(&scratch->allocator, scratch->getBufSizeXY(v1Channels));
    SizedBuf<cl_mem> v1Mean(&scratch->allocator, scratch->getBufSizeFloat(v1Channels*3));
    SizedBuf<cl_mem> v2Out(&scratch->allocator, scratch->getBufSizeFloat(v2Channels));

    v1Conv->apply(handle,batchSize,trunk,v1Out.buf,convWorkspace,convWorkspace2);
    v1BN->apply(handle,batchSize,v1Out.buf,v1Out.buf,mask);

    performValueHeadPool(handle, batchSize, v1Channels, paddedNNXYLen, v1Out.buf, v1Mean.buf, maskSum);

    v2Mul->apply(handle,batchSize,v1Mean.buf,v2Out.buf);
    v2Bias->apply(handle,batchSize,v2Out.buf);
    v3Mul->apply(handle,batchSize,v2Out.buf,value);
    v3Bias->apply(handle,batchSize,value);

    sv3Mul->apply(handle,batchSize,v2Out.buf,scoreValue);
    sv3Bias->apply(handle,batchSize,scoreValue);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("v1"), handle, v1Out.buf, batchSize, v1Channels);
    debugPrint2D(string("v1 pooled"), handle, v1Mean.buf, batchSize, v1Channels);
    debugPrint2D(string("v2"), handle, v2Out.buf, batchSize, v1Channels);
    #endif

    vOwnershipConv->apply(handle,batchSize,v1Out.buf,ownership,convWorkspace,convWorkspace2);
  }

};

//--------------------------------------------------------------

static void computeMaskSums(
  ComputeHandleInternal* handle,
  cl_mem mask,
  cl_mem maskSum,
  int batchSize,
  int paddedNNXYLen
) {
  CHECK_ERR(OpenCLHelpers::computeMaskSums(
    handle->sumChannelsNCHWKernel,
    handle->commandQueue,
    handle->tuneParams,
    mask,
    maskSum,
    batchSize,
    paddedNNXYLen,
    handle->profile.event("MaskSums")
  ));
}

//--------------------------------------------------------------

struct Model {
  string name;
  int modelVersion;
  int maxBatchSize;
  int nnXLen;
  int nnYLen;
  int paddedNNXYLen;
  int numInputChannels;
  int numInputGlobalChannels;
  int numInputMetaChannels;
  int numPolicyChannels;
  int numValueChannels;
  int numScoreValueChannels;
  int numOwnershipChannels;

  std::unique_ptr<Trunk> trunk;
  std::unique_ptr<PolicyHead> policyHead;
  std::unique_ptr<ValueHead> valueHead;

  KATAGO_DISABLE_COPY(Model);

  Model(
    ComputeHandleInternal* handle,
    const ModelDesc* desc,
    int maxBatchSz,
    int nnX,
    int nnY
  ) {
    name = desc->name;
    modelVersion = desc->modelVersion;
    maxBatchSize = maxBatchSz;

    nnXLen = nnX;
    nnYLen = nnY;
    paddedNNXYLen = handle->paddedNNXYLen;
    if(nnXLen > NNPos::MAX_BOARD_LEN)
      throw StringError(Global::strprintf("nnXLen (%d) is greater than NNPos::MAX_BOARD_LEN (%d)",
        nnXLen, NNPos::MAX_BOARD_LEN
      ));
    if(nnYLen > NNPos::MAX_BOARD_LEN)
      throw StringError(Global::strprintf("nnYLen (%d) is greater than NNPos::MAX_BOARD_LEN (%d)",
        nnYLen, NNPos::MAX_BOARD_LEN
      ));
    // Most kernels index a tensor of batch * padded board positions * channels with 32-bit ints.
    {
      const int maxChannels = desc->maxChannelsPerPosition();
      ModelDesc::checkMaxBatchSizeFits(
        "OpenCL",
        "its widest activation tensor, with " + Global::intToString(maxChannels) + " channels over " +
        Global::intToString(paddedNNXYLen) + " padded board positions,",
        maxBatchSize, (int64_t)paddedNNXYLen * maxChannels, TensorLimits::MAX_ELEMENTS_INT32_INDEXED);
    }

    numInputChannels = desc->numInputChannels;
    numInputGlobalChannels = desc->numInputGlobalChannels;
    numInputMetaChannels = desc->numInputMetaChannels;
    numPolicyChannels = desc->numPolicyChannels;
    numValueChannels = desc->numValueChannels;
    numScoreValueChannels = desc->numScoreValueChannels;
    numOwnershipChannels = desc->numOwnershipChannels;

    if(int numFeatures = NNModelVersion::getNumSpatialFeatures(modelVersion); numInputChannels != numFeatures)
      throw StringError(Global::strprintf("Neural net numInputChannels (%d) was not the expected number based on version (%d)",
        numInputChannels, numFeatures
      ));
    int numGlobalFeatures = NNModelVersion::getNumGlobalFeatures(modelVersion);
    if(numInputGlobalChannels != numGlobalFeatures)
      throw StringError(Global::strprintf("Neural net numInputGlobalChannels (%d) was not the expected number based on version (%d)",
        numInputGlobalChannels, numGlobalFeatures
      ));
    if(numInputMetaChannels > 0) {
      if(numInputMetaChannels != SGFMetadata::METADATA_INPUT_NUM_CHANNELS)
        throw StringError(Global::strprintf("Neural net numInputMetaChannels (%d) was not the expected number (%d)",
          numInputMetaChannels, SGFMetadata::METADATA_INPUT_NUM_CHANNELS
        ));
    }

    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputGlobalChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputMetaChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numPolicyChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numValueChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numScoreValueChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numOwnershipChannels);

    bool useFP16 = handle->usingFP16Storage;
    trunk = std::make_unique<Trunk>(handle,&desc->trunk,maxBatchSize,nnXLen,nnYLen,useFP16);
    policyHead = std::make_unique<PolicyHead>(handle,&desc->policyHead,nnXLen,nnYLen,useFP16);
    valueHead = std::make_unique<ValueHead>(handle,&desc->valueHead,nnXLen,nnYLen,useFP16);
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle) const {
    return requiredConvWorkspaceElts(handle, maxBatchSize);
  }
  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, int batchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,trunk->requiredConvWorkspaceElts(handle,batchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,policyHead->requiredConvWorkspaceElts(handle,batchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,valueHead->requiredConvWorkspaceElts(handle,batchSize));
    return maxElts;
  }

  // The Winograd convolution kernels index their workspaces with 32-bit ints. The workspace size depends
  // on the tuned tile size and padding, so this is checked separately from the activation tensors.
  void checkConvWorkspaceFits(ComputeHandleInternal* handle) const {
    const size_t maxElts = (size_t)TensorLimits::MAX_ELEMENTS_INT32_INDEXED;
    auto fits = [&](int batchSize) {
      ConvWorkspaceEltsNeeded elts = requiredConvWorkspaceElts(handle, batchSize);
      return elts.size1 <= maxElts && elts.size2 <= maxElts;
    };
    if(fits(maxBatchSize))
      return;
    int lo = 0;
    int hi = maxBatchSize;
    while(hi - lo > 1) {
      int mid = lo + (hi - lo) / 2;
      if(fits(mid))
        lo = mid;
      else
        hi = mid;
    }
    throw StringError(
      "OpenCL backend: nnMaxBatchSize is " + Global::intToString(maxBatchSize) + ", but at most " +
      Global::intToString(lo) + " is supported for this neural net at this board size (its convolution workspace " +
      "would exceed " + Global::uint64ToString(maxElts) + " elements). Lower nnMaxBatchSize.");
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,

    cl_mem input,
    cl_mem inputGlobal,
    cl_mem inputMeta,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem trunkBuf,

    cl_mem policyPass,
    cl_mem policy,

    cl_mem value,
    cl_mem scoreValue,
    cl_mem ownership,

    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {

    {
      cl_kernel kernel = handle->extractChannel0NCHWKernel;
      CHECK_ERR(setKernelArgs(kernel,input,mask,batchSize,numInputChannels,paddedNNXYLen));

      size_t globalSizes[2] = {powerOf2ify((size_t)paddedNNXYLen), powerOf2ify((size_t)batchSize)};
      size_t* localSizes = NULL;
      CHECK_ERR(enqueueKernel(handle->commandQueue,kernel,globalSizes,localSizes,handle->profile.event("ExtractMask")));
    }

    computeMaskSums(handle,mask,maskSum,batchSize,paddedNNXYLen);

    trunk->apply(
      handle,
      scratch,
      batchSize,
      input,
      inputGlobal,
      inputMeta,
      trunkBuf,
      mask,
      maskSum,
      convWorkspace,
      convWorkspace2
    );
    policyHead->apply(
      handle,
      scratch,
      batchSize,
      mask,
      maskSum,
      trunkBuf,
      policyPass,
      policy,
      convWorkspace,
      convWorkspace2
    );
    valueHead->apply(
      handle,
      scratch,
      batchSize,
      mask,
      maskSum,
      trunkBuf,
      value,
      scoreValue,
      ownership,
      convWorkspace,
      convWorkspace2
    );
  }

};

//--------------------------------------------------------------

struct Buffers {
  OwnedBuffer input;
  OwnedBuffer inputGlobal;
  OwnedBuffer inputMeta;
  size_t inputElts;
  size_t inputGlobalElts;
  size_t inputMetaElts;

  OwnedBuffer mask;
  OwnedBuffer maskSum;

  OwnedBuffer trunk;

  OwnedBuffer policyPass;
  OwnedBuffer policy;
  size_t policyPassElts;
  size_t policyElts;

  OwnedBuffer value;
  size_t valueElts;
  OwnedBuffer scoreValue;
  size_t scoreValueElts;
  OwnedBuffer ownership;
  size_t ownershipElts;

  OwnedBuffer convWorkspace;
  OwnedBuffer convWorkspace2;

  KATAGO_DISABLE_COPY(Buffers);

  Buffers(ComputeHandleInternal* handle, const Model& m) {
    size_t batchXYElts = (size_t)m.maxBatchSize * m.paddedNNXYLen;
    size_t batchElts = (size_t)m.maxBatchSize;

    bool useFP16 = handle->usingFP16Storage;

    inputElts = m.numInputChannels * batchXYElts;
    inputGlobalElts = m.numInputGlobalChannels * batchElts;
    inputMetaElts = m.numInputMetaChannels * batchElts;

    input = createReadWriteBuffer(handle, inputElts, useFP16);
    inputGlobal = createReadWriteBuffer(handle, inputGlobalElts, false);
    inputMeta = m.numInputMetaChannels > 0 ? createReadWriteBuffer(handle, inputMetaElts, false) : nullptr;

    mask = createReadWriteBuffer(handle, batchXYElts, useFP16);
    maskSum = createReadWriteBuffer(handle, batchElts, false);

    trunk = createReadWriteBuffer(handle, m.trunk->trunkNumChannels * batchXYElts, useFP16);

    NNOutputBatch::checkPolicyChannels(m.modelVersion,m.policyHead->p2Channels);

    policyPassElts = m.policyHead->p2Channels * batchElts;
    policyPass = createReadWriteBuffer(handle, policyPassElts, false);
    policyElts = m.policyHead->p2Channels * batchXYElts;
    policy = createReadWriteBuffer(handle, policyElts, useFP16);

    valueElts = m.valueHead->valueChannels * batchElts;
    value = createReadWriteBuffer(handle, valueElts, false);

    scoreValueElts = m.valueHead->scoreValueChannels * batchElts;
    scoreValue = createReadWriteBuffer(handle, scoreValueElts, false);

    ownershipElts = m.valueHead->ownershipChannels * batchXYElts;
    ownership = createReadWriteBuffer(handle, ownershipElts, useFP16);

    m.checkConvWorkspaceFits(handle);
    ConvWorkspaceEltsNeeded convWorkspaceElts = m.requiredConvWorkspaceElts(handle);
    convWorkspace = createReadWriteBuffer(handle, convWorkspaceElts.size1, useFP16);
    convWorkspace2 = createReadWriteBuffer(handle, convWorkspaceElts.size2, useFP16);
  }

};

//--------------------------------------------------------------

struct ComputeHandle {
  std::unique_ptr<ComputeHandleInternal> handle;
  std::unique_ptr<Model> model;
  std::unique_ptr<ScratchBuffers> scratch;
  std::unique_ptr<Buffers> buffers;
  const int nnXLen;
  const int nnYLen;
  const int policySize;
  const bool inputsUseNHWC;

  ComputeHandle(
    ComputeContext* context, const LoadedModel* loadedModel, int maxBatchSize, int gpuIdx, bool inputsUseNHWC_
  ):
    nnXLen(context->nnXLen),
    nnYLen(context->nnYLen),
    policySize(NNPos::getPolicySize(nnXLen, nnYLen)),
    inputsUseNHWC(inputsUseNHWC_)
  {
    handle = std::make_unique<ComputeHandleInternal>(context, gpuIdx, inputsUseNHWC);
    model = std::make_unique<Model>(handle.get(), &(loadedModel->modelDesc), maxBatchSize, nnXLen, nnYLen);
    scratch = std::make_unique<ScratchBuffers>(handle.get(), maxBatchSize);
    buffers = std::make_unique<Buffers>(handle.get(), *model);
  }

  KATAGO_DISABLE_COPY(ComputeHandle);
};

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  Logger* logger,
  int maxBatchSize,
  bool /*requireExactNNLen*/,
  bool inputsUseNHWC,
  int gpuIdxForThisThread,
  int serverThreadIdx
) {
  auto deviceStr = [&]() {
    return gpuIdxForThisThread < 0 ? string("") : " Device " + Global::intToString(gpuIdxForThisThread);
  };

  if(logger != NULL) {
    logger->write("OpenCL backend thread " + Global::intToString(serverThreadIdx) + ":" + deviceStr() + " Model version " + Global::intToString(loadedModel->modelDesc.modelVersion));
    logger->write("OpenCL backend thread " + Global::intToString(serverThreadIdx) + ":" + deviceStr() + " Model name: " + loadedModel->modelDesc.name + " (" + loadedModel->modelDesc.getShortInfoString() + ")");
  }

  //Current implementation always tolerates excess nn len
  ComputeHandle* handle = new ComputeHandle(context,loadedModel,maxBatchSize,gpuIdxForThisThread,inputsUseNHWC);

  if(logger != NULL) {
    logger->write(
      "OpenCL backend thread " + Global::intToString(serverThreadIdx) + ":" + deviceStr() +
      " FP16Storage " + Global::boolToString(handle->handle->usingFP16Storage) +
      " FP16Compute " + Global::boolToString(handle->handle->usingFP16Compute) +
      " FP16TensorCores " + Global::boolToString(handle->handle->usingFP16TensorCores) +
      " FP16TensorCoresFor1x1 " + Global::boolToString(handle->handle->usingFP16TensorCoresFor1x1)
    );
  }
  return handle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* handle) {
  return (
    handle->handle->usingFP16Storage ||
    handle->handle->usingFP16Compute ||
    handle->handle->usingFP16TensorCores ||
    handle->handle->usingFP16TensorCoresFor1x1
  );
}

//------------------------------------------------------------------------------

void NeuralNet::printDevices() {
  vector<DeviceInfo> devices = DeviceInfo::getAllDeviceInfosOnSystem(NULL);
  for(const DeviceInfo& device: devices) {
    string msg =
      "Found OpenCL Device " + Global::intToString(device.gpuIdx) + ": " + device.name + " (" + device.vendor + ")" +
      " (score " + Global::intToString(device.defaultDesirability) + ")";
    cout << msg << endl;
  }
}

int NeuralNet::getNumEffectiveDevices(ConfigParser& /*cfg*/, const std::vector<int>& gpuIdxByServerThread) {
  std::set<int> distinctDevices(gpuIdxByServerThread.begin(), gpuIdxByServerThread.end());
  return std::max(1, (int)distinctDevices.size());
}

//--------------------------------------------------------------

struct InputBuffers : NNOutputBatch::Shape {
  std::unique_ptr<float[]> userInputBuffer;
  std::unique_ptr<half_t[]> userInputBufferHalf;
  std::unique_ptr<float[]> userInputGlobalBuffer;
  std::unique_ptr<float[]> userInputMetaBuffer;

  std::unique_ptr<float[]> policyPassResults;
  std::unique_ptr<float[]> policyResults;
  std::unique_ptr<half_t[]> policyResultsHalf;
  std::unique_ptr<float[]> valueResults;
  std::unique_ptr<float[]> scoreValueResults;
  std::unique_ptr<float[]> ownershipResults;
  std::unique_ptr<half_t[]> ownershipResultsHalf;

  InputBuffers(const LoadedModel* loadedModel, int maxBatchSz, int nnXLen, int nnYLen) {
    const ModelDesc& m = loadedModel->modelDesc;
    initShape(m,maxBatchSz,nnXLen,nnYLen);

    userInputBuffer.reset(new float[spatialShape.total]);
    // Allocate half buffer large enough for padded spatial dimensions (paddedNNXYLen may be larger than nnXLen*nnYLen)
    int maxPaddedNNXYLen = roundUpToMultipleInt(nnXLen * nnYLen, OpenCLParams::HGemmWmmaNCHWParams::MAX_MWARP);
    userInputBufferHalf.reset(new half_t[(size_t)m.numInputChannels * maxBatchSize * maxPaddedNNXYLen]);
    userInputGlobalBuffer.reset(new float[globalShape.total]);
    if(m.numInputMetaChannels > 0)
      userInputMetaBuffer.reset(new float[metaShape.total]);

    policyPassResults.reset(new float[passShape.total]);
    policyResults.reset(new float[policyShape.total]);
    policyResultsHalf.reset(new half_t[(size_t)maxBatchSize * m.numPolicyChannels * maxPaddedNNXYLen]);
    valueResults.reset(new float[valueShape.total]);

    scoreValueResults.reset(new float[scoreShape.total]);
    ownershipResults.reset(new float[ownerShape.total]);
    ownershipResultsHalf.reset(new half_t[(size_t)maxBatchSize * maxPaddedNNXYLen * m.numOwnershipChannels]);
  }

  KATAGO_DISABLE_COPY(InputBuffers);

};

void NeuralNet::getOutput(
  ComputeHandle* gpuHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  assert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  assert(numBatchEltsFilled > 0);
  const int batchSize = numBatchEltsFilled;
  const int nnXLen = gpuHandle->nnXLen;
  const int nnYLen = gpuHandle->nnYLen;
  const int paddedNNXYLen = gpuHandle->handle->paddedNNXYLen;
  const int nnXYLen = nnXLen * nnYLen;
  const int modelVersion = gpuHandle->model->modelVersion;

  const int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(modelVersion);
  const int numGlobalFeatures = NNModelVersion::getNumGlobalFeatures(modelVersion);
  const int numMetaFeatures = inputBuffers->metaShape.row;
  assert(numSpatialFeatures == gpuHandle->model->numInputChannels);
  assert(numSpatialFeatures * nnXYLen == inputBuffers->spatialShape.row);
  assert(numGlobalFeatures == inputBuffers->globalShape.row);
  const int numPolicyChannels = gpuHandle->model->numPolicyChannels;

  const NNOutputBatch::Features features{
    inputBuffers->userInputBuffer.get(),inputBuffers->userInputGlobalBuffer.get(),
    inputBuffers->userInputMetaBuffer.get(),nullptr
  };
  NNOutputBatch::pack(*inputBuffers,features,inputBufs,batchSize,nnXLen,nnYLen,numSpatialFeatures,gpuHandle->inputsUseNHWC);

  Buffers* buffers = gpuHandle->buffers.get();

  assert(inputBuffers->globalShape.total == buffers->inputGlobalElts);
  assert(inputBuffers->metaShape.total == buffers->inputMetaElts);
  assert(inputBuffers->valueShape.total == buffers->valueElts);
  assert(inputBuffers->passShape.row == numPolicyChannels);
  assert(inputBuffers->policyShape.row == numPolicyChannels * nnXYLen);
  assert(inputBuffers->policyShape.row + inputBuffers->passShape.row == gpuHandle->policySize * numPolicyChannels);
  assert(inputBuffers->scoreShape.total == buffers->scoreValueElts);
  assert(inputBuffers->ownerShape.row == nnXYLen);

  ComputeHandleInternal* handle = gpuHandle->handle.get();
  bool useFP16Storage = gpuHandle->handle->usingFP16Storage;

  // The queue is in order. All uploads share the lifetime of inputBuffers,
  // and blocking reads complete before this batch can be reused.
  auto upload = [&](cl_mem dst, const auto* data, size_t count) {
    CHECK_ERR(clEnqueueWriteBuffer(handle->commandQueue,dst,CL_FALSE,0,count*sizeof(*data),data,0,nullptr,nullptr));
  };
  auto download = [&](cl_mem src, auto* data, size_t count) {
    CHECK_ERR(clEnqueueReadBuffer(handle->commandQueue,src,CL_TRUE,0,count*sizeof(*data),data,0,nullptr,nullptr));
  };

  // Upload input to GPU, padding from nnXYLen to paddedNNXYLen per channel
  if(useFP16Storage) {
    size_t paddedInputElts = (size_t)numSpatialFeatures * paddedNNXYLen * batchSize;
    size_t totalChannels = (size_t)numSpatialFeatures * batchSize;
    // Convert float to half with padding
    if(paddedNNXYLen == nnXYLen) {
      for(size_t i = 0; i < totalChannels * nnXYLen; i++)
        inputBuffers->userInputBufferHalf.get()[i] = half_float::half_cast<half_t>(inputBuffers->userInputBuffer.get()[i]);
    }
    else {
      for(size_t c = 0; c < totalChannels; c++) {
        for(int xy = 0; xy < nnXYLen; xy++)
          inputBuffers->userInputBufferHalf.get()[c * paddedNNXYLen + xy] = half_float::half_cast<half_t>(inputBuffers->userInputBuffer.get()[c * nnXYLen + xy]);
        for(int xy = nnXYLen; xy < paddedNNXYLen; xy++)
          inputBuffers->userInputBufferHalf.get()[c * paddedNNXYLen + xy] = half_float::half_cast<half_t>(0.0f);
      }
    }

    upload(buffers->input,inputBuffers->userInputBufferHalf.get(),paddedInputElts);
  }
  else {
    // Only the half-precision tensor-core path uses padding.
    if(paddedNNXYLen != nnXYLen)
      ASSERT_UNREACHABLE;
    upload(buffers->input,features.spatial,inputBuffers->spatialShape.row * batchSize);
  }
  upload(buffers->inputGlobal,features.global,inputBuffers->globalShape.row * batchSize);
  if(numMetaFeatures > 0)
    upload(buffers->inputMeta,features.meta,inputBuffers->metaShape.row * batchSize);

  gpuHandle->model->apply(
    handle,
    gpuHandle->scratch.get(),
    batchSize,

    buffers->input,
    buffers->inputGlobal,
    buffers->inputMeta,

    buffers->mask,
    buffers->maskSum,

    buffers->trunk,

    buffers->policyPass,
    buffers->policy,

    buffers->value,
    buffers->scoreValue,
    buffers->ownership,

    buffers->convWorkspace,
    buffers->convWorkspace2
  );

  auto readSpatial = [&](cl_mem src, float* result, half_t* halfResult, int channels) {
    const size_t rows = (size_t)channels * batchSize;
    if(!useFP16Storage) {
      download(src,result,rows * nnXYLen);
      return;
    }
    download(src,halfResult,rows * paddedNNXYLen);
    if(paddedNNXYLen == nnXYLen) {
      for(size_t j = 0; j < rows * nnXYLen; j++)
        result[j] = halfResult[j];
    }
    else {
      for(size_t c = 0; c < rows; c++)
        for(int xy = 0; xy < nnXYLen; xy++)
          result[c * nnXYLen + xy] = halfResult[c * paddedNNXYLen + xy];
    }
  };
  download(buffers->policyPass,inputBuffers->policyPassResults.get(),inputBuffers->passShape.row * batchSize);
  readSpatial(buffers->policy,inputBuffers->policyResults.get(),inputBuffers->policyResultsHalf.get(),numPolicyChannels);
  download(buffers->value,inputBuffers->valueResults.get(),inputBuffers->valueShape.row * batchSize);
  download(buffers->scoreValue,inputBuffers->scoreValueResults.get(),inputBuffers->scoreShape.row * batchSize);
  readSpatial(buffers->ownership,inputBuffers->ownershipResults.get(),inputBuffers->ownershipResultsHalf.get(),
              gpuHandle->model->numOwnershipChannels);

  handle->profile.finish();

  assert(outputs.size() == batchSize);

  // Decode host results.
  assert(gpuHandle->model->numOwnershipChannels == 1);
  NNOutputBatch::Heads heads{
    inputBuffers->policyResults.get(),inputBuffers->policyPassResults.get(),inputBuffers->valueResults.get(),
    inputBuffers->scoreValueResults.get(),inputBuffers->ownershipResults.get()
  };
  NNOutputBatch::decode(
    heads,modelVersion,numPolicyChannels,gpuHandle->model->numValueChannels,gpuHandle->model->numScoreValueChannels,
    NNOutputBatch::Layout::NCHW,
    nnXLen,nnYLen,batchSize,inputBufs,outputs
  );
}

bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  std::vector<float>& outputBuffer
) {
  cl_int err;

  if(useNHWC)
    return false;

  std::unique_ptr<ComputeContext> context(createComputeContextForTesting({0},nullptr,nnXLen,nnYLen,useFP16));
  ComputeHandleInternal device(context.get(),0,useNHWC);
  auto* handle = &device;

  ConvLayer layer(handle, desc, nnXLen, nnYLen, useFP16);

  size_t numInputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->inChannels;
  size_t numOutputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->outChannels;
  StringError::raiseIf(numInputFloats != inputBuffer.size(), "testEvaluateConv: unexpected input buffer size");
  outputBuffer.resize(numOutputFloats);

  vector<float> inputTmp = inputBuffer;
  OwnedBuffer input = createReadOnlyBuffer(handle,inputTmp,useFP16);
  ConvWorkspaceEltsNeeded convWorkspaceElts = layer.requiredConvWorkspaceElts(handle,batchSize);
  OwnedBuffer convWorkspace = createReadWriteBuffer(handle, convWorkspaceElts.size1, useFP16);
  OwnedBuffer convWorkspace2 = createReadWriteBuffer(handle, convWorkspaceElts.size2, useFP16);

  OwnedBuffer output = clCreateBuffer(handle->clContext, CL_MEM_READ_WRITE, byteSizeofVectorContents(outputBuffer), NULL, &err);
  CHECK_ERR(err);
  layer.apply(handle, batchSize, input, output, convWorkspace, convWorkspace2);

  blockingReadBuffer(handle->commandQueue, output, numOutputFloats, outputBuffer, useFP16);

  return true;
}

//Mask should be in 'NHW' format (no "C" channel).
bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  cl_int err;

  if(useNHWC)
    return false;

  std::unique_ptr<ComputeContext> context(createComputeContextForTesting({0},nullptr,nnXLen,nnYLen,useFP16));
  ComputeHandleInternal device(context.get(),0,useNHWC);
  auto* handle = &device;

  ActivationLayerDesc actDesc;
  actDesc.activation = ACTIVATION_IDENTITY;

  BatchNormLayer layer(handle, desc, &actDesc, useFP16);

  size_t numInputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->numChannels;
  size_t numOutputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->numChannels;
  StringError::raiseIf(numInputFloats != inputBuffer.size(), "testEvaluateBatchNorm: unexpected input buffer size");
  outputBuffer.resize(numOutputFloats);

  vector<float> inputTmp = inputBuffer;
  vector<float> maskTmp = maskBuffer;
  OwnedBuffer input = createReadOnlyBuffer(handle,inputTmp,useFP16);
  OwnedBuffer mask = createReadOnlyBuffer(handle,maskTmp,useFP16);

  OwnedBuffer output = clCreateBuffer(handle->clContext, CL_MEM_WRITE_ONLY, byteSizeofVectorContents(outputBuffer), NULL, &err);
  CHECK_ERR(err);
  layer.apply(handle, batchSize, input, output, mask);

  blockingReadBuffer(handle->commandQueue, output, numOutputFloats, outputBuffer, useFP16);

  return true;
}

template<typename Layer, typename Desc>
static bool evaluateTestBlock(
  const Desc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16, bool useNHWC,
  const std::vector<float>& inputBuffer, const std::vector<float>& maskBuffer, std::vector<float>& outputBuffer
) {
  if(useNHWC)
    return false;

  std::unique_ptr<ComputeContext> context(createComputeContextForTesting({0},nullptr,nnXLen,nnYLen,useFP16));
  ComputeHandleInternal device(context.get(),0,useNHWC);
  auto* handle = &device;
  Layer layer(handle,desc,nnXLen,nnYLen,useFP16);

  const size_t maskSize = (size_t)batchSize * nnXLen * nnYLen;
  const size_t trunkSize = maskSize * desc->preBN.numChannels;
  StringError::raiseIf(trunkSize != inputBuffer.size(), "testEvaluateResidualBlock: unexpected input buffer size");
  StringError::raiseIf(maskSize != maskBuffer.size(), "testEvaluateResidualBlock: unexpected mask buffer size");
  outputBuffer.resize(trunkSize);

  ScratchBuffers scratch(handle,batchSize);
  vector<float> inputTmp = inputBuffer;
  vector<float> maskTmp = maskBuffer;
  OwnedBuffer trunk = createReadWriteBuffer(handle,inputTmp,useFP16);
  OwnedBuffer mask = createReadOnlyBuffer(handle,maskTmp,useFP16);
  OwnedBuffer trunkScratch = createReadWriteBuffer(handle,trunkSize,useFP16);
  const auto sizes = layer.requiredConvWorkspaceElts(handle,batchSize);
  OwnedBuffer first = createReadWriteBuffer(handle,sizes.size1,useFP16);
  OwnedBuffer second = createReadWriteBuffer(handle,sizes.size2,useFP16);
  if constexpr(std::is_same_v<Layer,GlobalPoolingResidualBlock>) {
    OwnedBuffer maskSum = createReadWriteBuffer(handle,(size_t)batchSize,false);
    computeMaskSums(handle,mask,maskSum,batchSize,handle->paddedNNXYLen);
    layer.apply(handle,&scratch,batchSize,trunk,trunkScratch,mask,maskSum,first,second);
    // OpenCL keeps the enqueued buffer references until the commands complete.
  }
  else
    layer.apply(handle,&scratch,batchSize,trunk,trunkScratch,mask,first,second);

  blockingReadBuffer(handle->commandQueue,trunk,trunkSize,outputBuffer,useFP16);
  return true;
}

#include "../neuralnet/blocktests.inc"

#include "../neuralnet/backenddefaults.inc"

#endif  // USE_OPENCL_BACKEND
