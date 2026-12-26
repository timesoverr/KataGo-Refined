#include "../neuralnet/desc.h"

#include <type_traits>
#include <utility>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <zlib.h>

#include "../core/global.h"
#include "../core/fileutils.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/nninterface.h"

#include "../core/test.h"

using namespace std;

#if !defined(BYTE_ORDER) || (BYTE_ORDER != LITTLE_ENDIAN && BYTE_ORDER != BIG_ENDIAN)
#error Define BYTE_ORDER to be equal to either LITTLE_ENDIAN or BIG_ENDIAN
#endif

namespace {
// Preserve the original layer and error text. Formatting a diagnostic is
// unnecessary on the normal path through the model reader.
template<class... Args>
void rejectLayer(bool invalid, const string& layer, const char* detail, Args... args) {
  if(!invalid)
    return;
  if constexpr(sizeof...(args) == 0)
    throw StringError(layer + ": " + detail);
  else
    throw StringError(layer + ": " + Global::strprintf(detail,args...));
}

template<class... Fields>
void readLayerFields(istream& in, const string& layer, const char* error, Fields&... fields) {
  (in >> ... >> fields);
  rejectLayer(in.fail(),layer,error);
}

void readReserved(istream& in, const string& name, const char* section, const char* letters) {
  for(; *letters != '\0'; ++letters) {
    int unused = 0;
    in >> unused;
    rejectLayer(unused != 0,name,"unknown/unsupported %s option %c: %d",section,*letters,unused);
  }
}
}

static void checkDimensions(const string& layer, int left, int right, const char* detail) {
  rejectLayer(left != right,layer,detail,left,right);
}

// Stringify the same expressions we compare, so the dimension names in
// failure messages cannot drift out of sync with the actual checks.
#define CHECK_DIMENSIONS(layer,left,right) \
  checkDimensions(layer,(left),(right),#left " (%d) != " #right " (%d)")

// Bounds on layer sizes read from a model file, far above any real model, so that a malformed file
// cannot overflow the size computations below.
static constexpr int MAX_CONV_SIZE = 1024;
static constexpr int MAX_LAYER_CHANNELS = 1 << 20;
static constexpr int MAX_ATTENTION_HEADS_OR_DIM = 4096;

//For some strange reason, this function is noticeably faster than
//float x; in >> x;
static float readFloatFast(istream& in, string& tmp) {
  in >> tmp;
  char* endPtr;
  const char* cstr = tmp.c_str();
  float x = strtof(cstr,&endPtr);
  if(endPtr == cstr)
    in.setstate(ios_base::failbit);
  return x;
}

static void readFloats(istream& in, size_t numFloats, bool binaryFloats, const string& name, vector<float>& buf) {
  buf.resize(numFloats);
  if(!binaryFloats) {
    string tmp;
    for(size_t i = 0; i<numFloats; i++)
      buf[i] = readFloatFast(in,tmp);
    if(in.fail())
      throw StringError(name + ": could not read float weights. Invalid model - perhaps you are trying to load a .bin.gz model as a .txt.gz model?");
  }
  else {
    //KataGo hacky model format - "@BIN@" followed by the expected number of 32 bit floats, in little-endian binary
    testAssert(sizeof(float) == 4);
    {
      string s;
      int numCharsBeforeAt = 0;
      while((char)in.get() != '@') {
        numCharsBeforeAt++;
        //Something is wrong, there should not be this much whitespace
        if(numCharsBeforeAt > 100 || in.fail()) {
          throw StringError(name + ": could not read float weights. Invalid model - perhaps you are trying to load a .txt.gz model as a .bin.gz model?");
        }
      }
      for(int i = 0; i<4; i++)
        s += (char)in.get();
      rejectLayer(s != "BIN@",name,"did not find expected header for binary float block");
    }
    float* data = buf.data();
    char* bytes = (char*)data;
    in.read(bytes, numFloats*sizeof(float));

    rejectLayer(in.fail(),name,"did not find the expected number of floats in binary float block");

#if BYTE_ORDER == BIG_ENDIAN
    for(size_t i = 0; i<numFloats; i++) {
      //Reverse byte order for big endian
      std::swap(bytes[i*4 + 0], bytes[i*4 + 3]);
      std::swap(bytes[i*4 + 1], bytes[i*4 + 2]);
    }
#endif
  }

  //Flush fp32 subnormals to zero. Some model files have such values, which is negligible for behavior
  //but CPU arithmetic on them is extremely slow.
  for(size_t i = 0; i<numFloats; i++) {
    rejectLayer(!isfinite(buf[i]),name,"Nan or infinite neural net weight or parameter");
    if(std::fpclassify(buf[i]) == FP_SUBNORMAL)
      buf[i] = 0.0f;
  }
}

//-----------------------------------------------------------------------------

static void parseResidualBlockStack(
  std::istream& in,
  int modelVersion,
  bool binaryFloats,
  const std::string& name,
  int numBlocks,
  int trunkNumChannels,
  std::vector<std::pair<int, unique_ptr_void>>& blocks
);

//-----------------------------------------------------------------------------

ConvLayerDesc::ConvLayerDesc()
  : convYSize(0), convXSize(0), inChannels(0), outChannels(0), dilationY(1), dilationX(1) {}

ConvLayerDesc::ConvLayerDesc(istream& in, bool binaryFloats) {
  readLayerFields(in,name,"convlayer failed to parse sizes and channels and dilations",
    name,convYSize,convXSize,inChannels,outChannels,dilationY,dilationX);

  rejectLayer(convXSize <= 0 || convYSize <= 0,name,"convolution filter sizes must be positive");
  rejectLayer(inChannels <= 0 || outChannels <= 0,name,"number of in and out channels must be positive");
  rejectLayer(dilationX <= 0 || dilationY <= 0,name,"dilation factors must be positive");
  rejectLayer(convXSize % 2 != 1 || convYSize % 2 != 1,name,"convolution filter sizes must be odd, found even sizes");

  // Bound the sizes before multiplying them, so that the weight count cannot overflow. Backends
  // index weights with int, so the count must also fit in an int.
  rejectLayer(convYSize > MAX_CONV_SIZE || convXSize > MAX_CONV_SIZE,name,"convolution filter size too large");
  if(inChannels > MAX_LAYER_CHANNELS || outChannels > MAX_LAYER_CHANNELS)
    throw StringError(name + ": number of in or out channels too large");
  const size_t numWeights = (size_t)convYSize * convXSize * inChannels * outChannels;
  rejectLayer(numWeights > (size_t)INT32_MAX,name,"too many convolution weights");

  // Model file order is y,x,ic,oc
  // Cuda's order is oc,ic,y,x
  weights.resize(numWeights);
  int ocStride = convYSize * convXSize * inChannels;
  int icStride = convYSize * convXSize;
  int yStride = convXSize;
  int xStride = 1;

  vector<float> floats;
  readFloats(in, numWeights, binaryFloats, name, floats);
  size_t idx = 0;
  for(int y = 0; y < convYSize; y++) {
    for(int x = 0; x < convXSize; x++) {
      for(int ic = 0; ic < inChannels; ic++) {
        for(int oc = 0; oc < outChannels; oc++) {
          float w = floats[idx++];
          weights[oc * ocStride + ic * icStride + y * yStride + x * xStride] = w;
        }
      }
    }
  }
  rejectLayer(in.fail(),name,"convlayer failed to expected number of float weights");
}

double ConvLayerDesc::getSpatialConvDepth() const {
  // 1x1 = 0
  // 3x3 = 1
  // 5x5 = 2
  // ...
  return (convYSize + convXSize - 2) / 4.0;
}

void ConvLayerDesc::scaleOutputChannels(const std::vector<float>& scaling) {
  testAssert(weights.size() == convYSize * convXSize * inChannels * outChannels);
  testAssert(scaling.size() == outChannels);
  size_t idx = 0;
  for(int oc = 0; oc < outChannels; oc++) {
    for(int ic = 0; ic < inChannels; ic++) {
      for(int y = 0; y < convYSize; y++) {
        for(int x = 0; x < convXSize; x++) {
          weights[idx++] *= scaling[oc];
        }
      }
    }
  }
}

void ConvLayerDesc::releaseWeights() {
  std::vector<float>().swap(weights);
}

//-----------------------------------------------------------------------------

BatchNormLayerDesc::BatchNormLayerDesc() : numChannels(0), epsilon(0.001f), hasScale(false), hasBias(false) {}

BatchNormLayerDesc::BatchNormLayerDesc(istream& in, bool binaryFloats) {
  readLayerFields(in,name,"bnlayer failed to parse num channels and epsilon and hasScale and hasBias",
    name,numChannels,epsilon,hasScale,hasBias);

  if(numChannels < 1)
    throw StringError(name + ": numChannels (" + Global::intToString(numChannels) + ") < 1");
  if(!(epsilon > 0) || !isfinite(epsilon))
    throw StringError(name + ": epsilon (" + Global::floatToString(epsilon) + ") is not positive and finite");

  readFloats(in, (size_t)numChannels, binaryFloats, name, mean);
  readFloats(in, (size_t)numChannels, binaryFloats, name, variance);

  if(hasScale)
    readFloats(in, (size_t)numChannels, binaryFloats, name, scale);
  else
    scale.assign(numChannels,1.0f);

  if(hasBias)
    readFloats(in, (size_t)numChannels, binaryFloats, name, bias);
  else
    bias.assign(numChannels,0.0f);

  if(in.fail())
    throw StringError(
      name + ": bnlayer failed to parse expected number of batch norm mean, variance, bias, scale values");

  computeMerged();
}

int64_t BatchNormLayerDesc::getNumParameters() const {
  // Count the learnable scale and bias (gamma/beta); mean and variance are running
  // statistics rather than learned parameters.
  return (int64_t)(hasScale ? numChannels : 0) + (int64_t)(hasBias ? numChannels : 0);
}

void BatchNormLayerDesc::computeMerged() {
  mergedScale.resize(numChannels);
  mergedBias.resize(numChannels);
  for(int c = 0; c < numChannels; c++) {
    mergedScale[c] = scale[c] / sqrt(variance[c] + epsilon);
    mergedBias[c] = bias[c] - mergedScale[c] * mean[c];
  }
}

void BatchNormLayerDesc::scaleInputChannels(const std::vector<float>& scaling) {
  testAssert(mergedScale.size() == numChannels);
  testAssert(scaling.size() == numChannels);
  epsilon = (float)(1e-20);
  for(int c = 0; c < numChannels; c++) {
    mergedScale[c] *= scaling[c];

    mean[c] = 0.0f;
    variance[c] = 1.0f - epsilon;
    scale[c] = mergedScale[c];
    bias[c] = mergedBias[c];
  }
}

// Purpose of this is to grab any factors that downscale the values, and instead of applying
// them at this layer, return those values so they can be folded in to a different layer.
void BatchNormLayerDesc::extractChannelFactorsAbsLtOne(std::vector<float>& channelFactors) {
  epsilon = (float)(1e-20);

  channelFactors = std::vector<float>(numChannels);
  for(int i = 0; i < numChannels; i++) {
    if(abs(mergedScale[i]) < 1.0f) {
      channelFactors[i] = mergedScale[i];
      mergedScale[i] = 1.0f;
    }
    else {
      channelFactors[i] = 1.0f;
    }

    mean[i] = 0.0f;
    variance[i] = 1.0f - epsilon;
    scale[i] = mergedScale[i];
    bias[i] = mergedBias[i];
  }
}
void BatchNormLayerDesc::extractChannelFactorsAbsLtOneWithInverses(std::vector<float>& channelFactors, std::vector<float>& invChannelFactors) {
  epsilon = (float)(1e-20);

  channelFactors = std::vector<float>(numChannels);
  invChannelFactors = std::vector<float>(numChannels);
  for(int i = 0; i < numChannels; i++) {
    // Much more gentle, since if we want the inverse channels, then there might be places that still upscale.
    if(abs(mergedScale[i]) < 1.0f / 2.0f) {
      channelFactors[i] = 1.0f / 2.0f;
      invChannelFactors[i] = 2.0f;
      mergedScale[i] *= 2.0f;
    }
    else if(abs(mergedScale[i]) < 1.0f) {
      channelFactors[i] = mergedScale[i];
      invChannelFactors[i] = 1.0f / mergedScale[i];
      mergedScale[i] = 1.0f;
    }
    else {
      channelFactors[i] = 1.0f;
      invChannelFactors[i] = 1.0f;
    }

    mean[i] = 0.0f;
    variance[i] = 1.0f - epsilon;
    scale[i] = mergedScale[i];
    bias[i] = mergedBias[i];
  }
}

void BatchNormLayerDesc::applyScale8ToReduceActivations() {
  epsilon = (float)(1e-20);

  for(int c = 0; c < numChannels; c++) {
    mergedBias[c] *= 0.125f;

    mean[c] = 0.0f;
    variance[c] = 1.0f - epsilon;
    scale[c] = mergedScale[c];
    bias[c] = mergedBias[c];
  }
}

void BatchNormLayerDesc::releaseWeights() {
  std::vector<float>().swap(mean);
  std::vector<float>().swap(variance);
  std::vector<float>().swap(scale);
  std::vector<float>().swap(bias);
  std::vector<float>().swap(mergedScale);
  std::vector<float>().swap(mergedBias);
}

//-----------------------------------------------------------------------------

ActivationLayerDesc::ActivationLayerDesc() : name(), activation(ACTIVATION_RELU) {}

ActivationLayerDesc::ActivationLayerDesc(istream& in, int modelVersion) {
  in >> name;
  if(modelVersion >= 11) {
    string kind;
    in >> kind;
    if(kind == "ACTIVATION_IDENTITY")
      activation = ACTIVATION_IDENTITY;
    else if(kind == "ACTIVATION_RELU")
      activation = ACTIVATION_RELU;
    else if(kind == "ACTIVATION_MISH")
      activation = ACTIVATION_MISH;
    else if(kind == "ACTIVATION_SILU")
      activation = ACTIVATION_SILU;
    else
      throw StringError(
        name + ": unknown activation " + kind
      );
  }
  else {
    activation = ACTIVATION_RELU;
  }
}

// Scale 8 means that all activations in the relevant part of the net are divided by 8
// and we adapt all functions so that the computations we do are equivalent in this space.
// In particular, since we are transforming any input activation x => x/8, if the output
// of a layer was f(x) before, it now needs to be f(x)/8.
// Therefore, we need an activation function g s.t. g(x/8) => f(x)/8, or equivalently
// g(x) = f(8x)/8
void ActivationLayerDesc::applyScale8ToReduceActivations() {
  if(activation == ACTIVATION_IDENTITY) {
    // pass. If f(x) = x, then g(x) = f(8x)/8 = 8x/8 = x = f(x)
  }
  else if(activation == ACTIVATION_RELU) {
    // pass. If f(x) = max(x,0), then g(x) = f(8x)/8 = max(8x,0)/8 = max(x,0) = f(x)
  }
  else if(activation == ACTIVATION_MISH) {
    // If f(x) = x * tanh(softplus(x)) then g(x) = f(8x)/8 = 8x * tanh(softplus(8x)) / 8 = x * tanh(softplus(8x))
    // So we need a new activation function "mish_scale8" which we define as mish_scale8(x) = x * tanh(softplus(8x))
    activation = ACTIVATION_MISH_SCALE8;
  }
  else if(activation == ACTIVATION_SILU) {
    // Not implemented right now, but if we wanted to, it would be:
    // If f(x) = x / (1+exp(-x)) then g(x) = f(8x)/8 = 8x / (1+exp(-8x)) / 8 = x / (1+exp(-8x))
    // So we need a new activation function "silu_scale8" which we define as silu_scale8(x) = x / (1+exp(-8x))
    throw StringError("applyScale8ToReduceActivations not supported for ACTIVATION_SILU");
  }
  else if(activation == ACTIVATION_MISH_SCALE8) {
    throw StringError("Cannot applyScale8ToReduceActivations twice, already applied");
  }
  else {
    ASSERT_UNREACHABLE;
  }
}

//-----------------------------------------------------------------------------

MatMulLayerDesc::MatMulLayerDesc() : name(), inChannels(0), outChannels(0), weights() {}

MatMulLayerDesc::MatMulLayerDesc(istream& in, bool binaryFloats) {
  readLayerFields(in,name,"matmullayer failed to parse num channels",name,inChannels,outChannels);
  rejectLayer(inChannels <= 0 || outChannels <= 0,name,"number of in and out channels must be positive");

  if(inChannels > MAX_LAYER_CHANNELS || outChannels > MAX_LAYER_CHANNELS)
    throw StringError(name + ": number of in or out channels too large");
  const size_t numWeights = (size_t)inChannels * outChannels;
  rejectLayer(numWeights > (size_t)INT32_MAX,name,"too many matmul weights");

  // Model file order is ic,oc
  // Cublas order used is also ic,oc since we transpose
  weights.resize(numWeights);
  int icStride = outChannels;
  int ocStride = 1;

  vector<float> floats;
  readFloats(in, numWeights, binaryFloats, name, floats);
  size_t idx = 0;
  for(int ic = 0; ic < inChannels; ic++) {
    for(int oc = 0; oc < outChannels; oc++) {
      float w = floats[idx++];
      weights[oc * ocStride + ic * icStride] = w;
    }
  }
  rejectLayer(in.fail(),name,"matmullayer failed to parse expected number of matmul weights");
}

void MatMulLayerDesc::scaleOutputChannels(const std::vector<float>& scaling) {
  testAssert(weights.size() == inChannels * outChannels);
  testAssert(scaling.size() == outChannels);
  size_t idx = 0;
  for(int ic = 0; ic < inChannels; ic++) {
    for(int oc = 0; oc < outChannels; oc++) {
      weights[idx++] *= scaling[oc];
    }
  }
}

void MatMulLayerDesc::releaseWeights() {
  std::vector<float>().swap(weights);
}

//-----------------------------------------------------------------------------

MatBiasLayerDesc::MatBiasLayerDesc() : name(), numChannels(0), weights() {}

MatBiasLayerDesc::MatBiasLayerDesc(istream& in, bool binaryFloats) {
  readLayerFields(in,name,"matbiaslayer failed to parse num channels",name,numChannels);
  rejectLayer(numChannels <= 0,name,"number of channels must be positive");

  weights.resize(numChannels);

  readFloats(in, (size_t)numChannels, binaryFloats, name, weights);

  rejectLayer(in.fail(),name,"matbiaslayer failed to parse expected number of matbias weights");
}

void MatBiasLayerDesc::applyScale8ToReduceActivations() {
  for(int c = 0; c < numChannels; c++) {
    weights[c] *= 0.125f;
  }
}

void MatBiasLayerDesc::releaseWeights() {
  std::vector<float>().swap(weights);
}

//-----------------------------------------------------------------------------

ResidualBlockDesc::ResidualBlockDesc() {}

ResidualBlockDesc::ResidualBlockDesc(istream& in, int modelVersion, bool binaryFloats) {
  readLayerFields(in,name,"res block failed to parse name",name);

  preBN = BatchNormLayerDesc(in,binaryFloats);
  preActivation = ActivationLayerDesc(in,modelVersion);
  regularConv = ConvLayerDesc(in,binaryFloats);
  midBN = BatchNormLayerDesc(in,binaryFloats);
  midActivation = ActivationLayerDesc(in,modelVersion);
  finalConv = ConvLayerDesc(in,binaryFloats);

  CHECK_DIMENSIONS(name,preBN.numChannels,regularConv.inChannels);
  CHECK_DIMENSIONS(name,midBN.numChannels,regularConv.outChannels);
  CHECK_DIMENSIONS(name,midBN.numChannels,finalConv.inChannels);

  rejectLayer(in.fail(),name,"res block parse failure (istream fail() return true)");
}

void ResidualBlockDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(regularConv);
  f(finalConv);
}

template<class... Layers>
static int64_t layerParameters(const Layers&... layers) {
  return (int64_t{0} + ... + layers.getNumParameters());
}

template<class... Layers>
static void releaseLayers(Layers&... layers) {
  (layers.releaseWeights(), ...);
}

template<class... Layers>
static void scaleLayersByEighth(Layers&... layers) {
  (layers.applyScale8ToReduceActivations(), ...);
}

// Push small factors into every contributor to this normalization's input.
template<class... Layers>
static void foldChannelFactors(BatchNormLayerDesc& norm, Layers&... layers) {
  std::vector<float> factors;
  norm.extractChannelFactorsAbsLtOne(factors);
  (layers.scaleOutputChannels(factors), ...);
}

int64_t ResidualBlockDesc::getNumParameters() const {
  return layerParameters(preBN,regularConv,midBN,finalConv);
}

void ResidualBlockDesc::transformToReduceActivations() {
  foldChannelFactors(midBN,regularConv);
}

void ResidualBlockDesc::applyScale8ToReduceActivations() {
  scaleLayersByEighth(preBN,preActivation,midBN,midActivation);
}

void ResidualBlockDesc::releaseWeights() {
  releaseLayers(preBN,regularConv,midBN,finalConv);
}

//-----------------------------------------------------------------------------

GlobalPoolingResidualBlockDesc::GlobalPoolingResidualBlockDesc() {}

GlobalPoolingResidualBlockDesc::GlobalPoolingResidualBlockDesc(istream& in, int vrsn, bool binaryFloats) {
  readLayerFields(in,name,"gpool res block failed to parse name",name);
  modelVersion = vrsn;
  preBN = BatchNormLayerDesc(in,binaryFloats);
  preActivation = ActivationLayerDesc(in,modelVersion);
  regularConv = ConvLayerDesc(in,binaryFloats);
  gpoolConv = ConvLayerDesc(in,binaryFloats);
  gpoolBN = BatchNormLayerDesc(in,binaryFloats);
  gpoolActivation = ActivationLayerDesc(in,modelVersion);
  gpoolToBiasMul = MatMulLayerDesc(in,binaryFloats);
  midBN = BatchNormLayerDesc(in,binaryFloats);
  midActivation = ActivationLayerDesc(in,modelVersion);
  finalConv = ConvLayerDesc(in,binaryFloats);

  CHECK_DIMENSIONS(name,preBN.numChannels,regularConv.inChannels);
  CHECK_DIMENSIONS(name,preBN.numChannels,gpoolConv.inChannels);
  CHECK_DIMENSIONS(name,gpoolBN.numChannels,gpoolConv.outChannels);
  CHECK_DIMENSIONS(name,gpoolBN.numChannels * 3,gpoolToBiasMul.inChannels);
  CHECK_DIMENSIONS(name,midBN.numChannels,regularConv.outChannels);
  if(midBN.numChannels != gpoolToBiasMul.outChannels)
    throw StringError(
      name +
      Global::strprintf(
        ": midBN.numChannels (%d) != gpoolToBiasMul.outChannels (%d)", midBN.numChannels, gpoolToBiasMul.outChannels));
  CHECK_DIMENSIONS(name,midBN.numChannels,finalConv.inChannels);

  rejectLayer(in.fail(),name,"gpool res block parse failure (istream fail() return true)");
}

void GlobalPoolingResidualBlockDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(regularConv);
  f(gpoolConv);
  f(finalConv);
}

int64_t GlobalPoolingResidualBlockDesc::getNumParameters() const {
  return layerParameters(preBN,regularConv,gpoolConv,gpoolBN,gpoolToBiasMul,midBN,finalConv);
}

void GlobalPoolingResidualBlockDesc::transformToReduceActivations() {
  foldChannelFactors(midBN,regularConv,gpoolToBiasMul);
  foldChannelFactors(gpoolBN,gpoolConv);
}

void GlobalPoolingResidualBlockDesc::applyScale8ToReduceActivations() {
  scaleLayersByEighth(preBN,preActivation,gpoolBN,gpoolActivation,midBN,midActivation);
}

void GlobalPoolingResidualBlockDesc::releaseWeights() {
  releaseLayers(preBN,regularConv,gpoolConv,gpoolBN,gpoolToBiasMul,midBN,finalConv);
}

//-----------------------------------------------------------------------------

NestedBottleneckResidualBlockDesc::NestedBottleneckResidualBlockDesc() {}

NestedBottleneckResidualBlockDesc::NestedBottleneckResidualBlockDesc(istream& in, int modelVersion, bool binaryFloats) {
  readLayerFields(in,name,"res block failed to parse name",name);
  readLayerFields(in,name,"nested bottleneck res block failed to parse num blocks",numBlocks);
  rejectLayer(numBlocks < 1,name,"nested bottleneck res block num blocks must be positive");

  preBN = BatchNormLayerDesc(in,binaryFloats);
  preActivation = ActivationLayerDesc(in,modelVersion);
  preConv = ConvLayerDesc(in,binaryFloats);

  parseResidualBlockStack(in, modelVersion, binaryFloats, name, numBlocks, preConv.outChannels, blocks);

  postBN = BatchNormLayerDesc(in,binaryFloats);
  postActivation = ActivationLayerDesc(in,modelVersion);
  postConv = ConvLayerDesc(in,binaryFloats);

  CHECK_DIMENSIONS(name,preBN.numChannels,preConv.inChannels);
  CHECK_DIMENSIONS(name,postBN.numChannels,preConv.outChannels);
  CHECK_DIMENSIONS(name,postBN.numChannels,postConv.inChannels);

  rejectLayer(in.fail(),name,"nested res block parse failure (istream fail() return true)");
}

// The model file stores an ordered mixture of convolutional and transformer
// blocks. Decode the tag in one place and preserve constness of the owning
// stack. The callbacks below process one level and decide when to recurse.
namespace {
using BlockList = std::vector<std::pair<int,unique_ptr_void>>;

template<class Blocks, class ConvFn, class TransformerFn>
void visitBlocks(Blocks& blocks, ConvFn onConv, TransformerFn onTransformer) {
  auto invokeBlock = [](auto* ptr, auto& visitor) {
    if constexpr(std::is_const_v<Blocks>)
      visitor(std::as_const(*ptr));
    else
      visitor(*ptr);
  };
  for(auto& block: blocks) {
    void* ptr = block.second.get();
    switch(block.first) {
      case ORDINARY_BLOCK_KIND:
        invokeBlock(static_cast<ResidualBlockDesc*>(ptr),onConv);
        break;
      case GLOBAL_POOLING_BLOCK_KIND:
        invokeBlock(static_cast<GlobalPoolingResidualBlockDesc*>(ptr),onConv);
        break;
      case NESTED_BOTTLENECK_BLOCK_KIND:
        invokeBlock(static_cast<NestedBottleneckResidualBlockDesc*>(ptr),onConv);
        break;
      case TRANSFORMER_ATTENTION_BLOCK_KIND:
        invokeBlock(static_cast<TransformerAttentionDesc*>(ptr),onTransformer);
        break;
      case TRANSFORMER_FFN_BLOCK_KIND:
        invokeBlock(static_cast<TransformerFFNDesc*>(ptr),onTransformer);
        break;
      default: ASSERT_UNREACHABLE;
    }
  }
}

template<class Blocks, class Fn>
void visitBlocks(Blocks& blocks, Fn visitor) {
  visitBlocks(blocks,visitor,visitor);
}

void addBlockDepth(const BlockList& blocks, double& depth) {
  // The existing model-size estimate counts both transformer kinds as two
  // convolutions each, even though they have no spatial convolution layer.
  visitBlocks(blocks,
    [&](const auto& b) { depth += b.getSpatialConvDepth(); },
    [&](const auto&) { depth += 2; });
}

void scaleBlockChannels(BlockList& blocks, const vector<float>& factors, const vector<float>& inverse) {
  visitBlocks(blocks,[&](auto& block) {
    block.preBN.scaleInputChannels(inverse);
    if constexpr(std::is_same_v<std::decay_t<decltype(block)>,NestedBottleneckResidualBlockDesc>)
      block.postConv.scaleOutputChannels(factors);
    else
      block.finalConv.scaleOutputChannels(factors);
  },[](const auto&) { ASSERT_UNREACHABLE; });
}

void scale8Blocks(BlockList& blocks, const char* where) {
  visitBlocks(blocks,[](auto& b) { b.applyScale8ToReduceActivations(); },[&](const auto&) {
    throw StringError(string("applyScale8ToReduceActivations called on ") + where + " containing transformer blocks");
  });
}
}

void NestedBottleneckResidualBlockDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(preConv);
  visitBlocks(blocks,[&](const auto& b) { b.iterConvLayers(f); },[](const auto&) {});
  f(postConv);
}

double NestedBottleneckResidualBlockDesc::getSpatialConvDepth() const {
  double depth = 0;
  depth += preConv.getSpatialConvDepth();

  addBlockDepth(blocks,depth);
  depth += postConv.getSpatialConvDepth();
  return depth;
}

int64_t NestedBottleneckResidualBlockDesc::getNumParameters() const {
  int64_t numParameters = 0;
  numParameters += preBN.getNumParameters();
  numParameters += preConv.getNumParameters();

  visitBlocks(blocks,[&](const auto& b) { numParameters += b.getNumParameters(); });
  numParameters += postBN.getNumParameters();
  numParameters += postConv.getNumParameters();
  return numParameters;
}

static bool blocksContainTransformer(const std::vector<std::pair<int, unique_ptr_void>>& blocks) {
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND ||
       blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND)
      return true;
  }
  return false;
}

void NestedBottleneckResidualBlockDesc::transformToReduceActivations() {
  // Extract per-channel scale factors from postBN and push into adjacent layers.
  // Skip the per-channel scaling if any immediate child is a transformer block
  // (RMSNorm is not invariant to per-channel scaling). But still recurse into
  // child blocks for their own internal optimizations.
  bool hasTransformerChild = blocksContainTransformer(blocks);

  if(!hasTransformerChild) {
    std::vector<float> channelFactors;
    std::vector<float> invChannelFactors;
    postBN.extractChannelFactorsAbsLtOneWithInverses(channelFactors,invChannelFactors);
    preConv.scaleOutputChannels(channelFactors);

    scaleBlockChannels(blocks,channelFactors,invChannelFactors);
  }

  // Recurse into child blocks for their own internal optimizations
  visitBlocks(blocks,[](auto& b) { b.transformToReduceActivations(); },[](const auto&) {});
}

void NestedBottleneckResidualBlockDesc::applyScale8ToReduceActivations() {
  scaleLayersByEighth(preBN,preActivation);

  scale8Blocks(blocks,"block stack");
  scaleLayersByEighth(postBN,postActivation);
}

void NestedBottleneckResidualBlockDesc::releaseWeights() {
  releaseLayers(preBN,preConv);
  visitBlocks(blocks,[](auto& b) { b.releaseWeights(); });
  releaseLayers(postBN,postConv);
}

//-----------------------------------------------------------------------------

RMSNormLayerDesc::RMSNormLayerDesc() : numChannels(0), epsilon(0), spatial(false), cgroupSize(0) {}

RMSNormLayerDesc::RMSNormLayerDesc(istream& in, bool binaryFloats) {
  in >> name >> numChannels >> epsilon;
  int spatialInt;
  in >> spatialInt;
  spatial = (spatialInt != 0);
  readLayerFields(in,name,"rmsnorm layer failed to parse parameters",cgroupSize);
  if(!(epsilon > 0) || epsilon > 1.0f)
    throw StringError(name + ": rmsnorm epsilon (" + Global::doubleToString(epsilon) + ") is not positive or is too large");
  if(numChannels < 1)
    throw StringError(name + ": rmsnorm numChannels (" + Global::intToString(numChannels) + ") < 1");
  if(cgroupSize != 0)
    throw StringError(name + ": rmsnorm cgroupSize (" + Global::intToString(cgroupSize) + ") != 0, grouped spatial RMSNorm is not supported");

  readFloats(in, (size_t)numChannels, binaryFloats, name, gamma);
  readFloats(in, (size_t)numChannels, binaryFloats, name, beta);

  rejectLayer(in.fail(),name,"rmsnorm layer failed to parse gamma/beta weights");
}

void RMSNormLayerDesc::releaseWeights() {
  std::vector<float>().swap(gamma);
  std::vector<float>().swap(beta);
}

//-----------------------------------------------------------------------------

TransformerRMSNormDesc::TransformerRMSNormDesc() : numChannels(0), epsilon(0) {}

TransformerRMSNormDesc::TransformerRMSNormDesc(istream& in, bool binaryFloats) {
  readLayerFields(in,name,"transformer rmsnorm failed to parse parameters",name,numChannels,epsilon);
  if(numChannels < 1)
    throw StringError(name + ": transformer rmsnorm numChannels (" + Global::intToString(numChannels) + ") < 1");
  if(!(epsilon > 0) || epsilon > 1.0f)
    throw StringError(name + ": transformer rmsnorm epsilon (" + Global::doubleToString(epsilon) + ") is not positive or is too large");

  readFloats(in, (size_t)numChannels, binaryFloats, name, weight);

  rejectLayer(in.fail(),name,"transformer rmsnorm failed to parse weights");
}

void TransformerRMSNormDesc::releaseWeights() {
  std::vector<float>().swap(weight);
}

//-----------------------------------------------------------------------------

TransformerAttentionDesc::TransformerAttentionDesc() = default;

TransformerAttentionDesc::TransformerAttentionDesc(istream& in, bool binaryFloats) {
  readLayerFields(in,name,"transformer attention block failed to parse name",name);

  in >> numHeads >> numKVHeads >> qHeadDim >> vHeadDim;
  int useRopeInt, learnableRopeInt;
  in >> useRopeInt >> learnableRopeInt;
  useRope = (useRopeInt != 0);
  learnableRope = (learnableRopeInt != 0);

  rejectLayer(in.fail(),name,"transformer attention block failed to parse header");
  rejectLayer(numHeads < 1 || numKVHeads < 1,name,"transformer attention numHeads and numKVHeads must be positive");
  rejectLayer(numHeads % numKVHeads != 0,name,"numHeads must be divisible by numKVHeads");
  rejectLayer(qHeadDim < 1 || vHeadDim < 1,name,"head dims must be positive");
  if(numHeads > MAX_ATTENTION_HEADS_OR_DIM || numKVHeads > MAX_ATTENTION_HEADS_OR_DIM ||
     qHeadDim > MAX_ATTENTION_HEADS_OR_DIM || vHeadDim > MAX_ATTENTION_HEADS_OR_DIM)
    throw StringError(name + ": transformer attention head count or head dim too large");
  // RoPE rotates interleaved channel pairs (2p, 2p+1), so qHeadDim must be even when rope is used.
  // All backends assume this (qHeadDim/2 pairs); guard here so an odd qHeadDim fails loudly at load
  // rather than silently dropping the last channel.
  if(useRope && qHeadDim % 2 != 0)
    throw StringError(name + Global::strprintf(": qHeadDim (%d) must be even when RoPE is used", qHeadDim));

  preLN = TransformerRMSNormDesc(in, binaryFloats);
  qProj = MatMulLayerDesc(in, binaryFloats);
  kProj = MatMulLayerDesc(in, binaryFloats);
  vProj = MatMulLayerDesc(in, binaryFloats);
  outProj = MatMulLayerDesc(in, binaryFloats);

  CHECK_DIMENSIONS(name,qProj.outChannels,numHeads*qHeadDim);
  CHECK_DIMENSIONS(name,kProj.outChannels,numKVHeads*qHeadDim);
  CHECK_DIMENSIONS(name,vProj.outChannels,numKVHeads*vHeadDim);
  CHECK_DIMENSIONS(name,outProj.inChannels,numHeads*vHeadDim);
  // All of the block's inputs and its output have qProj.inChannels channels, which the enclosing
  // block stack checks against the trunk.
  CHECK_DIMENSIONS(name,preLN.numChannels,qProj.inChannels);
  CHECK_DIMENSIONS(name,kProj.inChannels,qProj.inChannels);
  CHECK_DIMENSIONS(name,vProj.inChannels,qProj.inChannels);
  CHECK_DIMENSIONS(name,outProj.outChannels,qProj.inChannels);

  ropeNumKVHeads = 0;
  ropeNumPairs = 0;
  ropeTheta = 0.0f;

  if(useRope) {
    if(learnableRope) {
      string ropeFreqsName;
      in >> ropeFreqsName >> ropeNumKVHeads >> ropeNumPairs;
      int ropeDim2;
      readLayerFields(in,name,"failed to parse learnable rope freq header",ropeDim2);
      CHECK_DIMENSIONS(name,ropeNumKVHeads,numKVHeads);
      CHECK_DIMENSIONS(name,ropeNumPairs,qHeadDim/2);
      rejectLayer(ropeDim2 != 2,name,"rope freq dim2 must be 2");

      readFloats(in, (size_t)ropeNumKVHeads * ropeNumPairs * 2, binaryFloats, name, ropeFreqs);
    }
    else {
      string ropeThetaName;
      readLayerFields(in,name,"failed to parse rope theta",ropeThetaName,ropeTheta);
      rejectLayer(!(ropeTheta > 0.0f) || !isfinite(ropeTheta),name,"rope theta must be positive and finite");
    }
  }

  rejectLayer(in.fail(),name,"transformer attention block parse failure (istream fail() return true)");
}

int64_t TransformerAttentionDesc::getNumParameters() const {
  // learnable RoPE frequencies, empty for fixed/no RoPE
  return layerParameters(preLN,qProj,kProj,vProj,outProj) + (int64_t)ropeFreqs.size();
}

void TransformerAttentionDesc::releaseWeights() {
  releaseLayers(preLN,qProj,kProj,vProj,outProj);
  std::vector<float>().swap(ropeFreqs);
}

void TransformerAttentionDesc::computeRopeCosSin(int nnXLen, int nnYLen, int paddedNNXYLen, std::vector<float>& cosTable, std::vector<float>& sinTable) const {
  StringError::raiseIf(!useRope, "TransformerAttentionDesc::computeRopeCosSin called but useRope is false");

  int numPairs = qHeadDim / 2;

  if(learnableRope) {
    // Precompute from learnable frequencies: ropeFreqs is (numKVHeads, numPairs, 2) flattened
    // For each KV head, pair, and position, angle = x*freq_x + y*freq_y
    testAssert(ropeNumKVHeads == numKVHeads);
    testAssert(ropeNumPairs == numPairs);
    testAssert(ropeFreqs.size() == (size_t)(numKVHeads * numPairs * 2));

    cosTable.resize(numKVHeads * numPairs * paddedNNXYLen, 0.0f);
    sinTable.resize(numKVHeads * numPairs * paddedNNXYLen, 0.0f);

    for(int h = 0; h < numKVHeads; h++) {
      for(int p = 0; p < numPairs; p++) {
        float freqX = ropeFreqs[(h * numPairs + p) * 2 + 0];
        float freqY = ropeFreqs[(h * numPairs + p) * 2 + 1];
        for(int y = 0; y < nnYLen; y++) {
          for(int x = 0; x < nnXLen; x++) {
            int xy = y * nnXLen + x;
            float angle = (float)x * freqX + (float)y * freqY;
            int idx = (h * numPairs + p) * paddedNNXYLen + xy;
            cosTable[idx] = cosf(angle);
            sinTable[idx] = sinf(angle);
          }
        }
      }
    }
  }
  else {
    // Fixed RoPE from theta.
    // Python: freqs = 1/(theta^(arange(0, dimHalf, 2) / dimHalf)) where dimHalf = headDim/2
    // emb = cat([y*freqs, x*freqs]).repeat_interleave(2)
    // First numPairsPerDim pairs are height, next numPairsPerDim are width.
    int numPairsPerDim = numPairs / 2;
    int dimHalf = qHeadDim / 2;

    cosTable.resize(numPairs * paddedNNXYLen, 0.0f);
    sinTable.resize(numPairs * paddedNNXYLen, 0.0f);

    for(int p = 0; p < numPairs; p++) {
      for(int y = 0; y < nnYLen; y++) {
        for(int x = 0; x < nnXLen; x++) {
          int xy = y * nnXLen + x;
          float angle;
          if(p < numPairsPerDim) {
            float freq = 1.0f / powf(ropeTheta, (float)(2 * p) / (float)dimHalf);
            angle = (float)y * freq;
          } else {
            int pAdj = p - numPairsPerDim;
            float freq = 1.0f / powf(ropeTheta, (float)(2 * pAdj) / (float)dimHalf);
            angle = (float)x * freq;
          }
          int idx = p * paddedNNXYLen + xy;
          cosTable[idx] = cosf(angle);
          sinTable[idx] = sinf(angle);
        }
      }
    }
  }
}

//-----------------------------------------------------------------------------

TransformerFFNDesc::TransformerFFNDesc() = default;

TransformerFFNDesc::TransformerFFNDesc(istream& in, bool binaryFloats) {
  readLayerFields(in,name,"transformer ffn block failed to parse name",name);

  in >> numChannels >> ffnChannels;
  int useSwiGLUInt;
  in >> useSwiGLUInt;
  useSwiGLU = (useSwiGLUInt != 0);

  rejectLayer(in.fail(),name,"transformer ffn block failed to parse header");
  rejectLayer(numChannels < 1 || ffnChannels < 1,name,"transformer ffn channels must be positive");

  preLN = TransformerRMSNormDesc(in, binaryFloats);
  linear1 = MatMulLayerDesc(in, binaryFloats);
  if(useSwiGLU) {
    linearGate = MatMulLayerDesc(in, binaryFloats);
  }
  linear2 = MatMulLayerDesc(in, binaryFloats);

  CHECK_DIMENSIONS(name,preLN.numChannels,numChannels);
  CHECK_DIMENSIONS(name,linear1.inChannels,numChannels);
  CHECK_DIMENSIONS(name,linear1.outChannels,ffnChannels);
  if(useSwiGLU && linearGate.inChannels != numChannels)
    throw StringError(name + Global::strprintf(": linearGate.inChannels (%d) != numChannels (%d)", linearGate.inChannels, numChannels));
  if(useSwiGLU && linearGate.outChannels != ffnChannels)
    throw StringError(name + Global::strprintf(": linearGate.outChannels (%d) != ffnChannels (%d)", linearGate.outChannels, ffnChannels));
  CHECK_DIMENSIONS(name,linear2.inChannels,ffnChannels);
  CHECK_DIMENSIONS(name,linear2.outChannels,numChannels);

  rejectLayer(in.fail(),name,"transformer ffn block parse failure (istream fail() return true)");
}

int64_t TransformerFFNDesc::getNumParameters() const {
  // empty when not using SwiGLU
  return layerParameters(preLN,linear1,linearGate,linear2);
}

void TransformerFFNDesc::releaseWeights() {
  releaseLayers(preLN,linear1,linearGate,linear2);
}

//-----------------------------------------------------------------------------

static void parseResidualBlockStack(
  std::istream& in,
  int modelVersion,
  bool binaryFloats,
  const std::string& name,
  int numBlocks,
  int trunkNumChannels,
  std::vector<std::pair<int, unique_ptr_void>>& blocks
) {
  string kind;
  for(int i = 0; i < numBlocks; i++) {
    readLayerFields(in,name,"failed to parse block kind",kind);
    if(kind == "ordinary_block") {
      unique_ptr_void descPtr = make_unique_void(new ResidualBlockDesc(in,modelVersion,binaryFloats));
      ResidualBlockDesc& desc = *((ResidualBlockDesc*)descPtr.get());

      rejectLayer(desc.preBN.numChannels != trunkNumChannels,name,
        "%s preBN.numChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.preBN.numChannels, trunkNumChannels);
      rejectLayer(desc.finalConv.outChannels != trunkNumChannels,name,
        "%s finalConv.outChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.finalConv.outChannels, trunkNumChannels);

      blocks.emplace_back(ORDINARY_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "gpool_block") {
      unique_ptr_void descPtr = make_unique_void(new GlobalPoolingResidualBlockDesc(in, modelVersion, binaryFloats));
      GlobalPoolingResidualBlockDesc& desc = *((GlobalPoolingResidualBlockDesc*)descPtr.get());

      rejectLayer(desc.preBN.numChannels != trunkNumChannels,name,
        "%s preBN.numChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.preBN.numChannels, trunkNumChannels);
      rejectLayer(desc.finalConv.outChannels != trunkNumChannels,name,
        "%s finalConv.outChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.finalConv.outChannels, trunkNumChannels);

      blocks.emplace_back(GLOBAL_POOLING_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "nested_bottleneck_block") {
      unique_ptr_void descPtr = make_unique_void(new NestedBottleneckResidualBlockDesc(in,modelVersion,binaryFloats));
      NestedBottleneckResidualBlockDesc& desc = *((NestedBottleneckResidualBlockDesc*)descPtr.get());

      rejectLayer(desc.preBN.numChannels != trunkNumChannels,name,
        "%s preBN.numChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.preBN.numChannels, trunkNumChannels);
      rejectLayer(desc.postConv.outChannels != trunkNumChannels,name,
        "%s postConv.outChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.postConv.outChannels, trunkNumChannels);

      blocks.emplace_back(NESTED_BOTTLENECK_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "transformer_attention_block") {
      unique_ptr_void descPtr = make_unique_void(new TransformerAttentionDesc(in, binaryFloats));
      TransformerAttentionDesc& desc = *((TransformerAttentionDesc*)descPtr.get());

      rejectLayer(desc.qProj.inChannels != trunkNumChannels,name,
        "%s qProj.inChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.qProj.inChannels, trunkNumChannels);
      rejectLayer(desc.outProj.outChannels != trunkNumChannels,name,
        "%s outProj.outChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.outProj.outChannels, trunkNumChannels);

      blocks.emplace_back(TRANSFORMER_ATTENTION_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "transformer_ffn_block") {
      unique_ptr_void descPtr = make_unique_void(new TransformerFFNDesc(in, binaryFloats));
      TransformerFFNDesc& desc = *((TransformerFFNDesc*)descPtr.get());

      rejectLayer(desc.numChannels != trunkNumChannels,name,
        "%s numChannels (%d) != trunkNumChannels (%d)",desc.name.c_str(), desc.numChannels, trunkNumChannels);

      blocks.emplace_back(TRANSFORMER_FFN_BLOCK_KIND, std::move(descPtr));
    }
    else
      throw StringError(name + ": found unknown block kind: " + kind);

    rejectLayer(in.fail(),name,"trunk istream fail after parsing block");
  }
}

//-----------------------------------------------------------------------------

SGFMetadataEncoderDesc::SGFMetadataEncoderDesc()
  : metaEncoderVersion(0),
    numInputMetaChannels(0)
{}

SGFMetadataEncoderDesc::SGFMetadataEncoderDesc(istream& in, int modelVersion, int metaEncVersion, bool binaryFloats) {
  readLayerFields(in,name,"sgf metadata encoder failed to parse name",name);

  metaEncoderVersion = metaEncVersion;
  readLayerFields(in,name,"sgf metadata encoder failed to parse num input channels",numInputMetaChannels);
  int expectedNumInputMetaChannels = NNModelVersion::getNumInputMetaChannels(metaEncoderVersion);
  rejectLayer(numInputMetaChannels != expectedNumInputMetaChannels,name,
    "number of in channels (%d) did not match expected (%d)",numInputMetaChannels, expectedNumInputMetaChannels);

  mul1 = MatMulLayerDesc(in,binaryFloats);
  bias1 = MatBiasLayerDesc(in,binaryFloats);
  act1 = ActivationLayerDesc(in,modelVersion);
  mul2 = MatMulLayerDesc(in,binaryFloats);
  bias2 = MatBiasLayerDesc(in,binaryFloats);
  act2 = ActivationLayerDesc(in,modelVersion);
  mul3 = MatMulLayerDesc(in,binaryFloats);

  rejectLayer(in.fail(),name,"sgf metadata encoder istream fail after parsing layers");

  if(mul1.outChannels != bias1.numChannels)
    throw StringError(
      name +
      Global::strprintf(": mul1.outChannels (%d) != bias1.numChannels (%d)", mul1.outChannels, bias1.numChannels));

  CHECK_DIMENSIONS(name,mul2.inChannels,mul1.outChannels);

  if(mul2.outChannels != bias2.numChannels)
    throw StringError(
      name +
      Global::strprintf(": mul2.outChannels (%d) != bias2.numChannels (%d)", mul2.outChannels, bias2.numChannels));
  if(mul2.outChannels != mul3.inChannels)
    throw StringError(
      name +
      Global::strprintf(": mul2.outChannels (%d) != mul3.inChannels (%d)", mul2.outChannels, mul3.inChannels));
}

int64_t SGFMetadataEncoderDesc::getNumParameters() const {
  return layerParameters(mul1,bias1,mul2,bias2,mul3);
}

void SGFMetadataEncoderDesc::releaseWeights() {
  releaseLayers(mul1,bias1,mul2,bias2,mul3);
}

//-----------------------------------------------------------------------------

TrunkDesc::TrunkDesc() = default;

TrunkDesc::TrunkDesc(istream& in, int vrsn, bool binaryFloats, int metaEncVersion) {
  in >> name;
  modelVersion = vrsn;
  in >> numBlocks >> trunkNumChannels >> midNumChannels >> regularNumChannels;
  int dilatedNumChannels; //unused
  in >> dilatedNumChannels >> gpoolNumChannels;

  metaEncoderVersion = metaEncVersion;

  trunkNormKind = TRUNK_NORM_KIND_STANDARD;
  if(modelVersion >= 15) {
    in >> trunkNormKind;
    readReserved(in,name,"trunk","BCDEF");
    rejectLayer(in.fail(),name,"trunk failed to parse trunk norm kind / unused params");
    if(trunkNormKind != TRUNK_NORM_KIND_STANDARD && trunkNormKind != TRUNK_NORM_KIND_RMSNORM)
      throw StringError(name + ": unknown or unsupported trunk norm kind: " + Global::intToString(trunkNormKind));
  }

  rejectLayer(in.fail(),name,"trunk failed to parse num blocks or various channel parameters");
  rejectLayer(numBlocks < 1,name,"trunk num blocks must be positive");
  if(
    trunkNumChannels <= 0 || midNumChannels <= 0 || regularNumChannels <= 0 ||
    gpoolNumChannels <= 0)
    throw StringError(name + ": all numbers of channels must be positive");

  initialConv = ConvLayerDesc(in,binaryFloats);
  rejectLayer(initialConv.outChannels != trunkNumChannels,name,
    "%s initialConv.outChannels (%d) != trunkNumChannels (%d)",initialConv.name.c_str(), initialConv.outChannels, trunkNumChannels);

  initialMatMul = MatMulLayerDesc(in,binaryFloats);
  rejectLayer(initialMatMul.outChannels != trunkNumChannels,name,
    "%s initialMatMul.outChannels (%d) != trunkNumChannels (%d)",initialMatMul.name.c_str(), initialMatMul.outChannels, trunkNumChannels);

  if(metaEncoderVersion > 0) {
    sgfMetadataEncoder = SGFMetadataEncoderDesc(in,modelVersion,metaEncoderVersion,binaryFloats);
    int numInputMetaChannels = NNModelVersion::getNumInputMetaChannels(metaEncoderVersion);
    rejectLayer(numInputMetaChannels != sgfMetadataEncoder.mul1.inChannels,name,
      "%s sgfMetadataEncoder.mul1.inChannels (%d) != numInputMetaChannels (%d)",sgfMetadataEncoder.name.c_str(), sgfMetadataEncoder.mul1.inChannels, numInputMetaChannels);
    rejectLayer(sgfMetadataEncoder.mul3.outChannels != trunkNumChannels,name,
      "%s sgfMetadataEncoder.mul3.outChannels (%d) != trunkNumChannels (%d)",sgfMetadataEncoder.name.c_str(), sgfMetadataEncoder.mul3.outChannels, trunkNumChannels);
  }

  parseResidualBlockStack(in, modelVersion, binaryFloats, name, numBlocks, trunkNumChannels, blocks);

  if(trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
    trunkTipBN = BatchNormLayerDesc(in,binaryFloats);
    CHECK_DIMENSIONS(name,trunkTipBN.numChannels,trunkNumChannels);
  }
  else {
    trunkTipRMSNorm = RMSNormLayerDesc(in,binaryFloats);
    CHECK_DIMENSIONS(name,trunkTipRMSNorm.numChannels,trunkNumChannels);
  }
  trunkTipActivation = ActivationLayerDesc(in,modelVersion);

  rejectLayer(in.fail(),name,"trunk istream fail after parsing tip");
}

void TrunkDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(initialConv);
  visitBlocks(blocks,[&](const auto& b) { b.iterConvLayers(f); },[](const auto&) {});
}

double TrunkDesc::getSpatialConvDepth() const {
  double depth = 0;
  depth += initialConv.getSpatialConvDepth();

  addBlockDepth(blocks,depth);
  return depth;
}

int64_t TrunkDesc::getNumParameters() const {
  int64_t numParameters = 0;
  numParameters += initialConv.getNumParameters();
  numParameters += initialMatMul.getNumParameters();
  if(metaEncoderVersion > 0)
    numParameters += sgfMetadataEncoder.getNumParameters();

  visitBlocks(blocks,[&](const auto& b) { numParameters += b.getNumParameters(); });
  // Whichever trunk tip norm is unused has empty parameter vectors, so summing both is safe.
  numParameters += trunkTipBN.getNumParameters();
  numParameters += trunkTipRMSNorm.getNumParameters();
  return numParameters;
}

void TrunkDesc::transformToReduceActivations() {
  // Top-level per-channel scaling: extract factors from trunk tip BN and push into
  // adjacent layers. This requires a standard BatchNorm trunk tip and no immediate-child
  // transformer blocks (RMSNorm is not invariant to per-channel scaling).
  bool canDoTopLevelScaling = (trunkNormKind == TRUNK_NORM_KIND_STANDARD) && !blocksContainTransformer(blocks);

  if(canDoTopLevelScaling) {
    std::vector<float> channelFactors;
    std::vector<float> invChannelFactors;
    trunkTipBN.extractChannelFactorsAbsLtOneWithInverses(channelFactors,invChannelFactors);

    initialConv.scaleOutputChannels(channelFactors);
    initialMatMul.scaleOutputChannels(channelFactors);
    if(metaEncoderVersion > 0) {
      sgfMetadataEncoder.mul3.scaleOutputChannels(channelFactors);
    }

    scaleBlockChannels(blocks,channelFactors,invChannelFactors);
  }

  // Always recurse into child blocks for their own internal optimizations
  visitBlocks(blocks,[](auto& b) { b.transformToReduceActivations(); },[](const auto&) {});
}

void TrunkDesc::applyScale8ToReduceActivations() {
  const std::vector<float> channelFactors(trunkNumChannels,0.125f);

  initialConv.scaleOutputChannels(channelFactors);
  initialMatMul.scaleOutputChannels(channelFactors);
  if(metaEncoderVersion > 0) {
    sgfMetadataEncoder.mul3.scaleOutputChannels(channelFactors);
  }

  scaleLayersByEighth(trunkTipBN,trunkTipActivation);

  scale8Blocks(blocks,"trunk");
}

void TrunkDesc::releaseWeights() {
  releaseLayers(initialConv,initialMatMul);
  if(metaEncoderVersion > 0)
    sgfMetadataEncoder.releaseWeights();
  visitBlocks(blocks,[](auto& b) { b.releaseWeights(); });
  // Whichever trunk tip norm is unused has empty parameter vectors, so releasing both is safe.
  releaseLayers(trunkTipBN,trunkTipRMSNorm);
}

//-----------------------------------------------------------------------------

PolicyHeadDesc::PolicyHeadDesc() : modelVersion(-1) {}

PolicyHeadDesc::PolicyHeadDesc(istream& in, int vrsn, bool binaryFloats) {
  in >> name;
  modelVersion = vrsn;

  rejectLayer(in.fail(),name,"policy head failed to parse name");

  if(modelVersion >= 17) {
    readLayerFields(in,name,"policy head failed to parse policyOutChannels",policyOutChannels);
    // version 17 supports q value predictions based on whether channels are 2 (optimistic policy only) or 4 (optimistic policy + q winloss and score)
    if(policyOutChannels != 2 && policyOutChannels != 4)
      throw StringError(name + ": policy head got invalid policyOutChannels " + Global::intToString(policyOutChannels));
  }
  else if(modelVersion == 16)
    policyOutChannels = 4; // added q value predictions
  else if(modelVersion >= 12)
    policyOutChannels = 2;
  else
    policyOutChannels = 1;

  if(modelVersion >= 17) {
    readReserved(in,name,"policy","ABC");
    rejectLayer(in.fail(),name,"model failed to parse unused params");
  }

  p1Conv = ConvLayerDesc(in,binaryFloats);
  g1Conv = ConvLayerDesc(in,binaryFloats);
  g1BN = BatchNormLayerDesc(in,binaryFloats);
  g1Activation = ActivationLayerDesc(in,modelVersion);
  gpoolToBiasMul = MatMulLayerDesc(in,binaryFloats);
  p1BN = BatchNormLayerDesc(in,binaryFloats);
  p1Activation = ActivationLayerDesc(in,modelVersion);
  p2Conv = ConvLayerDesc(in,binaryFloats);
  gpoolToPassMul = MatMulLayerDesc(in,binaryFloats);
  if(modelVersion >= 15) {
    gpoolToPassBias = MatBiasLayerDesc(in,binaryFloats);
    passActivation = ActivationLayerDesc(in,modelVersion);
    gpoolToPassMul2 = MatMulLayerDesc(in,binaryFloats);
  }
  else {
    gpoolToPassBias = MatBiasLayerDesc();
    passActivation = ActivationLayerDesc();
    gpoolToPassMul2 = MatMulLayerDesc();
  }

  rejectLayer(in.fail(),name,"policy head istream fail after parsing layers");

  if(p1Conv.outChannels != p1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(": p1Conv.outChannels (%d) != p1BN.numChannels (%d)", p1Conv.outChannels, p1BN.numChannels));
  if(g1Conv.outChannels != g1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(": g1Conv.outChannels (%d) != g1BN.numChannels (%d)", g1Conv.outChannels, g1BN.numChannels));
  CHECK_DIMENSIONS(name,gpoolToBiasMul.inChannels,g1BN.numChannels*3);
  if(gpoolToBiasMul.outChannels != p1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(
        ": gpoolToBiasMul.outChannels (%d) != p1BN.numChannels (%d)", gpoolToBiasMul.outChannels, p1BN.numChannels));
  if(p2Conv.inChannels != p1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(": p2Conv.inChannels (%d) != p1BN.numChannels (%d)", p2Conv.inChannels, p1BN.numChannels));
  CHECK_DIMENSIONS(name,gpoolToPassMul.inChannels,g1BN.numChannels*3);
  if(modelVersion >= 15) {
    rejectLayer(p2Conv.outChannels != policyOutChannels,name,
      "p2Conv.outChannels (%d) != %d",p2Conv.outChannels, policyOutChannels);
    CHECK_DIMENSIONS(name,gpoolToPassMul.outChannels,gpoolToPassBias.numChannels);
    CHECK_DIMENSIONS(name,gpoolToPassMul.outChannels,gpoolToPassMul2.inChannels);
    CHECK_DIMENSIONS(name,gpoolToPassMul.outChannels,p1Conv.outChannels);
    rejectLayer(gpoolToPassMul2.outChannels != policyOutChannels,name,
      "gpoolToPassMul2.outChannels (%d) != %d",gpoolToPassMul2.outChannels, policyOutChannels);
  }
  else {
    rejectLayer(p2Conv.outChannels != policyOutChannels,name,
      "p2Conv.outChannels (%d) != %d",p2Conv.outChannels, policyOutChannels);
    rejectLayer(gpoolToPassMul.outChannels != policyOutChannels,name,
      "gpoolToPassMul.outChannels (%d) != %d",gpoolToPassMul.outChannels, policyOutChannels);
  }
}

void PolicyHeadDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(p1Conv);
  f(g1Conv);
  f(p2Conv);
}

int64_t PolicyHeadDesc::getNumParameters() const {
  // empty for older model versions
  return layerParameters(p1Conv,g1Conv,g1BN,gpoolToBiasMul,p1BN,p2Conv,gpoolToPassMul,gpoolToPassBias,gpoolToPassMul2);
}

void PolicyHeadDesc::transformToReduceActivations() {
  foldChannelFactors(p1BN,p1Conv,gpoolToBiasMul);
  foldChannelFactors(g1BN,g1Conv);
}

void PolicyHeadDesc::applyScale8ToReduceActivations() {
  scaleLayersByEighth(g1BN,g1Activation,p1BN,p1Activation,gpoolToPassBias,passActivation);
}

void PolicyHeadDesc::releaseWeights() {
  releaseLayers(p1Conv,g1Conv,g1BN,gpoolToBiasMul,p1BN,p2Conv,gpoolToPassMul,gpoolToPassBias,gpoolToPassMul2);
}

//-----------------------------------------------------------------------------

ValueHeadDesc::ValueHeadDesc() : modelVersion(-1) {}

ValueHeadDesc::ValueHeadDesc(istream& in, int vrsn, bool binaryFloats) {
  in >> name;
  modelVersion = vrsn;

  rejectLayer(in.fail(),name,"value head failed to parse name");

  if(modelVersion >= 17) {
    readReserved(in,name,"value","ABC");
    rejectLayer(in.fail(),name,"model failed to parse unused params");
  }

  v1Conv = ConvLayerDesc(in,binaryFloats);
  v1BN = BatchNormLayerDesc(in,binaryFloats);
  v1Activation = ActivationLayerDesc(in,modelVersion);
  v2Mul = MatMulLayerDesc(in,binaryFloats);
  v2Bias = MatBiasLayerDesc(in,binaryFloats);
  v2Activation = ActivationLayerDesc(in,modelVersion);
  v3Mul = MatMulLayerDesc(in,binaryFloats);
  v3Bias = MatBiasLayerDesc(in,binaryFloats);

  sv3Mul = MatMulLayerDesc(in,binaryFloats);
  sv3Bias = MatBiasLayerDesc(in,binaryFloats);
  vOwnershipConv = ConvLayerDesc(in,binaryFloats);

  rejectLayer(in.fail(),name,"value head istream fail after parsing layers");

  if(v1Conv.outChannels != v1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(": v1Conv.outChannels (%d) != v1BN.numChannels (%d)", v1Conv.outChannels, v1BN.numChannels));

  CHECK_DIMENSIONS(name,v2Mul.inChannels,v1BN.numChannels*3);

  if(v2Mul.outChannels != v2Bias.numChannels)
    throw StringError(
      name +
      Global::strprintf(": v2Mul.outChannels (%d) != v2Bias.numChannels (%d)", v2Mul.outChannels, v2Bias.numChannels));
  if(v2Mul.outChannels != v3Mul.inChannels)
    throw StringError(
      name +
      Global::strprintf(": v2Mul.outChannels (%d) != v3Mul.inChannels (%d)", v2Mul.outChannels, v3Mul.inChannels));
  rejectLayer(v3Mul.outChannels != 3,name,"v3Mul.outChannels (%d) != 3",v3Mul.outChannels);
  rejectLayer(v3Bias.numChannels != 3,name,"v3Bias.numChannels (%d) != 3",v3Bias.numChannels);

  if(sv3Mul.inChannels != v2Mul.outChannels)
    throw StringError(
      name +
      Global::strprintf(": sv3Mul.inChannels (%d) != v2Mul.outChannels (%d)", sv3Mul.inChannels, v2Mul.outChannels));

  if(modelVersion >= 9) {
    rejectLayer(sv3Mul.outChannels != 6,name,"sv3Mul.outChannels (%d) != 6",sv3Mul.outChannels);
    rejectLayer(sv3Bias.numChannels != 6,name,"sv3Bias.numChannels (%d) != 6",sv3Bias.numChannels);
  }
  else if(modelVersion >= 8) {
    rejectLayer(sv3Mul.outChannels != 4,name,"sv3Mul.outChannels (%d) != 4",sv3Mul.outChannels);
    rejectLayer(sv3Bias.numChannels != 4,name,"sv3Bias.numChannels (%d) != 4",sv3Bias.numChannels);
  }
  else if(modelVersion >= 4) {
    rejectLayer(sv3Mul.outChannels != 2,name,"sv3Mul.outChannels (%d) != 2",sv3Mul.outChannels);
    rejectLayer(sv3Bias.numChannels != 2,name,"sv3Bias.numChannels (%d) != 2",sv3Bias.numChannels);
  }
  else {
    rejectLayer(sv3Mul.outChannels != 1,name,"sv3Mul.outChannels (%d) != 1",sv3Mul.outChannels);
    rejectLayer(sv3Bias.numChannels != 1,name,"sv3Bias.numChannels (%d) != 1",sv3Bias.numChannels);
  }

  rejectLayer(vOwnershipConv.inChannels != v1Conv.outChannels,name,
    "vOwnershipConv.outChannels (%d) != v1Conv.outChannels (%d)",vOwnershipConv.inChannels, v1Conv.outChannels);
  rejectLayer(vOwnershipConv.outChannels != 1,name,"vOwnershipConv.outChannels (%d) != 1",vOwnershipConv.outChannels);
}

void ValueHeadDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(v1Conv);
  f(vOwnershipConv);
}

int64_t ValueHeadDesc::getNumParameters() const {
  return layerParameters(v1Conv,v1BN,v2Mul,v2Bias,v3Mul,v3Bias,sv3Mul,sv3Bias,vOwnershipConv);
}

void ValueHeadDesc::transformToReduceActivations() {
  foldChannelFactors(v1BN,v1Conv);
}

void ValueHeadDesc::applyScale8ToReduceActivations() {
  scaleLayersByEighth(v1BN,v1Activation,v2Bias,v2Activation,v3Bias,sv3Bias);
}

void ValueHeadDesc::releaseWeights() {
  releaseLayers(v1Conv,v1BN,v2Mul,v2Bias,v3Mul,v3Bias,sv3Mul,sv3Bias,vOwnershipConv);
}

//-----------------------------------------------------------------------------

ModelPostProcessParams::ModelPostProcessParams() = default;

//-----------------------------------------------------------------------------

void ModelDesc::checkNameValid(const string& name) {
  StringError::raiseIf(name.size() <= 0, "Model name is empty, a nonempty model name is required");
  if(name.size() > 96)
    throw StringError("Model name is too long (" + Global::intToString((int)name.size()) + " chars, max 96): " + name);
  for(char c : name) {
    if(!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'))
      throw StringError("Model name must contain only alphanumeric characters, underscores, and hyphens: " + name);
  }
}

ModelDesc::ArchSummary::ArchSummary()
{}

ModelDesc::ModelDesc() = default;

ModelDesc::ModelDesc(istream& in, const string& sha256_, bool binaryFloats) {
  in >> name;
  sha256 = sha256_;
  in >> modelVersion;
  if(in.fail())
    throw StringError("Model failed to parse name or version. Is this a valid model file? You probably specified the wrong file.");

  checkNameValid(name);

  if(modelVersion < 0)
    throw StringError("This neural net has an invalid version, you probably specified the wrong file. Supposed model version: " + Global::intToString(modelVersion));
  if(modelVersion < 3)
    throw StringError("This neural net is from an extremely old version of KataGo and is no longer supported by the engine. Model version: " + Global::intToString(modelVersion));
  if(modelVersion > NNModelVersion::latestModelVersionImplemented)
    throw StringError("This neural net requires a newer KataGo version. Obtain a newer KataGo at https://github.com/lightvector/KataGo. Model version: " + Global::intToString(modelVersion));

  readLayerFields(in,name,"model failed to parse numInputChannels",numInputChannels);
  rejectLayer(numInputChannels <= 0,name,"model numInputChannels must be positive");

  readLayerFields(in,name,"model failed to parse numInputGlobalChannels",numInputGlobalChannels);
  rejectLayer(numInputGlobalChannels <= 0,name,"model numInputGlobalChannels must be positive");

  if(modelVersion >= 13) {
    in >> postProcessParams.tdScoreMultiplier;
    rejectLayer(in.fail(),name,"model failed to parse tdScoreMultiplier");
    if(!(postProcessParams.tdScoreMultiplier > 0) || !isfinite(postProcessParams.tdScoreMultiplier))
      throw StringError(name + ": model tdScoreMultiplier must be positive");
    in >> postProcessParams.scoreMeanMultiplier;
    rejectLayer(in.fail(),name,"model failed to parse scoreMeanMultiplier");
    if(!(postProcessParams.scoreMeanMultiplier > 0) || !isfinite(postProcessParams.scoreMeanMultiplier))
      throw StringError(name + ": model scoreMeanMultiplier must be positive");
    in >> postProcessParams.scoreStdevMultiplier;
    rejectLayer(in.fail(),name,"model failed to parse scoreStdevMultiplier");
    if(!(postProcessParams.scoreStdevMultiplier > 0) || !isfinite(postProcessParams.scoreStdevMultiplier))
      throw StringError(name + ": model scoreStdevMultiplier must be positive");
    in >> postProcessParams.leadMultiplier;
    rejectLayer(in.fail(),name,"model failed to parse leadMultiplier");
    if(!(postProcessParams.leadMultiplier > 0) || !isfinite(postProcessParams.leadMultiplier))
      throw StringError(name + ": model leadMultiplier must be positive");
    in >> postProcessParams.varianceTimeMultiplier;
    rejectLayer(in.fail(),name,"model failed to parse varianceTimeMultiplier");
    if(!(postProcessParams.varianceTimeMultiplier > 0) || !isfinite(postProcessParams.varianceTimeMultiplier))
      throw StringError(name + ": model varianceTimeMultiplier must be positive");
    in >> postProcessParams.shorttermValueErrorMultiplier;
    rejectLayer(in.fail(),name,"model failed to parse shorttermValueErrorMultiplier");
    if(!(postProcessParams.shorttermValueErrorMultiplier > 0) || !isfinite(postProcessParams.shorttermValueErrorMultiplier))
      throw StringError(name + ": model shorttermValueErrorMultiplier must be positive");
    in >> postProcessParams.shorttermScoreErrorMultiplier;
    rejectLayer(in.fail(),name,"model failed to parse shorttermScoreErrorMultiplier");
    if(!(postProcessParams.shorttermScoreErrorMultiplier > 0) || !isfinite(postProcessParams.shorttermScoreErrorMultiplier))
      throw StringError(name + ": model shorttermScoreErrorMultiplier must be positive");
  }
  else {
    postProcessParams = ModelPostProcessParams();
  }

  if(modelVersion >= 15) {
    readLayerFields(in,name,"model failed to parse metaEncoderVersion",metaEncoderVersion);
    if(metaEncoderVersion < 0)
      throw StringError(name + ": model metaEncoderVersion unexpected value: " + Global::intToString(metaEncoderVersion));
    if(metaEncoderVersion > 1)
      throw StringError(
        name + ": model metaEncoderVersion not implemented, you may need a newer KataGo version, value was: " +
        Global::intToString(metaEncoderVersion)
      );
    numInputMetaChannels = NNModelVersion::getNumInputMetaChannels(metaEncoderVersion);
    if(metaEncoderVersion > 0 && numInputMetaChannels != SGFMetadata::METADATA_INPUT_NUM_CHANNELS) {
      throw StringError(
        name + Global::strprintf(
          ": numInputMetaChannels (%d) != METADATA_INPUT_NUM_CHANNELS (%d)",
          numInputMetaChannels,
          SGFMetadata::METADATA_INPUT_NUM_CHANNELS));
    }

    //Whether the model expects pass-alive area features computed as if suicide were always legal.
    int preferPassAliveInt = 0;
    in >> preferPassAliveInt;
    if(preferPassAliveInt == 0)
      preferPassAliveUnderSuicideRules = false;
    else if(preferPassAliveInt == 1)
      preferPassAliveUnderSuicideRules = true;
    else
      throw StringError(name + ": model preferPassAliveUnderSuicideRules unexpected value: " + Global::intToString(preferPassAliveInt));
    rejectLayer(in.fail(),name,"model failed to parse preferPassAliveUnderSuicideRules");

    //Whether the model expects territory scoring with no seki tax to exclude points adjacent to atari (rules v3).
    int preferExcludeTerritoryAdjAtariInt = 0;
    in >> preferExcludeTerritoryAdjAtariInt;
    if(preferExcludeTerritoryAdjAtariInt == 0)
      preferExcludeTerritoryAdjacentToAtari = false;
    else if(preferExcludeTerritoryAdjAtariInt == 1)
      preferExcludeTerritoryAdjacentToAtari = true;
    else
      throw StringError(name + ": model preferExcludeTerritoryAdjacentToAtari unexpected value: " + Global::intToString(preferExcludeTerritoryAdjAtariInt));
    rejectLayer(in.fail(),name,"model failed to parse preferExcludeTerritoryAdjacentToAtari");

    //Spare slots for future model options. Claiming one means updating everything else that has to
    //carry the option alongside the model: export_model_pytorch.py writes this same slot layout,
    //and the ONNX metadata block needs a matching required "katago." key in onnxmodelbuilder.cpp
    //plus a row in docs/ONNX_Model_Files.md. A .onnx model has no header to parse, so an option
    //left out of that block reads as its default instead of failing the way a spare slot does here.
    readReserved(in,name,"model","DEFGH");
    rejectLayer(in.fail(),name,"model failed to parse unused params");
  }
  else {
    metaEncoderVersion = 0;
    numInputMetaChannels = 0;
    preferPassAliveUnderSuicideRules = false;
    preferExcludeTerritoryAdjacentToAtari = false;
  }

  trunk = TrunkDesc(in, modelVersion, binaryFloats, metaEncoderVersion);
  policyHead = PolicyHeadDesc(in, modelVersion, binaryFloats);
  valueHead = ValueHeadDesc(in, modelVersion, binaryFloats);

  numPolicyChannels = policyHead.policyOutChannels;
  numValueChannels = valueHead.v3Mul.outChannels;
  numScoreValueChannels = valueHead.sv3Mul.outChannels;
  numOwnershipChannels = valueHead.vOwnershipConv.outChannels;

  rejectLayer(in.fail(),name,"model desc istream fail after parsing model");

  CHECK_DIMENSIONS(name,numInputChannels,trunk.initialConv.inChannels);
  rejectLayer(numInputGlobalChannels != trunk.initialMatMul.inChannels,name,
    "numInputChannels (%d) != trunk.initialMatMul.inChannels (%d)",numInputGlobalChannels, trunk.initialMatMul.inChannels);

  CHECK_DIMENSIONS(name,trunk.trunkNumChannels,policyHead.p1Conv.inChannels);
  CHECK_DIMENSIONS(name,trunk.trunkNumChannels,policyHead.g1Conv.inChannels);
  CHECK_DIMENSIONS(name,trunk.trunkNumChannels,valueHead.v1Conv.inChannels);
}

#undef CHECK_DIMENSIONS

void ModelDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  trunk.iterConvLayers(f);
  policyHead.iterConvLayers(f);
  valueHead.iterConvLayers(f);
}

int ModelDesc::maxConvChannels(int convXSize, int convYSize) const {
  int c = 0;
  auto f = [&c,convXSize,convYSize](const ConvLayerDesc& desc) noexcept {
    if(desc.convXSize == convXSize && desc.convYSize == convYSize) {
      if(desc.inChannels > c)
        c = desc.inChannels;
      if(desc.outChannels > c)
        c = desc.outChannels;
    }
  };
  iterConvLayers(f);
  return c;
}

static void iterTransformerBlocksRecursive(
  const std::vector<std::pair<int, unique_ptr_void>>& blocks,
  const std::function<void(const TransformerAttentionDesc*)>& fAttention,
  const std::function<void(const TransformerFFNDesc*)>& fFFN
) {
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND)
      fAttention((const TransformerAttentionDesc*)blocks[i].second.get());
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND)
      fFFN((const TransformerFFNDesc*)blocks[i].second.get());
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND)
      iterTransformerBlocksRecursive(
        ((const NestedBottleneckResidualBlockDesc*)blocks[i].second.get())->blocks, fAttention, fFFN);
  }
}

int ModelDesc::maxChannelsPerPosition(bool fusedProjections) const {
  int c = trunk.trunkNumChannels;
  iterConvLayers([&c](const ConvLayerDesc& desc) noexcept {
    c = std::max(c, std::max(desc.inChannels, desc.outChannels));
  });
  iterTransformerBlocksRecursive(
    trunk.blocks,
    [&c,fusedProjections](const TransformerAttentionDesc* desc) noexcept {
      if(fusedProjections)
        c = std::max(c, desc->qProj.outChannels + desc->kProj.outChannels + desc->vProj.outChannels);
      c = std::max(c, desc->qProj.outChannels);
      c = std::max(c, desc->kProj.outChannels);
      c = std::max(c, desc->vProj.outChannels);
      c = std::max(c, desc->outProj.inChannels);
      c = std::max(c, desc->numHeads * std::max(desc->qHeadDim, desc->vHeadDim));
    },
    [&c,fusedProjections](const TransformerFFNDesc* desc) noexcept {
      c = std::max(c, desc->numChannels);
      c = std::max(c, desc->ffnChannels);
      if(fusedProjections && desc->useSwiGLU)
        c = std::max(c, 2 * desc->ffnChannels);
    }
  );
  return c;
}

int ModelDesc::maxAttentionHeads() const {
  int h = 0;
  iterTransformerBlocksRecursive(
    trunk.blocks,
    [&h](const TransformerAttentionDesc* desc) noexcept { h = std::max(h, desc->numHeads); },
    [](const TransformerFFNDesc*) noexcept {}
  );
  return h;
}

void ModelDesc::checkMaxBatchSizeFits(
  const string& backendName, const string& tensorDescription,
  int maxBatchSize, int64_t eltsPerBatchRow, int64_t maxElements
) {
  if(eltsPerBatchRow <= 0 || (int64_t)maxBatchSize * eltsPerBatchRow <= maxElements)
    return;
  const int64_t largestBatchSize = maxElements / eltsPerBatchRow;
  throw StringError(
    backendName + " backend: nnMaxBatchSize is " + Global::intToString(maxBatchSize) +
    ", but at most " + Global::int64ToString(largestBatchSize) + " is supported for this neural net at this board size (" +
    tensorDescription + " would exceed " + Global::int64ToString(maxElements) + " elements). Lower nnMaxBatchSize.");
}

double ModelDesc::getTrunkSpatialConvDepth() const {
  return archSummary.present ? archSummary.trunkSpatialConvDepth : trunk.getSpatialConvDepth();
}

int64_t ModelDesc::getNumParameters() const {
  if(archSummary.present)
    return archSummary.numParameters;
  return trunk.getNumParameters() + policyHead.getNumParameters() + valueHead.getNumParameters();
}

bool ModelDesc::hasAnyNestedBottleneckBlocks() const {
  if(archSummary.present)
    return archSummary.hasAnyNestedBottleneckBlocks;
  for(size_t i = 0; i < trunk.blocks.size(); i++) {
    if(trunk.blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND)
      return true;
  }
  return false;
}

string ModelDesc::getShortInfoString() const {
  bool isTransformer = hasAnyTransformerBlocks();
  bool isNbt = hasAnyNestedBottleneckBlocks();
  string kind;
  if(isNbt)
    kind = isTransformer ? "nbt transformer" : "nbt convnet";
  else
    kind = isTransformer ? "transformer" : "convnet";
  return kind + ", " + Global::int64ToString(getNumParameters()) + " params";
}

void ModelDesc::transformToReduceActivations() {
  trunk.transformToReduceActivations();
  policyHead.transformToReduceActivations();
  valueHead.transformToReduceActivations();
}

static bool blocksContainTransformerRecursive(const std::vector<std::pair<int, unique_ptr_void>>& blocks) {
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND ||
       blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND)
      return true;
    if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      if(blocksContainTransformerRecursive(desc->blocks))
        return true;
    }
  }
  return false;
}

bool NestedBottleneckResidualBlockDesc::hasAnyTransformerBlocks() const {
  return blocksContainTransformerRecursive(blocks);
}
bool TrunkDesc::hasAnyTransformerBlocks() const {
  return blocksContainTransformerRecursive(blocks);
}
bool ModelDesc::hasAnyTransformerBlocks() const {
  return archSummary.present ? archSummary.hasAnyTransformerBlocks : trunk.hasAnyTransformerBlocks();
}

bool ModelDesc::canApplyScale8ToReduceActivations() const {
  // Scale8 scales the entire net's activations by 1/8 and compensates with MISH_SCALE8.
  // This is unsafe when:
  // - Non-standard trunk norm (RMSNorm is scale-invariant, so it would undo the 1/8 scaling)
  // - SiLU activation anywhere (no SiLU_SCALE8 variant exists)
  // - Any transformer blocks (their internal RMSNorm would undo the scaling)
  if(trunk.trunkNormKind != TRUNK_NORM_KIND_STANDARD)
    return false;
  if(trunk.trunkTipActivation.activation == ACTIVATION_SILU)
    return false;
  if(blocksContainTransformerRecursive(trunk.blocks))
    return false;
  return true;
}

bool ModelDesc::applyScale8ToReduceActivations() {
  if(!canApplyScale8ToReduceActivations())
    return false;

  scaleLayersByEighth(trunk,policyHead,valueHead);

  postProcessParams.outputScaleMultiplier *= 8.0f;
  return true;
}

void ModelDesc::releaseWeights() {
  releaseLayers(trunk,policyHead,valueHead);
}

struct NonCopyingStreamBuf : public std::streambuf
{
  NonCopyingStreamBuf(string& str) {
    char* s = &str[0];
    size_t n = str.size();
    setg(s, s, s + n);
  }
};

void ModelDesc::loadFromFileMaybeGZipped(const string& fileName, ModelDesc& descBuf, const string& expectedSha256) {
  try {
    string lower = Global::toLower(fileName);
    if(Global::isSuffix(lower,".onnx") || Global::isSuffix(lower,".onnx.gz"))
      throw StringError(
        "Only the TensorRT and ONNX backends can load .onnx model files, KataGo normally requires a .bin.gz model."
      );
    //Read model file with no compression if it's directly named .txt or .bin
    if(Global::isSuffix(lower,".txt")) {
      bool binaryFloats = false;
      string uncompressed;
      string sha256Buf;
      FileUtils::loadFileIntoString(fileName,expectedSha256,uncompressed,&sha256Buf);
      NonCopyingStreamBuf uncompressedStreamBuf(uncompressed);
      std::istream uncompressedIn(&uncompressedStreamBuf);
      descBuf = ModelDesc(uncompressedIn,sha256Buf,binaryFloats);
    }
    else if(Global::isSuffix(lower,".bin")) {
      bool binaryFloats = true;
      string uncompressed;
      string sha256Buf;
      FileUtils::loadFileIntoString(fileName,expectedSha256,uncompressed,&sha256Buf);
      NonCopyingStreamBuf uncompressedStreamBuf(uncompressed);
      std::istream uncompressedIn(&uncompressedStreamBuf);
      descBuf = ModelDesc(uncompressedIn,sha256Buf,binaryFloats);
    }
    else if(Global::isSuffix(lower,".txt.gz") || Global::isSuffix(lower,".bin.gz") || Global::isSuffix(lower,".gz")) {
      string uncompressed;
      string sha256Buf;
      FileUtils::uncompressAndLoadFileIntoString(fileName,expectedSha256,uncompressed,&sha256Buf);

      bool binaryFloats = !Global::isSuffix(lower,".txt.gz");
      try {
        //Now, initialize an istream to read from the string
        NonCopyingStreamBuf uncompressedStreamBuf(uncompressed);
        std::istream uncompressedIn(&uncompressedStreamBuf);
        //And read in the model desc
        descBuf = ModelDesc(uncompressedIn,sha256Buf,binaryFloats);
      }
      catch(const StringError& e) {
        //On failure, try again to read as a .txt.gz file if the extension was ambiguous
        bool tryAgain = binaryFloats && !Global::isSuffix(lower,".bin.gz");
        if(!tryAgain)
          throw;
        else {
          binaryFloats = false;
          try {
            NonCopyingStreamBuf uncompressedStreamBuf(uncompressed);
            std::istream uncompressedIn(&uncompressedStreamBuf);
            descBuf = ModelDesc(uncompressedIn,sha256Buf,binaryFloats);
          }
          catch(const StringError& e2) {
            throw StringError(string("Could neither parse .gz model as .txt.gz model nor as .bin.gz model, errors were:\n") + e2.what() + "\n" + e.what());
          }
        }
      }
    }
    else {
      throw StringError("Model file should end with .txt, .bin, .txt.gz, .bin.gz, or possibly just .gz. (If it doesn't have one of these extensions already, it's probably the wrong file, renaming will probably NOT help).");
    }

    descBuf.transformToReduceActivations();
  }
  catch(const StringError& e) {
    throw StringError("Error loading or parsing model file " + fileName + ": " + e.what());
  }
}

Rules ModelDesc::getSupportedRules(const Rules& desiredRules, bool& supported) const {
  Rules rules = desiredRules;
  supported = true;
  if(modelVersion <= 6) {
    if(rules.koRule == Rules::KO_SIMPLE || rules.koRule == Rules::KO_SPIGHT) {
      rules.koRule = Rules::KO_SITUATIONAL;
      supported = false;
    }
    if(rules.scoringRule == Rules::SCORING_TERRITORY) {
      rules.scoringRule = Rules::SCORING_AREA;
      supported = false;
    }
    if(rules.taxRule != Rules::TAX_NONE) {
      rules.taxRule = Rules::TAX_NONE;
      supported = false;
    }
    if(rules.hasButton) {
      rules.hasButton = false;
      supported = false;
    }
  }
  else {
    if(rules.koRule == Rules::KO_SPIGHT) {
      rules.koRule = Rules::KO_SITUATIONAL;
      supported = false;
    }
    if(rules.hasButton && rules.scoringRule != Rules::SCORING_AREA) {
      rules.hasButton = false;
      supported = false;
    }
  }

  return rules;
}
