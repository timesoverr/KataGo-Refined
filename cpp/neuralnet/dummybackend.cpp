#include "../neuralnet/nninterface.h"
#include "../neuralnet/nninputs.h"

using namespace std;

// Global callbacks are valid even in builds without a neural network.
void NeuralNet::globalInitialize() {}
void NeuralNet::globalCleanup() {}

ComputeContext* NeuralNet::createComputeContext(
  const std::vector<int>&, Logger*, int, int, const string&, enabled_t, const LoadedModel*, ConfigParser&
) {
  throw StringError("Dummy neural net backend: NeuralNet::createComputeContext unimplemented");
}
void NeuralNet::freeComputeContext(ComputeContext*) {
  throw StringError("Dummy neural net backend: NeuralNet::freeComputeContext unimplemented");
}

LoadedModel* NeuralNet::loadModelFile(const string&, const string&) {
  throw StringError("Dummy neural net backend: NeuralNet::loadModelFile unimplemented");
}

void NeuralNet::freeLoadedModel(LoadedModel*) {
  throw StringError("Dummy neural net backend: NeuralNet::freeLoadedModel unimplemented");
}

const ModelDesc& NeuralNet::getModelDesc(const LoadedModel*) {
  throw StringError("Dummy neural net backend: NeuralNet::getModelDesc unimplemented");
}

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext*, const LoadedModel*, Logger*, int, bool, bool, int, int
) {
  throw StringError("Dummy neural net backend: NeuralNet::createLocalGpuHandle unimplemented");
}

void NeuralNet::freeComputeHandle(ComputeHandle* gpuHandle) {
  StringError::raiseIf(gpuHandle != NULL, "Dummy neural net backend: NeuralNet::freeLocalGpuHandle unimplemented");
}

bool NeuralNet::isUsingFP16(const ComputeHandle*) {
  return false;
}

bool NeuralNet::setIsWarmup(const ComputeHandle*, bool) {
  return false;
}

NeuralNet::WarmupConfig NeuralNet::getWarmupConfig(const ComputeHandle*) {
  return WarmupConfig();
}

void NeuralNet::printDevices() {
}

std::string NeuralNet::getRuntimeBackendDetail(ConfigParser&) {
  return std::string();
}

NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser&) {
  return NeuralNet::BatchPolicy::Dynamic;
}

int NeuralNet::getNumEffectiveDevices(ConfigParser&, const std::vector<int>& gpuIdxByServerThread) {
  std::set<int> distinctDevices(gpuIdxByServerThread.begin(), gpuIdxByServerThread.end());
  return std::max(1, (int)distinctDevices.size());
}

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel*, int, int, int) {
  throw StringError("Dummy neural net backend: NeuralNet::createInputBuffers unimplemented");
}

void NeuralNet::freeInputBuffers(InputBuffers* buffers) {
  StringError::raiseIf(buffers != NULL, "Dummy neural net backend: NeuralNet::freeInputBuffers unimplemented");
}

void NeuralNet::getOutput(
  ComputeHandle*, InputBuffers*, int, NNResultBuf**, vector<NNOutput*>&
) {
  throw StringError("Dummy neural net backend: NeuralNet::getOutput unimplemented");
}

#include "../neuralnet/unsupportedlayertests.inc"
