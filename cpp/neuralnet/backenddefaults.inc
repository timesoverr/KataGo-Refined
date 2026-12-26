// Include at the end of each backend, after all opaque handle types are complete.
// CUDA/ROCm need specialized warmup and graph-safe allocation. ONNX may select
// a runtime provider, and CPU and Metal have distinct batch scheduling policies.
void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}

void NeuralNet::freeComputeHandle(ComputeHandle* handle) {
  delete handle;
}

#if !defined(USE_CUDA_BACKEND) && !defined(USE_ROCM_BACKEND)
bool NeuralNet::setIsWarmup(const ComputeHandle*, bool) {
  return false;
}

NeuralNet::WarmupConfig NeuralNet::getWarmupConfig(const ComputeHandle*) {
  return WarmupConfig();
}

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  return new InputBuffers(loadedModel, maxBatchSize, nnXLen, nnYLen);
}

void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) {
  delete inputBuffers;
}
#endif

#ifndef USE_ONNX_BACKEND
std::string NeuralNet::getRuntimeBackendDetail(ConfigParser&) {
  return std::string();
}
#endif

#if defined(USE_CUDA_BACKEND) || defined(USE_ROCM_BACKEND) || defined(USE_TENSORRT_BACKEND) || defined(USE_OPENCL_BACKEND)
NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser&) {
  return NeuralNet::BatchPolicy::Dynamic;
}
#endif

#if defined(USE_CUDA_BACKEND) || defined(USE_ROCM_BACKEND) || defined(USE_TENSORRT_BACKEND)
int NeuralNet::getNumEffectiveDevices(ConfigParser&, const std::vector<int>& gpuIdxByServerThread) {
  // -1 (no device configured) selects device 0 in createComputeHandle.
  std::set<int> distinctDevices;
  for(int gpuIdx : gpuIdxByServerThread)
    distinctDevices.insert(gpuIdx == -1 ? 0 : gpuIdx);
  return std::max(1, (int)distinctDevices.size());
}
#endif
