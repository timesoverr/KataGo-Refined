// Model lifetime shared by the CUDA, ROCm, OpenCL and Eigen backends.
// Eigen keeps the original FP32 scale. GPU backends retain the model-specific scale check.
struct LoadedModel {
  ModelDesc modelDesc;

  LoadedModel(const std::string& fileName, const std::string& expectedSha256) {
    ModelDesc::loadFromFileMaybeGZipped(fileName,modelDesc,expectedSha256);
#ifndef USE_EIGEN_BACKEND
    modelDesc.applyScale8ToReduceActivations();
#endif
  }

  KATAGO_DISABLE_COPY(LoadedModel);
};

LoadedModel* NeuralNet::loadModelFile(const std::string& file, const std::string& expectedSha256) {
  return new LoadedModel(file,expectedSha256);
}

void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) {
  delete loadedModel;
}

const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) {
  return loadedModel->modelDesc;
}
