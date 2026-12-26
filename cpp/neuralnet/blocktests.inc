// The layer test entry points are the same across the native backends.
// Each backend chooses its own memory layout, precision and mask handling.
bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16, bool useNHWC,
  const std::vector<float>& input, const std::vector<float>& mask, std::vector<float>& output
) {
  return evaluateTestBlock<ResidualBlock>(desc,batchSize,nnXLen,nnYLen,useFP16,useNHWC,input,mask,output);
}

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16, bool useNHWC,
  const std::vector<float>& input, const std::vector<float>& mask, std::vector<float>& output
) {
  return evaluateTestBlock<GlobalPoolingResidualBlock>(desc,batchSize,nnXLen,nnYLen,useFP16,useNHWC,input,mask,output);
}
