#ifndef NEURALNET_NNOUTPUTBATCH_H_
#define NEURALNET_NNOUTPUTBATCH_H_

#include "../core/test.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nninputs.h"

#include <algorithm>
#include <cassert>

// Backends return raw logits from the point of view of the player to move.
// Inverse symmetry and policy optimism belong here. Softmax, scaling, perspective
// conversion and the cache key are handled later by NNEvaluator.
namespace NNOutputBatch {
  inline void copyScore(NNOutput& out, const float* score, int version, size_t channels) {
    if(version < 3)
      ASSERT_UNREACHABLE;
    assert(channels == (version >= 9 ? 6 : version >= 8 ? 4 : version >= 4 ? 2 : 1));
    (void)channels;
    out.whiteScoreMean = score[0];
    // V3 has no second moment, and models before V8 have no lead head.
    out.whiteScoreMeanSq = version >= 4 ? score[1] : out.whiteScoreMean * out.whiteScoreMean;
    out.whiteLead = version >= 8 ? score[2] : out.whiteScoreMean;
    out.varTimeLeft = version >= 8 ? score[3] : 0.0f;
    out.shorttermWinlossError = version >= 9 ? score[4] : 0.0f;
    out.shorttermScoreError = version >= 9 ? score[5] : 0.0f;
  }

  inline void checkPolicyChannels(int version, int channels) {
    if(version >= 17)
      testAssert(channels == 2 || channels == 4);
    else
      testAssert(channels == (version >= 16 ? 4 : version >= 12 ? 2 : 1));
  }

  enum class Layout { NCHW, NHWC };

  // Unpadded host tensors are FP32 even for half-precision device backends.
  // Keep counts and byte sizes tied to the same dimensions at allocation,
  // copy and decode time. Device-specific padded or half buffers stay separate.
  struct TensorSize {
    size_t row;
    size_t total;
    size_t rowBytes() const { return row * sizeof(float); }
    size_t bytes() const { return total * sizeof(float); }
  };

  struct Shape {
    int maxBatchSize;
    TensorSize maskShape, spatialShape, globalShape, metaShape;
    TensorSize passShape, policyShape, valueShape, scoreShape, ownerShape;

   protected:
    void initShape(const ModelDesc& m, int batch, int xLen, int yLen) {
      testAssert(NNModelVersion::getNumSpatialFeatures(m.modelVersion) == m.numInputChannels);
      testAssert(NNModelVersion::getNumGlobalFeatures(m.modelVersion) == m.numInputGlobalChannels);
      if(m.numInputMetaChannels > 0)
        testAssert(SGFMetadata::METADATA_INPUT_NUM_CHANNELS == m.numInputMetaChannels);
      maxBatchSize = batch;
      auto tensor = [batch](size_t count) { return TensorSize{count,count*(size_t)batch}; };
      const size_t area = (size_t)xLen*yLen;
      maskShape = tensor(area);
      spatialShape = tensor(area*m.numInputChannels);
      globalShape = tensor(m.numInputGlobalChannels);
      metaShape = tensor(m.numInputMetaChannels);
      passShape = tensor(m.numPolicyChannels);
      policyShape = tensor(area*m.numPolicyChannels);
      valueShape = tensor(m.numValueChannels);
      scoreShape = tensor(m.numScoreValueChannels);
      ownerShape = tensor(area*m.numOwnershipChannels);
    }
  };

  struct Features {
    float* spatial;
    float* global;
    float* meta;
    float* mask; // Optional explicit NCHW board mask for graph runtimes.
  };

  inline void pack(
    const Shape& shape, Features dst, NNResultBuf* const* inputs, int rows,
    int xLen, int yLen, int channels, bool nhwc
  ) {
    assert(rows <= shape.maxBatchSize && (!dst.mask || !nhwc));
    for(int i = 0; i<rows; i++) {
      const auto& row = *inputs[i];
      std::copy_n(row.rowGlobalBuf.data(),shape.globalShape.row,dst.global + i*shape.globalShape.row);
      testAssert(row.hasRowMeta == (shape.metaShape.row > 0));
      if(row.hasRowMeta) {
        testAssert(row.rowMetaBuf.data() != nullptr && dst.meta != nullptr);
        std::copy_n(row.rowMetaBuf.data(),shape.metaShape.row,dst.meta + i*shape.metaShape.row);
      }
      float* plane = dst.spatial + i*shape.spatialShape.row;
      SymmetryHelpers::copyInputsWithSymmetry(row.rowSpatialBuf.data(),plane,1,yLen,xLen,channels,nhwc,row.symmetry);
      if(dst.mask != nullptr)
        std::copy_n(plane,shape.maskShape.row,dst.mask + i*shape.maskShape.row);
    }
  }

  // Non-owning views of contiguous, unpadded host results. The layout only
  // affects the spatial policy tensor. Pass logits are separate in both cases.
  struct Heads {
    const float* policy;
    const float* pass;
    const float* value;
    const float* score;
    const float* ownership;
  };

  inline void decode(
    const Heads& heads, int version, int policyChannels, int valueChannels, int scoreChannels,
    Layout layout, int xLen, int yLen, int batchSize, NNResultBuf* const* inputs,
    const std::vector<NNOutput*>& outputs
  ) {
    assert(outputs.size() == static_cast<size_t>(batchSize));
    assert(valueChannels == 3);
    const int area = xLen * yLen;
    const bool mix = policyChannels == 2 || (policyChannels == 4 && version >= 16);
    assert(mix || policyChannels == 1);
    const int pointStride = layout == Layout::NHWC ? policyChannels : 1;
    const int channelStride = layout == Layout::NHWC ? 1 : area;
    float mixed[NNPos::MAX_NN_POLICY_SIZE];

    for(int row = 0; row<batchSize; row++) {
      NNOutput& out = *outputs[row];
      assert(out.nnXLen == xLen && out.nnYLen == yLen);
      const int symmetry = inputs[row]->symmetry;
      const size_t policyOffset = (size_t)row * policyChannels;
      const float* policy = heads.policy + policyOffset * area;
      const float* pass = heads.pass + policyOffset;
      float passLogit = pass[0];
      if(mix) {
        const float optimism = (float)inputs[row]->policyOptimism;
        for(int i = 0; i<area; i++) {
          const float p = policy[i*pointStride];
          const float pOpt = policy[i*pointStride + channelStride];
          mixed[i] = p + (pOpt-p) * optimism;
        }
        policy = mixed;
        passLogit += (pass[1] - pass[0]) * optimism;
      }
      SymmetryHelpers::copyOutputsWithSymmetry(policy,out.policyProbs,1,yLen,xLen,symmetry);
      out.policyProbs[area] = passLogit;

      const float* value = heads.value + (size_t)row * valueChannels;
      out.whiteWinProb = value[0];
      out.whiteLossProb = value[1];
      out.whiteNoResultProb = value[2];
      if(out.whiteOwnerMap != nullptr)
        SymmetryHelpers::copyOutputsWithSymmetry(heads.ownership + (size_t)row*area,out.whiteOwnerMap,1,yLen,xLen,symmetry);
      copyScore(out,heads.score + (size_t)row*scoreChannels,version,scoreChannels);
    }
  }
}

#endif
