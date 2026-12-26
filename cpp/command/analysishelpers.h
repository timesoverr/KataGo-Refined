#ifndef COMMAND_ANALYSISHELPERS_H_
#define COMMAND_ANALYSISHELPERS_H_

#include "../neuralnet/nneval.h"
#include "../external/nlohmann_json/json.hpp"

// Shared by GTP and the JSON analysis engine. Each protocol validates its
// own arguments before applying a move restriction.
namespace AnalysisIO {
  inline void applyLimits(std::vector<int>& limits, bool allow, const std::vector<Loc>& moves, int depth) {
    if(allow)
      limits.assign(Board::MAX_ARR_SIZE,depth);
    else
      limits.resize(Board::MAX_ARR_SIZE);
    for(Loc loc: moves)
      limits[loc] = allow ? 0 : depth;
  }

  inline nlohmann::json models(const NNEvaluator* main, const NNEvaluator* human) {
    auto result = nlohmann::json::array();
    for(const auto* model: {main,human}) {
      if(model == nullptr)
        continue;
      result.push_back({
        {"name",model->getModelName()},
        {"internalName",model->getInternalModelName()},
        {"maxBatchSize",model->getMaxBatchSize()},
        {"usesHumanSLProfile",model->requiresSGFMetadata()},
        {"version",model->getModelVersion()},
        {"usingFP16",model->getUsingFP16Mode().toString()},
      });
    }
    return result;
  }
}

#endif
