#include "../search/searchparams.h"

#include <type_traits>

#include "../core/sha2.h"
#include "../external/nlohmann_json/json.hpp"

using nlohmann::json;

SearchParams::SearchParams() = default;
SearchParams::~SearchParams() = default;

bool SearchParams::operator==(const SearchParams& other) const {
#define KG_SEARCH_FIELD(type, name, init, key) if(!(name == other.name)) return false;
#include "searchparams.inc"
#undef KG_SEARCH_FIELD
  return true;
}

bool SearchParams::operator!=(const SearchParams& other) const {
  return !(*this == other);
}


// Keep test presets independent of later changes to the recommended defaults.
static SearchParams baseSearchPreset() {
  SearchParams params;
  params.staticScoreUtilityFactor = 0.1;
  params.dynamicScoreUtilityFactor = 0.3;
  params.dynamicScoreCenterZeroWeight = 0.2;
  params.dynamicScoreCenterScale = 0.75;
  params.cpuctExploration = 0.9;
  params.cpuctExplorationLog = 0.4;
  params.rootFpuReductionMax = 0.1;
  params.rootPolicyTemperatureEarly = 1.2;
  params.rootPolicyTemperature = 1.1;
  params.useLcbForSelection = true;
  params.lcbStdevs = 5;
  params.minVisitPropForLCB = 0.15;
  params.rootEndingBonusPoints = 0.5;
  params.rootPruneUselessMoves = true;
  params.conservativePass = true;
  params.useNonBuggyLcb = true;
  return params;
}

static SearchParams graphSearchPreset() {
  SearchParams params = baseSearchPreset();
  params.useGraphSearch = true;
  params.fpuParentWeightByVisitedPolicy = true;
  params.valueWeightExponent = 0.25;
  params.useNoisePruning = true;
  params.useUncertainty = true;
  params.uncertaintyCoeff = 0.25;
  params.uncertaintyExponent = 1.0;
  params.uncertaintyMaxWeight = 8.0;
  params.cpuctUtilityStdevPrior = 0.40;
  params.cpuctUtilityStdevPriorWeight = 2.0;
  params.cpuctUtilityStdevScale = 0.85;
  params.fillDameBeforePass = true;
  params.subtreeValueBiasFactor = 0.45;
  params.subtreeValueBiasFreeProp = 0.8;
  params.subtreeValueBiasWeightExponent = 0.85;
  return params;
}

SearchParams SearchParams::forTestsV1() { return baseSearchPreset(); }
SearchParams SearchParams::forTestsV2() { return graphSearchPreset(); }

SearchParams SearchParams::basicDecentParams() {
  SearchParams params = graphSearchPreset();
  params.cpuctExploration = 1.0;
  params.cpuctExplorationLog = 0.45;
  params.rootPolicyTemperatureEarly = 1.0;
  params.rootPolicyTemperature = 1.0;
  params.minVisitPropForLCB = 0.20;
  params.enablePassingHacks = true;
  return params;
}

void SearchParams::failIfParamsDifferOnUnchangeableParameter(const SearchParams& initial, const SearchParams& dynamic) {
  if(dynamic.nodeTableShardsPowerOfTwo != initial.nodeTableShardsPowerOfTwo) {
    throw StringError("Cannot change nodeTableShardsPowerOfTwo after initialization");
  }

  // Analysis engine shares eval cache across multiple analysis threads, so changing/overriding it is awkward.
  StringError::raiseIf(dynamic.useEvalCache != initial.useEvalCache, "Cannot change useEvalCache after initialization");
  if(dynamic.evalCacheMinVisits != initial.evalCacheMinVisits) {
    throw StringError("Cannot change evalCacheMinVisits after initialization");
  }
}

// The text format uses the actual member name, while the JSON protocol
// may expose an alias or omit a field. Human profiles have their own format.
template<class Visitor>
static void visitParams(const SearchParams& params, Visitor visit) {
#define KG_SEARCH_FIELD(type, name, init, key) visit(#name,key,params.name);
#include "searchparams.inc"
#undef KG_SEARCH_FIELD
}

json SearchParams::changeableParametersToJson() const {
  json ret;
  visitParams(*this,[&](const char*, const char* key, const auto& value) {
    if(key == nullptr)
      return;
    using T = std::decay_t<decltype(value)>;
    if constexpr(std::is_same_v<T,Player>)
      ret[key] = PlayerIO::playerToStringShort(value);
    else if constexpr(std::is_same_v<T,enabled_t>)
      ret[key] = value.toString();
    else if constexpr(!std::is_same_v<T,SGFMetadata>)
      ret[key] = value;
  });
  return ret;
}

Hash128 SearchParams::getHash() const {
  // Build on changeableParametersToJson, but fold in the parameters it deliberately omits so that this
  // hash reflects *all* parameters (any of which can affect cached search results). If a new parameter is
  // added to operator== it should also be reflected here - either it will already flow through
  // changeableParametersToJson, or it must be added to the supplement below.
  json ret = changeableParametersToJson();

  // Parameters omitted from changeableParametersToJson
  ret["avoidMYTDaggerHackPla"] = (int)avoidMYTDaggerHackPla;
  ret["avoidRepeatedPatternUtility"] = avoidRepeatedPatternUtility;
  ret["antiMirror"] = antiMirror;
  ret["useEvalCache"] = useEvalCache;
  ret["evalCacheMinVisits"] = evalCacheMinVisits;
  ret["nodeTableShardsPowerOfTwo"] = nodeTableShardsPowerOfTwo;

  // humanSLProfile's own getHash asserts on an uninitialized profile,
  // so only call it when initialized (the common no-human-model case leaves it uninitialized).
  ret["humanSLProfileInitialized"] = humanSLProfile.initialized;
  if(humanSLProfile.initialized) {
    //Use a fixed player. We only need a stable value that distinguishes distinct profiles.
    Hash128 profileHash = humanSLProfile.getHash(P_BLACK);
    ret["humanSLProfileHash0"] = profileHash.hash0;
    ret["humanSLProfileHash1"] = profileHash.hash1;
  }

  const std::string dumped = ret.dump();
  uint64_t hash[4];
  SHA2::get256(dumped.c_str(), hash);
  return Hash128(hash[0], hash[1]);
}

void SearchParams::printParams(std::ostream& out) const {
  visitParams(*this,[&](const char* name, const char*, const auto& value) {
    using T = std::decay_t<decltype(value)>;
    if constexpr(std::is_same_v<T,Player>)
      out << name << ": " << (int)value << std::endl;
    else if constexpr(std::is_same_v<T,enabled_t>)
      out << name << ": " << value.toString() << std::endl;
    else if constexpr(!std::is_same_v<T,SGFMetadata>)
      out << name << ": " << value << std::endl;
  });
}
