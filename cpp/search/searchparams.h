#ifndef SEARCH_SEARCHPARAMS_H_
#define SEARCH_SEARCHPARAMS_H_

#include "../core/global.h"
#include "../core/commontypes.h"
#include "../game/board.h"
#include "../neuralnet/sgfmetadata.h"

#include "../external/nlohmann_json/json.hpp"

struct SearchParams {
  // Deterministic defaults used by tests. Setup::loadParams applies the
  // user-facing defaults for each mode and any per-bot overrides.
#define KG_SEARCH_FIELD(type, name, init, key) type name = init;
#include "searchparams.inc"
#undef KG_SEARCH_FIELD

  SearchParams();
  ~SearchParams();

  bool operator==(const SearchParams& other) const;
  bool operator!=(const SearchParams& other) const;

  // Hash of all parameters, such that params that compare unequal hash differently (with high probability).
  Hash128 getHash() const;

  nlohmann::json changeableParametersToJson() const;
  void printParams(std::ostream& out) const;

  //Params to use for testing, with some more recent values representative of more real use (as of Jan 2019)
  static SearchParams forTestsV1();
  //Params to use for testing, with some more recent values representative of more real use (as of Mar 2022)
  static SearchParams forTestsV2();

  static SearchParams basicDecentParams();

  static void failIfParamsDifferOnUnchangeableParameter(const SearchParams& initial, const SearchParams& dynamic);
};

#endif  // SEARCH_SEARCHPARAMS_H_
