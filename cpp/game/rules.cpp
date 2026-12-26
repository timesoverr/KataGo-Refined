#include "../game/rules.h"

#include "../external/nlohmann_json/json.hpp"

#include <sstream>

using namespace std;
using json = nlohmann::json;

// The default is Tromp-Taylor. Keep the argument order shared by all presets.
Rules::Rules() : Rules(KO_POSITIONAL,SCORING_AREA,TAX_NONE,true,false,WHB_ZERO,false,7.5f) {}

Rules::Rules(
  int kRule,
  int sRule,
  int tRule,
  bool suic,
  bool button,
  int whbRule,
  bool pOk,
  float km
)
  :koRule(kRule),
   scoringRule(sRule),
   taxRule(tRule),
   multiStoneSuicideLegal(suic),
   hasButton(button),
   whiteHandicapBonusRule(whbRule),
   friendlyPassOk(pOk),
   komi(km)
{}

Rules::~Rules() = default;

bool Rules::operator==(const Rules& other) const {
  return equalsIgnoringKomi(other) && komi == other.komi;
}

bool Rules::operator!=(const Rules& other) const {
  return !(*this == other);
}

bool Rules::equalsIgnoringKomi(const Rules& other) const {
  return
    koRule == other.koRule &&
    scoringRule == other.scoringRule &&
    taxRule == other.taxRule &&
    multiStoneSuicideLegal == other.multiStoneSuicideLegal &&
    hasButton == other.hasButton &&
    whiteHandicapBonusRule == other.whiteHandicapBonusRule &&
    friendlyPassOk == other.friendlyPassOk;
}

bool Rules::gameResultWillBeInteger() const {
  bool komiIsInteger = ((int)komi) == komi;
  return komiIsInteger != hasButton;
}

Rules Rules::getSimpleTerritory() {
  // The historical helper uses 7.5, distinct from the Japanese preset's default.
  return Rules(KO_SIMPLE,SCORING_TERRITORY,TAX_SEKI,false,false,WHB_ZERO,false,7.5f);
}

bool Rules::komiIsIntOrHalfInt(float komi) {
  return std::isfinite(komi) && komi * 2 == (int)(komi * 2);
}

namespace {
struct RuleOption { const char* name; int code; };
constexpr RuleOption koOptions[] = {
  {"SIMPLE",Rules::KO_SIMPLE},{"POSITIONAL",Rules::KO_POSITIONAL},
  {"SITUATIONAL",Rules::KO_SITUATIONAL},{"SPIGHT",Rules::KO_SPIGHT}
};
constexpr RuleOption scoringOptions[] = {
  {"AREA",Rules::SCORING_AREA},{"TERRITORY",Rules::SCORING_TERRITORY}
};
constexpr RuleOption taxOptions[] = {
  {"NONE",Rules::TAX_NONE},{"SEKI",Rules::TAX_SEKI},{"ALL",Rules::TAX_ALL}
};
constexpr RuleOption whbOptions[] = {
  {"0",Rules::WHB_ZERO},{"N-1",Rules::WHB_N_MINUS_ONE},{"N",Rules::WHB_N}
};
constexpr RuleOption booleanOptions[] = {{"1",1},{"0",0}};

template<size_t N>
set<string> optionNames(const RuleOption (&options)[N]) {
  set<string> result;
  for(auto option: options)
    result.emplace(option.name);
  return result;
}

template<size_t N>
int parseOption(const RuleOption (&options)[N], const string& text, const char* error) {
  for(auto option: options) {
    if(text == option.name) return option.code;
  }
  throw IOError(string(error)+text);
}

template<size_t N>
string writeOption(const RuleOption (&options)[N], int code) {
  for(auto option: options) {
    if(code == option.code) return option.name;
  }
  return "UNKNOWN";
}
}

set<string> Rules::koRuleStrings() { return optionNames(koOptions); }
int Rules::parseKoRule(const string& s) {
  return parseOption(koOptions,s,"Rules::parseKoRule: Invalid ko rule: ");
}
string Rules::writeKoRule(int code) { return writeOption(koOptions,code); }

set<string> Rules::scoringRuleStrings() { return optionNames(scoringOptions); }
int Rules::parseScoringRule(const string& s) {
  return parseOption(scoringOptions,s,"Rules::parseScoringRule: Invalid scoring rule: ");
}
string Rules::writeScoringRule(int code) { return writeOption(scoringOptions,code); }

set<string> Rules::taxRuleStrings() { return optionNames(taxOptions); }
int Rules::parseTaxRule(const string& s) {
  return parseOption(taxOptions,s,"Rules::parseTaxRule: Invalid tax rule: ");
}
string Rules::writeTaxRule(int code) { return writeOption(taxOptions,code); }

set<string> Rules::whiteHandicapBonusRuleStrings() { return optionNames(whbOptions); }
int Rules::parseWhiteHandicapBonusRule(const string& s) {
  return parseOption(whbOptions,s,"Rules::parseWhiteHandicapBonusRule: Invalid whiteHandicapBonus rule: ");
}
string Rules::writeWhiteHandicapBonusRule(int code) { return writeOption(whbOptions,code); }

static void writeWithoutKomi(ostream& out, const Rules& rules) {
  out << "ko" << Rules::writeKoRule(rules.koRule)
      << "score" << Rules::writeScoringRule(rules.scoringRule)
      << "tax" << Rules::writeTaxRule(rules.taxRule)
      << "sui" << rules.multiStoneSuicideLegal;
  if(rules.hasButton)
    out << "button" << rules.hasButton;
  if(rules.whiteHandicapBonusRule != Rules::WHB_ZERO)
    out << "whb" << Rules::writeWhiteHandicapBonusRule(rules.whiteHandicapBonusRule);
  if(rules.friendlyPassOk)
    out << "fpok" << rules.friendlyPassOk;
}

ostream& operator<<(ostream& out, const Rules& rules) {
  writeWithoutKomi(out,rules);
  return out << "komi" << rules.komi;
}

string Rules::toStringNoKomi() const {
  ostringstream out;
  writeWithoutKomi(out,*this);
  return out.str();
}

string Rules::toString() const {
  ostringstream out;
  out << (*this);
  return out.str();
}

//omitDefaults: Takes up a lot of string space to include stuff, so omit some less common things if matches tromp-taylor rules
//which is the default for parsing and if not otherwise specified
json Rules::toJsonHelper(bool omitKomi, bool omitDefaults) const {
  json ret;
  ret["ko"] = writeKoRule(koRule);
  ret["scoring"] = writeScoringRule(scoringRule);
  ret["tax"] = writeTaxRule(taxRule);
  ret["suicide"] = multiStoneSuicideLegal;
  if(!omitDefaults || hasButton)
    ret["hasButton"] = hasButton;
  if(!omitDefaults || whiteHandicapBonusRule != WHB_ZERO)
    ret["whiteHandicapBonus"] = writeWhiteHandicapBonusRule(whiteHandicapBonusRule);
  if(!omitDefaults || friendlyPassOk != false)
    ret["friendlyPassOk"] = friendlyPassOk;
  if(!omitKomi)
    ret["komi"] = komi;
  return ret;
}

Rules Rules::updateRules(const string& k, const string& v, const Rules& oldRules) {
  Rules rules = oldRules;
  string key = Global::trim(k);
  string value = Global::trim(Global::toUpper(v));
  if(key == "ko") rules.koRule = Rules::parseKoRule(value);
  else if(key == "score") rules.scoringRule = Rules::parseScoringRule(value);
  else if(key == "scoring") rules.scoringRule = Rules::parseScoringRule(value);
  else if(key == "tax") rules.taxRule = Rules::parseTaxRule(value);
  else if(key == "suicide") rules.multiStoneSuicideLegal = Global::stringToBool(value);
  else if(key == "hasButton") rules.hasButton = Global::stringToBool(value);
  else if(key == "whiteHandicapBonus") rules.whiteHandicapBonusRule = Rules::parseWhiteHandicapBonusRule(value);
  else if(key == "friendlyPassOk") rules.friendlyPassOk = Global::stringToBool(value);
  else throw IOError("Unknown rules option: " + key);
  return rules;
}

namespace {
struct Preset {
  const char* displayName; // Null for accepted aliases without a short output name.
  Rules rules;
  vector<string> aliases;
};

const auto& rulePresets() {
  using R = Rules;
  // Order determines the preferred display name. The fields are ko, scoring,
  // tax, suicide, button, white handicap bonus, friendly pass and komi.
  static const Preset presets[] = {
    {"TrompTaylor",R(R::KO_POSITIONAL,R::SCORING_AREA,R::TAX_NONE,true,false,R::WHB_ZERO,false,7.5f),
     {"tromp-taylor","tromp_taylor","tromp taylor","tromptaylor"}},
    {"Japanese",R(R::KO_SIMPLE,R::SCORING_TERRITORY,R::TAX_SEKI,false,false,R::WHB_ZERO,false,6.5f),
     {"japanese","korean"}},
    {"Chinese",R(R::KO_SIMPLE,R::SCORING_AREA,R::TAX_NONE,false,false,R::WHB_N,true,7.5f),
     {"chinese"}},
    {"Chinese-OGS",R(R::KO_POSITIONAL,R::SCORING_AREA,R::TAX_NONE,false,false,R::WHB_N,true,7.5f),
     {"chineseogs","chinese_ogs","chinese-ogs","chinesekgs","chinese_kgs","chinese-kgs"}},
    {"AGA",R(R::KO_SITUATIONAL,R::SCORING_AREA,R::TAX_NONE,false,false,R::WHB_N_MINUS_ONE,true,7.5f),
     {"aga","bga","french"}},
    {"StoneScoring",R(R::KO_SIMPLE,R::SCORING_AREA,R::TAX_ALL,false,false,R::WHB_ZERO,true,7.5f),
     {"ancientarea","ancient-area","ancient_area","ancient area","stonescoring","stone-scoring","stone_scoring","stone scoring"}},
    {"NewZealand",R(R::KO_SITUATIONAL,R::SCORING_AREA,R::TAX_NONE,true,false,R::WHB_ZERO,true,7.0f),
     {"nz","newzealand","new zealand","new-zealand","new_zealand"}},
    {nullptr,R(R::KO_SIMPLE,R::SCORING_TERRITORY,R::TAX_ALL,false,false,R::WHB_ZERO,false,6.5f),
     {"ancientterritory","ancient-territory","ancient_territory","ancient territory"}},
    {nullptr,R(R::KO_SITUATIONAL,R::SCORING_AREA,R::TAX_NONE,false,true,R::WHB_N_MINUS_ONE,true,7.0f),
     {"agabutton","aga-button","aga_button","aga button"}},
    {nullptr,R(R::KO_POSITIONAL,R::SCORING_AREA,R::TAX_NONE,true,false,R::WHB_ZERO,true,7.5f),
     {"goe","ing"}},
  };
  return presets;
}
}

static Rules parseRulesHelper(const string& sOrig, bool allowKomi) {
  Rules rules;
  string lowercased = Global::trim(Global::toLower(sOrig));
  for(const auto& preset: rulePresets()) {
    if(contains(preset.aliases,lowercased))
      return preset.rules;
  }

  bool komiSpecified = false;
  bool taxSpecified = false;
  if(!sOrig.empty() && sOrig[0] == '{') {
    try {
      json input = json::parse(sOrig);
      string s;
      for(json::iterator iter = input.begin(); iter != input.end(); ++iter) {
        const string& key = iter.key();
        if(key == "ko")
          rules.koRule = Rules::parseKoRule(iter.value().get<string>());
        else if(key == "score")
          rules.scoringRule = Rules::parseScoringRule(iter.value().get<string>());
        else if(key == "scoring")
          rules.scoringRule = Rules::parseScoringRule(iter.value().get<string>());
        else if(key == "tax") {
          rules.taxRule = Rules::parseTaxRule(iter.value().get<string>()); taxSpecified = true;
        }
        else if(key == "suicide")
          rules.multiStoneSuicideLegal = iter.value().get<bool>();
        else if(key == "hasButton")
          rules.hasButton = iter.value().get<bool>();
        else if(key == "whiteHandicapBonus")
          rules.whiteHandicapBonusRule = Rules::parseWhiteHandicapBonusRule(iter.value().get<string>());
        else if(key == "friendlyPassOk")
          rules.friendlyPassOk = iter.value().get<bool>();
        else if(key == "komi") {
          if(!allowKomi)
            throw IOError("Unknown rules option: " + key);
          rules.komi = iter.value().get<float>();
          komiSpecified = true;
          if(rules.komi < Rules::MIN_USER_KOMI || rules.komi > Rules::MAX_USER_KOMI || !Rules::komiIsIntOrHalfInt(rules.komi))
            throw IOError("Komi value is not a half-integer or is too extreme");
        }
        else
          throw IOError("Unknown rules option: " + key);
      }
    }
    catch(nlohmann::detail::exception&) {
      throw IOError("Could not parse rules: " + sOrig);
    }
  }
  //This is more of a legacy internal format, not recommended for users to provide
  else {
    auto startsWithAndStrip = [](string& str, const string& prefix) {
      bool matches = str.length() >= prefix.length() && str.substr(0,prefix.length()) == prefix;
      if(matches)
        str = str.substr(prefix.length());
      str = Global::trim(str);
      return matches;
    };

    string s = Global::trim(sOrig);
    if(s.empty())
      throw IOError("Could not parse rules: " + sOrig);

    auto option = [&](const auto& options) {
      for(const RuleOption& value: options) {
        if(startsWithAndStrip(s,value.name)) return value.code;
      }
      throw IOError("Could not parse rules: " + sOrig);
    };

    while(!s.empty()) {
      if(startsWithAndStrip(s,"komi")) {
        if(!allowKomi)
          throw IOError("Could not parse rules: " + sOrig);
        int endIdx = 0;
        while(endIdx < s.length() && !Global::isAlpha(s[endIdx]) && !Global::isWhitespace(s[endIdx]))
          endIdx++;
        float komi;
        if(!Global::tryStringToFloat(s.substr(0,endIdx),komi))
          throw IOError("Could not parse rules: " + sOrig);
        if(komi < Rules::MIN_USER_KOMI || komi > Rules::MAX_USER_KOMI || !Rules::komiIsIntOrHalfInt(komi))
          throw IOError("Komi value is not a half-integer or is too extreme in rules: " + sOrig);
        rules.komi = komi;
        komiSpecified = true;
        s = s.substr(endIdx);
        s = Global::trim(s);
        continue;
      }
      if(startsWithAndStrip(s,"ko"))
        rules.koRule = option(koOptions);
      else if(startsWithAndStrip(s,"scoring") || startsWithAndStrip(s,"score"))
        rules.scoringRule = option(scoringOptions);
      else if(startsWithAndStrip(s,"tax")) {
        rules.taxRule = option(taxOptions);
        taxSpecified = true;
      }
      else if(startsWithAndStrip(s,"sui"))
        rules.multiStoneSuicideLegal = option(booleanOptions) != 0;
      else if(startsWithAndStrip(s,"button"))
        rules.hasButton = option(booleanOptions) != 0;
      else if(startsWithAndStrip(s,"whb"))
        rules.whiteHandicapBonusRule = option(whbOptions); // Match N-1 before N.
      else if(startsWithAndStrip(s,"fpok"))
        rules.friendlyPassOk = option(booleanOptions) != 0;
      else
        throw IOError("Could not parse rules: " + sOrig);
    }
  }

  const bool territory = rules.scoringRule == Rules::SCORING_TERRITORY;
  if(!taxSpecified)
    rules.taxRule = territory ? Rules::TAX_SEKI : Rules::TAX_NONE;
  if(!komiSpecified)
    rules.komi = territory ? 6.5f : rules.hasButton ? 7.0f : 7.5f;
  return rules;
}

Rules Rules::parseRules(const string& sOrig) {
  return parseRulesHelper(sOrig,true);
}
Rules Rules::parseRulesWithoutKomi(const string& sOrig, float komi) {
  Rules rules = parseRulesHelper(sOrig,false);
  rules.komi = komi;
  return rules;
}

bool Rules::tryParseRules(const string& sOrig, Rules& buf) {
  Rules rules;
  try { rules = parseRulesHelper(sOrig,true); }
  catch(const StringError&) { return false; }
  buf = rules;
  return true;
}
bool Rules::tryParseRulesWithoutKomi(const string& sOrig, Rules& buf, float komi) {
  Rules rules;
  try { rules = parseRulesHelper(sOrig,false); }
  catch(const StringError&) { return false; }
  rules.komi = komi;
  buf = rules;
  return true;
}

string Rules::toStringNoKomiMaybeNice() const {
  for(const auto& preset: rulePresets()) {
    if(preset.displayName && equalsIgnoringKomi(preset.rules))
      return preset.displayName;
  }
  return toStringNoKomi();
}

const Hash128 Rules::ZOBRIST_KO_RULE_HASH[4] = {
  Hash128(0x3cc7e0bf846820f6ULL, 0x1fb7fbde5fc6ba4eULL),  //Based on sha256 hash of Rules::KO_SIMPLE
  Hash128(0xcc18f5d47188554aULL, 0x3a63152c23e4128dULL),  //Based on sha256 hash of Rules::KO_POSITIONAL
  Hash128(0x3bc55e42b23b35bfULL, 0xc75fa1e615621dcdULL),  //Based on sha256 hash of Rules::KO_SITUATIONAL
  Hash128(0x5b2096e48241d21bULL, 0x23cc18d4e85cd67fULL),  //Based on sha256 hash of Rules::KO_SPIGHT
};

const Hash128 Rules::ZOBRIST_SCORING_RULE_HASH[2] = {
  //Based on sha256 hash of Rules::SCORING_AREA, but also mixing none tax rule hash, to preserve legacy hashes
  Hash128(0x8b3ed7598f901494ULL ^ 0x72eeccc72c82a5e7ULL, 0x1dfd47ac77bce5f8ULL ^ 0x0d1265e413623e2bULL),
  //Based on sha256 hash of Rules::SCORING_TERRITORY, but also mixing seki tax rule hash, to preserve legacy hashes
  Hash128(0x381345dc357ec982ULL ^ 0x125bfe48a41042d5ULL, 0x03ba55c026026b56ULL ^ 0x061866b5f2b98a79ULL),
};
const Hash128 Rules::ZOBRIST_TAX_RULE_HASH[3] = {
  Hash128(0x72eeccc72c82a5e7ULL, 0x0d1265e413623e2bULL),  //Based on sha256 hash of Rules::TAX_NONE
  Hash128(0x125bfe48a41042d5ULL, 0x061866b5f2b98a79ULL),  //Based on sha256 hash of Rules::TAX_SEKI
  Hash128(0xa384ece9d8ee713cULL, 0xfdc9f3b5d1f3732bULL),  //Based on sha256 hash of Rules::TAX_ALL
};

const Hash128 Rules::ZOBRIST_MULTI_STONE_SUICIDE_HASH =   //Based on sha256 hash of Rules::ZOBRIST_MULTI_STONE_SUICIDE_HASH
  Hash128(0xf9b475b3bbf35e37ULL, 0xefa19d8b1e5b3e5aULL);

const Hash128 Rules::ZOBRIST_BUTTON_HASH =   //Based on sha256 hash of Rules::ZOBRIST_BUTTON_HASH
  Hash128(0xb8b914c9234ece84ULL, 0x3d759cddebe29c14ULL);

const Hash128 Rules::ZOBRIST_FRIENDLY_PASS_OK_HASH =   //Based on sha256 hash of Rules::ZOBRIST_FRIENDLY_PASS_OK_HASH
  Hash128(0x0113655998ef0a25ULL, 0x99c9d04ecd964874ULL);

const Hash128 Rules::ZOBRIST_PASS_ALIVE_UNDER_SUICIDE_HASH =   //Based on sha256 hash of Rules::ZOBRIST_PASS_ALIVE_UNDER_SUICIDE_HASH
  Hash128(0x3094018861134017ULL, 0x706330a293e266aaULL);

const Hash128 Rules::ZOBRIST_EXCLUDE_TERRITORY_ADJ_ATARI_HASH =   //Based on sha256 hash of Rules::ZOBRIST_EXCLUDE_TERRITORY_ADJ_ATARI_HASH
  Hash128(0x02755c10129903ceULL, 0x786bb096ee2f483dULL);
