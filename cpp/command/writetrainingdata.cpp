#include <initializer_list>
#include <limits>
#include "../core/global.h"
#include "../core/datetime.h"
#include "../core/fileutils.h"
#include "../core/makedir.h"
#include "../core/config_parser.h"
#include "../core/parallel.h"
#include "../dataio/sgf.h"
#include "../dataio/trainingwrite.h"
#include "../dataio/loadmodel.h"
#include "../dataio/files.h"
#include "../neuralnet/modelversion.h"
#include "../program/setup.h"
#include "../program/play.h"
#include "../program/playutils.h"
#include "../command/commandline.h"
#include "../core/test.h"
#include "../main.h"

#include <chrono>
#include <csignal>

using namespace std;

static ValueTargets makeForcedWinnerValueTarget(Player winner) {
  ValueTargets targets;
  if(winner == C_EMPTY) {
    targets.win = 0.5f;
    targets.loss = 0.5f;
    targets.noResult = 0.0f;
    targets.score = 0.0f;
    targets.hasLead = false;
    targets.lead = 0.0f;
    return targets;
  }
  testAssert(winner == P_BLACK || winner == P_WHITE);
  targets.win = winner == P_WHITE ? 1.0f : 0.0f;
  targets.loss = winner == P_BLACK ? 1.0f : 0.0f;
  targets.noResult = 0.0f;
  targets.score = winner == P_WHITE ? 0.5f : -0.5f;
  targets.hasLead = false;
  targets.lead = 0.0f;
  return targets;
}

static void getNNEval(
  const Board& board,
  const BoardHistory& hist,
  Player nextPla,
  double drawEquivalentWinsForWhite,
  Player playoutDoublingAdvantagePla,
  double playoutDoublingAdvantage,
  int maxHistory,
  NNEvaluator* nnEval,
  NNResultBuf& buf
) {
  bool skipCache = true;
  bool includeOwnerMap = true;
  MiscNNInputParams nnInputParams;
  // Use conservative pass so that if players interleave passing in the middle of their moves
  // when it would not be valid under a strict passing ruleset, it doesn't create a huge swing in value.
  nnInputParams.conservativePassAndIsRoot = true;
  nnInputParams.enablePassingHacks = true;
  nnInputParams.drawEquivalentWinsForWhite = drawEquivalentWinsForWhite;
  nnInputParams.playoutDoublingAdvantage = (playoutDoublingAdvantagePla == getOpp(nextPla) ? -playoutDoublingAdvantage : playoutDoublingAdvantage);
  nnInputParams.maxHistory = maxHistory;
  nnEval->evaluate(board,hist,nextPla,nnInputParams,buf,skipCache,includeOwnerMap);
}

// static double getPassProb(
//   const Board& board,
//   const BoardHistory& hist,
//   Player nextPla,
//   double drawEquivalentWinsForWhite,
//   Player playoutDoublingAdvantagePla,
//   double playoutDoublingAdvantage,
//   NNEvaluator* nnEval
// ) {
//   NNResultBuf buf;
//   getNNEval(board,hist,nextPla,drawEquivalentWinsForWhite,playoutDoublingAdvantagePla,playoutDoublingAdvantage,1000,nnEval,buf);
//   int passPos = NNPos::getPassPos(nnEval->getNNXLen(),nnEval->getNNYLen());
//   return buf.result->policyProbs[passPos];
// }

static ValueTargets makeWhiteValueTarget(
  const Board& board,
  const BoardHistory& hist,
  Player nextPla,
  double drawEquivalentWinsForWhite,
  Player playoutDoublingAdvantagePla,
  double playoutDoublingAdvantage,
  NNEvaluator* nnEval
) {
  ValueTargets targets;
  if(hist.isGameFinished) {
    if(hist.isNoResult) {
      targets.win = 0.0f;
      targets.loss = 0.0f;
      targets.noResult = 1.0f;
      targets.score = 0.0f;
      targets.hasLead = false;
      targets.lead = 0.0f;
    }
    else {
      BoardHistory copyHist(hist);
      copyHist.endAndScoreGameNow(board);
      targets.win = (float)ScoreValue::whiteWinsOfWinner(copyHist.winner, drawEquivalentWinsForWhite);
      targets.loss = 1.0f - targets.win;
      targets.noResult = 0.0f;
      targets.score = (float)ScoreValue::whiteScoreDrawAdjust(copyHist.finalWhiteMinusBlackScore,drawEquivalentWinsForWhite,hist);
      targets.hasLead = false;
      targets.lead = targets.score;
    }
    return targets;
  }

  NNResultBuf buf;
  int maxHistory = 1000;
  getNNEval(board,hist,nextPla,drawEquivalentWinsForWhite,playoutDoublingAdvantagePla,playoutDoublingAdvantage,maxHistory,nnEval,buf);

  targets.win = buf.result->whiteWinProb;
  targets.loss = buf.result->whiteLossProb;
  targets.noResult = buf.result->whiteNoResultProb;
  targets.score = buf.result->whiteScoreMean;
  targets.hasLead = false;
  targets.lead = buf.result->whiteLead;
  return targets;
}

static std::set<string> loadStrippedTxtFileLines(const string& path, bool stripComments = false) {
  std::set<string> result;
  for(const string& line: FileUtils::readFileLines(path,'\n')) {
    string text = Global::trim(stripComments ? Global::stripComments(line) : line);
    if(!text.empty())
      result.insert(std::move(text));
  }
  return result;
}

static bool isLikelyBot(const string& username, const string& source) {
  const string s = Global::trim(Global::toLower(username));
  static const char* const keywords[] = {
    "gnugo","gnu go","fuego","katago","kata-bot","crazystone","leela","pachi","manyfaces","amybot",
    "randombot","random_bot","random bot","weakbot","weak_bot","weak bot"
  };
  for(const char* keyword: keywords) {
    if(s.find(keyword) != string::npos)
      return true;
  }
  if(source == "ogs")
    return s.find("_bot_") != string::npos || Global::isSuffix(s,"_bot") || Global::isSuffix(s,"-bot");
  if(source != "kgs")
    return false;

  static const char* const prefixes[] = {
    "ayabot","ayamc","dcnn","jbxkata","hirabot","swissbot","golois","hiramc","petgo","easybot",
    "zen19","darkfmcts","valkyria","mogobot","orego","neuralz","rankbot","sai0bot","postneo"
  };
  for(const char* prefix: prefixes) {
    if(Global::isPrefix(s,prefix))
      return true;
  }
  return (Global::isPrefix(s,"mfgo") && (s.find("kyu") != string::npos || s.find("dnnbot") != string::npos)) ||
         (Global::isPrefix(s,"nexus") && (s.find("5k") != string::npos || s.find("10k") != string::npos)) ||
         s == "ericabot" || s == "bonobot" || s == "czechbot";
}

static void parseSGFRank(
  const string& rankStr,
  int& inverseRankRet,
  bool& isUnrankedRet,
  bool& isUnknownRet,
  const string& whatDataSource
) {
  enum class Rank { Unknown, Unranked, Pro, Dan, AmateurDan, Kyu, AmateurKyu };
  static const std::set<string> unknown = {"","?","insei","ama","ama.","amateur","nr"};
  static const std::set<string> titles = {
    "meijin","kisei","judan","holder","challenger","oza","tianyuan","mingren","tengen","guoshou","gosei"
  };
  // Titles ignore case. SGF suffixes retain their historical case sensitivity.
  // Keep compound amateur labels before the bare "a" suffix.
  static const std::pair<const char*,Rank> suffixes[] = {
    {" kyu",Rank::Kyu},{" k",Rank::Kyu},{"kyu",Rank::Kyu},{"k",Rank::Kyu},{"\xE7\xBA\xA7",Rank::Kyu},
    {"k ama",Rank::AmateurKyu},
    {" dan",Rank::Dan},{" d",Rank::Dan},{"dan",Rank::Dan},{"d",Rank::Dan},{"\xE6\xAE\xB5",Rank::Dan},
    {"d ama",Rank::AmateurDan},{"a",Rank::AmateurDan},
    {" pro",Rank::Pro},{" p",Rank::Pro},{"pro",Rank::Pro},{"p",Rank::Pro}
  };
  const string lower = Global::toLower(rankStr);
  int number = 0;
  auto classify = [&]() {
    if(unknown.count(lower)) return Rank::Unknown;
    if(rankStr == "-") return Rank::Unranked;
    if(titles.count(lower)) return Rank::Pro;
    for(const auto& [suffix,kind]: suffixes) {
      if(!Global::isSuffix(rankStr,suffix))
        continue;
      if(!Global::tryStringToInt(Global::chopSuffix(rankStr,suffix),number))
        break;
      return kind;
    }
    throw StringError("Unable to parse rank: " + rankStr);
  };
  Rank rank = classify();
  // GoGoD labels professionals as ordinary dan. Historical kyu ranks cannot
  // be reliably mapped to modern kyu; explicit amateur ranks remain usable.
  if(whatDataSource == "gogod") {
    if(rank == Rank::Dan) rank = Rank::Pro;
    if(rank == Rank::Kyu) rank = Rank::Unknown;
  }
  int inverse = 0;
  if(rank == Rank::Pro)
    inverse = 1;
  else if(rank == Rank::Dan || rank == Rank::AmateurDan) {
    if(number <= 0)
      throw StringError("Unable to parse rank: " + rankStr);
    inverse = 10 - std::min(number,9);
  }
  else if(rank == Rank::Kyu || rank == Rank::AmateurKyu) {
    if(number <= 0 || number > std::numeric_limits<int>::max()-9)
      throw StringError("Unable to parse rank: " + rankStr);
    inverse = 9 + number;
  }
  inverseRankRet = inverse;
  isUnrankedRet = rank == Rank::Unranked;
  isUnknownRet = rank == Rank::Unknown;
}

struct KGSCsvLine {
  SimpleDate date;
  string sgfWUsername;
  string sgfWRank;
  string sgfBUsername;
  string sgfBRank;
  int indexThisDayZeroIndexed;
  bool isRated;
  int boardSize;
  int handicap;
  float komi;
  string unknownField; // Not sure what this is
  float result;

  string getKey() const {
    return date.toString() + "|$#" + sgfWUsername + "|$#" + sgfBUsername + "|" + Global::intToString(indexThisDayZeroIndexed);
  }
  static string makeKey(const SimpleDate& date, const string &sgfWUsername, const string &sgfBUsername, int indexThisDayZeroIndexed) {
    return date.toString() + "|$#" + sgfWUsername + "|$#" + sgfBUsername + "|" + Global::intToString(indexThisDayZeroIndexed);
  }
};

static void readKgsCsv(
  const string& kgsCsv,
  const SimpleDate& kgsCsvMinDate,
  const SimpleDate& kgsCsvMaxDate,
  Logger& logger,
  std::map<string,KGSCsvLine>& kgsCsvMap
) {
  std::vector<string> lines = FileUtils::readFileLines(kgsCsv, '\n');
  logger.write("Loaded KGS csv with " + Global::uint64ToString(lines.size()) + " lines");
  for(const string& origLine: lines) {
    std::vector<string> pieces = Global::split(Global::trim(origLine),',');
    if(pieces.size() != 12)
      continue;
    for(size_t i = 0; i<pieces.size(); i++)
      pieces[i] = Global::trim(pieces[i],"\"");

    KGSCsvLine data;
    data.date = SimpleDate(pieces[0]);
    if(data.date < kgsCsvMinDate || data.date > kgsCsvMaxDate)
      continue;

    data.sgfWUsername = pieces[1];
    data.sgfWRank = pieces[2];
    data.sgfBUsername = pieces[3];
    data.sgfBRank = pieces[4];
    data.indexThisDayZeroIndexed = Global::stringToInt(pieces[5]);
    if(pieces[6] == "ranked" || pieces[6] == "tournament")
      data.isRated = true;
    else if(pieces[6] == "free" || pieces[6] == "teaching" || pieces[6] == "simul")
      data.isRated = false;
    else
      throw StringError("Unknown option for rating field in kgs csv: " + pieces[6]);
    data.boardSize = Global::stringToInt(pieces[7]);
    data.handicap = Global::stringToInt(pieces[8]);
    data.komi = Global::stringToFloat(pieces[9]);
    data.unknownField = pieces[10];
    data.result = -Global::stringToFloat(pieces[11]);
    kgsCsvMap[data.getKey()] = data;
  }
  logger.write("Parsed KGS csv and kept " + Global::uint64ToString(kgsCsvMap.size()) + " lines");
}

static string parseFileNameToKgsCsvKey(
  const string& fileName,
  const string& sgfWUsername,
  const string& sgfBUsername
) {
  std::vector<string> fileNamePieces = Global::split(fileName,'/');
  if(fileNamePieces.size() >= 4) {
    int year, month, day;
    if(
      Global::tryStringToInt(fileNamePieces[fileNamePieces.size()-4],year) &&
      Global::tryStringToInt(fileNamePieces[fileNamePieces.size()-3],month) &&
      Global::tryStringToInt(fileNamePieces[fileNamePieces.size()-2],day)
    ) {
      SimpleDate fileDirDate;
      bool parsedDate = false;
      try {
        fileDirDate = SimpleDate(year,month,day);
        parsedDate = true;
      }
      catch(const StringError& /*e*/) {
      }
      if(parsedDate) {
        string fileNameBase = fileNamePieces[fileNamePieces.size()-1];
        if(Global::isSuffix(fileNameBase,".sgf"))
          fileNameBase = Global::chopSuffix(fileNameBase,".sgf");
        string expectedFileNamePrefix = sgfWUsername + "-" + sgfBUsername;
        if(Global::isPrefix(fileNameBase,expectedFileNamePrefix)) {
          string remainder = Global::chopPrefix(fileNameBase,expectedFileNamePrefix);
          int indexThisDayOneIndexed;
          if(remainder == "")
            indexThisDayOneIndexed = 1;
          else if(Global::isPrefix(remainder,"-") && Global::tryStringToInt(remainder,indexThisDayOneIndexed)) {
            indexThisDayOneIndexed = -indexThisDayOneIndexed;
          }
          else {
            indexThisDayOneIndexed = -1;
          }
          if(indexThisDayOneIndexed > 0) {
            int indexThisDayZeroIndexed = indexThisDayOneIndexed - 1;
            return KGSCsvLine::makeKey(fileDirDate, sgfWUsername, sgfBUsername, indexThisDayZeroIndexed);
          }
        }
      }
    }
  }
  return string();
}

int MainCmds::writetrainingdata(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();
  Rand seedRand;

  ConfigParser cfg;
  string nnModelFile;
  vector<string> sgfDirs;
  string noTrainUsersFile;
  string onlyTrainUsersFile;
  string noGameUsersFile;
  string isBotUsersFile;
  string excludeGamesFile;
  bool noTrainOnBots;
  bool useFancyBotUsers;
  string whatDataSource;
  string kgsCsv;
  SimpleDate kgsCsvMinDate("0000-01-01");
  SimpleDate kgsCsvMaxDate("9999-12-31");
  size_t maxFilesToLoad;
  bool shuffleFiles;
  double keepProb;
  double gameKeepFracMin;
  double gameKeepFracMax;
  int maxVisits;
  string outputDir;
  int verbosity;

  {
    KataGoCommandLine cmd("Generate training data from sgfs.");
    cmd.addConfigFileArg("","");
    cmd.addModelFileArg();
    cmd.addOverrideConfigArg();

    TCLAP::ValueArg<string> kgsCsvMinDateArg("","kgs-csv-min-date","Min date to use from csv",false,string(),"DATE");
    TCLAP::ValueArg<string> kgsCsvMaxDateArg("","kgs-csv-max-date","Max date to use from csv",false,string(),"DATE");

    cmd.bindStrings(sgfDirs, "sgfdir","Directory of sgf files",false,"DIR");
    cmd.bindValue(noTrainUsersFile, "no-train-users-file","Avoid training on these player's moves",true,string(),"TXTFILE");
    cmd.bindValue(onlyTrainUsersFile, "only-train-users-file","Only train on these player's moves",false,string(),"TXTFILE");
    cmd.bindValue(noGameUsersFile, "no-game-users-file","Avoid training on games with these players",true,string(),"TXTFILE");
    cmd.bindValue(isBotUsersFile, "is-bot-users-file","Mark these usernames as bots",true,string(),"TXTFILE");
    cmd.bindValue(excludeGamesFile, "exclude-games-file","Exclude games whose paths contain these strings",false,string(),"TXTFILE");
    cmd.bindSwitch(noTrainOnBots, "no-train-on-bots","Use bot users files as additional no train users file");
    cmd.bindSwitch(useFancyBotUsers, "use-fancy-bot-users","Use some hardcoded rules to mark as bots some common names");
    cmd.bindValue(whatDataSource, "what-data-source","What data source",true,string(),"NAME");
    cmd.bindValue(kgsCsv, "kgs-csv","KGS keeps whether games are rated as separate csv",false,string(),"CSVFILE");
    cmd.add(kgsCsvMinDateArg);
    cmd.add(kgsCsvMaxDateArg);
    cmd.bindValue(maxFilesToLoad, "max-files-to-load","Max sgf files to try to load",false,(size_t)10000000000000ULL,"NUM");
    cmd.bindSwitch(shuffleFiles, "shuffle-files","Shuffle order of files handled");
    cmd.bindValue(keepProb, "keep-prob","Keep poses with this prob",false,1.0,"PROB");
    cmd.bindValue(gameKeepFracMin, "game-keep-frac-min","Keep games frac min",false,0.0,"MIN");
    cmd.bindValue(gameKeepFracMax, "game-keep-frac-max","Keep games frac max",false,1.0,"MAX");
    cmd.bindValue(maxVisits, "max-visits","Max visits",false,30,"NUM");
    cmd.bindValue(outputDir, "output-dir","Dir to output files",true,string(),"DIR");
    cmd.bindValue(verbosity, "verbosity","1-3",false,1,"NUM");

    cmd.parseArgs(args);

    nnModelFile = cmd.getModelFile();
    if(kgsCsvMinDateArg.getValue() != "")
      kgsCsvMinDate = SimpleDate(kgsCsvMinDateArg.getValue());
    if(kgsCsvMaxDateArg.getValue() != "")
      kgsCsvMaxDate = SimpleDate(kgsCsvMaxDateArg.getValue());

    cmd.getConfig(cfg);
  }
  if(maxVisits < 1) {
    cerr << "Error: -max-visits must be at least 1" << endl;
    return 1;
  }

  const bool logToStdout = true;
  Logger logger(nullptr, logToStdout, /*logToStderr=*/false, /*logTimeStamp=*/true);
  for(const string& arg: args)
    logger.write(string("Command: ") + arg);

  {
    MakeDir::make(outputDir);
    std::vector<string> outputDirFiles = FileUtils::listFiles(outputDir);
    for(const string& file: outputDirFiles) {
      if(Global::isSuffix(file,".npz"))
        throw StringError("outputDir already contains npz files: " + outputDir);
    }
  }
  logger.addFile(outputDir + "/" + "log.log");

  const int numWorkerThreads = 64;
  const int numSearchThreads = 1;
  const int numTotalThreads = numWorkerThreads * numSearchThreads;

  const int dataBoardLen = cfg.getInt("dataBoardLen",3,Board::MAX_LEN);
  const int maxApproxRowsPerTrainFile = cfg.getInt("maxApproxRowsPerTrainFile",1,100000000);

  const std::vector<std::pair<int,int>> allowedBoardSizes =
    cfg.getNonNegativeIntDashedPairs("allowedBoardSizes", 2, Board::MAX_LEN);

  StringError::raiseIf(dataBoardLen > Board::MAX_LEN, "dataBoardLen > maximum board len, must recompile to increase");

  static_assert(NNModelVersion::latestInputsVersionImplemented == 7, "");
  const int inputsVersion = 7;
  const int numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V7;
  const int numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V7;

  const std::set<string> noTrainUsers = loadStrippedTxtFileLines(noTrainUsersFile);
  const std::set<string> onlyTrainUsers =
    (onlyTrainUsersFile != "") ? loadStrippedTxtFileLines(onlyTrainUsersFile) : std::set<string>();
  const std::set<string> noGameUsers = loadStrippedTxtFileLines(noGameUsersFile);
  const std::set<string> isBotUsers = loadStrippedTxtFileLines(isBotUsersFile);
  const std::set<string> excludeFiles =
    (excludeGamesFile != "") ? loadStrippedTxtFileLines(excludeGamesFile,true) : std::set<string>();

  NNEvaluator* nnEval;
  {
    Setup::initializeSession(cfg);
    nnEval = Setup::LocalModelSetup{cfg,logger,seedRand,numTotalThreads,Setup::SETUP_FOR_ANALYSIS}.load(nnModelFile);
  }
  logger.write("Loaded neural net");

  string searchRandSeed = Global::uint64ToString(seedRand.nextUInt64());
  SearchParams params = SearchParams::basicDecentParams();
  //BoardHistoryModes, applied uniformly to game replay/adjudication, featurization,
  //training targets, and the searches below. Auto resolves to the model's declared preferences.
  if(cfg.contains("alwaysComputePassAliveUnderSuicideRules"))
    params.alwaysComputePassAliveUnderSuicideRules = cfg.getEnabled("alwaysComputePassAliveUnderSuicideRules");
  if(cfg.contains("excludeTerritoryAdjacentToAtari"))
    params.excludeTerritoryAdjacentToAtari = cfg.getEnabled("excludeTerritoryAdjacentToAtari");
  const BoardHistoryModes historyModes = Search::resolveHistoryModes(params, nnEval);
  params.maxVisits = maxVisits;
  params.chosenMoveTemperatureEarly = 0.1;
  params.chosenMoveTemperature = 0.1;
  params.useUncertainty = false; // To prevent weird selection effects at low playouts
  params.numThreads = numSearchThreads;
  params.rootEndingBonusPoints = 0.8; // More aggressive game ending
  params.conservativePass = false; // false since we want game completions to be consistent with strict rules
  params.enablePassingHacks = true;

  std::map<string,KGSCsvLine> kgsCsvMap;
  if(kgsCsv != "") {
    StringError::raiseIf(whatDataSource != "kgs", "Provided kgs csv but data source is not kgs");
    readKgsCsv(kgsCsv, kgsCsvMinDate, kgsCsvMaxDate, logger, kgsCsvMap);
  }

  vector<string> sgfFiles;
  FileHelpers::collectSgfsFromDirsOrFiles(sgfDirs,sgfFiles);
  logger.write("Collected " + Global::int64ToString(sgfFiles.size()) + " files");

  if(shuffleFiles) {
    seedRand.shuffle(sgfFiles);
  }

  Setup::initializeSession(cfg);

  cfg.warnUnusedKeys(cerr,&logger);

  // Done loading!
  // ------------------------------------------------------------------------------------
  std::atomic<int64_t> numSgfsDone(0);
  std::atomic<int64_t> numSgfErrors(0);
  std::atomic<int64_t> numTotalRows(0);

  std::mutex statsLock;
  using Counts = std::map<string,int64_t>;
  struct GameCounts {
    Counts username, rank, bSize, rules, komi, handicap, result, timeControl, isRated, event, place;
    void recordPlayer(const string& name, const string& level) {
      username[name]++;
      rank[level]++;
    }
  };
  GameCounts seen, accepted;
  std::map<string,int64_t> acceptedGameCountByYear;

  std::map<string,int64_t> acceptedGameCountByUsage;
  std::map<string,int64_t> doneGameCountByReason;
  std::map<string,int64_t> warningsByReason;

  auto reportSgfDone = [&](bool wasSuccess, const string& reasonLabel) {
    if(!wasSuccess)
      numSgfErrors.fetch_add(1);
    int64_t numErrors = numSgfErrors.load();
    int64_t numDone = numSgfsDone.fetch_add(1) + 1;
    {
      std::lock_guard<std::mutex> lock(statsLock);
      doneGameCountByReason[reasonLabel] += 1;
    }

    if(numDone == sgfFiles.size() || numDone % 100 == 0) {
      logger.write(
        "Done " + Global::int64ToString(numDone) + " / " + Global::int64ToString(sgfFiles.size()) + " sgfs, " +
        string("errors ") + Global::int64ToString(numErrors)
      );
    }
  };

  std::vector<TrainingWriteBuffers*> threadDataBuffers;
  std::vector<Rand*> threadRands;
  std::vector<Search*> threadSearchers;
  for(int threadIdx = 0; threadIdx<numWorkerThreads; threadIdx++) {
    threadRands.push_back(new Rand());
    threadDataBuffers.push_back(
      new TrainingWriteBuffers(
        inputsVersion,
        (maxApproxRowsPerTrainFile * 4/3 + Board::MAX_PLAY_SIZE * 2 + 100),
        numBinaryChannels,
        numGlobalChannels,
        dataBoardLen,
        dataBoardLen,
        /*hasMetadataInput=*/true
      )
    );
    Search* search = new Search(params,nnEval,&logger,searchRandSeed);
    search->setAlwaysIncludeOwnerMap(true);
    threadSearchers.push_back(search);
  }

  auto saveDataBuffer = [&](TrainingWriteBuffers* dataBuffer, Rand& rand) {
    int64_t numRows = dataBuffer->curRows;
    string resultingFilename = outputDir + "/" + Global::uint64ToHexString(rand.nextUInt64()) + ".npz";
    string tmpFilename = resultingFilename + ".tmp";
    dataBuffer->writeToZipFile(tmpFilename);
    dataBuffer->clear();
    FileUtils::rename(tmpFilename,resultingFilename);
    logger.write("Saved output file with " + Global::int64ToString(numRows) + " rows: " + resultingFilename);
    numTotalRows.fetch_add(numRows);
  };

  auto containsAny = [](const string& text, std::initializer_list<const char*> phrases) {
    for(const char* phrase : phrases)
      if(text.find(phrase) != string::npos)
        return true;
    return false;
  };
  auto rejectSgf = [&](const char* reason, const string& message) {
    logger.write(message);
    reportSgfDone(false,reason);
  };

  auto processSgf = [&](int threadIdx, size_t index) {
    TrainingWriteBuffers* dataBuffer = threadDataBuffers[threadIdx];
    Rand& rand = *threadRands[threadIdx];

    const string& fileName = sgfFiles[index];
    {
      double d = Hash::seededHashFloat(fileName,"writeTrainingDataKeepFrac");
      if(d < gameKeepFracMin || d >= gameKeepFracMax)
        return reportSgfDone(false,"SGFNotInKeepFrac");
    }

    for(const string& excluded: excludeFiles) {
      if(fileName.find(excluded) != string::npos)
        return reportSgfDone(false,"SGFExcluded");
    }

    std::unique_ptr<Sgf> sgfRaw = nullptr;
    XYSize xySize;
    try {
      sgfRaw = std::unique_ptr<Sgf>(Sgf::loadFile(fileName));
      xySize = sgfRaw->getXYSize();
    }
    catch(const StringError& e) {
      return rejectSgf("SGFInvalid","Invalid SGF " + fileName + ": " + e.what());
    }

    if(xySize.x > dataBoardLen || xySize.y > dataBoardLen) {
      logger.write(
        "SGF board size > dataBoardLen in " + fileName + ":"
        + " " + Global::intToString(xySize.x)
        + " " + Global::intToString(xySize.y)
        + " " + Global::intToString(dataBoardLen)
      );
      return reportSgfDone(false,"SGFGreaterThanDataBoardLen");
    }
    {
      bool foundBoardSize = false;
      for(const std::pair<int,int>& p: allowedBoardSizes) {
        if(p.first == xySize.x && p.second == xySize.y)
          foundBoardSize = true;
        if(p.first == xySize.y && p.second == xySize.x)
          foundBoardSize = true;
      }
      if(!foundBoardSize) {
        logger.write(
          "SGF board size not in allowedBoardSizes in " + fileName + ":"
          + " " + Global::intToString(xySize.x)
          + " " + Global::intToString(xySize.y)
        );
        return reportSgfDone(false,"SGFDisallowedBoardSize");
      }
    }

    //Hack since some foxwq sgfs aren't labeled - get komi to parse properly
    if(whatDataSource == "fox" && !(sgfRaw->hasRootProperty("AP") && contains(sgfRaw->getRootProperties("AP"),"foxwq"))) {
      sgfRaw->addRootProperty("AP","foxwq");
    }

    const int boardArea = xySize.x * xySize.y;
    const double sqrtBoardArea = sqrt(boardArea);
    const string sizeStr = " (size " + Global::intToString(xySize.x) + "x" + Global::intToString(xySize.y) + ")";
    const string bSizeStr = Global::intToString(xySize.x) + "x" + Global::intToString(xySize.y);

    std::unique_ptr<CompactSgf> sgf = nullptr;
    try {
      sgf = std::make_unique<CompactSgf>(*sgfRaw);
    }
    catch(const StringError& e) {
      return rejectSgf("SGFInvalidCompact","Invalid SGF " + fileName + ": " + e.what());
    }

    string sgfBUsername;
    string sgfWUsername;
    string sgfBRank;
    string sgfWRank;
    string sgfRules;
    string sgfKomi;
    string sgfHandicap;
    string sgfResult;
    string sgfEvent;
    string sgfDate;
    string sgfPlace;
    try {
      sgfBUsername = Global::trim(sgfRaw->getRootPropertyWithDefault("PB", ""));
      sgfWUsername = Global::trim(sgfRaw->getRootPropertyWithDefault("PW", ""));
      sgfBRank = sgfRaw->getRootPropertyWithDefault("BR", "");
      sgfWRank = sgfRaw->getRootPropertyWithDefault("WR", "");
      sgfRules = sgfRaw->getRootPropertyWithDefault("RU", "");
      sgfKomi = sgfRaw->getRootPropertyWithDefault("KM", "");
      sgfHandicap = sgfRaw->getRootPropertyWithDefault("HA", "");
      sgfResult = sgfRaw->getRootPropertyWithDefault("RE", "");
      sgfEvent = sgfRaw->getRootPropertyWithDefault("EV", "");
      sgfDate = sgfRaw->getRootPropertyWithDefault("DT", "");
      sgfPlace = sgfRaw->getRootPropertyWithDefault("PC", "");
    }
    catch(const StringError& e) {
      return rejectSgf("SGFInvalid","Invalid SGF " + fileName + ": " + e.what());
    }

    bool sgfGameIsRated = false;
    bool sgfGameRatednessIsUnknown = false;
    bool foundKgsEntry = false;
    KGSCsvLine kgsEntry;
    if(whatDataSource == "ogs") {
      string sgfGC = sgfRaw->getRootPropertyWithDefault("GC", "");
      std::vector<string> pieces = Global::split(sgfGC,',');
      bool isRated = false;
      bool isUnrated = false;
      for(const string& s: pieces) {
        if(s == "ranked")
          isRated = true;
        if(s == "unranked")
          isUnrated = true;
      }
      if(!isRated && !isUnrated)
        return rejectSgf("GameUnknownRatingStatus","Unknown rating status in SGF " + fileName);
      sgfGameIsRated = isRated;
    }
    else if(whatDataSource == "kgs") {
      sgfGameRatednessIsUnknown = true;
      if(sgfBRank == "")
        sgfBRank = "-";
      if(sgfWRank == "")
        sgfWRank = "-";
      if(kgsCsv != "") {
        string key = parseFileNameToKgsCsvKey(fileName, sgfWUsername, sgfBUsername);
        if(key == "") {
          logger.write("WARNING: Unable to parse KGS csv key from file path for " + fileName);
          std::lock_guard<std::mutex> lock(statsLock);
          warningsByReason["UnableParseKGSCsvKey"] += 1;
        }
        else {
          const auto& iter = kgsCsvMap.find(key);
          if(iter != kgsCsvMap.end()) {
            kgsEntry = iter->second;
            foundKgsEntry = true;
            sgfGameIsRated = kgsEntry.isRated;
            sgfGameRatednessIsUnknown = false;
          }
          else {
            logger.write("WARNING: Unable to find KGS csv key for " + fileName);
            std::lock_guard<std::mutex> lock(statsLock);
            warningsByReason["UnableFindKGSCsvKey"] += 1;
          }
        }
      }
    }
    else if(whatDataSource == "gogod") {
      sgfGameIsRated = true;
    }
    else if(whatDataSource == "go4go") {
      sgfGameIsRated = true;
    }
    else if(whatDataSource == "fox") {
      sgfGameRatednessIsUnknown = true;
    }
    else {
      throw StringError("Unknown what-data-source " + whatDataSource);
    }

    string sgfTM = sgfRaw->getRootPropertyWithDefault("TM", "");
    string sgfOT = sgfRaw->getRootPropertyWithDefault("OT", "");
    string sgfLC = sgfRaw->getRootPropertyWithDefault("LC", "");
    string sgfLT = sgfRaw->getRootPropertyWithDefault("LT", "");
    string sgfTC = sgfRaw->getRootPropertyWithDefault("TC", "");
    string sgfTT = sgfRaw->getRootPropertyWithDefault("TT", "");
    string sgfTimeControl;
    if(whatDataSource == "ogs" || whatDataSource == "kgs") {
      if(sgfTM != "" && sgfOT != "")
        sgfTimeControl = sgfTM + "+" + sgfOT;
      else if(sgfTM != "" && (sgfLC != "" || sgfLT != ""))
        sgfTimeControl = sgfTM + "+" + sgfLC + "x" + sgfLT;
      else if(sgfTM != "")
        sgfTimeControl = sgfTM;
      else if(sgfOT != "")
        sgfTimeControl = sgfOT;
      else if(sgfLC != "" || sgfLT != "")
        sgfTimeControl = sgfLC + "x" + sgfLT;
    }
    else if(whatDataSource == "fox") {
      if(sgfTM != "" && sgfOT != "")
        sgfTimeControl = sgfTM + "+" + sgfOT;
      else if(sgfTM != "" && (sgfTC != "" || sgfTT != ""))
        sgfTimeControl = sgfTM + "+" + sgfTC + "x" + sgfTT;
      else if(sgfTM != "")
        sgfTimeControl = sgfTM;
      else if(sgfOT != "")
        sgfTimeControl = sgfOT;
      else if(sgfTC != "" || sgfTT != "")
        sgfTimeControl = sgfTC + "x" + sgfTT;
    }
    else if(whatDataSource == "gogod") {
      sgfTimeControl = "";
    }
    else if(whatDataSource == "go4go") {
      sgfTimeControl = "";
    }
    else {
      throw StringError("Unknown data source: " + whatDataSource);
    }

    auto countGame = [&](GameCounts& counts, bool black, bool white) {
      if(black)
        counts.recordPlayer(sgfBUsername,sgfBRank);
      if(white)
        counts.recordPlayer(sgfWUsername,sgfWRank);
      counts.bSize[bSizeStr] += 1;
      counts.rules[sgfRules] += 1;
      counts.komi[sgfKomi] += 1;
      counts.handicap[sgfHandicap] += 1;
      counts.result[sgfResult] += 1;
      counts.timeControl[sgfTimeControl] += 1;
      counts.isRated[sgfGameRatednessIsUnknown ? "unknown" : sgfGameIsRated ? "true" : "false"] += 1;
      counts.event[sgfEvent] += 1;
      counts.place[sgfPlace] += 1;
    };
    {
      std::lock_guard<std::mutex> lock(statsLock);
      countGame(seen,true,true);
    }

    if(noGameUsers.find(sgfBUsername) != noGameUsers.end() || noGameUsers.find(sgfWUsername) != noGameUsers.end())
      return rejectSgf("UserInNoGameUsers","Filtering due to undesired user in sgf " + fileName);

    bool isBotB = isBotUsers.find(sgfBUsername) != isBotUsers.end();
    bool isBotW = isBotUsers.find(sgfWUsername) != isBotUsers.end();
    if(useFancyBotUsers) {
      isBotB = isBotB || isLikelyBot(sgfBUsername,whatDataSource);
      isBotW = isBotW || isLikelyBot(sgfWUsername,whatDataSource);
    }

    const bool shouldTrainB =
      noTrainUsers.find(sgfBUsername) == noTrainUsers.end()
      && !(noTrainOnBots && isBotB)
      && !(onlyTrainUsers.size() > 0 && onlyTrainUsers.find(sgfBUsername) == onlyTrainUsers.end());
    const bool shouldTrainW =
      noTrainUsers.find(sgfWUsername) == noTrainUsers.end()
      && !(noTrainOnBots && isBotW)
      && !(onlyTrainUsers.size() > 0 && onlyTrainUsers.find(sgfWUsername) == onlyTrainUsers.end());

    if(!shouldTrainB && !shouldTrainW) {
      if(verbosity >= 2)
        logger.write("Filtering due to both users no training in sgf " + fileName);
      return reportSgfDone(false,"UserBothNoTrain");
    }

    int sgfHandicapParsed = -1;
    if(sgfHandicap != "") {
      const int maxAllowedHandicap = (int)(sqrtBoardArea / 2.0);
      if(Global::tryStringToInt(sgfHandicap,sgfHandicapParsed) && sgfHandicapParsed >= 0 && sgfHandicapParsed <= maxAllowedHandicap) {
        // Yay
      }
      else {
        return rejectSgf("GameBadHandicap",
          "Unable to parse handicap or handicap too extreme in sgf " + fileName + ": " + sgfHandicap + sizeStr);
      }
    }
    //Some Fox games have implict handicap placement, rather than trying to match/replicate we just ignore it.
    if(whatDataSource == "fox" && sgfHandicapParsed != 0 && sgfHandicapParsed != 1) {
      return rejectSgf("GameSkipHandicap",
        "Skipping handicap game, not implemented, for sgf: " + fileName + ": " + sgfHandicap + sizeStr);
    }

    Rules rules;
    bool rulesDisableValueTraining = false;
    if(whatDataSource == "ogs" || whatDataSource == "kgs") {
      try {
        rules = sgf->getRulesOrFail();
      }
      catch(const StringError& e) {
        return rejectSgf("GameBadRules","Failed to get rules for sgf: " + fileName + " " + e.what());
      }
    }
    else if(whatDataSource == "fox") {
      try {
        rules = sgf->getRulesOrFail();
      }
      catch(const StringError& e) {
        return rejectSgf("GameBadRules","Failed to get rules for sgf: " + fileName + " " + e.what());
      }
      //Ugly hack for fox that seems to have komi 0 when the real komi is 6.5
      if(sgfRules == "Japanese" && rules.komi == 0.0 && sgfHandicapParsed == 0) {
        rules.komi = 6.5;
      }
      else if(
        (sgfRules == "Japanese" && rules.komi == 0.0 && sgfHandicapParsed == 1)
        || (sgfRules == "Japanese" && rules.komi == 6.5 && sgfHandicapParsed == 0)
        || (sgfRules == "Japanese" && rules.komi == 7.5 && sgfHandicapParsed == 0)
        || (sgfRules == "Chinese" && rules.komi == 0.0 && sgfHandicapParsed == 1)
        || (sgfRules == "Chinese" && rules.komi == 7.5 && sgfHandicapParsed == 0)
      ) {
        //Good.
      }
      else if(sgfHandicapParsed == 1 && rules.komi != 0.0) {
        //Weird, let's filter this out.
        return reportSgfDone(false,"GameHandicap1MismatchKomi");
      }
      else {
        throw StringError(
          "Unhandled case " + sgfKomi + " " + sgfRules + " " +
          Global::doubleToString(rules.komi) + " " + Global::intToString(sgfHandicapParsed) + " " + fileName);
      }
    }
    else if(whatDataSource == "gogod") {
      string sgfPlaceAndEvent = sgfPlace + " | " + sgfEvent;

      // Filter out unusual events and games that are hard to know the rules and player strengths
      const bool excludedEvent = containsAny(sgfPlaceAndEvent,{
        "Environmental Go", "Children", "Student", "Youth", "Young ",
        "1-dans v. 9-dans", "Teaching", "teaching", "pair go", "Pair go",
        "Amateur", "amateur", "Internet", "Online", "online",
        "on-line", "High School", "Middle School", "Primary School", "Elementary School",
        "Cross-Straits", "Computer", "computer", "Machine", "Sunjang",
        "World AI ",
      });
      if(excludedEvent || containsAny(sgfRules,{"gives komi","Sunjang"}) ||
         Global::isPrefix(sgfPlaceAndEvent,"AI ") || sgfBRank.find("&") != string::npos || sgfWRank.find("&") != string::npos) {
        if(verbosity >= 2)
          logger.write("Unable to handle rules in sgf " + fileName + ": " + sgfRules + "|" + sgfKomi + "|" + sgfPlace + "|" + sgfEvent);
        return reportSgfDone(false,"UnsupportedRules");
      }

      auto unrecognizedRules = [&]() {
        return rejectSgf("GameRulesParsing",
          "Unable to handle rules, need more cases in sgf " + fileName + ": " +
          sgfRules + "|" + sgfKomi + "|" + sgfPlace + "|" + sgfEvent);
      };
      bool whiteWinsJigo = false;
      if(sgfRules == "Chinese" || sgfRules == "Korean" || sgfRules == "Japanese" || sgfRules == "NZ" || sgfRules == "AGA") {
        rules = Rules::parseRules(sgfRules);
      }
      else if(sgfRules == "Ing" || sgfRules == "Ing Goe") {
        rules = Rules::parseRules("Chinese");
        // Ing rules with komi 8 are basically 7.5 with black winning draws.
        if(rules.komi == 8)
          rules.komi = 7.5;
        else if(rules.komi != 7.5)
          return unrecognizedRules();
      }
      else if(Global::isPrefix(sgfRules,"Tang")) {
        rules = Rules::parseRules("Japanese");
        rules.taxRule = Rules::TAX_ALL;
        rulesDisableValueTraining = true; // Since we're not entirely sure on the evaluation, also many games are incomplete
      }
      else if(sgfRules == "Old Chinese") {
        rules = Rules::parseRules("Chinese");
        rulesDisableValueTraining = true; // Since we're not entirely sure on the evaluation, also many games are incomplete
      }
      else {
        if(sgfRules == "W wins jigo") {
          whiteWinsJigo = true;
        }
        bool mentionsKorea = sgfPlaceAndEvent.find("Korea") != string::npos;
        bool mentionsJapan = sgfPlaceAndEvent.find("Japan") != string::npos;
        bool mentionsChina = sgfPlaceAndEvent.find("China") != string::npos || sgfPlaceAndEvent.find("Chinese") != string::npos;
        if((int)mentionsKorea + (int)mentionsJapan + (int)mentionsChina > 1) {
          return unrecognizedRules();
        }

        if(
          mentionsKorea
          || sgfPlaceAndEvent.find("Hanguk Kiweon") != string::npos
          || sgfPlaceAndEvent.find("LG Cup") != string::npos
          || sgfPlaceAndEvent.find("Samsung Cup") != string::npos
          || sgfPlaceAndEvent.find("Seoul") != string::npos
          || sgfPlaceAndEvent.find("BC Card") != string::npos
          || sgfPlaceAndEvent.find("Myeongin") != string::npos
          || sgfPlaceAndEvent.find("Hayago") != string::npos
          || sgfPlaceAndEvent.find("KBS Cup") != string::npos
          || sgfPlaceAndEvent.find("Paedal") != string::npos
          || sgfPlaceAndEvent.find("Kuksu") != string::npos
          || sgfPlaceAndEvent.find("Nongshim Cup") != string::npos
          || sgfPlaceAndEvent.find("Maxim Cup") != string::npos
          || sgfPlaceAndEvent.find("Tong Yang Cup") != string::npos
          || sgfPlaceAndEvent.find("Kiseong") != string::npos
          || sgfPlaceAndEvent.find("Kiwang") != string::npos
          || sgfPlaceAndEvent.find("Ki wang") != string::npos
          || sgfPlaceAndEvent.find("Chaegowi") != string::npos
          || sgfPlaceAndEvent.find("Wangwi") != string::npos
          || sgfPlaceAndEvent.find("GG Auction") != string::npos
          || sgfPlaceAndEvent.find("GS Caltex") != string::npos
          || sgfPlaceAndEvent.find("Ha Ch'an-seok Cup") != string::npos
        ) {
          rules = Rules::parseRules("Korean");
        }
        else if(
          mentionsJapan
          || sgfPlaceAndEvent.find("Nihon Ki-in") != string::npos
          || sgfPlaceAndEvent.find("Kansai Ki-in") != string::npos
          || sgfPlaceAndEvent.find("Tokyo") != string::npos
          || sgfPlaceAndEvent.find("Honinbo") != string::npos
          || sgfPlaceAndEvent.find("Oza") != string::npos
          || sgfPlaceAndEvent.find("Tengen") != string::npos
          || sgfPlaceAndEvent.find("Gosei") != string::npos
          || sgfPlaceAndEvent.find("Judan") != string::npos
          || sgfPlaceAndEvent.find("Ryusei") != string::npos
          || sgfPlaceAndEvent.find("Kisei") != string::npos
          || sgfPlaceAndEvent.find("Meijin") != string::npos
          || sgfPlaceAndEvent.find("NHK Cup") != string::npos
          || sgfPlaceAndEvent.find("Osaka") != string::npos
          || sgfPlaceAndEvent.find("Saikyo") != string::npos
          || sgfPlaceAndEvent.find("Daiwa Cup") != string::npos
          || sgfPlaceAndEvent.find("Castle Game") != string::npos
          || sgfPlaceAndEvent.find("Globis Cup") != string::npos
          || sgfPlaceAndEvent.find("Shinei") != string::npos
          || sgfPlaceAndEvent.find("Shinjin-O") != string::npos
          || sgfPlaceAndEvent.find("Kakusei") != string::npos
          || sgfPlaceAndEvent.find("Fujitsu Cup") != string::npos
          || sgfPlaceAndEvent.find("Toyota") != string::npos
          || sgfPlaceAndEvent.find("Oteai") != string::npos
       ) {
          rules = Rules::parseRules("Japanese");
        }
        else if(
          mentionsChina
          || sgfPlaceAndEvent.find("Beijing") != string::npos
          || sgfPlaceAndEvent.find("Chunlan Cup") != string::npos
          || sgfPlaceAndEvent.find("MLily Cup") != string::npos
          || sgfPlaceAndEvent.find("Lanke Cup") != string::npos
          || sgfPlaceAndEvent.find("CCTV Cup") != string::npos
        ) {
          rules = Rules::parseRules("Chinese");
        }
        else {
          return unrecognizedRules();
        }

        // If komi is unrecorded, just go ahead and use modern komi, maybe some results will differ but otherwise it's not too bad.
        if(sgfKomi != "") {
          //Also rejects NaN and huge values, for which the conversions to int below would be undefined.
          if(!Global::tryStringToFloat(sgfKomi,rules.komi) || !(rules.komi >= Rules::MIN_USER_KOMI && rules.komi <= Rules::MAX_USER_KOMI)) {
            return unrecognizedRules();
          }
        }

        // gogod uses zi for chinese komi, we should check if there's any weirdness
        if(rules.scoringRule == Rules::SCORING_AREA && rules.komi >= 4) {
          return unrecognizedRules();
        }
        if(rules.scoringRule == Rules::SCORING_AREA) {
          rules.komi *= 2;
        }

        if(whiteWinsJigo) {
          if(rules.komi != (int)rules.komi) {
            return unrecognizedRules();
          }
          rules.komi += 0.5f;
        }

        if(!Rules::komiIsIntOrHalfInt(rules.komi)) {
          return unrecognizedRules();
        }
      }
    }
    else if(whatDataSource == "go4go") {
      // Go4Go doesn't list rules, but is only modern games and with non-zi scoring, so just guess the rules based on komi.
      // And basically everything using komi 8 in go4go is "komi 8 but black wins ties
      if(sgfKomi == "6.5")
        rules = Rules::parseRulesWithoutKomi("japanese",6.5);
      else if(sgfKomi == "7.5")
        rules = Rules::parseRulesWithoutKomi("chinese",7.5);
      else if(sgfKomi == "8")
        rules = Rules::parseRulesWithoutKomi("ing",7.5);
      else
        return rejectSgf("GameBadRules","Failed to get rules for sgf: " + fileName);
    }
    else {
      throw StringError("Unknown data source: " + whatDataSource);
    }

    // No friendly pass since we want to complete consistent with strict rules
    rules.friendlyPassOk = false;

    Board board;
    Player nextPla;
    BoardHistory hist;
    try {
      //Set up before replaying so game replay/adjudication, featurization, and targets are all uniform
      //with each other and with the searches (whose setPosition resolves to the same value from params).
      //Only main-phase positions are used below, where a game is cut off once it reaches a cleanup phase, so also
      //start in the main phase even if the sgf records that the game began in a cleanup phase.
      sgf->setupInitialBoardAndHist(rules, board, nextPla, hist, historyModes, /*useBeganInEncorePhase=*/false);
    }
    catch(const StringError& e) {
      return rejectSgf("BadInitialSetup","Bad initial setup in sgf " + fileName + " " + e.what());
    }
    const vector<Move>& sgfMoves = sgf->moves;

    if(sgfMoves.size() > boardArea * 1.5 + 40.0) {
      return rejectSgf("MovesTooManyMoves",
        "Too many moves in sgf " + fileName + ": " + Global::uint64ToString(sgfMoves.size()) + sizeStr);
    }

    enum class Finish { Other, Resign, Time, Score, Incomplete };
    Finish finish = Finish::Other;
    Player sgfGameWinner = C_EMPTY;
    double sgfGameWhiteFinalScore = 0.0;

    if(sgfResult != "") {
      string s = Global::trim(Global::toLower(sgfResult));
      // Remove annotations for score in zi, we don't use the actual score so it doesn't matter if
      // it's inaccurate.
      for(const char* annotation : {" (zi)", " {zi}"}) {
        if(size_t found = s.find(annotation); found != string::npos)
          s.erase(found,5);
      }
      // Remove annotations for ko connecting
      {
        size_t foundConnect = s.find("connect");
        if(foundConnect == string::npos)
          foundConnect = s.find("win");
        if(size_t foundKo = s.find("ko"); foundConnect != string::npos && foundKo != string::npos) {
          size_t foundL = s.find_last_of('(',foundConnect);
          if(foundL == string::npos)
            foundL = s.find_last_of('{',foundConnect);
          size_t foundR = s.find_first_of(')',foundKo);
          if(foundR == string::npos)
            foundR = s.find_first_of('}',foundKo);
          if(foundL != string::npos && foundKo != string::npos && foundL < foundR) {
            s.erase(foundL, foundR-foundL+1);
            s = Global::trim(s);
          }
        }
      }

      // Don't use games with time penalty that might have changed result
      if(s.find("time penalty") != string::npos)
        rulesDisableValueTraining = true;

      const bool black = Global::isPrefix(s,"b+") || Global::isPrefix(s,"black+");
      const bool white = Global::isPrefix(s,"w+") || Global::isPrefix(s,"white+");
      const bool shortName = (black || white) && s[1] == '+';
      const string suffix = (black || white) ? s.substr(s.find('+')+1) : "";
      sgfGameWinner = black ? P_BLACK : white ? P_WHITE : C_EMPTY;

      auto invalidScore = [&]() {
        logger.write("Game ended with invalid score " + fileName + " result " + sgfResult + sizeStr);
        reportSgfDone(false,"ResultInvalidScore");
      };
      // Preserve the original SGF spellings: long result names require b+ or w+.
      if(suffix == "r" || (shortName && suffix == "resign"))
        finish = Finish::Resign;
      else if(suffix == "t" || (shortName && suffix == "time"))
        finish = Finish::Time;
      else if(suffix == "f" || (shortName && suffix == "forfeit") || s == "void" || s == "?")
        finish = Finish::Other;
      else if(s == "draw" || s == "0" || s == "jigo")
        finish = Finish::Score;
      else if((black || white) && Global::tryStringToDouble(suffix,sgfGameWhiteFinalScore)) {
        if(!std::isfinite(sgfGameWhiteFinalScore) || std::abs(sgfGameWhiteFinalScore) >= boardArea)
          return invalidScore();
        finish = Finish::Score;
        if(black)
          sgfGameWhiteFinalScore *= -1;
        if(sgfGameWhiteFinalScore == 0.0)
          sgfGameWinner = C_EMPTY;
      }
      else {
        const bool incomplete = containsAny(s,{"oves beyond","oves after","urther moves"})
          && containsAny(s,{"not known","not recorded","not given","no further","omitted"});
        if(incomplete || s == "b+" || s == "w+") {
          if(!black && !white && !Global::isPrefix(s,"draw") && !Global::isPrefix(s,"jigo"))
            return invalidScore();
          finish = Finish::Incomplete;
        }
        else
          return rejectSgf("ResultUnknown","Game ended with unknown result " + fileName + " result " + sgfResult);
      }
    }

    bool assumeMultipleStartingBlackMovesAreHandicap;
    int overrideNumHandicapStones = -1;
    bool tcIsUnknown = false;
    bool tcIsNone = false;
    bool tcIsAbsolute = false;
    bool tcIsSimple = false;
    bool tcIsByoYomi = false;
    bool tcIsCanadian = false;
    bool tcIsFischer = false;
    double mainTimeSeconds = 0.0;
    double periodTimeSeconds = 0.0;
    int byoYomiPeriods = 0;
    int canadianMoves = 0;
    SimpleDate gameDate;
    int sgfSource;
    if(whatDataSource == "ogs" || whatDataSource == "kgs") {
      assumeMultipleStartingBlackMovesAreHandicap = false;
      if(sgfHandicapParsed >= 0)
        overrideNumHandicapStones = sgfHandicapParsed;

      if(sgfTM != "" && sgfOT != "") {
        tcIsByoYomi = sgfOT.find(" byo-yomi") != string::npos;
        tcIsFischer = !tcIsByoYomi && sgfOT.find(" fischer") != string::npos;
        tcIsSimple = !tcIsByoYomi && !tcIsFischer && sgfOT.find(" simple") != string::npos;
        tcIsCanadian = !tcIsByoYomi && !tcIsFischer && !tcIsSimple &&
          (sgfOT.find(" canadian") != string::npos || sgfOT.find(" Canadian") != string::npos);
        if(tcIsByoYomi || tcIsFischer || tcIsSimple || tcIsCanadian) {
          mainTimeSeconds = Global::stringToDouble(sgfTM);
          const string field = Global::split(sgfOT,' ').at(0);
          int count = 1;
          if(tcIsByoYomi || tcIsCanadian) {
            const vector<string> pieces = Global::split(field,tcIsByoYomi ? 'x' : '/');
            if(pieces.size() != 2)
              throw StringError("Could not parse OT: " + sgfOT);
            count = Global::stringToInt(pieces[0]);
            if(tcIsByoYomi)
              byoYomiPeriods = count;
            else
              canadianMoves = count;
            periodTimeSeconds = Global::stringToDouble(pieces[1]);
          }
          else
            periodTimeSeconds = Global::stringToDouble(field);
          if(count <= 0 || count > 1000 || !std::isfinite(periodTimeSeconds) ||
             periodTimeSeconds <= 0 || periodTimeSeconds > 100000000) {
            return rejectSgf("BadTimeControl","Could not parse OT: " + sgfOT);
          }
          // Compare Canadian periods using their per-move time.
          if(tcIsCanadian)
            periodTimeSeconds /= canadianMoves;
        }
        if(!std::isfinite(mainTimeSeconds) || mainTimeSeconds < 0 || mainTimeSeconds > 1000000000)
          throw StringError("Could not parse TM: " + sgfTM);
      }
      else if(sgfTM != "") {
        tcIsAbsolute = true;
        mainTimeSeconds = Global::stringToDouble(sgfTM);
        if(!std::isfinite(mainTimeSeconds) || mainTimeSeconds <= 0 || mainTimeSeconds > 1000000000)
          throw StringError("Could not parse TM: " + sgfTM);
      }
      else if(sgfOT != "") {
        throw StringError("Unexpected OGS/KGS time control with OT only: " + sgfOT + " in " + fileName);
      }
      else {
        tcIsNone = true;
      }

      gameDate = SimpleDate(sgfDate);
      sgfSource = whatDataSource == "ogs" ? SGFMetadata::SOURCE_OGS : SGFMetadata::SOURCE_KGS;
    }
    else if(whatDataSource == "fox") {
      assumeMultipleStartingBlackMovesAreHandicap = false;
      if(sgfHandicapParsed >= 0)
        overrideNumHandicapStones = sgfHandicapParsed;

      if(sgfTM != "" && sgfTC != "" && sgfTT != "") {
        tcIsByoYomi = true;
        mainTimeSeconds = Global::stringToDouble(sgfTM);
        byoYomiPeriods = Global::stringToInt(sgfTC);
        periodTimeSeconds = Global::stringToDouble(sgfTT);
        if(byoYomiPeriods <= 0 || byoYomiPeriods > 1000 || !std::isfinite(periodTimeSeconds) || periodTimeSeconds <= 0 || periodTimeSeconds > 100000000)
          return rejectSgf("BadTimeControl","Could not parse time control: " + sgfTM + " " + sgfTC + " " + sgfTT);
      }
      else if(sgfTM != "") {
        tcIsAbsolute = true;
        mainTimeSeconds = Global::stringToDouble(sgfTM);
        if(!std::isfinite(mainTimeSeconds) || mainTimeSeconds <= 0 || mainTimeSeconds > 1000000000)
          throw StringError("Could not parse TM: " + sgfTM);
      }
      else {
        throw StringError("Unexpected Fox time control: " + sgfTimeControl + " in " + fileName);
      }

      gameDate = SimpleDate(sgfDate);
      sgfSource = SGFMetadata::SOURCE_FOX;
    }
    else if(whatDataSource == "gogod") {
      assumeMultipleStartingBlackMovesAreHandicap = false;
      if(sgfHandicapParsed >= 0)
        overrideNumHandicapStones = sgfHandicapParsed;

      //gogod doesn't seem to have TC
      tcIsUnknown = true;

      // Handle unusual date annotations
      string sgfDateToParse;
      size_t startIdx = sgfDate.find_first_of("0123456789");
      if(startIdx != string::npos
         && sgfDate.size() >= startIdx+4
         && Global::isDigit(sgfDate[startIdx+1])
         && Global::isDigit(sgfDate[startIdx+2])
         && Global::isDigit(sgfDate[startIdx+3])
      ) {
        if(sgfDate.size() >= startIdx+7
           && sgfDate[startIdx+4] == '-'
           && Global::isDigit(sgfDate[startIdx+5])
           && Global::isDigit(sgfDate[startIdx+6])
        ) {
          if(sgfDate.size() >= startIdx+10
             && sgfDate[startIdx+7] == '-'
             && Global::isDigit(sgfDate[startIdx+8])
             && Global::isDigit(sgfDate[startIdx+9])
          ) {
            sgfDateToParse = sgfDate.substr(startIdx,10);
          }
          else {
            sgfDateToParse = sgfDate.substr(startIdx,7) + "-01";
          }
        }
        else {
          sgfDateToParse = sgfDate.substr(startIdx,4) + "-01-01";
        }
      }
      else
        return rejectSgf("GameDateParsing","Unable to handle date" + fileName + ": " + sgfDate);

      if(Global::isSuffix(sgfDateToParse,"-00-00"))
        sgfDateToParse = Global::chopSuffix(sgfDateToParse,"-00-00") + "-01-01";
      else if(Global::isSuffix(sgfDateToParse,"-00"))
        sgfDateToParse = Global::chopSuffix(sgfDateToParse,"-00") + "-01";

      try {
        gameDate = SimpleDate(sgfDateToParse);
      }
      catch(const StringError& e) {
        return rejectSgf("GameBadDate","Failed to get date for sgf: " + fileName + " " + e.what());
      }
      sgfSource = SGFMetadata::SOURCE_GOGOD;
    }
    else if(whatDataSource == "go4go") {
      assumeMultipleStartingBlackMovesAreHandicap = false;
      if(sgfHandicapParsed >= 0)
        overrideNumHandicapStones = sgfHandicapParsed;
      tcIsUnknown = true;
      gameDate = SimpleDate(sgfDate);
      sgfSource = SGFMetadata::SOURCE_GO4GO;
    }
    else {
      throw StringError("Unknown data source: " + whatDataSource);
    }

    // Error check
    if(foundKgsEntry) {
      if(overrideNumHandicapStones > 0 && overrideNumHandicapStones != kgsEntry.handicap)
        throw StringError("Handicap doesn't match csv for " + fileName);
      float k;
      if(Global::tryStringToFloat(sgfKomi,k) && k != kgsEntry.komi)
        throw StringError("Komi doesn't match csv for " + fileName);
      if(finish == Finish::Score && sgfGameWhiteFinalScore != kgsEntry.result)
        throw StringError("Score doesn't match csv for " + fileName);
    }

    SGFMetadata sgfMeta;
    try {
      parseSGFRank(sgfBRank, sgfMeta.inverseBRank, sgfMeta.bIsUnranked, sgfMeta.bRankIsUnknown, whatDataSource);
      parseSGFRank(sgfWRank, sgfMeta.inverseWRank, sgfMeta.wIsUnranked, sgfMeta.wRankIsUnknown, whatDataSource);
    }
    catch(const std::exception& e) {
      return rejectSgf("GameBadRankParse","Failed to get rules for sgf: " + fileName + " " + e.what());
    }
    sgfMeta.bIsHuman = !isBotB;
    sgfMeta.wIsHuman = !isBotW;
    sgfMeta.gameIsUnrated = !sgfGameIsRated;
    sgfMeta.gameRatednessIsUnknown = sgfGameRatednessIsUnknown;

    sgfMeta.tcIsUnknown = tcIsUnknown;
    sgfMeta.tcIsNone = tcIsNone;
    sgfMeta.tcIsAbsolute = tcIsAbsolute;
    sgfMeta.tcIsSimple = tcIsSimple;
    sgfMeta.tcIsByoYomi = tcIsByoYomi;
    sgfMeta.tcIsCanadian = tcIsCanadian;
    sgfMeta.tcIsFischer = tcIsFischer;

    sgfMeta.mainTimeSeconds = mainTimeSeconds;
    sgfMeta.periodTimeSeconds = periodTimeSeconds;
    sgfMeta.byoYomiPeriods = byoYomiPeriods;
    sgfMeta.canadianMoves = canadianMoves;

    sgfMeta.gameDate = gameDate;

    sgfMeta.source = sgfSource;
    sgfMeta.initialized = true;

    const int consecBlackMovesTurns = 6 + boardArea / 40;
    const int skipEarlyPassesTurns = 12 + boardArea / 20;
    const int disallowEarlyPassesTurns = 14 + boardArea / 10;
    const int minGameLenToWrite = 15 + boardArea / 8;
    const int maxKataFinishMoves = 30 + boardArea / 5;

    // If there are any passes in the early moves, start only on the move after the latest such pass.
    int startGameAt = 0;
    for(size_t m = 0; m<sgfMoves.size() && m < skipEarlyPassesTurns; m++) {
      if(sgfMoves[m].loc == Board::PASS_LOC)
        startGameAt = m+2;
    }
    // If there are any passes in moves semi-early moves, reject, we're invalid.
    for(size_t m = skipEarlyPassesTurns; m<sgfMoves.size() && m < disallowEarlyPassesTurns; m++) {
      if(sgfMoves[m].loc == Board::PASS_LOC) {
        logger.write(
          "Pass during moves " +
          Global::intToString(skipEarlyPassesTurns) + "-" + Global::intToString(disallowEarlyPassesTurns)
          + " in " + fileName + sizeStr
        );
        return reportSgfDone(false,"MovesSemiEarlyPass");
      }
    }

    // If there are multiple black moves in a row to start, start at the last one.
    for(size_t m = 1; m<sgfMoves.size() && m < consecBlackMovesTurns; m++) {
      if(sgfMoves[m].pla == P_BLACK && sgfMoves[m-1].pla == P_BLACK) {
        startGameAt = std::max(startGameAt,(int)m);
      }
    }

    if(startGameAt >= sgfMoves.size()) {
      if(verbosity >= 2)
        logger.write("Game too short overlaps with start in " + fileName + " turns " + Global::uint64ToString(sgfMoves.size()) + sizeStr);
      return reportSgfDone(false,"MovesTooShortOverlaps");
    }

    // Fastforward through initial bit before we start
    for(size_t m = 0; m<startGameAt; m++) {
      Move move = sgfMoves[m];

      // Quit out if according to our rules, we already finished the game, or we're somehow in a cleanup phase
      if(hist.isGameFinished || hist.encorePhase > 0)
        return rejectSgf("MovesUnexpectedGameEndNearStart","Game unexpectedly ended near start in " + fileName + sizeStr);
      if(!hist.isLegal(board,move.loc,move.pla)) {
        return rejectSgf("MovesIllegalMoveNearStart",
          "Illegal move near start in " + fileName + " move " + Location::toString(move.loc, board.x_size, board.y_size) + sizeStr);
      }
      hist.makeBoardMoveAssumeLegal(board,move.loc,move.pla,NULL,/*preventEncore=*/false);
    }

    // Use the actual first player of the game.
    nextPla = sgfMoves[startGameAt].pla;

    // Set up handicap behavior
    hist.setAssumeMultipleStartingBlackMovesAreHandicap(assumeMultipleStartingBlackMovesAreHandicap);
    hist.setOverrideNumHandicapStones(overrideNumHandicapStones);
    int numExtraBlack = hist.computeNumHandicapStones();

    const double drawEquivalentWinsForWhite = 0.5;
    const Player playoutDoublingAdvantagePla = C_EMPTY;
    const double playoutDoublingAdvantage = 0.0;

    vector<Board> boards;
    vector<BoardHistory> hists;
    vector<Player> nextPlas;
    vector<ValueTargets> whiteValueTargets;
    vector<Loc> moves;
    vector<vector<PolicyTargetMove>> policyTargets;
    vector<double> trainingWeights;

    for(size_t m = startGameAt; m<sgfMoves.size()+1; m++) {
      boards.push_back(board);
      hists.push_back(hist);
      nextPlas.push_back(nextPla);

      ValueTargets targets = makeWhiteValueTarget(
        board, hist, nextPla, drawEquivalentWinsForWhite, playoutDoublingAdvantagePla, playoutDoublingAdvantage, nnEval
      );
      whiteValueTargets.push_back(targets);

      if(m >= sgfMoves.size())
        break;
      // Quit out if according to our rules, we already finished the game, or we're somehow in a cleanup phase
      if(hist.isGameFinished || hist.encorePhase > 0)
        break;

      Move move = sgfMoves[m];
      moves.push_back(move.loc);
      policyTargets.emplace_back();
      policyTargets[policyTargets.size()-1].emplace_back(move.loc,1);

      // We want policies learned from human moves to be compatible with KataGo using them in a search which may use
      // stricter computer rules. So if a player passes, we do NOT train on it. And do NOT train on the opponent's response
      // to a pass, to avoid nonpunishment of bad passes under strict game end rules.
      double trainingWeight = 1.0;
      if(move.loc == Board::PASS_LOC || (moves.size() > 1 && moves[moves.size()-2] == Board::PASS_LOC))
        trainingWeight = 0.0;
      trainingWeights.push_back(trainingWeight);

      // Bad data checks
      if(move.pla != nextPla && m > 0) {
        return rejectSgf("MovesNonAlternating",
          "Bad SGF " + fileName + " due to non-alternating players on turn " + Global::intToString(m));
      }
      if(!hist.isLegal(board,move.loc,move.pla)) {
        return rejectSgf("MovesIllegal",
          "Illegal move in " + fileName + " turn " + Global::intToString(m) + " move " + Location::toString(move.loc, board.x_size, board.y_size));
      }
      hist.makeBoardMoveAssumeLegal(board,move.loc,move.pla,NULL,/*preventEncore=*/false);
      nextPla = getOpp(move.pla);
    }

    // Now that we finished game play from the SGF, pop off as many passes as possible
    while(moves.size() > 0 && moves[moves.size()-1] == Board::PASS_LOC) {
      boards.pop_back();
      hists.pop_back();
      nextPlas.pop_back();
      whiteValueTargets.pop_back();
      moves.pop_back();
      policyTargets.pop_back();
      trainingWeights.pop_back();

      board = boards[boards.size()-1];
      hist = hists[hists.size()-1];
      nextPla = nextPlas[nextPlas.size()-1];
    }

    if(policyTargets.size() < minGameLenToWrite) {
      if(verbosity >= 2)
        logger.write("Game too short in " + fileName + " turns " + Global::uint64ToString(policyTargets.size()) + sizeStr);
      return reportSgfDone(false,"MovesTooShort");
    }

    int endIdxFromSgf = (int)policyTargets.size();
    (void)endIdxFromSgf;

    string usageStr;
    float valueTargetWeight = 0.0f;
    bool hasOwnershipTargets = false;
    bool hasForcedWinner = false; // Did we manually modify value targets to declare the winner?
    Color finalOwnership[Board::MAX_ARR_SIZE];
    Color finalFullArea[Board::MAX_ARR_SIZE];
    float finalWhiteScoring[Board::MAX_ARR_SIZE];
    std::fill(finalFullArea,finalFullArea+Board::MAX_ARR_SIZE,C_EMPTY);
    std::fill(finalOwnership,finalOwnership+Board::MAX_ARR_SIZE,C_EMPTY);
    std::fill(finalWhiteScoring,finalWhiteScoring+Board::MAX_ARR_SIZE,0.0f);

    // If this was a scored position, fill out the remaining turns with KataGo making moves, just to clean
    // up the position and carry out encore for JP-style rules.
    if(finish == Finish::Score && !rulesDisableValueTraining) {
      Search* search = threadSearchers[threadIdx];

      // Before we have KataGo play anything, require KataGo to agree that the game ended in a position
      // that was basically finished.
      bool gameIsNearEnd = false;
      {
        // Search with each player to move. The history only allows moves by hist.presumedNextMovePla, so for the other
        // player, runWholeSearchAndGetMove keeps the board but clears the history.
        ReportedSearchValues valuesIfBlackFirst;
        vector<double> ownershipIfBlackFirst;
        {
          search->setPosition(hist.presumedNextMovePla,board,hist);
          search->runWholeSearchAndGetMove(P_BLACK);
          valuesIfBlackFirst = search->getRootValuesRequireSuccess();
          ownershipIfBlackFirst = search->getAverageTreeOwnership();
        }
        ReportedSearchValues valuesIfWhiteFirst;
        vector<double> ownershipIfWhiteFirst;
        {
          search->setPosition(hist.presumedNextMovePla,board,hist);
          search->runWholeSearchAndGetMove(P_WHITE);
          valuesIfWhiteFirst = search->getRootValuesRequireSuccess();
          ownershipIfWhiteFirst = search->getAverageTreeOwnership();
        }

        double absAvgLead = abs(0.5 * (valuesIfBlackFirst.lead + valuesIfWhiteFirst.lead));
        double leadDiff = abs(valuesIfBlackFirst.lead - valuesIfWhiteFirst.lead);
        double winlossDiff = abs(valuesIfBlackFirst.winLossValue - valuesIfWhiteFirst.winLossValue);
        // Remaining difference between side to move is less than 4 pointsish, and the winrate is close
        if(leadDiff < 3.5 + 0.05 * absAvgLead && winlossDiff < 0.2) {
          gameIsNearEnd = PlayUtils::isGameNearEndByOwnership(
            board, ownershipIfBlackFirst, ownershipIfWhiteFirst, nnEval->getNNXLen()
          );
        }
      }

      if(!gameIsNearEnd) {
        logger.write("SGF " + fileName + " ended with score but is not near ending position");
        // if(verbosity >= 3) {
        //   ostringstream out;
        //   out << board << endl;
        //   logger.write(out.str());
        // }
        valueTargetWeight = 0.0f;
        hasOwnershipTargets = false;
        usageStr = "NoValueScoredNotNearEnding";
      }
      else {
        bool gameFinishedProperly = false;
        vector<Loc> locsBuf;
        vector<double> playSelectionValuesBuf;
        for(int extraM = 0; extraM<maxKataFinishMoves; extraM++) {
          search->setPosition(nextPla,board,hist);
          Loc moveLoc = search->runWholeSearchAndGetMove(nextPla);

          moves.push_back(moveLoc);
          policyTargets.emplace_back();
          // With -max-visits 1 the root has no children and the move above came from the raw policy, so use that as the target too.
          Play::extractPolicyTarget(policyTargets.back(),search,search->rootNode,locsBuf,playSelectionValuesBuf,/*allowDirectPolicyMoves=*/true);

          // KataGo cleanup moves get weighted a tiny bit, so we can preserve the instinct to cleanup
          // in the right way for strict rules as according to KataGo's cleanup instincts.
          trainingWeights.push_back(0.05);

          bool suc = hist.isLegal(board,moveLoc,nextPla);
          testAssert(suc);

          hist.makeBoardMoveAssumeLegal(board,moveLoc,nextPla,NULL,/*preventEncore=*/false);
          nextPla = getOpp(nextPla);

          boards.push_back(board);
          hists.push_back(hist);
          nextPlas.push_back(nextPla);

          ValueTargets targets = makeWhiteValueTarget(
            board, hist, nextPla, drawEquivalentWinsForWhite, playoutDoublingAdvantagePla, playoutDoublingAdvantage, nnEval
          );
          whiteValueTargets.push_back(targets);

          if(hist.isGameFinished) {
            gameFinishedProperly = true;
            break;
          }
        }

        if(gameFinishedProperly) {
          // Ownership stuff!
          hasOwnershipTargets = true;
          hists[hists.size()-1].endAndScoreGameNow(board,finalOwnership);
          board.calculateArea(finalFullArea, true, true, true, hist.suicideLegalForPassAlive());
          NNInputs::fillScoring(board,finalOwnership,hist.rules.taxRule == Rules::TAX_ALL,finalWhiteScoring);

          // Make sure KataGo didn't leave huge unscored regions due to passing weirdness, and make sure the scoring agrees with
          // a historyless nn eval of the position.
          bool weirdScoringState = false;
          {
            NNResultBuf buf;
            const int maxHistory = 0;
            getNNEval(board,hist,nextPla,drawEquivalentWinsForWhite,playoutDoublingAdvantagePla,playoutDoublingAdvantage,maxHistory,nnEval,buf);
            int ownershipDisagreeCount = 0;
            int unscoredCount = 0;
            Location::forEachPoint(board.x_size,board.y_size,[&](int x, int y, Loc loc) {
              int pos = NNPos::xyToPos(x,y,nnEval->getNNXLen());
              if(buf.result->whiteOwnerMap[pos] > 0.90 && finalOwnership[loc] != P_WHITE)
                ownershipDisagreeCount += 1;
              else if(buf.result->whiteOwnerMap[pos] < -0.90 && finalOwnership[loc] != P_BLACK)
                ownershipDisagreeCount += 1;

              if(finalOwnership[loc] == C_EMPTY)
                unscoredCount += 1;
            });

            const double maxFractionOfBoardUnscored = 0.01 + 5.0 / boardArea;
            const double maxFractionOfBoardDisagree = 0.01 + 5.0 / boardArea;
            if(
              unscoredCount > boardArea * maxFractionOfBoardUnscored ||
              ownershipDisagreeCount > boardArea * maxFractionOfBoardDisagree
            ) {
              weirdScoringState = true;
            }
          }

          // Does our result match the sgf recorded result for winner?
          // If no, reduce weight a lot
          // Also check for weird scoring state
          if(weirdScoringState) {
            logger.write("SGF " + fileName + " ended with score and was finishable but scoring state was weird");
            valueTargetWeight = 0.0;
            hasOwnershipTargets = false;
            usageStr = "NoValueWeirdScoringState";
            if(verbosity >= 3) {
              ostringstream out;
              out << endIdxFromSgf << endl;
              out << boards[endIdxFromSgf] << endl;
              out << boards.size() << endl;
              out << board << endl;
              WriteSgf::writeSgf(out, "", "", hist, NULL, true, true);
              logger.write(out.str());
            }
          }
          else if(hist.winner == sgfGameWinner) {
            if(verbosity >= 2)
              logger.write("SGF " + fileName + " ended with score and was good data " + Global::uint64ToString(moves.size()-endIdxFromSgf));
            valueTargetWeight = 1.0f;
            usageStr = "GoodValueAndOwnerScored";
          }
          else {
            logger.write("SGF " + fileName + " ended with score and was finishable but got different result than sgf " + Global::uint64ToString(moves.size()-endIdxFromSgf));
            valueTargetWeight = 0.1f;
            usageStr = "LowWeightValueAndOwnerDisagreeingResult";
            if(verbosity >= 3) {
              ostringstream out;
              out << endIdxFromSgf << endl;
              out << boards[endIdxFromSgf] << endl;
              out << boards.size() << endl;
              out << board << endl;
              WriteSgf::writeSgf(out, "", "", hist, NULL, true, true);
              logger.write(out.str());
            }
          }
        }
        else {
          logger.write("SGF " + fileName + " ended with score but it doesn't finish in a reasonable time");
          if(verbosity >= 3) {
            ostringstream out;
            out << endIdxFromSgf << endl;
            out << boards[endIdxFromSgf] << endl;
            out << boards.size() << endl;
            out << board << endl;
            logger.write(out.str());
          }
          valueTargetWeight = 0.0f;
          hasOwnershipTargets = false;
          usageStr = "NoValueDoesntFinish";
        }
      }
    }
    else if((finish == Finish::Resign || finish == Finish::Time) && !rulesDisableValueTraining) {
      const double whiteFinalWinProb = std::max(whiteValueTargets[whiteValueTargets.size()-1].win, 0.0f);
      const double whiteFinalLossProb = std::max(whiteValueTargets[whiteValueTargets.size()-1].loss, 0.0f);
      if(sgfGameWinner == P_WHITE) {
        valueTargetWeight = 2.0f * (float)std::max(0.0, whiteFinalWinProb - 0.5);

        // Assume white catches up in score at the same rate from turn 0 to 200 - does that leave white ahead?
        if(numExtraBlack > 0 && board.x_size == 19 && board.y_size == 19 && whiteValueTargets.size() < 200 && whiteValueTargets.size() > 30) {
          double change = whiteValueTargets[whiteValueTargets.size()-1].lead - whiteValueTargets[0].lead;
          double extrapolatedChange = change * (200.0 / whiteValueTargets.size());
          if(whiteValueTargets[0].lead + extrapolatedChange > 0.5) {
            // Black resigned while ahead, but white was catching up in a handicp game, so count full weight.
            valueTargetWeight = 1.0f;
            usageStr = "FullValueBlackHandicapResign";
          }
        }
        hasOwnershipTargets = false;
        hasForcedWinner = true;
        whiteValueTargets[whiteValueTargets.size()-1] = makeForcedWinnerValueTarget(P_WHITE);
        usageStr = (
          valueTargetWeight <= 0.0 ? "NoValue" :
          valueTargetWeight <= 0.9 ? "ReducedValue" :
          "FullValue"
        );
      }
      else if(sgfGameWinner == P_BLACK) {
        // Player resigned when they were still ahead. Downweight and/or don't use.
        valueTargetWeight = 2.0f * (float)std::max(0.0, whiteFinalLossProb - 0.5);
        hasOwnershipTargets = false;
        hasForcedWinner = true;
        whiteValueTargets[whiteValueTargets.size()-1] = makeForcedWinnerValueTarget(P_BLACK);
        usageStr = (
          valueTargetWeight <= 0.0 ? "NoValue" :
          valueTargetWeight <= 0.9 ? "ReducedValue" :
          "FullValue"
        );
      }
      else {
        ASSERT_UNREACHABLE;
      }
      // For games ending by time, treat them similarly to resigns except use a lower and sharper weighting for outcome.
      // Square so that we require the winrate to have been more clear to accept such a loss, and further downeight by constant factor.
      if(finish == Finish::Time) {
        valueTargetWeight = 0.5f * valueTargetWeight * valueTargetWeight;
        usageStr += "EndedByTime";
      }
      else {
        usageStr += "EndedByResign";
      }
    }
    else if(finish == Finish::Incomplete && !rulesDisableValueTraining) {
      const double whiteFinalWinProb = std::max(whiteValueTargets[whiteValueTargets.size()-1].win, 0.0f);
      const double whiteFinalLossProb = std::max(whiteValueTargets[whiteValueTargets.size()-1].loss, 0.0f);
      if(sgfGameWinner == P_WHITE) {
        // Downweight results that are really very contrary to the lead as misrecords but otherwise use it.
        valueTargetWeight = (float)pow(whiteFinalWinProb, 0.25);
        hasOwnershipTargets = false;
        hasForcedWinner = true;
        whiteValueTargets[whiteValueTargets.size()-1] = makeForcedWinnerValueTarget(P_WHITE);
        usageStr = (
          valueTargetWeight <= 0.0 ? "NoValue" :
          valueTargetWeight <= 0.9 ? "ReducedValue" :
          "FullValue"
        );
      }
      else if(sgfGameWinner == P_BLACK) {
        // Downweight results that are really very contrary to the lead as misrecords but otherwise use it.
        valueTargetWeight = (float)pow(whiteFinalLossProb, 0.25);
        hasOwnershipTargets = false;
        hasForcedWinner = true;
        whiteValueTargets[whiteValueTargets.size()-1] = makeForcedWinnerValueTarget(P_BLACK);
      }
      else if(sgfGameWinner == C_EMPTY) {
        // Downweight results that are really very contrary to the lead as misrecords but otherwise use it.
        valueTargetWeight = (float)pow(whiteFinalWinProb * whiteFinalLossProb, 0.25);
        hasOwnershipTargets = false;
        hasForcedWinner = true;
        whiteValueTargets[whiteValueTargets.size()-1] = makeForcedWinnerValueTarget(C_EMPTY);
      }
      else {
        ASSERT_UNREACHABLE;
      }

      usageStr = (
        valueTargetWeight <= 0.0 ? "NoValue" :
        valueTargetWeight <= 0.9 ? "ReducedValue" :
        "FullValue"
      );
      usageStr += "EndedButRecordIncomplete";
    }
    else {
      valueTargetWeight = 0.0f;
      hasOwnershipTargets = false;
      usageStr += "NoValueOtherResult";
    }

    // Everything in gogod is sketchy for value learning, due to the uneven mix of data
    // and very different komis.
    if(whatDataSource == "gogod") {
      valueTargetWeight *= 0.2f;
    }

    // The lead target needs to be the final game outcome because otherwise it will just learn to
    // judge what KataGo's notion of the lead is which is not reflective of the player level
    // being modeled.
    // Only fill in the lead when we have ownership targets, with the game scored correctly.
    // Lead is going to be pretty high variance,
    if(hasOwnershipTargets) {
      testAssert(!hasForcedWinner);
      for(size_t m = 0; m<whiteValueTargets.size()-1; m++) {
        const ValueTargets& finalTargets = whiteValueTargets[whiteValueTargets.size()-1];
        whiteValueTargets[m].hasLead = true;
        whiteValueTargets[m].lead = finalTargets.score;
      }
    }

    // No q value targets for sgf data, but the data writer expects an entry for every turn.
    const std::vector<QValueTargets> whiteQValueTargets(whiteValueTargets.size());

    for(size_t m = 0; m<policyTargets.size(); m++) {
      int turnIdx = (int)m;
      int64_t unreducedNumVisits = 0;
      const double policySurprise = 0;
      const double policyEntropy = 0;
      const double searchEntropy = 0;

      NNRawStats nnRawStats;
      nnRawStats.whiteWinLoss = 0;
      nnRawStats.whiteScoreMean = 0;
      nnRawStats.policyEntropy = 0;

      // If we manually hacked the td value, prevent an abrupt game end with a forced value from biasing it too much
      // by disabling the td targets if we get too close.
      float tdValueTargetWeight = valueTargetWeight;
      if(hasForcedWinner && whiteValueTargets.size() - m < (5 + boardArea / 8)) {
        tdValueTargetWeight = 0.0f;
      }

      // Lead is going to be a lot higher variance than KataGo normally handles, so reduce it a bunch.
      float leadTargetWeightFactor = 0.25f;

      const bool isSidePosition = false;
      const int numNeuralNetsBehindLatest = 0;
      const Hash128 gameHash;
      const std::vector<ChangedNeuralNet*> changedNeuralNets;
      const bool hitTurnLimit = false;
      const int mode = 0;

      if(
        trainingWeights[m] > 1e-8
        && ((nextPlas[m] == P_BLACK && shouldTrainB) || (nextPlas[m] == P_WHITE && shouldTrainW))
        && rand.nextDouble() < keepProb
      ) {
        dataBuffer->addRow(
          boards[m],
          hists[m],
          nextPlas[m],
          hists[0],
          hists[hists.size()-1],
          turnIdx,
          (float)trainingWeights[m],
          unreducedNumVisits,
          &policyTargets[m],
          (m+1 < policyTargets.size() && rand.nextDouble() < trainingWeights[m+1] ? &policyTargets[m+1] : NULL),
          policySurprise,
          policyEntropy,
          searchEntropy,
          whiteValueTargets,
          whiteQValueTargets,
          turnIdx,
          valueTargetWeight,
          tdValueTargetWeight,
          leadTargetWeightFactor,
          nnRawStats,
          &boards[boards.size()-1],
          (hasOwnershipTargets ? finalFullArea : NULL),
          (hasOwnershipTargets ? finalOwnership : NULL),
          (hasOwnershipTargets ? finalWhiteScoring : NULL),
          &boards,
          isSidePosition,
          numNeuralNetsBehindLatest,
          drawEquivalentWinsForWhite,
          playoutDoublingAdvantagePla,
          playoutDoublingAdvantage,
          gameHash,
          changedNeuralNets,
          hitTurnLimit,
          numExtraBlack,
          mode,
          &sgfMeta,
          rand
        );
      }
    }

    if(dataBuffer->curRows >= maxApproxRowsPerTrainFile)
      saveDataBuffer(dataBuffer,rand);

    {
      std::lock_guard<std::mutex> lock(statsLock);
      countGame(accepted,shouldTrainB,shouldTrainW);
      acceptedGameCountByUsage[usageStr] += 1;
      acceptedGameCountByYear[Global::intToString(gameDate.year)] += 1;
    }

    reportSgfDone(true,"Used");
  };

  Parallel::iterRange(
    numWorkerThreads,
    std::min(maxFilesToLoad,sgfFiles.size()),
    logger,
    std::function<void(int,size_t)>(processSgf)
  );

  auto saveDataBufferJob = [&](int /*threadIdx*/, size_t bufferToSaveIdx) {
    Rand& rand = *threadRands[bufferToSaveIdx];
    if(TrainingWriteBuffers* dataBuffer = threadDataBuffers[bufferToSaveIdx]; dataBuffer->curRows > 0)
      saveDataBuffer(dataBuffer,rand);
  };

  Parallel::iterRange(
    std::min(8,numWorkerThreads),
    numWorkerThreads,
    logger,
    std::function<void(int,size_t)>(saveDataBufferJob)
  );

  auto printGameCountsMap = [&](
    const std::map<string,int64_t>& counts,
    const string& label,
    bool sortByCount,
    std::map<string,int64_t>* accCounts
  ) {
    logger.write("===================================================");
    logger.write("Counts by " + label);
    std::vector<std::pair<string, int64_t>> pairVec(counts.begin(), counts.end());
    if(sortByCount) {
      std::sort(
        pairVec.begin(),
        pairVec.end(),
        [](const std::pair<string, int64_t>& a, const std::pair<string, int64_t>& b) {
          return a.second > b.second;
        }
      );
    }
    for(const auto& keyAndCount: pairVec) {
      const string& key = keyAndCount.first;
      if(accCounts != NULL && contains(*accCounts,key)) {
        logger.write(key + ": " + Global::int64ToString(keyAndCount.second) + " (acc " + Global::int64ToString((*accCounts)[key]) + ")");
      }
      else {
        logger.write(key + ": " + Global::int64ToString(keyAndCount.second));
      }
    }
    logger.write("===================================================");
  };
  auto printBoth = [&](Counts GameCounts::*field, const string& label, bool sortByCount) {
    printGameCountsMap(seen.*field,label,sortByCount,&(accepted.*field));
    printGameCountsMap(accepted.*field,label+" (accepted)",sortByCount,nullptr);
  };
  printBoth(&GameCounts::username,"username",true);
  printBoth(&GameCounts::rank,"rank",false);
  printBoth(&GameCounts::bSize,"bSize",true);
  printBoth(&GameCounts::timeControl,"time control",false);
  printBoth(&GameCounts::rules,"rules",false);
  printBoth(&GameCounts::komi,"komi",false);
  printBoth(&GameCounts::handicap,"handicap",false);
  printBoth(&GameCounts::result,"result",false);
  printBoth(&GameCounts::event,"event",false);
  if(whatDataSource != "ogs") {
    printBoth(&GameCounts::place,"place",false);
  }
  printBoth(&GameCounts::isRated,"isRated",false);
  printGameCountsMap(acceptedGameCountByUsage,"usage (accepted)",false,NULL);
  printGameCountsMap(acceptedGameCountByYear,"year (accepted)",false,NULL);
  printGameCountsMap(doneGameCountByReason,"done",false,NULL);
  printGameCountsMap(warningsByReason,"warnings",false,NULL);
  logger.write("Total rows: " + Global::int64ToString(numTotalRows.load()));

  logger.write(nnEval->getModelFileName());
  logger.write("NN rows: " + Global::int64ToString(nnEval->numRowsProcessed()));
  logger.write("NN batches: " + Global::int64ToString(nnEval->numBatchesProcessed()));
  logger.write("NN avg batch size: " + Global::doubleToString(nnEval->averageProcessedBatchSize()));

  logger.write("All done");

  for(int i = 0; i<numWorkerThreads; i++) {
    delete threadDataBuffers[i];
    delete threadRands[i];
    delete threadSearchers[i];
  }

  delete nnEval;
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();
  return 0;
}
