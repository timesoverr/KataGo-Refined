#include "../core/global.h"
#include "../core/commandloop.h"
#include "../core/config_parser.h"
#include "../core/fileutils.h"
#include "../core/timer.h"
#include "../core/datetime.h"
#include "../core/makedir.h"
#include "../core/test.h"
#include "../dataio/sgf.h"
#include "../search/searchnode.h"
#include "../search/asyncbot.h"
#include "../search/patternbonustable.h"
#include "../program/setup.h"
#include "../program/playutils.h"
#include "../program/play.h"
#include "../tests/tests.h"
#include "../command/analysishelpers.h"
#include "../command/commandline.h"
#include "../main.h"

#include <tuple>
#include <utility>

using namespace std;

// Public order matters for list_commands. Searches and moves can reuse
// a bot restarted for the other player, and pure queries never inspect
// its board. All other commands first synchronize the bot with the record.
struct GTPCommands {
  vector<string> names;
  std::set<string> withoutReplay{"analyze","genmove_analyze"}; // Accepted but not advertised.

  GTPCommands() {
    auto add = [&](bool replay, std::initializer_list<const char*> keys) {
      for(const char* key: keys) {
        names.emplace_back(key);
        if(!replay)
          withoutReplay.emplace(key);
      }
    };
    add(false,{"protocol_version","name","version","known_command","list_commands","quit"});
    add(true,{"boardsize","rectangular_boardsize","clear_board","set_position","komi","get_komi"});
    add(false,{"play"});
    add(true,{"undo","kata-get-rules","kata-set-rule","kata-set-rules"});
    add(false,{"kata-get-models","kata-get-param","kata-get-params"});
    add(true,{"kata-set-param","kata-set-params"});
    add(false,{"kata-list-params"});
    add(true,{"kgs-rules"});
    add(false,{"genmove","kata-search","kata-search_cancellable","genmove_debug","kata-search_debug"});
    add(true,{"clear_cache","showboard","fixed_handicap","place_free_handicap","set_free_handicap"});
    add(false,{"time_settings","kgs-time_settings","time_left","kata-list_time_settings","kata-time_settings"});
    add(true,{"final_score","final_status_list","loadsgf","printsgf"});
    add(false,{"lz-genmove_analyze","kata-genmove_analyze","kata-search_analyze",
      "kata-search_analyze_cancellable","lz-analyze","kata-analyze"});
    add(true,{"kata-raw-nn","kata-raw-human-nn"});
    add(false,{"cputime","gomill-cpu_time"});
    add(true,{"kata-benchmark"});
    add(false,{"kata-debug-print-tc","debug_moves","stop"});
  }
};
static const GTPCommands gtpCommands;

static bool tryParseLoc(const string& s, const Board& b, Loc& loc) {
  return Location::tryOfString(s,b,loc);
}

//Filter out all double newlines, since double newline terminates GTP command responses
static string filterDoubleNewlines(const string& s) {
  string filtered;
  for(int i = 0; i<s.length(); i++) {
    if(i > 0 && s[i-1] == '\n' && s[i] == '\n')
      continue;
    filtered += s[i];
  }
  return filtered;
}

static double parseTime(const vector<string>& args, int index, const string& name, bool allowNegative = false) {
  double value;
  if(args.size() <= (size_t)index || !Global::tryStringToDouble(args[index],value))
    throw StringError("Expected float for " + name + " as argument " + Global::intToString(index));
  const double limit = TimeControls::MAX_USER_INPUT_TIME;
  if(!isfinite(value) || value < (allowNegative ? -limit : 0.0) || value > limit)
    throw StringError(name + " is an invalid value: " + args[index]);
  return value;
}

static int parseByoYomiCount(const vector<string>& args, int index, const string& unit) {
  int value;
  if(args.size() <= (size_t)index || !Global::tryStringToInt(args[index],value))
    throw StringError("Expected int for byo-yomi overtime " + unit + " as argument " + Global::intToString(index));
  if(value < 0 || value > 1000000)
    throw StringError("byo-yomi overtime " + unit + " is an invalid value: " + args[index]);
  return value;
}

// GTP omits the mode name; KGS and KataGo supply it before the main time.
// Finish validation before changing either player's clock.
static bool parseTimeSettings(const string& command, const vector<string>& args, TimeControls& tc) {
  const bool standard = command == "time_settings";
  if(!standard && args.empty())
    return false;
  const string mode = standard ? "canadian" : Global::toLower(Global::trim(args[0]));
  if(mode == "none") {
    tc = TimeControls();
    return true;
  }
  const bool fischer = command == "kata-time_settings" && (mode == "fischer" || mode == "fischer-capped");
  if(mode != "absolute" && mode != "canadian" && mode != "byoyomi" && !fischer)
    return false;

  const int start = standard ? 0 : 1;
  const double mainTime = parseTime(args,start,"main time");
  if(mode == "absolute")
    tc = TimeControls::absoluteTime(mainTime);
  else if(fischer) {
    const double increment = parseTime(args,2,"increment time");
    if(mode == "fischer")
      tc = TimeControls::fischerTime(mainTime,increment);
    else {
      auto cap = [&](int index, const char* label) {
        const double value = parseTime(args,index,label,true);
        return value < 0 ? TimeControls::MAX_USER_INPUT_TIME : value;
      };
      const double mainLimit = cap(3,"main time limit");
      const double moveLimit = cap(4,"max time per move");
      tc = TimeControls::fischerCappedTime(mainTime,increment,mainLimit,moveLimit);
    }
  }
  else {
    const bool canadian = mode == "canadian";
    const double period = parseTime(args,start+1,
      canadian && !standard ? "byo-yomi period time" : "byo-yomi per-period time");
    const int count = parseByoYomiCount(args,start+2,canadian ? "stones" : "periods");
    // Positive overtime with zero stones means unlimited time in standard GTP.
    if(count == 0)
      tc = canadian && period > 0.0 ? TimeControls() : TimeControls::absoluteTime(mainTime);
    else
      tc = TimeControls::canadianOrByoYomiTime(mainTime,period,canadian ? 1 : count,canadian ? count : 1);
  }
  return true;
}

//Assumes that stones are worth 15 points area and 14 points territory, and that 7 komi is fair.
//Black's opening moves count as extra stones even if hist does not count them as handicap, since they are on the
//board either way, but white is credited only with the handicap bonus that hist actually gives.
static double initialBlackAdvantage(const BoardHistory& hist) {
  BoardHistory histCopy = hist;
  histCopy.setAssumeMultipleStartingBlackMovesAreHandicap(true);
  int handicapStones = histCopy.computeNumHandicapStones();
  if(handicapStones <= 1)
    return 7.0 - hist.rules.komi;

  //Subtract one since white gets the first move afterward
  int extraBlackStones = handicapStones - 1;
  double stoneValue = hist.rules.scoringRule == Rules::SCORING_AREA ? 15.0 : 14.0;
  return stoneValue * extraBlackStones + (7.0 - hist.rules.komi - hist.whiteHandicapBonusScore);
}

static double getBoardSizeScaling(const Board& board) {
  return pow(19.0 * 19.0 / (double)(board.x_size * board.y_size), 0.75);
}
static double getPointsThresholdForHandicapGame(double boardSizeScaling) {
  return std::max(4.0 / boardSizeScaling, 2.0);
}

static bool noWhiteStonesOnBoard(const Board& board) {
  for(int y = 0; y < board.y_size; y++) {
    for(int x = 0; x < board.x_size; x++) {
      if(Loc loc = Location::getLoc(x,y,board.x_size); board.colors[loc] == P_WHITE)
        return false;
    }
  }
  return true;
}

static void updateDynamicPDAHelper(
  const Board& board, const BoardHistory& hist,
  const double dynamicPlayoutDoublingAdvantageCapPerOppLead,
  const vector<double>& recentWinLossValues,
  double& desiredDynamicPDAForWhite
) {
  (void)board;
  if(dynamicPlayoutDoublingAdvantageCapPerOppLead <= 0.0) {
    desiredDynamicPDAForWhite = 0.0;
  }
  else {
    double boardSizeScaling = getBoardSizeScaling(board);
    double pdaScalingStartPoints = getPointsThresholdForHandicapGame(boardSizeScaling);
    double initialBlackAdvantageInPoints = initialBlackAdvantage(hist);
    Player disadvantagedPla = initialBlackAdvantageInPoints >= 0 ? P_WHITE : P_BLACK;
    double initialAdvantageInPoints = std::fabs(initialBlackAdvantageInPoints);
    if(initialAdvantageInPoints < pdaScalingStartPoints || board.x_size <= 7 || board.y_size <= 7) {
      desiredDynamicPDAForWhite = 0.0;
    }
    else {
      double desiredDynamicPDAForDisadvantagedPla =
        (disadvantagedPla == P_WHITE) ? desiredDynamicPDAForWhite : -desiredDynamicPDAForWhite;

      //What increment to adjust desiredPDA at.
      //Power of 2 to avoid any rounding issues.
      const double increment = 0.125;

      //Hard cap of 2.75 in this parameter, since more extreme values start to reach into values without good training.
      //Scale mildly with board size - small board a given point lead counts as "more".
      double pdaCap = std::min(
        2.75,
        dynamicPlayoutDoublingAdvantageCapPerOppLead *
        (initialAdvantageInPoints - pdaScalingStartPoints) * boardSizeScaling
      );
      pdaCap = round(pdaCap / increment) * increment;

      //No history, or literally no white stones on board? Then this is a new game or a newly set position
      if(recentWinLossValues.size() <= 0 || noWhiteStonesOnBoard(board)) {
        //Just use the cap
        desiredDynamicPDAForDisadvantagedPla = pdaCap;
      }
      else {
        double winLossValue = recentWinLossValues[recentWinLossValues.size()-1];
        //Convert to perspective of disadvantagedPla
        if(disadvantagedPla == P_BLACK)
          winLossValue = -winLossValue;

        //Keep winLossValue between 5% and 25%, subject to available caps.
        if(winLossValue < -0.9)
          desiredDynamicPDAForDisadvantagedPla = desiredDynamicPDAForDisadvantagedPla + 0.125;
        else if(winLossValue > -0.5)
          desiredDynamicPDAForDisadvantagedPla = desiredDynamicPDAForDisadvantagedPla - 0.125;

        desiredDynamicPDAForDisadvantagedPla = std::max(desiredDynamicPDAForDisadvantagedPla, 0.0);
        desiredDynamicPDAForDisadvantagedPla = std::min(desiredDynamicPDAForDisadvantagedPla, pdaCap);
      }

      desiredDynamicPDAForWhite = (disadvantagedPla == P_WHITE) ? desiredDynamicPDAForDisadvantagedPla : -desiredDynamicPDAForDisadvantagedPla;
    }
  }
}

//numMovesInGame counts all moves of the game so far, which hist may not have if it restarted after a move out of turn.
static bool shouldResign(
  const Board& board,
  const BoardHistory& hist,
  size_t numMovesInGame,
  Player pla,
  const vector<double>& recentWinLossValues,
  const vector<Player>& recentWinLossValuePlas,
  double lead,
  const double resignThreshold,
  const int resignConsecTurns,
  const double resignMinScoreDifference,
  const double resignMinMovesPerBoardArea
) {
  double initialBlackAdvantageInPoints = initialBlackAdvantage(hist);

  int minTurnForResignation = 0;
  double noResignationWhenWhiteScoreAbove = board.x_size * board.y_size;
  if(initialBlackAdvantageInPoints > 0.9 && pla == P_WHITE) {
    //Play at least some moves no matter what
    minTurnForResignation = 1 + board.x_size * board.y_size / 5;

    //In a handicap game, also only resign if the lead difference is well behind schedule assuming
    //that we're supposed to catch up over many moves.
    double numTurnsToCatchUp = 0.60 * board.x_size * board.y_size - minTurnForResignation;
    double numTurnsSpent = (double)numMovesInGame - minTurnForResignation;
    if(numTurnsToCatchUp <= 1.0)
      numTurnsToCatchUp = 1.0;
    if(numTurnsSpent <= 0.0)
      numTurnsSpent = 0.0;
    if(numTurnsSpent > numTurnsToCatchUp)
      numTurnsSpent = numTurnsToCatchUp;

    double resignScore = -initialBlackAdvantageInPoints * ((numTurnsToCatchUp - numTurnsSpent) / numTurnsToCatchUp);
    resignScore -= 5.0; //Always require at least a 5 point buffer
    resignScore -= initialBlackAdvantageInPoints * 0.15; //And also require a 15% of the initial handicap

    noResignationWhenWhiteScoreAbove = resignScore;
  }
  if(minTurnForResignation < resignMinMovesPerBoardArea * board.x_size * board.y_size)
    minTurnForResignation = (int)(resignMinMovesPerBoardArea * board.x_size * board.y_size);

  if(numMovesInGame < minTurnForResignation)
    return false;
  if(pla == P_WHITE && lead > noResignationWhenWhiteScoreAbove)
    return false;
  if(resignConsecTurns > recentWinLossValues.size())
    return false;
  //Don't resign close games.
  if((pla == P_WHITE && lead > -resignMinScoreDifference) || (pla == P_BLACK && lead < resignMinScoreDifference))
    return false;

  //The most recent resignConsecTurns searches that were done for pla must all agree that pla should resign.
  //Searches for the opponent are skipped, since settings like playoutDoublingAdvantage can bias a search
  //towards the side that it is for.
  int numTurnsOfPla = 0;
  for(size_t i = recentWinLossValues.size(); i > 0 && numTurnsOfPla < resignConsecTurns; i--) {
    if(recentWinLossValuePlas[i-1] != pla)
      continue;
    double winLossValue = recentWinLossValues[i-1];
    Player resignPlayerThisTurn = C_EMPTY;
    if(winLossValue < resignThreshold)
      resignPlayerThisTurn = P_WHITE;
    else if(winLossValue > -resignThreshold)
      resignPlayerThisTurn = P_BLACK;

    if(resignPlayerThisTurn != pla)
      return false;
    numTurnsOfPla++;
  }

  return numTurnsOfPla >= resignConsecTurns;
}

struct GTPEngine {
  GTPEngine(const GTPEngine&) = delete;
  GTPEngine& operator=(const GTPEngine&) = delete;

  const string nnModelFile;
  const string humanModelFile;
  const bool assumeMultipleStartingBlackMovesAreHandicap;
  const int analysisPVLen;
  const bool preventEncore;
  const bool autoAvoidPatterns;

  const double dynamicPlayoutDoublingAdvantageCapPerOppLead;
  bool staticPDATakesPrecedence;
  double normalAvoidRepeatedPatternUtility;
  double handicapAvoidRepeatedPatternUtility;

  NNEvaluator* nnEval;
  NNEvaluator* humanEval;
  AsyncBot* bot;
  Rules currentRules; //Should always be the same as the rules in bot, if bot is not NULL.

  //Stores the params we want to be using during genmoves or analysis
  SearchParams genmoveParams;
  SearchParams analysisParams;
  bool isGenmoveParams = true;

  TimeControls bTimeControls{};
  TimeControls wTimeControls{};

  //This move history doesn't get cleared upon consecutive moves by the same side, and is used
  //for undo, whereas the one in search does.
  Board initialBoard;
  Player initialPla;
  int64_t initialTurnNumber;
  //The cleanup phase that the game record starts in, nonzero only for a loaded sgf that records one. It is kept
  //independent of the current rules and of preventEncore, so that rule changes can be undone exactly. The phase the
  //game actually starts in is given by startingEncorePhase().
  int recordedInitialEncorePhase;
  vector<Move> moveHistory{};
  //Parallel to moveHistory. For a move made as a pass for ko, moveHistory holds a pass and this holds the location
  //of the pass for ko. Board::NULL_LOC for every other move. Replays make such a move as a pass for ko whenever it is
  //one in the replayed position, and as an ordinary pass otherwise, for example under area scoring. So rule changes
  //turn passes for ko into passes and back without losing them.
  vector<Loc> passForKoLocs;
  //A search for the player not to move restarts the bot's history at the current position with that player to move, as
  //a move out of turn does, but without any move being recorded here. Afterwards, the bot's history, such as ko
  //recapture blocks and consecutive passes, may differ from a replay of the record. This is the player the bot was
  //restarted for, or C_EMPTY if the bot matches a replay of the record. While set, the bot is exactly a replay of the
  //record followed by that restart, since only a rebuild from the record or a recorded move changes it afterwards.
  Player botRestartedForPla = C_EMPTY;

  //Results of genmove-style searches, part of the game record. Entry t is for the position after the first t moves.
  //Only searches for the side to move in the record are kept, and searching a position again replaces its entry.
  //Resignation, dynamic playout doubling advantage and search time factors are computed from these entries, so
  //undoing moves also undoes their effect.
  struct SearchResult {
    bool exists;
    //Root winLoss value, from white's perspective.
    double winLossValue;
    //The dynamic playout doubling advantage computed for this search.
    double dynamicPDAForWhite;
  };
  vector<SearchResult> searchResultByTurn;
  std::unique_ptr<PatternBonusTable> patternBonusTable;

  double delayMoveScale;
  double delayMoveMax;

  Player perspective;

  Rand gtpRand{};

  ClockTimer genmoveTimer{};
  double genmoveTimeSum = 0.0;
  std::atomic<int> genmoveExpectedId{0};

  //Positions during this game when genmove was called
  std::vector<Sgf::PositionSample> genmoveSamples{};

  GTPEngine(
    const string& modelFile, const string& hModelFile,
    const SearchParams& initialGenmoveParams, const SearchParams& initialAnalysisParams,
    const Rules& initialRules,
    bool assumeMultiBlackHandicap, bool prevtEncore, bool autoPattern,
    double dynamicPDACapPerOppLead, bool staticPDAPrecedence,
    double normAvoidRepeatedPatternUtility, double hcapAvoidRepeatedPatternUtility,
    double delayScale, double delayMax,
    Player persp, int pvLen,
    std::unique_ptr<PatternBonusTable>&& pbTable
  )
    :nnModelFile(modelFile),
     humanModelFile(hModelFile),
     assumeMultipleStartingBlackMovesAreHandicap(assumeMultiBlackHandicap),
     analysisPVLen(pvLen),
     preventEncore(prevtEncore),
     autoAvoidPatterns(autoPattern),
     dynamicPlayoutDoublingAdvantageCapPerOppLead(dynamicPDACapPerOppLead),
     staticPDATakesPrecedence(staticPDAPrecedence),
     normalAvoidRepeatedPatternUtility(normAvoidRepeatedPatternUtility),
     handicapAvoidRepeatedPatternUtility(hcapAvoidRepeatedPatternUtility),
     nnEval(NULL),
     humanEval(NULL),
     bot(NULL),
     currentRules(initialRules),
     genmoveParams(initialGenmoveParams),
     analysisParams(initialAnalysisParams),
     initialBoard(),
     initialPla(P_BLACK),
     initialTurnNumber(0),
     recordedInitialEncorePhase(0),
     passForKoLocs(),
     searchResultByTurn(),
     patternBonusTable(std::move(pbTable)),
     delayMoveScale(delayScale),
     delayMoveMax(delayMax),
     perspective(persp)
  {
  }

  ~GTPEngine() {
    stopAndWait();
    delete bot;
    delete nnEval;
    delete humanEval;
  }

  void stopAndWait() {
    // Invalidate any ongoing genmove
    int expectedSearchId = (genmoveExpectedId.load() + 1) & 0x3FFFFFFF;
    genmoveExpectedId.store(expectedSearchId);
    bot->stopAndWait();
  }

  Rules getCurrentRules() {
    return currentRules;
  }

  void clearStatsForNewGame() {
  }

  //Specify -1 for the sizes for a default
  void setOrResetBoardSize(ConfigParser& cfg, Logger& logger, Rand& seedRand, int boardXSize, int boardYSize, bool loggingToStderr) {
    bool wasDefault = false;
    if(boardXSize == -1 || boardYSize == -1) {
      boardXSize = Board::DEFAULT_LEN;
      boardYSize = Board::DEFAULT_LEN;
      wasDefault = true;
    }

    bool defaultRequireExactNNLen = true;
    int nnXLen = boardXSize;
    int nnYLen = boardYSize;

    if(cfg.contains("gtpForceMaxNNSize") && cfg.getBool("gtpForceMaxNNSize")) {
      defaultRequireExactNNLen = false;
      nnXLen = Board::MAX_LEN;
      nnYLen = Board::MAX_LEN;
    }

    //If the neural net is wrongly sized, we need to create or recreate it
    if(nnEval == NULL || !(nnXLen == nnEval->getNNXLen() && nnYLen == nnEval->getNNYLen())) {

      if(nnEval != NULL) {
        assert(bot != NULL);
        bot->stopAndWait();
        delete bot;
        delete nnEval;
        delete humanEval;
        bot = NULL;
        nnEval = NULL;
        humanEval = NULL;
        logger.write("Cleaned up old neural net and bot");
      }

      const Setup::LocalModelSetup models{
        cfg,logger,seedRand,std::max(genmoveParams.numThreads, analysisParams.numThreads),Setup::SETUP_FOR_GTP,nnXLen,nnYLen,defaultRequireExactNNLen
      };
      nnEval = models.load(nnModelFile);
      logger.write("Loaded neural net with nnXLen " + Global::intToString(nnEval->getNNXLen()) + " nnYLen " + Global::intToString(nnEval->getNNYLen()));
      if(humanModelFile != "") {
        humanEval = models.load(humanModelFile);
        logger.write("Loaded human SL net with nnXLen " + Global::intToString(humanEval->getNNXLen()) + " nnYLen " + Global::intToString(humanEval->getNNYLen()));
        if(!humanEval->requiresSGFMetadata()) {
          string warning;
          warning += "WARNING: Human model was not trained from SGF metadata to vary by rank! Did you pass the wrong model for -human-model?\n";
          logger.write(warning);
          if(!loggingToStderr)
            cerr << warning << endl;
        }
      }

      {
        bool rulesWereSupported;
        nnEval->getSupportedRules(currentRules,rulesWereSupported);
        if(!rulesWereSupported) {
          throw StringError("Rules " + currentRules.toJsonStringNoKomi() + " from config file " + cfg.getFileName() + " are NOT supported by neural net");
        }
      }
    }

    //On default setup, also override board size to whatever the neural net was initialized with
    //So that if the net was initalized smaller, we don't fail with a big board
    if(wasDefault) {
      boardXSize = nnEval->getNNXLen();
      boardYSize = nnEval->getNNYLen();
    }

    //If the bot is wrongly sized, we need to create or recreate the bot
    if(bot == NULL || bot->getRootBoard().x_size != boardXSize || bot->getRootBoard().y_size != boardYSize) {
      if(bot != NULL) {
        assert(bot != NULL);
        bot->stopAndWait();
        delete bot;
        bot = NULL;
        logger.write("Cleaned up old bot");
      }

      logger.write("Initializing board with boardXSize " + Global::intToString(boardXSize) + " boardYSize " + Global::intToString(boardYSize));
      if(!loggingToStderr)
        cerr << ("Initializing board with boardXSize " + Global::intToString(boardXSize) + " boardYSize " + Global::intToString(boardYSize)) << endl;

      string searchRandSeed;
      if(cfg.contains("searchRandSeed"))
        searchRandSeed = cfg.getString("searchRandSeed");
      else
        searchRandSeed = Global::uint64ToString(seedRand.nextUInt64());

      bot = new AsyncBot(genmoveParams, nnEval, humanEval, &logger, searchRandSeed);
      bot->setCopyOfExternalPatternBonusTable(patternBonusTable);
      isGenmoveParams = true;

      Board board(boardXSize,boardYSize);
      Player pla = P_BLACK;
      BoardHistory hist(board,pla,currentRules,0,Search::resolveHistoryModes(genmoveParams,nnEval));
      setPositionAndRules(pla,board,hist,0);
      clearStatsForNewGame();
    }
  }

  void setPatternBonusTable(std::unique_ptr<PatternBonusTable>&& pbTable) {
    patternBonusTable = std::move(pbTable);
    if(bot != nullptr)
      bot->setCopyOfExternalPatternBonusTable(patternBonusTable);
  }

  //Returns the phase that a game whose record starts in recordedPhase starts in under the given rules.
  //Cleanup phases exist only under territory scoring, and are never entered if preventEncore is set.
  int startingEncorePhase(const Rules& rules, int recordedPhase) const {
    return (preventEncore || rules.scoringRule != Rules::SCORING_TERRITORY) ? 0 : recordedPhase;
  }
  int startingEncorePhase(const Rules& rules) const {
    return startingEncorePhase(rules,recordedInitialEncorePhase);
  }

  //Starts a new game at board with pla to move and no moves yet. h must be a history with no moves that starts in
  //the phase that startingEncorePhase gives for newRecordedInitialEncorePhase.
  void setPositionAndRules(Player pla, const Board& board, const BoardHistory& h, int newRecordedInitialEncorePhase) {
    BoardHistory hist(h);
    //Ensure we always have this value correct
    hist.setAssumeMultipleStartingBlackMovesAreHandicap(assumeMultipleStartingBlackMovesAreHandicap);
    testAssert(hist.moveHistory.size() == 0);
    testAssert(hist.initialEncorePhase == startingEncorePhase(hist.rules,newRecordedInitialEncorePhase));

    currentRules = hist.rules;
    bot->setPosition(pla,board,hist);
    initialBoard = board;
    initialPla = pla;
    initialTurnNumber = hist.initialTurnNumber;
    recordedInitialEncorePhase = newRecordedInitialEncorePhase;
    moveHistory.clear();
    passForKoLocs.clear();
    botRestartedForPla = C_EMPTY;
    searchResultByTurn.clear();
  }

  //Call at the start of each command not in gtpCommands.withoutReplay, after stopping any search, so that commands
  //that read the bot's board and history, such as showboard, printsgf and final_score, see the actual game rather
  //than the history restart from a search for the player not to move.
  void syncBotWithRecord() {
    if(botRestartedForPla != C_EMPTY)
      rebuildBotFromRecord();
  }

  //Call before anything else when starting a search for pla, since rebuilding the bot resets search settings such as
  //avoid moves. Keeps the bot as it is if it was already restarted for pla, so the search can reuse the tree.
  void prepareBotForSearchFor(Player pla) {
    if(botRestartedForPla != C_EMPTY && botRestartedForPla != pla)
      rebuildBotFromRecord();
    if(pla != bot->getRootPla())
      botRestartedForPla = pla;
  }

  Player sideToMove() const {
    return sideToMoveInRecord(moveHistory.size());
  }

  void rebuildBotFromRecord() {
    GameRecord record = getGameRecord();
    const bool allowNewPassForKo = false;
    size_t failedMoveIdx;
    bool failedAsNewPassForKo;
    bool suc = setGameFromRecord(record,record.moves.size(),allowNewPassForKo,failedMoveIdx,failedAsNewPassForKo);
    testAssert(suc);
  }

  //Makes a move and records it, the same way for live play and for replaying recorded moves.
  //passForKoLoc is the location of a move recorded as a pass for ko, or Board::NULL_LOC for any other move.
  //If allowNewPassForKo is false, fails if loc would be interpreted as a pass for ko although it was not recorded as
  //one, since that would change what the move did. Sets *failedAsNewPassForKo, if not null, to whether that happened.
  bool makeMoveAndRecord(Loc loc, Player pla, Loc passForKoLoc, bool allowNewPassForKo, bool* failedAsNewPassForKo) {
    if(failedAsNewPassForKo != nullptr)
      *failedAsNewPassForKo = false;
    //Make the move exactly as a replay of the record would. If the bot was restarted for pla, then making the move
    //directly is the same, since a replay restarts the history for a move out of turn too, and it keeps the search
    //tree. Otherwise, start from a replay.
    if(botRestartedForPla != C_EMPTY && botRestartedForPla != pla)
      rebuildBotFromRecord();

    const Board& board = bot->getRootBoard();
    const BoardHistory& hist = bot->getRootHist();
    //A move out of turn clears the history, which removes all ko recapture blocks, so it is never a pass for ko.
    //Search::isLegalTolerant checks its legality accordingly, as an ordinary move.
    const bool isInTurn = pla == sideToMove();
    Loc locToPlay = loc;
    if(passForKoLoc != Board::NULL_LOC)
      locToPlay = (isInTurn && hist.isPassForKo(board,passForKoLoc,pla)) ? passForKoLoc : Board::PASS_LOC;
    else if(isInTurn && hist.isPassForKo(board,loc,pla)) {
      if(!allowNewPassForKo) {
        if(failedAsNewPassForKo != nullptr)
          *failedAsNewPassForKo = true;
        return false;
      }
      passForKoLoc = loc;
    }
    if(!bot->makeMove(locToPlay,pla,preventEncore))
      return false;
    moveHistory.emplace_back(passForKoLoc != Board::NULL_LOC ? Board::PASS_LOC : loc, pla);
    passForKoLocs.push_back(passForKoLoc);
    botRestartedForPla = C_EMPTY;
    return true;
  }

  //Writes the whole game record, under the current rules. The bot's own history may restart partway through the
  //game, after consecutive moves by the same player.
  void writeSgfOfRecord(ostream& out, double overrideFinishedWhiteScore) const {
    //Passes for ko exist only under territory scoring and only if this engine may enter cleanup phases. Otherwise
    //recorded passes for ko were made as ordinary passes, and are written that way.
    //A recorded pass for ko that was not valid where it was made can only come from a loaded sgf, and is written as
    //it was recorded. Replaying the sgf treats it as an ordinary pass again.
    const bool writePassesForKo = !preventEncore && currentRules.scoringRule == Rules::SCORING_TERRITORY;
    const vector<Loc> passForKoLocsToWrite = writePassesForKo ? passForKoLocs : vector<Loc>(moveHistory.size(),Board::NULL_LOC);
    WriteSgf::writeSgfForMoves(
      out,"","",bot->getRootHist(),initialBoard,initialPla,startingEncorePhase(currentRules),
      moveHistory,passForKoLocsToWrite,/*tryNicerRulesString=*/true,overrideFinishedWhiteScore
    );
  }

  //Everything needed to rebuild the current game under possibly different rules.
  struct GameRecord {
    Rules rules;
    Board initialBoard;
    Player initialPla;
    int64_t initialTurnNumber;
    int recordedInitialEncorePhase;
    vector<Move> moves;
    vector<Loc> passForKoLocs;
    vector<SearchResult> searchResultByTurn;
  };

  GameRecord getGameRecord() const {
    return GameRecord{
      currentRules,initialBoard,initialPla,initialTurnNumber,recordedInitialEncorePhase,moveHistory,passForKoLocs,searchResultByTurn
    };
  }

  //Starts the game in record and replays its first numMoves moves, as in makeMoveAndRecord, keeping the search
  //results for the positions up to there.
  //If a move fails, returns false and sets failedMoveIdx and failedAsNewPassForKo, leaving the game replayed up to
  //before that move and with no search results.
  bool setGameFromRecord(
    const GameRecord& record, size_t numMoves, bool allowNewPassForKo, size_t& failedMoveIdx, bool& failedAsNewPassForKo
  ) {
    testAssert(numMoves <= record.moves.size() && record.moves.size() == record.passForKoLocs.size());
    Board board = record.initialBoard;
    BoardHistory hist(
      board,record.initialPla,record.rules,startingEncorePhase(record.rules,record.recordedInitialEncorePhase),
      Search::resolveHistoryModes(genmoveParams,nnEval)
    );
    hist.setInitialTurnNumber(record.initialTurnNumber);
    setPositionAndRules(record.initialPla,board,hist,record.recordedInitialEncorePhase);
    for(size_t i = 0; i<numMoves; i++) {
      if(!makeMoveAndRecord(record.moves[i].loc,record.moves[i].pla,record.passForKoLocs[i],allowNewPassForKo,&failedAsNewPassForKo)) {
        failedMoveIdx = i;
        return false;
      }
    }
    searchResultByTurn = record.searchResultByTurn;
    if(searchResultByTurn.size() > numMoves+1)
      searchResultByTurn.resize(numMoves+1);
    return true;
  }

  //The player to move in the record after its first turn moves.
  Player sideToMoveInRecord(size_t turn) const {
    testAssert(turn <= moveHistory.size());
    return turn == 0 ? initialPla : getOpp(moveHistory[turn-1].pla);
  }

  //The win/loss values of the search results for positions before endTurn, in order, and the player of each search.
  void getRecordedWinLossValues(size_t endTurn, vector<double>& values, vector<Player>& plas) const {
    values.clear();
    plas.clear();
    for(size_t t = 0; t < std::min(endTurn,searchResultByTurn.size()); t++) {
      if(searchResultByTurn[t].exists) {
        values.push_back(searchResultByTurn[t].winLossValue);
        plas.push_back(sideToMoveInRecord(t));
      }
    }
  }

  //The dynamic playout doubling advantage for a search at the current position: the one computed for the most recent
  //earlier search result, adjusted according to that search's value. Must be called while the bot matches the record.
  double computeDynamicPDAForWhite() const {
    vector<double> lastValue;
    double dynamicPDAForWhite = 0.0;
    for(size_t t = std::min(moveHistory.size(),searchResultByTurn.size()); t > 0; t--) {
      if(searchResultByTurn[t-1].exists) {
        lastValue.push_back(searchResultByTurn[t-1].winLossValue);
        dynamicPDAForWhite = searchResultByTurn[t-1].dynamicPDAForWhite;
        break;
      }
    }
    updateDynamicPDAHelper(
      bot->getRootBoard(),bot->getRootHist(),dynamicPlayoutDoublingAdvantageCapPerOppLead,lastValue,dynamicPDAForWhite
    );
    return dynamicPDAForWhite;
  }

  void clearBoard() {
    testAssert(bot->getRootHist().rules == currentRules);
    int newXSize = bot->getRootBoard().x_size;
    int newYSize = bot->getRootBoard().y_size;
    Board board(newXSize,newYSize);
    Player pla = P_BLACK;
    BoardHistory hist(board,pla,currentRules,0,Search::resolveHistoryModes(genmoveParams,nnEval));
    setPositionAndRules(pla,board,hist,0);
    clearStatsForNewGame();
  }

  bool setPosition(const vector<Move>& initialStones) {
    testAssert(bot->getRootHist().rules == currentRules);
    int newXSize = bot->getRootBoard().x_size;
    int newYSize = bot->getRootBoard().y_size;
    Board board(newXSize,newYSize);
    if(!board.setStonesFailIfNoLibs(initialStones))
      return false;

    //Sanity check
    for(int i = 0; i<initialStones.size(); i++) {
      if(board.colors[initialStones[i].loc] != initialStones[i].pla) {
        return false;
      }
    }
    Player pla = P_BLACK;
    BoardHistory hist(board,pla,currentRules,0,Search::resolveHistoryModes(genmoveParams,nnEval));
    hist.setInitialTurnNumber(board.numStonesOnBoard()); //Heuristic to guess at what turn this is
    setPositionAndRules(pla,board,hist,0);
    clearStatsForNewGame();
    return true;
  }

  void updateKomiIfNew(float newKomi) {
    //Results of searches under a different komi are not comparable. Controllers that resend the same komi every
    //move must not lose them.
    if(newKomi != currentRules.komi)
      searchResultByTurn.clear();
    bot->setKomiIfNew(newKomi);
    currentRules.komi = newKomi;
  }

  bool play(Loc loc, Player pla) {
    testAssert(bot->getRootHist().rules == currentRules);
    return makeMoveAndRecord(loc,pla,Board::NULL_LOC,/*allowNewPassForKo=*/true,nullptr);
  }

  bool undo() {
    if(moveHistory.size() <= 0)
      return false;
    testAssert(bot->getRootHist().rules == currentRules);

    //Replaying the same moves under the same rules always reproduces the same game.
    GameRecord record = getGameRecord();
    const bool allowNewPassForKo = false;
    size_t failedMoveIdx;
    bool failedAsNewPassForKo;
    bool suc = setGameFromRecord(record,record.moves.size()-1,allowNewPassForKo,failedMoveIdx,failedAsNewPassForKo);
    testAssert(suc);
    return true;
  }

  bool setRulesNotIncludingKomi(Rules newRules, string& error) {
    testAssert(nnEval != NULL);
    testAssert(bot->getRootHist().rules == currentRules);
    newRules.komi = currentRules.komi;

    bool rulesWereSupported;
    nnEval->getSupportedRules(newRules,rulesWereSupported);
    if(!rulesWereSupported) {
      error = "Rules " + newRules.toJsonStringNoKomi() + " are not supported by this neural net version";
      return false;
    }
    //Controllers may resend the same rules, which must not clear the search results for the game.
    if(newRules == currentRules)
      return true;

    //Replay is tolerant of ko and suicide, and passes for ko become ordinary passes under rules without them.
    //The replay can still fail if the new rules have cleanup phases and an earlier ko capture would become a pass
    //for ko, which changes the board. In that case keep the old rules and game.
    GameRecord oldRecord = getGameRecord();
    GameRecord newRecord = oldRecord;
    newRecord.rules = newRules;
    //Results of searches under different rules are not comparable.
    newRecord.searchResultByTurn.clear();
    const bool allowNewPassForKo = false;
    size_t failedMoveIdx;
    bool failedAsNewPassForKo;
    if(!setGameFromRecord(newRecord,newRecord.moves.size(),allowNewPassForKo,failedMoveIdx,failedAsNewPassForKo)) {
      size_t restoreFailedMoveIdx;
      bool restoreFailedAsNewPassForKo;
      bool restored = setGameFromRecord(
        oldRecord,oldRecord.moves.size(),allowNewPassForKo,restoreFailedMoveIdx,restoreFailedAsNewPassForKo
      );
      testAssert(restored);
      const Move& move = oldRecord.moves[failedMoveIdx];
      string moveStr =
        "move " + Global::uint64ToString(failedMoveIdx+1) + " of the game (" + PlayerIO::playerToStringShort(move.pla) + " " +
        Location::toString(move.loc,oldRecord.initialBoard.x_size,oldRecord.initialBoard.y_size) + ")";
      error =
        "Could not make the rules change, because under the new rules " + moveStr +
        (failedAsNewPassForKo ? " would be a pass for ko instead of a ko capture" : " would be illegal");
      return false;
    }
    return true;
  }

  //Re-replay the current game from the beginning under the currently resolved
  //BoardHistoryModes. Used when a runtime params change (kata-set-param)
  //flips a mode - the bot's own rootHistory gets re-stamped by setParams, but re-stamping
  //deliberately does not re-adjudicate game state recorded under the old modes (e.g. an
  //automatically detected game end), whereas replaying recomputes everything as if the engine had
  //been using the new modes all along. This also keeps the state consistent with what a later
  //rebuild-and-replay (undo, kata-set-rules) would produce.
  void rereplayGameForHistoryModesChange() {
    testAssert(bot->getRootHist().rules == currentRules);
    //Same as undo(), the modes never affect move legality or passes for ko.
    GameRecord record = getGameRecord();
    //The modes affect scoring, so results of searches under the old modes are not comparable.
    record.searchResultByTurn.clear();
    const bool allowNewPassForKo = false;
    size_t failedMoveIdx;
    bool failedAsNewPassForKo;
    bool suc = setGameFromRecord(record,record.moves.size(),allowNewPassForKo,failedMoveIdx,failedAsNewPassForKo);
    testAssert(suc);
  }

  void ponder(double searchFactorWhenWinningThreshold, double searchFactorWhenWinning) {
    //Use the search time factor of the player of the most recent search result, normally the side the bot plays.
    vector<double> winLossValues;
    vector<Player> winLossValuePlas;
    getRecordedWinLossValues(moveHistory.size()+1,winLossValues,winLossValuePlas);
    double searchFactor = 1.0;
    if(winLossValuePlas.size() > 0)
      searchFactor = PlayUtils::getSearchFactor(
        searchFactorWhenWinningThreshold,searchFactorWhenWinning,genmoveParams,winLossValues,winLossValuePlas.back()
      );
    bot->ponder(searchFactor);
  }

  struct GenmoveArgs {
    double searchFactorWhenWinningThreshold;
    double searchFactorWhenWinning;
    enabled_t cleanupBeforePass;
    enabled_t friendlyPass;
    bool ogsChatToStderr;
    bool allowResignation;
    double resignThreshold;
    int resignConsecTurns;
    double resignMinScoreDifference;
    double resignMinMovesPerBoardArea;
    bool logSearchInfo;
    bool logSearchInfoForChosenMove;
    PrintTreeOptions logSearchTreeOptions;
    bool debug;
  };

  struct AnalyzeArgs {
    bool analyzing = false;
    bool lz = false;
    bool kata = false;
    int minMoves = 0;
    int maxMoves = 10000000;
    bool showRootInfo = false;
    bool showOwnership = false;
    bool showOwnershipStdev = false;
    bool showMovesOwnership = false;
    bool showMovesOwnershipStdev = false;
    bool showPVVisits = false;
    bool showPVEdgeVisits = false;
    bool showNoResultValue = false;
    double secondsPerReport = TimeControls::UNLIMITED_TIME_DEFAULT;
    vector<int> avoidMoveUntilByLocBlack;
    vector<int> avoidMoveUntilByLocWhite;
    vector<Loc> focusMoves;
    vector<double> focusWeights;
    double focusProb = 0.0;
  };

  void filterZeroVisitMoves(const AnalyzeArgs& args, vector<AnalysisData>& buf) {
    //Avoid printing moves that have 0 visits, unless we need them
    //These should already be sorted so that 0-visit moves only appear at the end.
    int keptMoves = 0;
    for(int i = 0; i<buf.size(); i++) {
      if(buf[i].childVisits > 0 || keptMoves < args.minMoves) {
        if(keptMoves != i)
          buf[keptMoves] = std::move(buf[i]);
        keptMoves++;
      }
    }
    buf.resize(keptMoves);
  }

  std::function<void(const Search* search)> getAnalyzeCallback(Player pla, const AnalyzeArgs& args) {
    std::function<void(const Search* search)> callback;
    //lz-analyze
    if(args.lz && !args.kata) {
      //Avoid capturing anything by reference except [this], since this will potentially be used
      //asynchronously and called after we return
      callback = [args,pla,this](const Search* search) {
        vector<AnalysisData> buf;
        search->getAnalysisData(buf,args.minMoves,false,analysisPVLen,/*duplicateForSymmetries=*/true);
        filterZeroVisitMoves(args,buf);
        if(buf.size() > args.maxMoves)
          buf.resize(args.maxMoves);
        if(buf.size() <= 0)
          return;

        const Board board = search->getRootBoard();
        for(int i = 0; i<buf.size(); i++) {
          if(i > 0)
            cout << " ";
          const AnalysisData& data = buf[i];
          double winrate = 0.5 * (1.0 + data.winLossValue);
          double lcb = PlayUtils::getHackedLCBForWinrate(search,data,pla);
          if(perspective == P_BLACK || (perspective != P_BLACK && perspective != P_WHITE && pla == P_BLACK)) {
            winrate = 1.0-winrate;
            lcb = 1.0 - lcb;
          }
          cout << "info";
          cout << " move " << Location::toString(data.move,board);
          cout << " visits " << data.childVisits;
          cout << " winrate " << round(winrate * 10000.0);
          cout << " prior " << round(data.policyPrior * 10000.0);
          cout << " lcb " << round(lcb * 10000.0);
          cout << " order " << data.order;
          data.writeGTPPV(
            cout,board,search->getRootHist(),search->getRootPla(),
            preventEncore,args.showPVVisits,args.showPVEdgeVisits
          );
        }
        cout << endl;
      };
    }
    //kata-analyze, analyze (sabaki)
    else {
      callback = [args,pla,this](const Search* search) {
        vector<AnalysisData> buf;
        search->getAnalysisData(buf,args.minMoves,false,analysisPVLen,/*duplicateForSymmetries=*/true);
        ReportedSearchValues rootVals;
        if(!search->getPrunedRootValues(rootVals))
          return;
        filterZeroVisitMoves(args,buf);
        //Wait until the root has some moves before reporting. This must be checked before truncating to
        //maxMoves, since with maxmoves 0 the root fields are still reported.
        if(buf.size() <= 0)
          return;
        if(buf.size() > args.maxMoves)
          buf.resize(args.maxMoves);
        const SearchNode* rootNode = search->getRootNode();

        vector<double> ownership, ownershipStdev;
        if(args.showOwnershipStdev) {
          std::tie(ownership,ownershipStdev) = search->getAverageAndStandardDeviationTreeOwnership();
        }
        else if(args.showOwnership) {
          ownership = search->getAverageTreeOwnership();
        }

        ostringstream out;
        if(!args.kata) {
          //Hack for sabaki - ensure always showing decimal point. Also causes output to be more verbose with trailing zeros,
          //unfortunately, despite doing not improving the precision of the values.
          out << std::showpoint;
        }

        const Board board = search->getRootBoard();
        for(int i = 0; i<buf.size(); i++) {
          if(i > 0)
            out << " ";
          const AnalysisData& data = buf[i];
          double winrate = 0.5 * (1.0 + data.winLossValue);
          double utility = data.utility;
          //We still hack the LCB for consistency with LZ-analyze
          double lcb = PlayUtils::getHackedLCBForWinrate(search,data,pla);
          ///But now we also offer the proper LCB that KataGo actually uses.
          double utilityLcb = data.lcb;
          double scoreMean = data.scoreMean;
          double lead = data.lead;
          if(perspective == P_BLACK || (perspective != P_BLACK && perspective != P_WHITE && pla == P_BLACK)) {
            winrate = 1.0-winrate;
            lcb = 1.0 - lcb;
            utility = -utility;
            scoreMean = -scoreMean;
            lead = -lead;
            utilityLcb = -utilityLcb;
          }
          out << "info";
          out << " move " << Location::toString(data.move,board);
          out << " visits " << data.childVisits;
          out << " edgeVisits " << data.numVisits;
          out << " utility " << utility;
          out << " winrate " << winrate;
          // We report lead for scoreMean here so that a bunch of legacy tools that use KataGo use lead instead, which
          // is usually a better field for user applications. We report scoreMean instead as scoreSelfplay
          out << " scoreMean " << lead;
          out << " scoreStdev " << data.scoreStdev;
          out << " scoreLead " << lead;
          out << " scoreSelfplay " << scoreMean;
          if(args.showNoResultValue)
            out << " noResultValue " << data.noResultValue;
          out << " prior " << data.policyPrior;
          out << " lcb " << lcb;
          out << " utilityLcb " << utilityLcb;
          out << " weight " << data.childWeightSum;
          if(data.isSymmetryOf != Board::NULL_LOC)
            out << " isSymmetryOf " << Location::toString(data.isSymmetryOf,board);
          out << " order " << data.order;
          data.writeGTPPV(
            out,board,search->getRootHist(),search->getRootPla(),
            preventEncore,args.showPVVisits,args.showPVEdgeVisits
          );
          vector<double> movesOwnership, movesOwnershipStdev;
          if(args.showMovesOwnershipStdev) {
            std::tie(movesOwnership,movesOwnershipStdev) = search->getAverageAndStandardDeviationTreeOwnership(perspective,data.node,data.symmetry);
          }
          else if(args.showMovesOwnership) {
            movesOwnership = search->getAverageTreeOwnership(perspective,data.node,data.symmetry);
          }
          //Unlike the root ownership below, these per-move vectors are board-sized, indexed y*x_size+x,
          //and perspective is already applied.
          if(args.showMovesOwnership) {
            out << " ";

            out << "movesOwnership";
            for(int y = 0; y<board.y_size; y++) {
              for(int x = 0; x<board.x_size; x++)
                out << " " << movesOwnership[y*board.x_size + x];
            }
          }
          if(args.showMovesOwnershipStdev) {
            out << " ";

            out << "movesOwnershipStdev";
            for(int y = 0; y<board.y_size; y++) {
              for(int x = 0; x<board.x_size; x++)
                out << " " << movesOwnershipStdev[y*board.x_size + x];
            }
          }
        }

        //With maxmoves 0 there are no move fields before the root fields, so only separate fields that
        //follow something.
        if(args.showRootInfo) {
          if(out.tellp() > 0)
            out << " ";
          out << "rootInfo";
          double winrate = 0.5 * (1.0 + rootVals.winLossValue);
          double scoreMean = rootVals.expectedScore;
          double lead = rootVals.lead;
          double utility = rootVals.utility;
          if(perspective == P_BLACK || (perspective != P_BLACK && perspective != P_WHITE && pla == P_BLACK)) {
            winrate = 1.0 - winrate;
            scoreMean = -scoreMean;
            lead = -lead;
            utility = -utility;
          }
          out << " visits " << rootVals.visits;
          out << " utility " << utility;
          out << " winrate " << winrate;
          out << " scoreMean " << lead;
          out << " scoreStdev " << rootVals.expectedScoreStdev;
          out << " scoreLead " << lead;
          out << " scoreSelfplay " << scoreMean;
          out << " weight " << rootVals.weight;
          if(rootNode != NULL) {
            if(const NNOutput* nnOutput = rootNode->getNNOutput(); nnOutput != NULL) {
              out << " rawStWrError " << nnOutput->shorttermWinlossError;
              out << " rawStScoreError " << nnOutput->shorttermScoreError;
              out << " rawVarTimeLeft " << nnOutput->varTimeLeft;
            }
          }
        }

        if(args.showOwnership) {
          if(out.tellp() > 0)
            out << " ";
          out << "ownership";
          int nnXLen = search->nnXLen;
          Location::forEachPoint(board.x_size,board.y_size,[&](int x, int y, Loc) {
            int pos = NNPos::xyToPos(x,y,nnXLen);
            if(perspective == P_BLACK || (perspective != P_BLACK && perspective != P_WHITE && pla == P_BLACK))
              out << " " << -ownership[pos];
            else
              out << " " << ownership[pos];
          });
        }

        if(args.showOwnershipStdev) {
          if(out.tellp() > 0)
            out << " ";
          out << "ownershipStdev";
          int nnXLen = search->nnXLen;
          Location::forEachPoint(board.x_size,board.y_size,[&](int x, int y, Loc) {
            int pos = NNPos::xyToPos(x,y,nnXLen);
            out << " " << ownershipStdev[pos];
          });
        }

        //Nothing to report, e.g. maxmoves 0 with no root fields requested.
        if(out.tellp() <= 0)
          return;
        cout << out.str() << endl;
      };
    }
    return callback;
  }

  void genMove(
    Player pla,
    Logger& logger,
    const GenmoveArgs& gargs,
    const AnalyzeArgs& args,
    bool playChosenMove,
    const std::function<void(const string&, bool)>& printGTPResponse,
    bool& maybeStartPondering
  ) {
    bool onMoveWasCalled = false;
    Loc genmoveMoveLoc = Board::NULL_LOC;
    auto onMove = [&genmoveMoveLoc,&onMoveWasCalled](Loc moveLoc, int /*searchId*/, Search* /*search*/) noexcept {
      onMoveWasCalled = true;
      genmoveMoveLoc = moveLoc;
    };
    launchGenMove(pla,gargs,args,onMove);
    bot->waitForSearchToEnd();
    testAssert(onMoveWasCalled);
    string response;
    bool responseIsError = false;
    Loc moveLocToPlay = Board::NULL_LOC;
    handleGenMoveResult(pla,bot->getSearchStopAndWait(),logger,gargs,args,genmoveMoveLoc,response,responseIsError,moveLocToPlay);
    printGTPResponse(response,responseIsError);
    if(moveLocToPlay != Board::NULL_LOC && playChosenMove) {
      if(!makeMoveAndRecord(moveLocToPlay,pla,Board::NULL_LOC,/*allowNewPassForKo=*/true,nullptr)) {
        ostringstream sout;
        sout << "Engine chose move but makeMove failed" << "\n";
        sout << bot->getRootBoard() << "\n";
        sout << "Pla: " << PlayerIO::playerToString(pla) << "\n";
        sout << "MoveLoc: " << Location::toString(moveLocToPlay,bot->getRootBoard()) << "\n";
        logger.write(sout.str());
        Global::fatalError(sout.str());
      }

      maybeStartPondering = true;
    }
  }

  void genMoveCancellable(
    Player pla,
    Logger& logger,
    const GenmoveArgs& gargs,
    const AnalyzeArgs& args,
    const std::function<void(const string&, bool)>& printGTPResponse
  ) {
    // Make sure to capture things by value unless they're long-lived, since the callback needs to survive past the current scope.
    auto onMove = [pla,&logger,gargs,args,printGTPResponse,this](Loc moveLoc, int searchId, Search* search) {
      string response;
      bool responseIsError = false;
      Loc moveLocToPlay = Board::NULL_LOC;

      // Search invalidated before completion
      if(searchId != genmoveExpectedId.load()) {
        response = args.analyzing ? "play cancelled" : "cancelled";
        printGTPResponse(response,responseIsError);
        return;
      }
      handleGenMoveResult(pla,search,logger,gargs,args,moveLoc,response,responseIsError,moveLocToPlay);
      printGTPResponse(response,responseIsError);
    };
    launchGenMove(pla,gargs,args,onMove);
  }

  void launchGenMove(
    Player pla,
    const GenmoveArgs& gargs,
    const AnalyzeArgs& args,
    const std::function<void(Loc, int, Search*)>& onMove
  ) {
    prepareBotForSearchFor(pla);
    genmoveTimer.reset();

    nnEval->clearStats();
    if(humanEval != NULL)
      humanEval->clearStats();
    TimeControls tc = pla == P_BLACK ? bTimeControls : wTimeControls;

    if(!isGenmoveParams) {
      bot->setParams(genmoveParams);
      isGenmoveParams = true;
    }

    //Dynamic PDA from the most recent search results, if we're using dynamic
    const double desiredDynamicPDAForWhite = computeDynamicPDAForWhite();

    SearchParams paramsToUse = genmoveParams;
    //Make sure we have the right parameters, in case someone updated params in the meantime.
    if(!staticPDATakesPrecedence) {
      double desiredDynamicPDA =
        (paramsToUse.playoutDoublingAdvantagePla == P_WHITE) ? desiredDynamicPDAForWhite :
        (paramsToUse.playoutDoublingAdvantagePla == P_BLACK) ? -desiredDynamicPDAForWhite :
        (paramsToUse.playoutDoublingAdvantagePla == C_EMPTY && pla == P_WHITE) ? desiredDynamicPDAForWhite :
        (paramsToUse.playoutDoublingAdvantagePla == C_EMPTY && pla == P_BLACK) ? -desiredDynamicPDAForWhite :
        NAN;
      testAssert(!std::isnan(desiredDynamicPDA));

      paramsToUse.playoutDoublingAdvantage = desiredDynamicPDA;
    }

    {
      double avoidRepeatedPatternUtility = normalAvoidRepeatedPatternUtility;
      if(!args.analyzing) {
        double initialOppAdvantage = initialBlackAdvantage(bot->getRootHist()) * (pla == P_WHITE ? 1 : -1);
        if(initialOppAdvantage > getPointsThresholdForHandicapGame(getBoardSizeScaling(bot->getRootBoard())))
          avoidRepeatedPatternUtility = handicapAvoidRepeatedPatternUtility;
      }
      paramsToUse.avoidRepeatedPatternUtility = avoidRepeatedPatternUtility;
    }

    if(paramsToUse != bot->getParams())
      bot->setParams(paramsToUse);

    //Play faster when winning
    vector<double> winLossValues;
    vector<Player> winLossValuePlas;
    getRecordedWinLossValues(moveHistory.size(),winLossValues,winLossValuePlas);
    double searchFactor = PlayUtils::getSearchFactor(gargs.searchFactorWhenWinningThreshold,gargs.searchFactorWhenWinning,paramsToUse,winLossValues,pla);

    bot->setAvoidMoveUntilByLoc(args.avoidMoveUntilByLocBlack,args.avoidMoveUntilByLocWhite);
    bot->setRootFocus(args.focusMoves,args.focusWeights,args.focusProb);

    //So that we can tell by the end of the search whether we still care for the result.
    int expectedSearchId = (genmoveExpectedId.load() + 1) & 0x3FFFFFFF;
    genmoveExpectedId.store(expectedSearchId);

    if(args.analyzing) {
      std::function<void(const Search* search)> callback = getAnalyzeCallback(pla,args);
      if(args.showOwnership || args.showOwnershipStdev || args.showMovesOwnership || args.showMovesOwnershipStdev)
        bot->setAlwaysIncludeOwnerMap(true);
      else
        bot->setAlwaysIncludeOwnerMap(false);

      //Make sure callback happens at least once
      auto onMoveWrapped = [onMove,callback](Loc moveLoc, int searchId, Search* search) {
        callback(search);
        onMove(moveLoc,searchId,search);
      };
      bot->genMoveAsyncAnalyze(pla, expectedSearchId, tc, searchFactor, onMoveWrapped, args.secondsPerReport, args.secondsPerReport, callback);
    }
    else {
      bot->genMoveAsync(pla,expectedSearchId,tc,searchFactor,onMove);
    }
  }

  void handleGenMoveResult(
    Player pla,
    Search* searchBot,
    Logger& logger,
    const GenmoveArgs& gargs,
    const AnalyzeArgs& args,
    Loc moveLoc,
    string& response, bool& responseIsError,
    Loc& moveLocToPlay
  ) {
    response = "";
    responseIsError = false;
    moveLocToPlay = Board::NULL_LOC;

    const Search* search = searchBot;

    if(bool isLegal = search->isLegalStrict(moveLoc,pla); moveLoc == Board::NULL_LOC || !isLegal) {
      responseIsError = true;
      response = "genmove returned null location or illegal move";
      ostringstream sout;
      sout << "genmove null location or illegal move!?!" << "\n";
      sout << search->getRootBoard() << "\n";
      sout << "Pla: " << PlayerIO::playerToString(pla) << "\n";
      sout << "MoveLoc: " << Location::toString(moveLoc,search->getRootBoard()) << "\n";
      logger.write(sout.str());
      genmoveTimeSum += genmoveTimer.getSeconds();
      return;
    }

    SearchNode* rootNode = search->rootNode;
    if(rootNode != NULL && delayMoveScale > 0.0 && delayMoveMax > 0.0) {
      int pos = search->getPos(moveLoc);
      const NNOutput* nnOutput = rootNode->getHumanOutput();
      nnOutput = nnOutput != NULL ? nnOutput : rootNode->getNNOutput();
      const float* policyProbs = nnOutput != NULL ? nnOutput->getPolicyProbsMaybeNoised() : NULL;
      if(policyProbs != NULL) {
        double prob = std::max(0.0,(double)policyProbs[pos]);
        double meanWait = 0.5 * delayMoveScale / (prob + 0.10);
        double waitTime = gtpRand.nextGamma(2.0) * meanWait / 2.0;
        waitTime = std::min(waitTime,delayMoveMax);
        waitTime = std::max(waitTime,0.0001);
        std::this_thread::sleep_for(std::chrono::duration<double>(waitTime));
      }
    }

    ReportedSearchValues values;
    double winLossValue;
    double lead;
    {
      values = search->getRootValuesRequireSuccess();
      winLossValue = values.winLossValue;
      lead = values.lead;
    }

    //Record data for resignation or adjusting handicap behavior ------------------------
    //The resignation decision uses this search's value after those of the earlier search results in the record.
    const size_t turnIdx = moveHistory.size();
    vector<double> winLossValues;
    vector<Player> winLossValuePlas;
    getRecordedWinLossValues(turnIdx,winLossValues,winLossValuePlas);
    winLossValues.push_back(winLossValue);
    winLossValuePlas.push_back(pla);
    //Only keep the result of a search for the side to move in the record. A search for the other player, such as
    //for a move out of turn, is not comparable with the others.
    if(pla == sideToMoveInRecord(turnIdx)) {
      SearchResult result = SearchResult{true,winLossValue,computeDynamicPDAForWhite()};
      if(searchResultByTurn.size() <= turnIdx)
        searchResultByTurn.resize(turnIdx+1,SearchResult{false,0.0,0.0});
      searchResultByTurn[turnIdx] = result;
    }

    //Decide whether we should resign---------------------
    bool resigned = gargs.allowResignation && shouldResign(
      search->getRootBoard(),search->getRootHist(),turnIdx,pla,winLossValues,winLossValuePlas,lead,
      gargs.resignThreshold,gargs.resignConsecTurns,gargs.resignMinScoreDifference,gargs.resignMinMovesPerBoardArea
    );

    //Snapshot the time NOW - all meaningful play-related computation time is done, the rest is just
    //output of various things.
    double timeTaken = genmoveTimer.getSeconds();
    genmoveTimeSum += timeTaken;

    //Chatting and logging ----------------------------

    const SearchParams& params = search->searchParams;

    if(gargs.ogsChatToStderr) {
      int64_t visits = search->getRootVisits();
      double winrate = 0.5 * (1.0 + (values.winValue - values.lossValue));
      double leadForPrinting = lead;
      //Print winrate from desired perspective
      if(perspective == P_BLACK || (perspective != P_BLACK && perspective != P_WHITE && pla == P_BLACK)) {
        winrate = 1.0 - winrate;
        leadForPrinting = -leadForPrinting;
      }
      cerr << "MALKOVICH:"
           << "Visits " << visits
           << " Winrate " << Global::strprintf("%.2f%%", winrate * 100.0)
           << " ScoreLead " << Global::strprintf("%.1f", leadForPrinting)
           << " ScoreStdev " << Global::strprintf("%.1f", values.expectedScoreStdev);
      if(params.playoutDoublingAdvantage != 0.0) {
        cerr << Global::strprintf(
          " (PDA %.2f)",
          search->getRootPla() == getOpp(params.playoutDoublingAdvantagePla) ?
          -params.playoutDoublingAdvantage : params.playoutDoublingAdvantage);
      }
      cerr << " PV ";
      search->printPVForMove(cerr,search->rootNode, moveLoc, analysisPVLen);
      cerr << endl;
    }

    if(gargs.logSearchInfo) {
      ostringstream sout;
      PlayUtils::printGenmoveLog(sout,search,nnEval,moveLoc,timeTaken,perspective,gargs.logSearchInfoForChosenMove,gargs.logSearchTreeOptions);
      logger.write(sout.str());
    }
    if(gargs.debug) {
      PlayUtils::printGenmoveLog(cerr,search,nnEval,moveLoc,timeTaken,perspective,gargs.logSearchInfoForChosenMove,gargs.logSearchTreeOptions);
    }

    //Hacks--------------------------------------------------
    //At least one of these hacks will use the bot to search stuff and clears its tree, so we apply them AFTER
    //all relevant logging and stuff.

    //Implement friendly pass - in area scoring rules other than tromp-taylor, maybe pass once there are no points
    //left to gain.
    int64_t numVisitsForFriendlyPass = 8 + std::min((int64_t)1000, std::min(params.maxVisits, params.maxPlayouts) / 10);
    moveLoc = PlayUtils::maybeFriendlyPass(gargs.cleanupBeforePass, gargs.friendlyPass, pla, moveLoc, searchBot, numVisitsForFriendlyPass);

    //Implement cleanupBeforePass hack - if the bot wants to pass, instead cleanup if there is something to clean
    //and we are in a ruleset where this is necessary or the user has configured it.
    moveLoc = PlayUtils::maybeCleanupBeforePass(gargs.cleanupBeforePass, gargs.friendlyPass, pla, moveLoc, bot);

    //Actual reporting of chosen move---------------------
    if(resigned)
      response = "resign";
    else
      response = Location::toString(moveLoc,search->getRootBoard());

    if(autoAvoidPatterns) {
      // Auto pattern expects moveless records using hintloc to contain the move.
      Sgf::PositionSample posSample;
      const BoardHistory& hist = search->getRootHist();
      posSample.board = search->getRootBoard();
      posSample.nextPla = pla;
      posSample.initialTurnNumber = hist.getCurrentTurnNumber();
      posSample.hintLoc = moveLoc;
      posSample.weight = 1.0;
      genmoveSamples.push_back(posSample);
    }

    if(!resigned) {
      moveLocToPlay = moveLoc;
    }

    if(args.analyzing) {
      response = "play " + response;
    }

    return;
  }

  void clearCache() {
    bot->clearSearch();
    bot->clearEvalCache();
    nnEval->clearCache();
    if(humanEval != NULL)
      humanEval->clearCache();
  }

  void placeFixedHandicap(int n, string& response, bool& responseIsError) {
    int xSize = bot->getRootBoard().x_size;
    int ySize = bot->getRootBoard().y_size;
    Board board(xSize,ySize);
    try {
      PlayUtils::placeFixedHandicap(board,n);
    }
    catch(const StringError& e) {
      responseIsError = true;
      response = string(e.what()) + ", try place_free_handicap";
      return;
    }
    testAssert(bot->getRootHist().rules == currentRules);

    Player pla = P_BLACK;
    BoardHistory hist(board,pla,currentRules,0,Search::resolveHistoryModes(genmoveParams,nnEval));

    //Also switch the initial player, expecting white should be next.
    hist.clear(board,P_WHITE,currentRules,0);
    hist.setAssumeMultipleStartingBlackMovesAreHandicap(assumeMultipleStartingBlackMovesAreHandicap);
    hist.setInitialTurnNumber(board.numStonesOnBoard()); //Should give more accurate temperaure and time control behavior
    pla = P_WHITE;

    response = "";
    Location::forEachPoint(board.x_size,board.y_size,[&](int, int, Loc loc) {
      if(board.colors[loc] != C_EMPTY) {
        response += " " + Location::toString(loc,board);
      }
    });
    response = Global::trim(response);
    (void)responseIsError;

    setPositionAndRules(pla,board,hist,0);
    clearStatsForNewGame();
  }

  void placeFreeHandicap(int n, string& response, bool& /*responseIsError*/, Rand& rand) {
    stopAndWait();

    //If asked to place more, we just go ahead and only place up to 30, or a quarter of the board
    int xSize = bot->getRootBoard().x_size;
    int ySize = bot->getRootBoard().y_size;
    int maxHandicap = xSize*ySize / 4;
    if(maxHandicap > 30)
      maxHandicap = 30;
    if(n > maxHandicap)
      n = maxHandicap;

    testAssert(bot->getRootHist().rules == currentRules);

    Board board(xSize,ySize);
    Player pla = P_BLACK;
    BoardHistory hist(board,pla,currentRules,0,Search::resolveHistoryModes(genmoveParams,nnEval));
    double extraBlackTemperature = 0.25;
    PlayUtils::playExtraBlack(bot->getSearchStopAndWait(), n, board, hist, extraBlackTemperature, rand);
    //Also switch the initial player, expecting white should be next.
    hist.clear(board,P_WHITE,currentRules,0);
    hist.setAssumeMultipleStartingBlackMovesAreHandicap(assumeMultipleStartingBlackMovesAreHandicap);
    hist.setInitialTurnNumber(board.numStonesOnBoard()); //Should give more accurate temperaure and time control behavior
    pla = P_WHITE;

    response = "";
    Location::forEachPoint(board.x_size,board.y_size,[&](int, int, Loc loc) {
      if(board.colors[loc] != C_EMPTY) {
        response += " " + Location::toString(loc,board);
      }
    });
    response = Global::trim(response);

    setPositionAndRules(pla,board,hist,0);
    clearStatsForNewGame();
  }

  void analyze(Player pla, const AnalyzeArgs& args) {
    testAssert(args.analyzing);
    prepareBotForSearchFor(pla);
    if(isGenmoveParams) {
      bot->setParams(analysisParams);
      isGenmoveParams = false;
    }

    std::function<void(const Search* search)> callback = getAnalyzeCallback(pla,args);
    bot->setAvoidMoveUntilByLoc(args.avoidMoveUntilByLocBlack,args.avoidMoveUntilByLocWhite);
    bot->setRootFocus(args.focusMoves,args.focusWeights,args.focusProb);
    if(args.showOwnership || args.showOwnershipStdev || args.showMovesOwnership || args.showMovesOwnershipStdev)
      bot->setAlwaysIncludeOwnerMap(true);
    else
      bot->setAlwaysIncludeOwnerMap(false);

    double searchFactor = 1e40; //go basically forever
    bot->analyzeAsync(pla, searchFactor, args.secondsPerReport, args.secondsPerReport, callback);
  }

  template<typename Evaluate>
  void withScoringPosition(Evaluate evaluate) {
    stopAndWait();

    //No playoutDoublingAdvantage or visitCapContempt to avoid bias
    //Also never assume the game will end abruptly due to pass
    SearchParams tmpParams = genmoveParams;
    tmpParams.playoutDoublingAdvantage = 0.0;
    tmpParams.visitCapContempt = 0;
    tmpParams.conservativePass = true;
    tmpParams.humanSLChosenMoveProp = 0.0;
    tmpParams.humanSLRootExploreProbWeightful = 0.0;
    tmpParams.humanSLRootExploreProbWeightless = 0.0;
    tmpParams.humanSLPlaExploreProbWeightful = 0.0;
    tmpParams.humanSLPlaExploreProbWeightless = 0.0;
    tmpParams.humanSLOppExploreProbWeightful = 0.0;
    tmpParams.humanSLOppExploreProbWeightless = 0.0;
    tmpParams.antiMirror = false;
    tmpParams.avoidRepeatedPatternUtility = 0;
    bot->setParams(tmpParams);

    //Make absolutely sure we can restore the bot's old state
    const Player oldPla = bot->getRootPla();
    const Board oldBoard = bot->getRootBoard();
    const BoardHistory oldHist = bot->getRootHist();

    auto restore = [&]() {
      bot->setPosition(oldPla,oldBoard,oldHist);
      bot->setParams(genmoveParams);
      isGenmoveParams = true;
    };
    const Rules& rules = oldHist.rules;
    const bool final = oldHist.isGameFinished &&
      ((rules.scoringRule == Rules::SCORING_AREA && !rules.friendlyPassOk) || rules.scoringRule == Rules::SCORING_TERRITORY);
    try {
      evaluate(oldBoard,oldHist,oldPla,final);
    }
    catch(...) {
      restore();
      throw;
    }
    restore();
  }

  void computeAnticipatedWinnerAndScore(Player& winner, double& finalWhiteMinusBlackScore) {
    withScoringPosition([&](Board board, BoardHistory hist, Player pla, bool final) {
      //Tromp-taylorish scoring, or finished territory game scoring (including noresult)
      if(final) {
        //For GTP purposes, we treat noResult as a draw since there is no provision for anything else.
        winner = hist.winner;
        finalWhiteMinusBlackScore = hist.finalWhiteMinusBlackScore;
      }
      //Human-friendly score or incomplete game score estimation
      else {
        int64_t numVisits = std::max(50, genmoveParams.numThreads * 10);
        //Try computing the lead for white
        double lead = PlayUtils::computeLead(bot->getSearchStopAndWait(),NULL,board,hist,pla,numVisits,OtherGameProperties());

        //Round lead to nearest integer or half-integer
        lead = hist.rules.gameResultWillBeInteger() ? round(lead) : round(lead+0.5)-0.5;

        finalWhiteMinusBlackScore = lead;
        winner = lead > 0 ? P_WHITE : lead < 0 ? P_BLACK : C_EMPTY;
      }
    });
  }

  vector<bool> computeAnticipatedStatuses() {
    vector<bool> isAlive;
    withScoringPosition([&](Board board, BoardHistory hist, Player pla, bool final) {
      int64_t numVisits = std::max(100, genmoveParams.numThreads * 20);
      //Tromp-taylorish statuses, or finished territory game statuses (including noresult)
      if(final)
        isAlive = PlayUtils::computeAnticipatedStatusesSimple(board,hist);
      //Human-friendly statuses or incomplete game status estimation
      else {
        vector<double> ownershipsBuf;
        isAlive = PlayUtils::computeAnticipatedStatusesWithOwnership(bot->getSearchStopAndWait(),board,hist,pla,numVisits,ownershipsBuf);
      }
    });
    return isAlive;
  }

  string rawNNBrief(const std::vector<Loc>& branch, int whichSymmetry) {
    if(nnEval == NULL)
      return "";
    ostringstream out;

    Player pla = bot->getRootPla();
    Board board = bot->getRootBoard();
    BoardHistory hist = bot->getRootHist();

    Player prevPla = pla;
    Board prevBoard = board;
    BoardHistory prevHist = hist;
    Loc prevLoc = Board::NULL_LOC;

    for(Loc loc: branch) {
      prevPla = pla;
      prevBoard = board;
      prevHist = hist;
      prevLoc = loc;
      if(!hist.makeBoardMoveTolerant(board, loc, pla, false))
        return "illegal move sequence";
      pla = getOpp(pla);
    }

    string policyStr = "Policy: ";
    string wlStr = "White winloss: ";
    string leadStr = "White lead: ";

    for(int symmetry = 0; symmetry < SymmetryHelpers::NUM_SYMMETRIES; symmetry++) {
      if(whichSymmetry == NNInputs::SYMMETRY_ALL || whichSymmetry == symmetry) {
        {
          MiscNNInputParams nnInputParams;
          nnInputParams.playoutDoublingAdvantage =
            (analysisParams.playoutDoublingAdvantagePla == C_EMPTY || analysisParams.playoutDoublingAdvantagePla == pla) ?
            analysisParams.playoutDoublingAdvantage : -analysisParams.playoutDoublingAdvantage;
          nnInputParams.symmetry = symmetry;

          NNResultBuf buf;
          nnEval->evaluate(board,hist,pla,&analysisParams.humanSLProfile,nnInputParams,buf,/*skipCache=*/true,/*includeOwnerMap=*/false);

          NNOutput* nnOutput = buf.result.get();
          wlStr += Global::strprintf("%.2fc ", 100.0 * (nnOutput->whiteWinProb - nnOutput->whiteLossProb));
          leadStr += Global::strprintf("%.2f ", nnOutput->whiteLead);
        }
        if(prevLoc != Board::NULL_LOC) {
          MiscNNInputParams nnInputParams;
          nnInputParams.playoutDoublingAdvantage =
            (analysisParams.playoutDoublingAdvantagePla == C_EMPTY || analysisParams.playoutDoublingAdvantagePla == prevPla) ?
            analysisParams.playoutDoublingAdvantage : -analysisParams.playoutDoublingAdvantage;
          nnInputParams.symmetry = symmetry;

          NNResultBuf buf;
          nnEval->evaluate(prevBoard,prevHist,prevPla,&analysisParams.humanSLProfile,nnInputParams,buf,/*skipCache=*/true,/*includeOwnerMap=*/false);

          NNOutput* nnOutput = buf.result.get();
          int pos = NNPos::locToPos(prevLoc,board.x_size,nnOutput->nnXLen,nnOutput->nnYLen);
          policyStr += Global::strprintf("%.2f%% ", 100.0 * (nnOutput->policyProbs[pos]));
        }
      }
    }
    return Global::trim(policyStr + "\n" + wlStr + "\n" + leadStr);
  }

  string rawNN(int whichSymmetry, double policyOptimism, bool useHumanModel, Player nextPla) {
    NNEvaluator* nnEvalToUse = useHumanModel ? humanEval : nnEval;
    if(nnEvalToUse == NULL)
      return "";
    ostringstream out;

    for(int symmetry = 0; symmetry < SymmetryHelpers::NUM_SYMMETRIES; symmetry++) {
      if(whichSymmetry == NNInputs::SYMMETRY_ALL || whichSymmetry == symmetry) {
        Board board = bot->getRootBoard();
        BoardHistory hist = bot->getRootHist();
        //If evaluating from a player other than the one naturally to move, rebuild the history so that player
        //is to move (mirrors how the analysis engine handles a player switch). The NN evaluator asserts that
        //nextPla matches the history's presumed next mover. This resets ko/pass history for the position.
        if(nextPla != hist.presumedNextMovePla)
          hist.restartWithPlayerToMove(board,nextPla);

        MiscNNInputParams nnInputParams;
        nnInputParams.playoutDoublingAdvantage =
          (analysisParams.playoutDoublingAdvantagePla == C_EMPTY || analysisParams.playoutDoublingAdvantagePla == nextPla) ?
          analysisParams.playoutDoublingAdvantage : -analysisParams.playoutDoublingAdvantage;
        nnInputParams.symmetry = symmetry;
        nnInputParams.policyOptimism = policyOptimism;
        //When evaluating the human model, featurize per its own resolution (which may differ from the
        //main search's modes carried by the history), matching how in-search human evals featurize.
        if(useHumanModel) {
          nnInputParams.passAliveSuicideRulesOverride =
            Search::resolveAlwaysComputePassAliveUnderSuicideRules(analysisParams, humanEval) ? 1 : 0;
          nnInputParams.excludeTerritoryAdjAtariOverride =
            Search::resolveExcludeTerritoryAdjacentToAtari(analysisParams, humanEval) ? 1 : 0;
        }
        NNResultBuf buf;
        nnEvalToUse->evaluate(board,hist,nextPla,&analysisParams.humanSLProfile,nnInputParams,buf,/*skipCache=*/true,/*includeOwnerMap=*/true);

        NNOutput* nnOutput = buf.result.get();
        out << "symmetry " << symmetry << endl;
        out << "whiteWin " << Global::strprintf("%.6f",nnOutput->whiteWinProb) << endl;
        out << "whiteLoss " << Global::strprintf("%.6f",nnOutput->whiteLossProb) << endl;
        out << "noResult " << Global::strprintf("%.6f",nnOutput->whiteNoResultProb) << endl;
        if(useHumanModel) {
          out << "whiteScore " << Global::strprintf("%.3f",nnOutput->whiteScoreMean) << endl;
          out << "whiteScoreSq " << Global::strprintf("%.3f",nnOutput->whiteScoreMeanSq) << endl;
        }
        else {
          out << "whiteLead " << Global::strprintf("%.3f",nnOutput->whiteLead) << endl;
          out << "whiteScoreSelfplay " << Global::strprintf("%.3f",nnOutput->whiteScoreMean) << endl;
          out << "whiteScoreSelfplaySq " << Global::strprintf("%.3f",nnOutput->whiteScoreMeanSq) << endl;
          out << "varTimeLeft " << Global::strprintf("%.3f",nnOutput->varTimeLeft) << endl;
        }
        out << "shorttermWinlossError " << Global::strprintf("%.3f",nnOutput->shorttermWinlossError) << endl;
        out << "shorttermScoreError " << Global::strprintf("%.3f",nnOutput->shorttermScoreError) << endl;

        out << "policy" << endl;
        for(int y = 0; y<board.y_size; y++) {
          for(int x = 0; x<board.x_size; x++) {
            int pos = NNPos::xyToPos(x,y,nnOutput->nnXLen);
            float prob = nnOutput->policyProbs[pos];
            if(prob < 0)
              out << "    NAN ";
            else
              out << Global::strprintf("%8.6f ", prob);
          }
          out << endl;
        }
        out << "policyPass ";
        {
          int pos = NNPos::locToPos(Board::PASS_LOC,board.x_size,nnOutput->nnXLen,nnOutput->nnYLen);
          float prob = nnOutput->policyProbs[pos];
          if(prob < 0)
            out << "    NAN "; // Probably shouldn't ever happen for pass unles the rules change, but we handle it anyways
          else
            out << Global::strprintf("%8.6f ", prob);
          out << endl;
        }

        out << "whiteOwnership" << endl;
        for(int y = 0; y<board.y_size; y++) {
          for(int x = 0; x<board.x_size; x++) {
            int pos = NNPos::xyToPos(x,y,nnOutput->nnXLen);
            float whiteOwn = nnOutput->whiteOwnerMap[pos];
            out << Global::strprintf("%9.7f ", whiteOwn);
          }
          out << endl;
        }
        out << endl;
      }
    }

    return Global::trim(out.str());
  }

  const SearchParams& getGenmoveParams() {
    return genmoveParams;
  }

  void setGenmoveParamsIfChanged(const SearchParams& p) {
    if(genmoveParams != p) {
      genmoveParams = p;
      if(isGenmoveParams)
        bot->setParams(genmoveParams);
    }
  }

  const SearchParams& getAnalysisParams() {
    return analysisParams;
  }

  void setAnalysisParamsIfChanged(const SearchParams& p) {
    if(analysisParams != p) {
      analysisParams = p;
      if(!isGenmoveParams)
        bot->setParams(analysisParams);
    }
  }
};

//User should pre-fill pla with a default value, as it will not get filled in if the parsed command doesn't specify
static GTPEngine::AnalyzeArgs parseAnalyzeCommand(
  const string& command,
  const vector<string>& pieces,
  Player& pla,
  bool& parseFailed,
  GTPEngine* engine
) {
  GTPEngine::AnalyzeArgs args;
  args.analyzing = true;
  args.lz = command == "lz-analyze" || command == "lz-genmove_analyze";
  args.kata = command == "kata-analyze" || command == "kata-genmove_analyze" ||
    command == "kata-search_analyze" || command == "kata-search_analyze_cancellable";

  // Parse directly into the result. Only the interval is kept in its wire
  // units (centiseconds) until the entire command is valid.
  parseFailed = true;
  size_t next = 0;
  double interval = TimeControls::UNLIMITED_TIME_DEFAULT;
  auto readInterval = [&](const string& value) {
    return Global::tryStringToDouble(value,interval) &&
      interval >= 0 && interval < TimeControls::MAX_USER_INPUT_TIME;
  };
  if(next < pieces.size() && PlayerIO::tryParsePlayer(pieces[next],pla))
    next++;
  if(next < pieces.size() && readInterval(pieces[next]))
    next++;

  auto readMoves = [&](const string& text, vector<Loc>& moves, vector<double>* weights) {
    for(const string& item: Global::split(text,',')) {
      string token = Global::trim(item);
      if(token.empty())
        continue;
      double weight = 1.0;
      if(weights != nullptr) {
        if(const size_t colon = token.find(':'); colon != string::npos) {
          if(!Global::tryStringToDouble(token.substr(colon+1),weight) || !isfinite(weight) || weight <= 0.0)
            return false;
          token.resize(colon);
        }
      }
      Loc loc;
      if(!tryParseLoc(token,engine->bot->getRootBoard(),loc))
        return false;
      moves.push_back(loc);
      if(weights != nullptr)
        weights->push_back(weight);
    }
    return true;
  };

  struct Flag {
    const char* key;
    bool& target;
  };
  const Flag flags[] = {
    {"rootInfo",args.showRootInfo},
    {"ownership",args.showOwnership},
    {"ownershipStdev",args.showOwnershipStdev},
    {"movesOwnership",args.showMovesOwnership},
    {"movesOwnershipStdev",args.showMovesOwnershipStdev},
    {"pvVisits",args.showPVVisits},
    {"pvEdgeVisits",args.showPVEdgeVisits},
    {"noResultValue",args.showNoResultValue},
  };

  bool allowedBlack = false;
  bool allowedWhite = false;
  bool gotFocus = false;
  while(next < pieces.size()) {
    if(pieces.size()-next < 2)
      return args;
    const string& key = pieces[next++];
    const string& value = pieces[next++];
    if(key == "interval") {
      if(!readInterval(value))
        return args;
    }
    else if(key == "minmoves" || key == "maxmoves") {
      int& count = key == "minmoves" ? args.minMoves : args.maxMoves;
      if(!Global::tryStringToInt(value,count) || count < 0 || count >= 1000000000)
        return args;
    }
    else if(key == "avoid" || key == "allow") {
      // avoid/allow <player> <comma-separated moves> <until depth>.
      if(pieces.size()-next < 2)
        return args;
      Player player;
      int depth;
      vector<Loc> moves;
      if(!Global::tryStringToInt(pieces[next+1],depth) || depth < 1 ||
         !PlayerIO::tryParsePlayer(value,player) || !readMoves(pieces[next],moves,nullptr))
        return args;
      next += 2;

      // Multiple avoids are cumulative. A single allow is exclusive per color.
      auto& limits = player == P_BLACK ? args.avoidMoveUntilByLocBlack : args.avoidMoveUntilByLocWhite;
      bool& allowed = player == P_BLACK ? allowedBlack : allowedWhite;
      if(allowed || (key == "allow" && !limits.empty()))
        return args;
      allowed = key == "allow";
      AnalysisIO::applyLimits(limits,allowed,moves,depth);
    }
    else if(key == "focus") {
      // focus <move[:weight],...> <probability>
      if(gotFocus || next == pieces.size() || !Global::tryStringToDouble(pieces[next++],args.focusProb) ||
         !(args.focusProb >= 0.0 && args.focusProb <= 1.0) || !readMoves(value,args.focusMoves,&args.focusWeights))
        return args;
      gotFocus = true;
    }
    else {
      if(!args.kata)
        return args;
      const auto* flag = std::find_if(std::begin(flags),std::end(flags),[&](const Flag& opt) { return key == opt.key; });
      if(flag == std::end(flags) || !Global::tryStringToBool(value,flag->target))
        return args;
    }
  }
  args.secondsPerReport = interval * 0.01;
  parseFailed = false;
  return args;
}

//Parse args for kata-raw-nn / kata-raw-human-nn: an optional leading player color ("b"/"w"/"black"/"white"),
//a required symmetry ("all" or an index 0-7), and (if allowOptimism) an optional trailing policy optimism value
//in [0,1]. This is positional and mirrors the optional-player convention used by the analyze commands (see
//parseAnalyzeCommand): a color, if present, must come first, and the optimism, if present, must come last.
//'pla' and 'policyOptimism' should be pre-filled with defaults; each is overwritten only if its argument is given.
//Returns false and fills 'error' on any missing, extra, or unparseable argument.
//Note: only "b"/"w"/"black"/"white" parse as a player (see PlayerIO::tryParsePlayer). An integer never parses as a
//player, so a bare symmetry index such as "kata-raw-nn 3" is unambiguously the symmetry, exactly as before.
static bool parseRawNNArgs(
  const vector<string>& pieces,
  bool allowOptimism,
  Player& pla,
  int& whichSymmetry,
  double& policyOptimism,
  string& error
) {
  size_t idx = 0;

  //Optional leading player color.
  Player parsedPla;
  if(idx < pieces.size() && PlayerIO::tryParsePlayer(Global::trim(Global::toLower(pieces[idx])),parsedPla)) {
    pla = parsedPla;
    idx += 1;
  }

  //Required symmetry.
  if(idx >= pieces.size()) {
    error = "Expected a symmetry argument 'all' or index [0-7]";
    return false;
  }
  {
    string s = Global::trim(Global::toLower(pieces[idx]));
    int parsedSym;
    if(s == "all")
      whichSymmetry = NNInputs::SYMMETRY_ALL;
    else if(Global::tryStringToInt(s,parsedSym) && parsedSym >= 0 && parsedSym <= SymmetryHelpers::NUM_SYMMETRIES-1)
      whichSymmetry = parsedSym;
    else {
      error = "Expected a symmetry argument 'all' or index [0-7] but got '" + pieces[idx] + "'";
      return false;
    }
    idx += 1;
  }

  //Optional trailing policy optimism in [0,1].
  if(allowOptimism && idx < pieces.size()) {
    double parsedOpt;
    if(Global::tryStringToDouble(pieces[idx],parsedOpt) && !isnan(parsedOpt) && parsedOpt >= 0.0 && parsedOpt <= 1.0) {
      policyOptimism = parsedOpt;
      idx += 1;
    }
    else {
      error = "Expected an optimism value in [0,1] but got '" + pieces[idx] + "'";
      return false;
    }
  }

  //No further arguments allowed.
  if(idx < pieces.size()) {
    error = "Unexpected extra argument '" + pieces[idx] + "'";
    return false;
  }
  return true;
}

int MainCmds::gtp(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();
  Rand seedRand;

  ConfigParser cfg;
  string nnModelFile;
  string humanModelFile;
  string overrideVersion;
  KataGoCommandLine cmd("Run KataGo main GTP engine for playing games or casual analysis.");
  {
    cmd.addConfigFileArg(KataGoCommandLine::defaultGtpConfigFileName(),"gtp_example.cfg");
    cmd.addModelFileArg();
    cmd.addHumanModelFileArg();
    cmd.setShortUsageArgLimit();
    cmd.addOverrideConfigArg();

    cmd.bindValue(overrideVersion, "override-version","Force KataGo to say a certain value in response to gtp version command",false,string(),"VERSION");
    cmd.parseArgs(args);
    nnModelFile = cmd.getModelFile();
    humanModelFile = cmd.getHumanModelFile();

    cmd.getConfig(cfg);
  }

  Logger logger(&cfg);

  const bool logAllGTPCommunication = cfg.getBool("logAllGTPCommunication");
  GTPEngine::GenmoveArgs moveSettings{};
  moveSettings.logSearchInfo = cfg.getBool("logSearchInfo");
  moveSettings.logSearchInfoForChosenMove = cfg.getBoolOr("logSearchInfoForChosenMove",false);
  moveSettings.logSearchTreeOptions = Setup::loadLogSearchTreeOptions(cfg);

  bool startupPrintMessageToStderr = true;
  if(cfg.contains("startupPrintMessageToStderr"))
    startupPrintMessageToStderr = cfg.getBool("startupPrintMessageToStderr");

  logger.write("GTP Engine starting...");
  logger.write(Version::getKataGoVersionForHelp());
  //Also check loggingToStderr so that we don't duplicate the message from the log file
  if(startupPrintMessageToStderr && !logger.isLoggingToStderr()) {
    cerr << Version::getKataGoVersionForHelp() << endl;
  }

  //Defaults to 7.5 komi, gtp will generally override this
  Rules initialRules = Setup::loadSingleRules(cfg,/*loadKomiFromCfg=*/false);
  logger.write("Using " + initialRules.toStringNoKomiMaybeNice() + " rules initially, unless GTP/GUI overrides this");
  if(startupPrintMessageToStderr && !logger.isLoggingToStderr()) {
    cerr << "Using " + initialRules.toStringNoKomiMaybeNice() + " rules initially, unless GTP/GUI overrides this" << endl;
  }
  bool isForcingKomi = false;
  float forcedKomi = 0;
  if(cfg.contains("ignoreGTPAndForceKomi")) {
    isForcingKomi = true;
    forcedKomi = cfg.getFloat("ignoreGTPAndForceKomi", Rules::MIN_USER_KOMI, Rules::MAX_USER_KOMI);
    initialRules.komi = forcedKomi;
  }

  const bool hasHumanModel = humanModelFile != "";

  auto loadParams = [&hasHumanModel](ConfigParser& config, SearchParams& genmoveOut, SearchParams& analysisOut) {
    SearchParams params = Setup::loadSingleParams(config,Setup::SETUP_FOR_GTP,hasHumanModel);
    //Set a default for conservativePass that differs from matches or selfplay
    if(!config.contains("conservativePass"))
      params.conservativePass = true;
    if(!config.contains("fillDameBeforePass"))
      params.fillDameBeforePass = true;

    const double analysisWideRootNoise =
      config.getDoubleOr("analysisWideRootNoise",0.0,5.0,Setup::DEFAULT_ANALYSIS_WIDE_ROOT_NOISE);
    const bool analysisIgnorePreRootHistory =
      config.getBoolOr("analysisIgnorePreRootHistory",Setup::DEFAULT_ANALYSIS_IGNORE_PRE_ROOT_HISTORY);
    const bool genmoveAntiMirror =
      config.contains("genmoveAntiMirror") ? config.getBool("genmoveAntiMirror") : config.contains("antiMirror") ? config.getBool("antiMirror") : true;

    genmoveOut = params;
    analysisOut = params;

    genmoveOut.antiMirror = genmoveAntiMirror;
    analysisOut.wideRootNoise = analysisWideRootNoise;
    analysisOut.ignorePreRootHistory = analysisIgnorePreRootHistory;
  };

  SearchParams initialGenmoveParams;
  SearchParams initialAnalysisParams;
  loadParams(cfg,initialGenmoveParams,initialAnalysisParams);
  logger.write("Using " + Global::intToString(initialGenmoveParams.numThreads) + " CPU thread(s) for search");

  bool ponderingEnabled = cfg.getBoolOr("ponderingEnabled",false);

  moveSettings.cleanupBeforePass = cfg.getEnabledOr("cleanupBeforePass",enabled_t::Auto);
  moveSettings.friendlyPass = cfg.getEnabledOr("friendlyPass",enabled_t::Auto);
  if(moveSettings.cleanupBeforePass == enabled_t::True && moveSettings.friendlyPass == enabled_t::True)
    throw StringError("Cannot specify both cleanupBeforePass = true and friendlyPass = true at the same time");

  moveSettings.allowResignation = cfg.getBoolOr("allowResignation",false);
  //Read regardless of allowResignation, since allowResignation can be turned on later via kata-set-param.
  moveSettings.resignThreshold = cfg.getDoubleOr("resignThreshold",-1.0,0.0,-0.90); //Threshold on [-1,1], regardless of winLossUtilityFactor
  moveSettings.resignConsecTurns = cfg.getIntOr("resignConsecTurns",1,100,3);
  moveSettings.resignMinScoreDifference = cfg.getDoubleOr("resignMinScoreDifference",0.0,1000.0,-1e10);
  moveSettings.resignMinMovesPerBoardArea = cfg.getDoubleOr("resignMinMovesPerBoardArea",0.0,1.0,0.0);

  Setup::initializeSession(cfg);

  moveSettings.searchFactorWhenWinning = cfg.getDoubleOr("searchFactorWhenWinning",0.01,1.0,1.0);
  moveSettings.searchFactorWhenWinningThreshold = cfg.getDoubleOr("searchFactorWhenWinningThreshold",0.0,1.0,1.0);
  moveSettings.ogsChatToStderr = cfg.getBoolOr("ogsChatToStderr",false);
  const int analysisPVLen = cfg.getIntOr("analysisPVLen",1,1000,13);
  const bool assumeMultipleStartingBlackMovesAreHandicap =
    cfg.getBoolOr("assumeMultipleStartingBlackMovesAreHandicap",true);
  const bool preventEncore = cfg.getBoolOr("preventCleanupPhase",true);
  const double dynamicPlayoutDoublingAdvantageCapPerOppLead =
    cfg.getDoubleOr("dynamicPlayoutDoublingAdvantageCapPerOppLead",0.0,0.5,0.045);
  bool staticPDATakesPrecedence = cfg.contains("playoutDoublingAdvantage") && !cfg.contains("dynamicPlayoutDoublingAdvantageCapPerOppLead");
  const double normalAvoidRepeatedPatternUtility = initialGenmoveParams.avoidRepeatedPatternUtility;
  const double handicapAvoidRepeatedPatternUtility = cfg.contains("avoidRepeatedPatternUtility") ?
    initialGenmoveParams.avoidRepeatedPatternUtility : 0.005;
  const double initialDelayMoveScale = cfg.getDoubleOr("delayMoveScale",0.0,10000.0,0.0);
  const double initialDelayMoveMax = cfg.getDoubleOr("delayMoveMax",0.0,1000000.0,1000000.0);

  int defaultBoardXSize = -1;
  int defaultBoardYSize = -1;
  Setup::loadDefaultBoardXYSize(cfg,logger,defaultBoardXSize,defaultBoardYSize);

  const bool forDeterministicTesting =
    cfg.getBoolOr("forDeterministicTesting",false);

  if(forDeterministicTesting)
    seedRand.init("forDeterministicTesting");

  std::unique_ptr<PatternBonusTable> patternBonusTable = nullptr;
  {
    std::vector<std::unique_ptr<PatternBonusTable>> tables = Setup::loadAvoidSgfPatternBonusTables(cfg,logger);
    testAssert(tables.size() == 1);
    patternBonusTable = std::move(tables[0]);
  }

  bool autoAvoidPatterns = false;
  {
    std::unique_ptr<PatternBonusTable> autoTable = Setup::loadAndPruneAutoPatternBonusTables(cfg,logger);
    if(autoTable != nullptr && patternBonusTable != nullptr)
      throw StringError("Providing both sgf avoid patterns and auto avoid patterns is not implemented right now");
    if(autoTable != nullptr) {
      autoAvoidPatterns = true;
      patternBonusTable = std::move(autoTable);
    }
  }
  // Toggled to true every time we save, toggled back to false once we do load.
  bool shouldReloadAutoAvoidPatterns = false;

  Player perspective = Setup::parseReportAnalysisWinrates(cfg,C_EMPTY);

  GTPEngine* engine = new GTPEngine(
    nnModelFile,humanModelFile,
    initialGenmoveParams,initialAnalysisParams,
    initialRules,
    assumeMultipleStartingBlackMovesAreHandicap,preventEncore,autoAvoidPatterns,
    dynamicPlayoutDoublingAdvantageCapPerOppLead,
    staticPDATakesPrecedence,
    normalAvoidRepeatedPatternUtility, handicapAvoidRepeatedPatternUtility,
    initialDelayMoveScale,initialDelayMoveMax,
    perspective,analysisPVLen,
    std::move(patternBonusTable)
  );
  engine->setOrResetBoardSize(cfg,logger,seedRand,defaultBoardXSize,defaultBoardYSize,logger.isLoggingToStderr());

  auto maybeSaveAvoidPatterns = [&](bool forceSave) {
    if(engine != NULL && autoAvoidPatterns) {
      int samplesPerSave = 200;
      if(cfg.contains("autoAvoidRepeatSaveChunkSize"))
        samplesPerSave = cfg.getInt("autoAvoidRepeatSaveChunkSize",1,10000);

      if(forceSave || engine->genmoveSamples.size() >= samplesPerSave) {
        if(Setup::saveAutoPatternBonusData(engine->genmoveSamples, cfg, logger, seedRand)) {
          engine->genmoveSamples.clear();
          shouldReloadAutoAvoidPatterns = true;
        }
      }
    }
  };

  //Until the controller sends any time command, the time controls follow the config: if it specifies no search
  //limit at all, assume a relatively fast time control, otherwise no time limit. Applied at startup and after every
  //parameter change. Once the controller has sent time settings, they are never changed here.
  bool controllerSetTimeControls = false;
  bool usingFallbackTimeControls = false;
  auto updateFallbackTimeControls = [&]() {
    if(controllerSetTimeControls)
      return;
    bool hasSearchLimit = cfg.contains("maxPlayouts") || cfg.contains("maxVisits") || cfg.contains("maxTime");
    if(!hasSearchLimit && !usingFallbackTimeControls) {
      double mainTime = 1.0;
      double byoYomiTime = 5.0;
      int byoYomiPeriods = 5;
      TimeControls tc = TimeControls::canadianOrByoYomiTime(mainTime,byoYomiTime,byoYomiPeriods,1);
      engine->bTimeControls = tc;
      engine->wTimeControls = tc;
      usingFallbackTimeControls = true;
    }
    else if(hasSearchLimit && usingFallbackTimeControls) {
      engine->bTimeControls = TimeControls();
      engine->wTimeControls = TimeControls();
      usingFallbackTimeControls = false;
    }
  };
  auto setControllerTimeControls = [&](const TimeControls& tc) {
    engine->bTimeControls = tc;
    engine->wTimeControls = tc;
    controllerSetTimeControls = true;
  };
  updateFallbackTimeControls();

  //Check for unused config keys
  cfg.warnUnusedKeys(cerr,&logger);
  Setup::maybeWarnHumanSLParams(initialGenmoveParams,engine->nnEval,engine->humanEval,cerr,&logger);

  logger.write("Loaded config " + cfg.getFileName());
  logger.write("Loaded model " + nnModelFile);
  if(humanModelFile != "")
    logger.write("Loaded human SL model " + humanModelFile);
  cmd.logOverrides(logger);
  logger.write("Model name: "+ (engine->nnEval == NULL ? string() : engine->nnEval->getInternalModelName()));
  if(engine->humanEval != NULL)
    logger.write("Human SL model name: "+ (engine->humanEval->getInternalModelName()));
  logger.write("GTP ready, beginning main protocol loop");
  //Also check loggingToStderr so that we don't duplicate the message from the log file
  if(startupPrintMessageToStderr && !logger.isLoggingToStderr()) {
    cerr << "Loaded config " << cfg.getFileName() << endl;
    cerr << "Loaded model " << nnModelFile << endl;
    if(humanModelFile != "")
      cerr << "Loaded human SL model " << humanModelFile << endl;
    cerr << "Model name: "+ (engine->nnEval == NULL ? string() : engine->nnEval->getInternalModelName()) << endl;
    if(engine->humanEval != NULL)
      cerr << "Human SL model name: "+ (engine->humanEval->getInternalModelName()) << endl;
    cerr << "GTP ready, beginning main protocol loop" << endl;
  }

  if(humanModelFile != "" && !cfg.contains("humanSLProfile") && engine->humanEval->requiresSGFMetadata()) {
    logger.write("WARNING: Provided -human-model but humanSLProfile was not set in the config or overrides. The human SL model will not be used until it is set in the config or at runtime via kata-set-param.");
    if(!logger.isLoggingToStderr())
      cerr << "WARNING: Provided -human-model but humanSLProfile was not set in the config or overrides. The human SL model will not be used until it is set in the config or at runtime via kata-set-param." << endl;
  }

  bool currentlyGenmoving = false;
  bool currentlyAnalyzing = false;
  string line;
  while(getline(cin,line)) {
    //Parse command, extracting out the command itself, the arguments, and any GTP id number for the command.
    string command;
    vector<string> pieces;
    bool hasId = false;
    int id = 0;
    {
      line = CommandLoop::processSingleCommandLine(line);

      //Upon any input line at all, stop any analysis and output a newline
      //Only difference between analysis and genmove is that genmove handles its own
      //double newline in its onmove callback.
      if(currentlyAnalyzing) {
        currentlyAnalyzing = false;
        engine->stopAndWait();
        cout << endl;
      }
      if(currentlyGenmoving) {
        currentlyGenmoving = false;
        engine->stopAndWait();
      }

      if(line.length() == 0)
        continue;

      if(logAllGTPCommunication)
        logger.write("Controller: " + line);

      //Parse id number of command, if present
      size_t digitPrefixLen = 0;
      while(digitPrefixLen < line.length() && Global::isDigit(line[digitPrefixLen]))
        digitPrefixLen++;
      if(digitPrefixLen > 0) {
        hasId = true;
        try {
          id = Global::parseDigits(line,0,digitPrefixLen);
        }
        catch(const IOError& e) {
          //Echo the id as given, since it could not be parsed as a number. End with a blank line like any response.
          string response = "?" + line.substr(0,digitPrefixLen) + " GTP id could not be parsed: " + e.what();
          cout << response << endl << endl;
          if(logAllGTPCommunication)
            logger.write(response);
          continue;
        }
        line = line.substr(digitPrefixLen);
      }

      line = Global::trim(line);
      if(line.length() <= 0) {
        string response = (hasId ? "?" + Global::intToString(id) : string("?")) + " empty command";
        cout << response << endl << endl;
        if(logAllGTPCommunication)
          logger.write(response);
        continue;
      }

      pieces = Global::split(line,' ');
      for(size_t i = 0; i<pieces.size(); i++)
        pieces[i] = Global::trim(pieces[i]);
      testAssert(pieces.size() > 0);

      command = pieces[0];
      pieces.erase(pieces.begin());
    }

    if(!gtpCommands.withoutReplay.count(command))
      engine->syncBotWithRecord();

    auto printGTPResponse = [hasId,id,&logger,logAllGTPCommunication](const string& response, bool responseIsError) {
      string postProcessed = response;
      postProcessed = hasId ? Global::intToString(id) + " " + postProcessed : " " + postProcessed;

      if(responseIsError)
        postProcessed = "?" + postProcessed;
      else
        postProcessed = "=" + postProcessed;

      cout << postProcessed << endl;
      cout << endl;

      if(logAllGTPCommunication)
        logger.write(postProcessed);
    };
    auto printGTPResponseHeader = [hasId,id,&logger,logAllGTPCommunication]() {
      if(hasId) {
        string s = "=" + Global::intToString(id);
        cout << s << endl;
        if(logAllGTPCommunication)
          logger.write(s);
      }
      else {
        cout << "=" << endl;
        if(logAllGTPCommunication)
          logger.write("=");
      }
    };

    auto printGTPResponseNoHeader = [&logger,logAllGTPCommunication](const string& response, bool responseIsError) {
      //Postprocessing of response in the case where we already printed the "=" and a newline ahead of time via printGTPResponseHeader.
      if(!responseIsError) {
        cout << response << endl;
        cout << endl;
      }
      else {
        cout << endl;
        if(!logger.isLoggingToStderr())
          cerr << response << endl;
      }
      if(logAllGTPCommunication)
        logger.write(response);
    };

    bool responseIsError = false;
    bool suppressResponse = false;
    bool shouldQuitAfterResponse = false;
    bool maybeStartPondering = false;
    string response;

    auto reject = [&](string message) {
      responseIsError = true;
      response = std::move(message);
    };
    auto badArguments = [&](const string& expected) {
      reject("Expected " + expected + " but got '" + Global::concat(pieces," ") + "'");
    };
    auto badTimeSettings = [&]() {
      reject(command == "kata-time_settings" ?
        "Expected 'none', 'absolute', 'byoyomi', 'canadian', 'fischer', or 'fischer-capped' as first argument for kata-time_settings" :
        "Expected 'none', 'absolute', 'byoyomi', or 'canadian' as first argument for kgs-time_settings");
    };
    auto applyRules = [&](const Rules& rules) {
      Rules old = engine->getCurrentRules();
      old.komi = rules.komi;
      string error;
      if(!engine->setRulesNotIncludingKomi(rules,error)) {
        reject(error);
        return;
      }
      const string msg = string(old == rules ? "Kept rules as " : "Changed rules to ") + rules.toStringNoKomiMaybeNice();
      logger.write(msg);
      if(!logger.isLoggingToStderr())
        cerr << msg << endl;
    };

    auto runGenMove = [&](Player pla, const GTPEngine::AnalyzeArgs& analysis,
                          bool debug, bool playChosenMove, const auto& printResponse) {
      auto options = moveSettings;
      options.debug = debug;
      if(command == "kata-search_cancellable" || command == "kata-search_analyze_cancellable") {
        engine->genMoveCancellable(pla,logger,options,analysis,printResponse);
        currentlyGenmoving = true; // A subsequent command may interrupt the search.
      }
      else
        engine->genMove(pla,logger,options,analysis,playChosenMove,printResponse,maybeStartPondering);
      suppressResponse = true; // The move callback owns the response.
    };

    if(command == "protocol_version") {
      response = "2";
    }

    else if(command == "name") {
      response = "KataGo";
    }

    else if(command == "version") {
      if(overrideVersion.size() > 0)
        response = overrideVersion;
      else {
        std::vector<string> parts;
        parts.push_back(Version::getKataGoVersion());
        if(engine->nnEval != NULL)
          parts.push_back(engine->nnEval->getAbbrevInternalModelName());
        if(engine->humanEval != NULL)
          parts.push_back(engine->humanEval->getAbbrevInternalModelName());
        response = Global::concat(parts,"+");
      }
    }

    else if(command == "known_command") {
      if(pieces.size() != 1)
        badArguments("single argument for known_command");
      else
        response = Global::boolToString(contains(gtpCommands.names,pieces[0]));
    }

    else if(command == "list_commands")
      response = Global::concat(gtpCommands.names,"\n");

    else if(command == "quit") {
      maybeSaveAvoidPatterns(true);
      shouldQuitAfterResponse = true;
      logger.write("Quit requested by controller");
    }

    else if(command == "boardsize" || command == "rectangular_boardsize") {
      maybeSaveAvoidPatterns(false);
      int newXSize = 0;
      int newYSize = 0;
      bool suc = false;

      if(pieces.size() == 1) {
        if(contains(pieces[0],':')) {
          vector<string> subpieces = Global::split(pieces[0],':');
          if(subpieces.size() == 2 && Global::tryStringToInt(subpieces[0], newXSize) && Global::tryStringToInt(subpieces[1], newYSize))
            suc = true;
        }
        else {
          if(Global::tryStringToInt(pieces[0], newXSize)) {
            suc = true;
            newYSize = newXSize;
          }
        }
      }
      else if(pieces.size() == 2) {
        if(Global::tryStringToInt(pieces[0], newXSize) && Global::tryStringToInt(pieces[1], newYSize))
          suc = true;
      }

      if(!suc)
        badArguments("int argument for boardsize or pair of ints");
      else if(newXSize < 2 || newYSize < 2)
        reject("unacceptable size");
      else if(newXSize > Board::MAX_LEN || newYSize > Board::MAX_LEN)
        reject(Global::strprintf("unacceptable size (Board::MAX_LEN is %d, consider increasing and recompiling)",(int)Board::MAX_LEN));
      else {
        engine->setOrResetBoardSize(cfg,logger,seedRand,newXSize,newYSize,logger.isLoggingToStderr());
      }
    }

    else if(command == "clear_board") {
      maybeSaveAvoidPatterns(false);
      if(autoAvoidPatterns && shouldReloadAutoAvoidPatterns) {
        std::unique_ptr<PatternBonusTable> autoTable = Setup::loadAndPruneAutoPatternBonusTables(cfg,logger);
        engine->setPatternBonusTable(std::move(autoTable));
        shouldReloadAutoAvoidPatterns = false;
      }
      engine->clearBoard();
    }

    else if(command == "komi") {
      float newKomi = 0;
      if(pieces.size() != 1 || !Global::tryStringToFloat(pieces[0],newKomi))
        badArguments("single float argument for komi");
      //GTP spec says that we should accept any komi, but we're going to ignore that.
      else if(isnan(newKomi) || newKomi < Rules::MIN_USER_KOMI || newKomi > Rules::MAX_USER_KOMI)
        reject("unacceptable komi");
      else if(!Rules::komiIsIntOrHalfInt(newKomi))
        reject("komi must be an integer or half-integer");
      else {
        if(isForcingKomi)
          newKomi = forcedKomi;
        engine->updateKomiIfNew(newKomi);
        //In case the controller tells us komi every move, restart pondering afterward.
        //This deliberately checks the bot's own history rather than the game record. After a search for the player
        //not to move, that history is empty, and pondering is not restarted while the controller does unusual things like that.
        maybeStartPondering = engine->bot->getRootHist().moveHistory.size() > 0;
      }
    }

    else if(command == "get_komi") {
      response = Global::doubleToString(engine->getCurrentRules().komi);
    }

    else if(command == "kata-get-rules") {
      if(pieces.size() != 0)
        badArguments("no arguments for kata-get-rules");
      else {
        response = engine->getCurrentRules().toJsonStringNoKomi();
      }
    }

    else if(command == "kata-set-rules") {
      string rest = Global::concat(pieces," ");
      bool parseSuccess = false;
      Rules newRules;
      try {
        newRules = Rules::parseRulesWithoutKomi(rest,engine->getCurrentRules().komi);
        parseSuccess = true;
      }
      catch(const StringError& err) {
        reject("Unknown rules '" + rest + "', " + err.what());
      }
      if(parseSuccess)
        applyRules(newRules);
    }

    else if(command == "kata-set-rule") {
      if(pieces.size() != 2)
        badArguments("two arguments for kata-set-rule");
      else {
        bool parseSuccess = false;
        Rules currentRules = engine->getCurrentRules();
        Rules newRules;
        try {
          newRules = Rules::updateRules(pieces[0], pieces[1], currentRules);
          parseSuccess = true;
        }
        catch(const StringError& err) {
          reject(err.what());
        }
        if(parseSuccess)
          applyRules(newRules);
      }
    }

    else if(command == "kgs-rules") {
      bool parseSuccess = false;
      Rules newRules;
      if(pieces.size() <= 0)
        reject("Expected one argument kgs-rules");
      else {
        string s = Global::toLower(Global::trim(pieces[0]));
        if(s == "chinese") {
          newRules = Rules::parseRulesWithoutKomi("chinese-kgs",engine->getCurrentRules().komi);
          parseSuccess = true;
        }
        else if(s == "aga") {
          newRules = Rules::parseRulesWithoutKomi("aga",engine->getCurrentRules().komi);
          parseSuccess = true;
        }
        else if(s == "new_zealand") {
          newRules = Rules::parseRulesWithoutKomi("new_zealand",engine->getCurrentRules().komi);
          parseSuccess = true;
        }
        else if(s == "japanese") {
          newRules = Rules::parseRulesWithoutKomi("japanese",engine->getCurrentRules().komi);
          parseSuccess = true;
        }
        else {
          reject("Unknown rules '" + s + "'");
        }
      }
      if(parseSuccess)
        applyRules(newRules);
    }

    else if(command == "kata-list-params" || command == "kata-get-param" || command == "kata-get-params") {
      const bool list = command == "kata-list-params";
      const bool single = command == "kata-get-param";
      if(single && pieces.size() != 1)
        badArguments("one arguments for kata-get-param");
      else {
        const auto& genmoveParams = engine->getGenmoveParams();
        const auto& analysisParams = engine->getAnalysisParams();
        // GTP-specific fields are strings even in the JSON response. Preserve
        // key order in the list, and avoid evaluating unrelated config values.
        vector<string> names;
        nlohmann::json params;
        if(!single)
          params = genmoveParams.changeableParametersToJson();
        bool found = false;
        auto field = [&](const char* key, auto read) {
          if(list)
            names.emplace_back(key);
          else if(!single)
            params[key] = read();
          else if(pieces[0] == key) {
            response = read();
            found = true;
          }
        };
        field("analysisWideRootNoise",[&]() { return Global::doubleToString(analysisParams.wideRootNoise); });
        field("analysisIgnorePreRootHistory",[&]() { return Global::boolToString(analysisParams.ignorePreRootHistory); });
        field("genmoveAntiMirror",[&]() { return Global::boolToString(genmoveParams.antiMirror); });
        field("antiMirror",[&]() { return Global::boolToString(analysisParams.antiMirror); });
        field("humanSLProfile",[&]() { return cfg.getStringOr("humanSLProfile",""); });
        field("allowResignation",[&]() { return Global::boolToString(moveSettings.allowResignation); });
        field("ponderingEnabled",[&]() { return Global::boolToString(ponderingEnabled); });
        field("delayMoveScale",[&]() { return Global::doubleToString(engine->delayMoveScale); });
        field("delayMoveMax",[&]() { return Global::doubleToString(engine->delayMoveMax); });
        if(list) {
          for(auto& entry: params.items())
            names.push_back(entry.key());
          response = Global::concat(names," ");
        }
        else if(!single)
          response = params.dump();
        else if(!found) {
          params = genmoveParams.changeableParametersToJson();
          if(params.contains(pieces[0]))
            response = params[pieces[0]].dump();
          else {
            reject("Invalid parameter: " + pieces[0]);
          }
        }
      }
    }
    else if(command == "kata-get-models") {
      response = AnalysisIO::models(engine->nnEval,engine->humanEval).dump();
    }

    else if(command == "kata-set-param" || command == "kata-set-params") {
      std::map<string,string> overrideSettings;
      if(command == "kata-set-param") {
        if(pieces.size() != 1 && pieces.size() != 2)
          badArguments("one or two arguments for kata-set-param");
        else if(pieces.size() == 1) {
          overrideSettings[pieces[0]] = "";
        }
        else {
          overrideSettings[pieces[0]] = pieces[1];
        }
      }
      else {
        if(pieces.size() < 1)
          badArguments("argument for kata-set-param");
        else {
          try {
            string rejoined = Global::concat(pieces, " ", 0, pieces.size());
            nlohmann::json settings = nlohmann::json::parse(rejoined);
            StringError::raiseIf(!settings.is_object(), "Argument to kata-set-params must be a json object");

            for(auto it = settings.begin(); it != settings.end(); ++it) {
              overrideSettings[it.key()] = it.value().is_string() ? it.value().get<string>(): it.value().dump(); // always convert to string
            }
          }
          catch(const nlohmann::json::exception& exception) {
            reject(string("Could not set params: ") + exception.what());
          }
          catch(const StringError& exception) {
            reject(string("Could not set params: ") + exception.what());
          }
        }
      }

      if(!responseIsError) {
        try {
          // These parameters have special handling elsewhere, so they cannot be changed here.
          if(contains(overrideSettings,"dynamicPlayoutDoublingAdvantageCapPerOppLead")) throw StringError("Cannot be overridden in kata-set-param: dynamicPlayoutDoublingAdvantageCapPerOppLead");
          if(contains(overrideSettings,"avoidRepeatedPatternUtility")) throw StringError("Cannot be overridden in kata-set-param: avoidRepeatedPatternUtility");

          // An empty value deletes the key, resetting it to its default. Deleting a key that is not set does nothing.
          std::map<string,string> nonEmptySettings;
          std::set<string> keysToCheck;
          for(auto it = overrideSettings.begin(); it != overrideSettings.end(); ++it) {
            if(it->second.size() > 0) {
              nonEmptySettings[it->first] = it->second;
              keysToCheck.insert(it->first);
            }
            else if(cfg.contains(it->first)) {
              keysToCheck.insert(it->first);
            }
          }

          // Check that each key being set or deleted is one that this command can change: load the parameters from the
          // current config with the new values applied, and check that each such key was read. Deleted keys are checked
          // with their current values still in place. This uses the actual config rather than the new keys alone,
          // because whether some keys are read depends on the values of others, such as fpuParentWeight on
          // fpuParentWeightByVisitedPolicy.
          {
            ConfigParser checkCfg(cfg);
            checkCfg.overrideKeys(nonEmptySettings);
            for(const string& key: keysToCheck)
              checkCfg.unsetUsedKey(key);
            SearchParams checkGenmoveParams;
            SearchParams checkAnalysisParams;
            loadParams(checkCfg, checkGenmoveParams, checkAnalysisParams);
            //Read by GTP itself rather than by loadParams, and validated below
            for(const char* key: {"allowResignation", "ponderingEnabled", "delayMoveScale", "delayMoveMax"})
              checkCfg.markKeyUsed(key);

            vector<string> unusedKeys = checkCfg.unusedKeys();
            for(const string& key: keysToCheck) {
              if(contains(unusedKeys,key))
                throw StringError("Unrecognized or non-overridable parameter in kata-set-params: " + key);
            }
            bool settingHumanSLProfile = contains(nonEmptySettings,"humanSLProfile");
            ostringstream out;
            if(settingHumanSLProfile && Setup::maybeWarnHumanSLParams(checkGenmoveParams,engine->nnEval,engine->humanEval,out,NULL)) {
              throw StringError(out.str());
            }
          }

          // Validate the complete resulting config before changing either the stored config or the engine.
          // Failed overrides must not remain in the config and affect later commands.
          ConfigParser nextCfg(cfg);
          nextCfg.overrideKeys(overrideSettings);
          SearchParams genmoveParams;
          SearchParams analysisParams;
          loadParams(nextCfg,genmoveParams,analysisParams);

          // These are only ever set from the config, so a key absent from it means the default, the same as at startup.
          bool desiredAllowResignation = nextCfg.getBoolOr("allowResignation",false);
          bool desiredPonderingEnabled = nextCfg.getBoolOr("ponderingEnabled",false);
          double desiredDelayMoveScale = nextCfg.getDoubleOr("delayMoveScale",0.0,10000.0,0.0);
          double desiredDelayMoveMax = nextCfg.getDoubleOr("delayMoveMax",0.0,1000000.0,1000000.0);
          bool desiredStaticPDATakesPrecedence = nextCfg.contains("playoutDoublingAdvantage") && !nextCfg.contains("dynamicPlayoutDoublingAdvantageCapPerOppLead");

          SearchParams::failIfParamsDifferOnUnchangeableParameter(initialGenmoveParams,genmoveParams);
          SearchParams::failIfParamsDifferOnUnchangeableParameter(initialAnalysisParams,analysisParams);

          // All input validation succeeded. Commit the config and the prepared runtime settings together.
          cfg.overrideKeys(overrideSettings);
          cfg.markAllKeysUsedWithPrefix("");
          BoardHistoryModes oldHistoryModes = Search::resolveHistoryModes(engine->getGenmoveParams(),engine->nnEval);
          engine->setGenmoveParamsIfChanged(genmoveParams);
          engine->setAnalysisParamsIfChanged(analysisParams);
          //If the params change flipped any resolved BoardHistoryModes flag, re-replay the game
          //so all recorded game state is recomputed under the new modes (re-stamping alone does not
          //re-adjudicate). Done after both param sets are updated so the replay runs under the new modes.
          BoardHistoryModes newHistoryModes = Search::resolveHistoryModes(engine->getGenmoveParams(),engine->nnEval);
          if(newHistoryModes != oldHistoryModes)
            engine->rereplayGameForHistoryModesChange();
          staticPDATakesPrecedence = desiredStaticPDATakesPrecedence;
          engine->staticPDATakesPrecedence = staticPDATakesPrecedence;
          moveSettings.allowResignation = desiredAllowResignation;
          ponderingEnabled = desiredPonderingEnabled;
          engine->delayMoveScale = desiredDelayMoveScale;
          engine->delayMoveMax = desiredDelayMoveMax;
          updateFallbackTimeControls();
        }
        catch(const StringError& exception) {
          reject(string("Could not set params: ") + exception.what());
        }
      }
    }

    else if(command == "kata-list_time_settings")
      response = "none absolute byoyomi canadian fischer fischer-capped";

    else if(command == "time_settings" || command == "kgs-time_settings" || command == "kata-time_settings") {
      TimeControls tc;
      try {
        if(parseTimeSettings(command,pieces,tc))
          setControllerTimeControls(tc);
        else
          badTimeSettings();
      }
      catch(const StringError& e) {
        reject(e.what());
      }
    }

    else if(command == "time_left") {
      Player pla;
      double time;
      int stones;
      if(pieces.size() != 3
         || !PlayerIO::tryParsePlayer(pieces[0],pla)
         || !Global::tryStringToDouble(pieces[1],time)
         || !Global::tryStringToInt(pieces[2],stones)
         ) {
        badArguments("player and float time and int stones for time_left");
      }
      //Be slightly tolerant of negative time left
      else if(isnan(time) || time < -10.0 || time > TimeControls::MAX_USER_INPUT_TIME)
        reject("invalid time");
      else if(stones < 0 || stones > 100000)
        reject("invalid stones");
      else {
        TimeControls tc = pla == P_BLACK ? engine->bTimeControls : engine->wTimeControls;
        if(stones > 0 && tc.originalNumPeriods <= 0)
          reject("stones left in period is > 0 but the time control used does not have any overtime periods");
        else {
          //Main time
          if(stones == 0) {
            tc.mainTimeLeft = time;
            tc.inOvertime = false;
            tc.numPeriodsLeftIncludingCurrent = tc.originalNumPeriods;
            tc.numStonesLeftInPeriod = 0;
            tc.timeLeftInPeriod = 0;
          }
          else {
            //Hack for KGS byo-yomi - interpret num stones as periods instead
            if(tc.originalNumPeriods > 1 && tc.numStonesPerPeriod == 1) {
              tc.mainTimeLeft = 0.0;
              tc.inOvertime = true;
              tc.numPeriodsLeftIncludingCurrent = std::min(stones,tc.originalNumPeriods);
              tc.numStonesLeftInPeriod = 1;
              tc.timeLeftInPeriod = time;
            }
            //Normal canadian time interpertation of GTP
            else {
              tc.mainTimeLeft = 0.0;
              tc.inOvertime = true;
              tc.numPeriodsLeftIncludingCurrent = 1;
              tc.numStonesLeftInPeriod = std::min(stones,tc.numStonesPerPeriod);
              tc.timeLeftInPeriod = time;
            }
          }
          if(pla == P_BLACK)
            engine->bTimeControls = tc;
          else
            engine->wTimeControls = tc;
          controllerSetTimeControls = true;

          //In case the controller tells us time left every move, restart pondering afterward.
          //As for komi, this deliberately counts the bot's own history rather than the game record.
          maybeStartPondering = engine->bot->getRootHist().moveHistory.size() > 0;
        }
      }
    }

    else if(command == "kata-debug-print-tc") {
      response += "Black "+ engine->bTimeControls.toDebugString(engine->bot->getRootBoard(),engine->bot->getRootHist(),engine->getGenmoveParams().lagBuffer);
      response += "\n";
      response += "White "+ engine->wTimeControls.toDebugString(engine->bot->getRootBoard(),engine->bot->getRootHist(),engine->getGenmoveParams().lagBuffer);
    }

    else if(command == "play") {
      Player pla;
      Loc loc;
      if(pieces.size() != 2)
        badArguments("two arguments for play");
      else if(!PlayerIO::tryParsePlayer(pieces[0],pla))
        reject("Could not parse color: '" + pieces[0] + "'");
      else if(!tryParseLoc(pieces[1],engine->bot->getRootBoard(),loc))
        reject("Could not parse vertex: '" + pieces[1] + "'");
      else {
        if(!engine->play(loc,pla))
          reject("illegal move");
        maybeStartPondering = true;
      }
    }

    else if(command == "set_position") {
      if(pieces.size() % 2 != 0)
        badArguments("a space-separated sequence of <COLOR> <VERTEX> pairs");
      else {
        vector<Move> initialStones;
        for(int i = 0; i<pieces.size(); i += 2) {
          Player pla;
          Loc loc;
          if(!PlayerIO::tryParsePlayer(pieces[i],pla)) {
            reject("Expected a space-separated sequence of <COLOR> <VERTEX> pairs but got '" + Global::concat(pieces," ") + "': ");
            response += "could not parse color: '" + pieces[i] + "'";
            break;
          }
          else if(!tryParseLoc(pieces[i+1],engine->bot->getRootBoard(),loc)) {
            reject("Expected a space-separated sequence of <COLOR> <VERTEX> pairs but got '" + Global::concat(pieces," ") + "': ");
            response += "could not parse vertex: '" + pieces[i+1] + "'";
            break;
          }
          else if(loc == Board::PASS_LOC) {
            reject("Expected a space-separated sequence of <COLOR> <VERTEX> pairs but got '" + Global::concat(pieces," ") + "': ");
            response += "could not parse vertex: '" + pieces[i+1] + "'";
            break;
          }
          initialStones.emplace_back(loc,pla);
        }
        if(!responseIsError) {
          maybeSaveAvoidPatterns(false);
          if(!engine->setPosition(initialStones))
            reject("Illegal stone placements - overlapping stones or stones with no liberties?");
          maybeStartPondering = false;
        }
      }
    }

    else if(command == "undo") {
      if(!engine->undo())
        reject("cannot undo");
    }

    else if(
      command == "genmove" ||
      command == "genmove_debug" ||
      command == "kata-search" ||
      command == "kata-search_cancellable" ||
      command == "kata-search_debug") {
      Player pla;
      if(pieces.size() != 1)
        badArguments("one argument for " + command);
      else if(!PlayerIO::tryParsePlayer(pieces[0],pla))
        reject("Could not parse color: '" + pieces[0] + "'");
      else {
        bool debug = command == "genmove_debug" || command == "kata-search_debug";
        bool playChosenMove = command == "genmove" || command == "genmove_debug";

        runGenMove(pla,GTPEngine::AnalyzeArgs(),debug,playChosenMove,printGTPResponse);
      }
    }

    else if(
      command == "genmove_analyze" ||
      command == "lz-genmove_analyze" ||
      command == "kata-genmove_analyze" ||
      command == "kata-search_analyze" ||
      command == "kata-search_analyze_cancellable"
    ) {
      Player pla = engine->sideToMove();
      bool parseFailed = false;
      GTPEngine::AnalyzeArgs analyzeArgs = parseAnalyzeCommand(command, pieces, pla, parseFailed, engine);
      if(parseFailed)
        reject("Could not parse genmove_analyze arguments or arguments out of range: '" + Global::concat(pieces," ") + "'");
      else {
        bool playChosenMove = command == "genmove_analyze" || command == "lz-genmove_analyze" || command == "kata-genmove_analyze";

        // Write the header before any analysis callback can emit a line.
        printGTPResponseHeader();
        runGenMove(pla,analyzeArgs,false,playChosenMove,printGTPResponseNoHeader);
      }
    }

    else if(command == "clear_cache") {
      engine->clearCache();
    }
    else if(command == "showboard") {
      ostringstream sout;
      engine->bot->getRootHist().printBasicInfo(sout, engine->bot->getRootBoard());
      response = Global::trim(filterDoubleNewlines(sout.str()));
    }

    else if(command == "fixed_handicap") {
      int n;
      if(pieces.size() != 1)
        badArguments("one argument for fixed_handicap");
      else if(!Global::tryStringToInt(pieces[0],n))
        reject("Could not parse number of handicap stones: '" + pieces[0] + "'");
      else if(n < 2)
        reject("Number of handicap stones less than 2: '" + pieces[0] + "'");
      else if(!engine->bot->getRootBoard().isEmpty())
        reject("Board is not empty");
      else {
        maybeSaveAvoidPatterns(false);
        engine->placeFixedHandicap(n,response,responseIsError);
      }
    }

    else if(command == "place_free_handicap") {
      int n;
      if(pieces.size() != 1)
        badArguments("one argument for place_free_handicap");
      else if(!Global::tryStringToInt(pieces[0],n))
        reject("Could not parse number of handicap stones: '" + pieces[0] + "'");
      else if(n < 2)
        reject("Number of handicap stones less than 2: '" + pieces[0] + "'");
      else if(!engine->bot->getRootBoard().isEmpty())
        reject("Board is not empty");
      else {
        maybeSaveAvoidPatterns(false);
        engine->placeFreeHandicap(n,response,responseIsError,seedRand);
      }
    }

    else if(command == "set_free_handicap") {
      if(!engine->bot->getRootBoard().isEmpty())
        reject("Board is not empty");
      else {
        vector<Move> locs;
        int xSize = engine->bot->getRootBoard().x_size;
        int ySize = engine->bot->getRootBoard().y_size;
        Board board(xSize,ySize);
        for(int i = 0; i<pieces.size(); i++) {
          Loc loc;
          if(!(tryParseLoc(pieces[i],board,loc)) || loc == Board::PASS_LOC) {
            reject("Invalid handicap location: " + pieces[i]);
            break;
          }
          locs.emplace_back(loc,P_BLACK);
        }
        if(!responseIsError) {
          if(!board.setStonesFailIfNoLibs(locs))
            reject("Handicap placement is invalid");
          else {
            maybeSaveAvoidPatterns(false);
            Player pla = P_WHITE;
            BoardHistory hist(board,pla,engine->getCurrentRules(),0,Search::resolveHistoryModes(engine->getGenmoveParams(),engine->nnEval));
            hist.setInitialTurnNumber(board.numStonesOnBoard()); //Should give more accurate temperaure and time control behavior
            engine->setPositionAndRules(pla,board,hist,0);
          }
        }
      }
    }

    else if(command == "final_score") {
      engine->stopAndWait();

      Player winner = C_EMPTY;
      double finalWhiteMinusBlackScore = 0.0;
      engine->computeAnticipatedWinnerAndScore(winner,finalWhiteMinusBlackScore);

      if(winner == C_EMPTY)
        response = "0";
      else if(winner == C_BLACK)
        response = "B+" + Global::strprintf("%.1f",-finalWhiteMinusBlackScore);
      else if(winner == C_WHITE)
        response = "W+" + Global::strprintf("%.1f",finalWhiteMinusBlackScore);
      else
        ASSERT_UNREACHABLE;
    }

    else if(command == "final_status_list") {
      int statusMode = 0;
      if(pieces.size() != 1)
        badArguments("one argument for final_status_list");
      else {
        if(pieces[0] == "alive")
          statusMode = 0;
        else if(pieces[0] == "seki")
          statusMode = 1;
        else if(pieces[0] == "dead")
          statusMode = 2;
        else {
          reject("Argument to final_status_list must be 'alive' or 'seki' or 'dead'");
          statusMode = 3;
        }

        if(statusMode < 3) {
          vector<bool> isAlive = engine->computeAnticipatedStatuses();
          Board board = engine->bot->getRootBoard();
          vector<Loc> locsToReport;

          if(statusMode == 0) {
            Location::forEachPoint(board.x_size,board.y_size,[&](int, int, Loc loc) {
              if(board.colors[loc] != C_EMPTY && isAlive[loc])
                locsToReport.push_back(loc);
            });
          }
          if(statusMode == 2) {
            Location::forEachPoint(board.x_size,board.y_size,[&](int, int, Loc loc) {
              if(board.colors[loc] != C_EMPTY && !isAlive[loc])
                locsToReport.push_back(loc);
            });
          }

          response = "";
          for(int i = 0; i<locsToReport.size(); i++) {
            Loc loc = locsToReport[i];
            if(i > 0)
              response += " ";
            response += Location::toString(loc,board);
          }
        }
      }
    }

    else if(command == "loadsgf") {
      if(pieces.size() != 1 && pieces.size() != 2)
        badArguments("one or two arguments for loadsgf");
      else {
        string filename = pieces[0];
        bool parseFailed = false;
        bool moveNumberSpecified = false;
        int moveNumber = 0;
        if(pieces.size() == 2) {
          bool suc = Global::tryStringToInt(pieces[1],moveNumber);
          moveNumber--;
          if(!suc || moveNumber < 0 || moveNumber > 10000000)
            parseFailed = true;
          else {
            moveNumberSpecified = true;
          }
        }
        if(parseFailed)
          reject("Invalid value for moveNumber for loadsgf");
        else {
          Board sgfInitialBoard;
          Player sgfInitialNextPla;
          BoardHistory sgfInitialHist;
          Rules sgfRules;
          GTPEngine::GameRecord sgfRecord;
          //Messages about changes to the game, logged only once the sgf has loaded successfully.
          vector<string> changeMessages;

          bool sgfParseSuccess = false;
          std::unique_ptr<CompactSgf> sgf = nullptr;
          try {
            sgf = CompactSgf::loadFile(filename);

            StringError::raiseIf(sgf->moves.size() > 0x3FFFFFFF, "Sgf has too many moves");
            if(!moveNumberSpecified || moveNumber > sgf->moves.size())
              moveNumber = (int)sgf->moves.size();

            sgfRules = sgf->getRulesOrWarn(
              engine->getCurrentRules(), //Use current rules as default
              [&logger](const string& msg) { logger.write(msg); cerr << msg << endl; }
            );
            if(engine->nnEval != NULL) {
              bool rulesWereSupported;
              Rules supportedRules = engine->nnEval->getSupportedRules(sgfRules,rulesWereSupported);
              if(!rulesWereSupported) {
                ostringstream out;
                out << "WARNING: Rules " << sgfRules.toJsonStringNoKomi()
                    << " from sgf not supported by neural net, using " << supportedRules.toJsonStringNoKomi() << " instead";
                logger.write(out.str());
                if(!logger.isLoggingToStderr())
                  cerr << out.str() << endl;
                sgfRules = supportedRules;
              }
            }

            if(isForcingKomi)
              sgfRules.komi = forcedKomi;

            {
              //See if the rules differ, IGNORING komi differences
              Rules currentRules = engine->getCurrentRules();
              currentRules.komi = sgfRules.komi;
              if(sgfRules != currentRules)
                changeMessages.push_back("Changing rules to " + sgfRules.toJsonStringNoKomi());
            }

            //Start in the cleanup phase recorded in the sgf only if this engine may enter cleanup phases at all.
            const int sgfRecordedEncorePhase = sgf->getBeganInEncorePhase();
            sgf->setupInitialBoardAndHist(
              sgfRules, sgfInitialBoard, sgfInitialNextPla, sgfInitialHist,
              Search::resolveHistoryModes(engine->getGenmoveParams(), engine->nnEval),
              !preventEncore
            );
            if(sgfRecordedEncorePhase != 0 && sgfInitialHist.initialEncorePhase == 0) {
              string msg = "Sgf records that the game began in a cleanup phase, but starting in the main phase instead";
              msg += preventEncore ? " because preventCleanupPhase is enabled" : " because the rules use area scoring";
              changeMessages.push_back(msg);
            }

            //The moves are replayed below exactly as if they were entered by play commands, so that undo and rule
            //changes, which replay them that way, reproduce the same game. Passes marked as passes for ko in the
            //sgf are recorded as passes for ko, even when they are ordinary passes under the current rules.
            sgfRecord.rules = sgfRules;
            sgfRecord.initialBoard = sgfInitialBoard;
            sgfRecord.initialPla = sgfInitialNextPla;
            //The shared sgf reader takes the first player from the first move. GTP keeps PL when the sgf gives it, so
            //that a game whose first move was out of turn, as printsgf writes it, loads back the same.
            {
              if(const Color plPlayer = sgf->rootNode.getPLSpecifiedColor(); plPlayer == P_BLACK || plPlayer == P_WHITE)
                sgfRecord.initialPla = plPlayer;
            }
            sgfRecord.initialTurnNumber = sgfInitialBoard.numStonesOnBoard(); //Should give more accurate temperaure and time control behavior
            sgfRecord.recordedInitialEncorePhase = sgfRecordedEncorePhase;
            sgfRecord.moves = sgf->moves;
            sgfRecord.passForKoLocs = sgf->passForKoLocs;

            sgf = nullptr;
            sgfParseSuccess = true;
          }
          catch(const StringError& err) {
            sgf = nullptr;
            reject("Could not load sgf: " + string(err.what()));
          }
          catch(...) {
            sgf = nullptr;
            reject("Cannot load file");
          }

          if(sgfParseSuccess) {
            const GTPEngine::GameRecord oldRecord = engine->getGameRecord();
            const int oldXSize = engine->bot->getRootBoard().x_size;
            const int oldYSize = engine->bot->getRootBoard().y_size;
            maybeSaveAvoidPatterns(false);
            engine->setOrResetBoardSize(cfg,logger,seedRand,sgfInitialBoard.x_size,sgfInitialBoard.y_size,logger.isLoggingToStderr());
            const bool allowNewPassForKo = true;
            size_t failedMoveIdx;
            bool failedAsNewPassForKo;
            if(engine->setGameFromRecord(sgfRecord,moveNumber,allowNewPassForKo,failedMoveIdx,failedAsNewPassForKo)) {
              if(sgfRules.komi != oldRecord.rules.komi)
                changeMessages.push_back("Changing komi to " + Global::floatToString(sgfRules.komi));
              for(const string& msg: changeMessages) {
                logger.write(msg);
                if(!logger.isLoggingToStderr())
                  cerr << msg << endl;
              }
            }
            else {
              //Put back the game from before the loadsgf.
              engine->setOrResetBoardSize(cfg,logger,seedRand,oldXSize,oldYSize,logger.isLoggingToStderr());
              size_t restoreFailedMoveIdx;
              bool restoreFailedAsNewPassForKo;
              bool restored = engine->setGameFromRecord(
                oldRecord,oldRecord.moves.size(),false,restoreFailedMoveIdx,restoreFailedAsNewPassForKo
              );
              testAssert(restored);
              responseIsError = true;
              const Move& move = sgfRecord.moves[failedMoveIdx];
              response =
                "Could not load sgf " + filename + ", because move " + Global::uint64ToString(failedMoveIdx+1) + " of the game (" +
                PlayerIO::playerToStringShort(move.pla) + " " + Location::toString(move.loc, sgfInitialBoard.x_size, sgfInitialBoard.y_size) +
                ") is illegal";
            }
          }
        }
      }
    }

    else if(command == "printsgf") {
      if(pieces.size() != 0 && pieces.size() != 1)
        badArguments("zero or one argument for print");
      else {
        auto writeSgfToStream = [&](ostream& out) {
          double overrideFinalScore = std::numeric_limits<double>::quiet_NaN();
          if(engine->bot->getRootHist().isGameFinished) {
            Player winner = C_EMPTY;
            double finalWhiteMinusBlackScore = 0.0;
            engine->computeAnticipatedWinnerAndScore(winner,finalWhiteMinusBlackScore);
            overrideFinalScore = finalWhiteMinusBlackScore;
          }
          engine->writeSgfOfRecord(out,overrideFinalScore);
        };

        if(pieces.size() == 0 || pieces[0] == "-") {
          ostringstream out;
          writeSgfToStream(out);
          response = out.str();
        }
        else {
          ofstream out;
          if(FileUtils::tryOpen(out,pieces[0])) {
            writeSgfToStream(out);
            out.close();
            response = "";
          }
          else {
            reject("Could not open or write to file: " + pieces[0]);
          }
        }
      }
    }

    else if(command == "analyze" || command == "lz-analyze" || command == "kata-analyze") {
      Player pla = engine->sideToMove();
      bool parseFailed = false;
      GTPEngine::AnalyzeArgs analyzeArgs = parseAnalyzeCommand(command, pieces, pla, parseFailed, engine);

      if(parseFailed)
        reject("Could not parse analyze arguments or arguments out of range: '" + Global::concat(pieces," ") + "'");
      else {
        //Make sure the "equals" for GTP is printed out prior to the first analyze line, regardless of thread racing
        printGTPResponseHeader();

        engine->analyze(pla, analyzeArgs);

        //No response - currentlyAnalyzing will make sure we get a newline at the appropriate time, when stopped.
        suppressResponse = true;
        currentlyAnalyzing = true;
      }
    }

    else if(command == "kata-raw-nn" || command == "kata-raw-human-nn") {
      const bool human = command == "kata-raw-human-nn";
      int whichSymmetry = NNInputs::SYMMETRY_ALL;
      Player pla = engine->bot->getRootPla();
      double policyOptimism = engine->getGenmoveParams().rootPolicyOptimism;
      string error;
      if(!parseRawNNArgs(pieces,!human,pla,whichSymmetry,policyOptimism,error)) {
        reject(error + (human
          ? " for kata-raw-human-nn (expected an optional color followed by a symmetry 'all' or index [0-7])"
          : " for kata-raw-nn (expected an optional color, a symmetry 'all' or index [0-7], and an optional optimism [0-1])"));
      }
      else if(human && engine->humanEval == nullptr)
        reject("Cannot run kata-raw-human-nn, -human-model was not provided");
      else if(human && !engine->getGenmoveParams().humanSLProfile.initialized && engine->humanEval->requiresSGFMetadata())
        reject("Cannot run kata-raw-human-nn, humanSLProfile parameter was not set");
      else
        response = engine->rawNN(whichSymmetry,policyOptimism,human,pla);
    }

    else if(command == "debug_moves") {
      PrintTreeOptions options;
      options = options.maxDepth(1);
      string printBranch;
      bool printRawStats = false;
      for(size_t i = 0; i<pieces.size(); i++) {
        if(pieces[i] == "rawstats") {
          printRawStats = true;
          continue;
        }
        if(i > 0)
          printBranch += " ";
        printBranch += pieces[i];
      }
      try {
        if(printBranch.length() > 0)
          options = options.onlyBranch(engine->bot->getRootBoard(),printBranch);
      }
      catch(const StringError& /*e*/) {
        reject("Invalid move sequence");
      }
      if(!responseIsError) {
        Search* search = engine->bot->getSearchStopAndWait();
        ostringstream sout;

        Player pla = engine->bot->getRootPla();
        Board board = engine->bot->getRootBoard();
        BoardHistory hist = engine->bot->getRootHist();
        bool allLegal = true;
        for(Loc loc: options.branch_) {
          if(!hist.makeBoardMoveTolerant(board, loc, pla, false)) {
            allLegal = false;
            break;
          }
          pla = getOpp(pla);
        }
        if(allLegal) {
          Board::printBoard(sout, board, Board::NULL_LOC, &hist.moveHistory);
        }
        search->printTree(sout, search->rootNode, options, perspective);
        if(printRawStats) {
          sout << engine->rawNNBrief(options.branch_, NNInputs::SYMMETRY_ALL);
        }
        response = filterDoubleNewlines(sout.str());
      }
    }
    else if(command == "cputime" || command == "gomill-cpu_time") {
      response = Global::doubleToString(engine->genmoveTimeSum);
    }

    else if(command == "kata-benchmark") {
      bool parsed = false;
      int64_t numVisits = 0;
      if(pieces.size() != 1)
        badArguments("one argument for kata-benchmark");
      else {
        bool suc = Global::tryStringToInt64(pieces[0],numVisits);
        if(!suc || numVisits < 1)
          reject("Could not parse number of visits, expected a positive integer: " + pieces[0]);
        else {
          parsed = true;
        }
      }

      if(parsed) {
        engine->stopAndWait();

        int boardSizeX = engine->bot->getRootBoard().x_size;
        int boardSizeY = engine->bot->getRootBoard().y_size;
        if(boardSizeX != boardSizeY) {
          reject("Current board size is " + Global::intToString(boardSizeX) + "x" + Global::intToString(boardSizeY) +
            ", no built-in benchmarks for rectangular boards");
        }
        else {
          std::unique_ptr<CompactSgf> sgf = nullptr;
          try {
            string sgfData = TestCommon::getBenchmarkSGFData(boardSizeX);
            sgf = CompactSgf::parse(sgfData);
          }
          catch(const StringError& e) {
            reject(e.what());
          }
          if(sgf != nullptr) {
            const PlayUtils::BenchmarkResults* baseline = NULL;
            const double secondsPerGameMove = 1.0;
            const bool printElo = false;
            SearchParams params = engine->getGenmoveParams();
            params.maxTime = 1.0e20;
            params.maxPlayouts = ((int64_t)1) << 50;
            params.maxVisits = numVisits;
            //Make sure the "equals" for GTP is printed out prior to the benchmark line
            printGTPResponseHeader();

            try {
              PlayUtils::BenchmarkResults results = PlayUtils::benchmarkSearchOnPositionsAndPrint(
                params,
                *sgf,
                10,
                engine->nnEval,
                baseline,
                secondsPerGameMove,
                printElo
              );
              (void)results;
            }
            catch(const StringError& e) {
              reject(e.what());
              sgf = nullptr;
            }
            if(sgf != nullptr) {
              //Act of benchmarking will write to stdout with a newline at the end, so we just need one more newline ourselves
              //to complete GTP protocol.
              suppressResponse = true;
              cout << endl;
            }
          }
        }
      }
    }

    else if(command == "stop") {
      //Stop any ongoing ponder or analysis
      engine->stopAndWait();
    }

    else {
      reject("unknown command");
    }

    if(!suppressResponse)
      printGTPResponse(response,responseIsError);

    if(shouldQuitAfterResponse)
      break;

    if(maybeStartPondering && ponderingEnabled)
      engine->ponder(moveSettings.searchFactorWhenWinningThreshold,moveSettings.searchFactorWhenWinning);

  } //Close read loop

  // Interrupt stuff if we close stdout
  if(currentlyAnalyzing) {
    currentlyAnalyzing = false;
    engine->stopAndWait();
    cout << endl;
  }
  if(currentlyGenmoving) {
    currentlyGenmoving = false;
    engine->stopAndWait();
  }

  maybeSaveAvoidPatterns(true);
  delete engine;
  engine = NULL;
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();

  logger.write("All cleaned up, quitting");
  return 0;
}
