
#include <sstream>
#include "../core/global.h"
#include "../core/bsearch.h"
#include "../core/rand.h"
#include "../core/elo.h"
#include "../core/fancymath.h"
#include "../core/config_parser.h"
#include "../core/datetime.h"
#include "../core/fileutils.h"
#include "../core/base64.h"
#include "../core/timer.h"
#include "../core/threadtest.h"
#include "../game/board.h"
#include "../game/rules.h"
#include "../game/boardhistory.h"
#include "../neuralnet/nninputs.h"
#include "../program/gtpconfig.h"
#include "../program/setup.h"
#include "../tests/tests.h"
#include "../tests/tinymodel.h"
#include "../command/commandline.h"
#include "../main.h"

using namespace std;

namespace {
// All early returns, including invalid command lines, release the score table.
struct TestTables {
  TestTables() {
    Board::initHash();
    ScoreValue::initTables();
  }
  ~TestTables() { ScoreValue::freeTables(); }
};

static int runModelTest(const vector<string>& args, void (*test)(const string&)) {
  if(args.size() != 2) {
    cerr << "Must supply exactly one argument: MODEL_FILE" << endl;
    return 1;
  }
  TestTables tables;
  test(args[1]);
  return 0;
}

static int runModelTest(const vector<string>& args, void (*test)(const string&,bool,bool,bool)) {
  if(args.size() != 5) {
    cerr << "Must supply exactly four arguments: MODEL_FILE INPUTSNHWC CUDANHWC FP16" << endl;
    return 1;
  }
  TestTables tables;
  test(args[1],Global::stringToBool(args[2]),Global::stringToBool(args[3]),Global::stringToBool(args[4]));
  return 0;
}

static int runModelTest(const vector<string>& args, void (*test)(const string&,bool,bool,int,bool)) {
  if(args.size() != 6) {
    cerr << "Must supply exactly five arguments: MODEL_FILE INPUTSNHWC CUDANHWC SYMMETRY FP16" << endl;
    return 1;
  }
  TestTables tables;
  test(args[1],Global::stringToBool(args[2]),Global::stringToBool(args[3]),Global::stringToInt(args[4]),Global::stringToBool(args[5]));
  return 0;
}
}

int MainCmds::runtests(const vector<string>& args) {
  (void)args;
  testAssert(sizeof(size_t) == 8);
  TestTables tables;

  BSearch::runTests();
  Rand::runTests();
  DateTime::runTests();
  FancyMath::runTests();
  ComputeElos::runTests();
  Base64::runTests();
  ThreadTest::runTests();

  Tests::runBoardIOTests();
  Tests::runBoardBasicTests();

  Tests::runBoardAreaTests();

  Tests::runRulesTests();
  Tests::runPassAliveSuicideModeTests();
  Tests::runExcludeTerritoryAtariModeTests();

  Tests::runBoardUndoTest();
  Tests::runBoardHandicapTest();
  Tests::runBoardStressTest();

  Tests::runSgfTests();
  Tests::runNearEndByOwnershipTests();
  Tests::runBasicSymmetryTests();
  Tests::runBoardSymmetryTests();
  Tests::runSymmetryDifferenceTests();
  Tests::runBoardReplayTest();
  Tests::runNNCacheTableTests();
#ifdef USE_OPENCL_BACKEND
  Tests::runOpenCLTuneParamsTests();
#endif
  Tests::runTrainingDataVersionTests();


  Tests::runInlineConfigTests();

  // Pick an arbitrary file that the test uses
  if(FileUtils::exists("tests/data/configs/folded/test-parent.cfg"))
    Tests::runConfigTests({});
  else {
    cout << "Not being run out of git repo, skipping config parsing tests" << endl;
  }

  cout << "All tests passed" << endl;
  return 0;
}

int MainCmds::runoutputtests(const vector<string>& /*args*/) {
  TestTables tables;

  Tests::runNNInputsV3V4Tests();
  Tests::runExcludeTerritoryAtariNNInputsTests();
  Tests::runNNLessSearchTests();
  Tests::runTrainingWriteTests();
  Tests::runPassAliveSuicideGameTests();
  Tests::runStartPosRulesTests();
  Tests::runTimeControlsTests();
  Tests::runScoreTests();
  Tests::runNNSymmetryTests();
  Tests::runSgfFileTests();
  Tests::runCollectFilesTests();
  Tests::runLoadModelTests();
  Tests::runTaskParsingTests();
  Tests::runBookTests();


  return 0;
}

int MainCmds::runsearchtests(const vector<string>& args) {
  return runModelTest(args,Tests::runSearchTests);
}

int MainCmds::runsearchtestsv3(const vector<string>& args) {
  return runModelTest(args,Tests::runSearchTestsV3);
}

int MainCmds::runsearchtestsv8(const vector<string>& args) {
  return runModelTest(args,Tests::runSearchTestsV8);
}

int MainCmds::runsearchtestsv9(const vector<string>& args) {
  return runModelTest(args,Tests::runSearchTestsV9);
}

int MainCmds::runselfplayinittests(const vector<string>& args) {
  return runModelTest(args,[](const string& path) {
    Tests::runSelfplayInitTestsWithNN(path);
    Tests::runMoreSelfplayTestsWithNN(path);
  });
}

int MainCmds::runselfplayinitstattests(const vector<string>& args) {
  return runModelTest(args,Tests::runSelfplayStatTestsWithNN);
}

int MainCmds::runsekitrainwritetests(const vector<string>& args) {
  return runModelTest(args,Tests::runSekiTrainWriteTests);
}

int MainCmds::runnnlayertests(const vector<string>& /*args*/) {
  Tests::runNNLayerTests();
  return 0;
}

int MainCmds::runnnontinyboardtest(const vector<string>& args) {
  return runModelTest(args,Tests::runNNOnTinyBoard);
}

int MainCmds::runonnxmodelfiletests(const vector<string>& args) {
  // Arguments are positional, so treat anything that looks like a flag as a mistake or a request for
  // usage, rather than as a scratch directory to write into.
  const bool looksLikeFlag = args.size() >= 2 && args[1].size() > 0 && args[1][0] == '-';
  const bool askedForHelp = looksLikeFlag && (args[1] == "-h" || args[1] == "-help" || args[1] == "--help");
  if((args.size() != 2 && args.size() != 3) || looksLikeFlag) {
    cerr << "Usage: runonnxmodelfiletests SCRATCHDIR [MODELFILE]" << endl;
    cerr << "SCRATCHDIR is a directory where the test writes its temporary model files." << endl;
    return askedForHelp ? 0 : 1;
  }
  Tests::runOnnxModelFileTests(args[1], args.size() >= 3 ? args[2] : "");
  return 0;
}

int MainCmds::runnnsymmetriestest(const vector<string>& args) {
  return runModelTest(args,Tests::runNNSymmetries);
}

int MainCmds::runnnonmanyposestest(const vector<string>& args) {
  if(args.size() != 6 && args.size() != 7) {
    cerr << "Must supply five or six arguments: MODEL_FILE INPUTSNHWC CUDANHWC SYMMETRY FP16 [COMPARISONFILE]" << endl;
    return 1;
  }
  TestTables tables;

  Tests::runNNOnManyPoses(
    args[1],Global::stringToBool(args[2]),Global::stringToBool(args[3]),
    Global::stringToInt(args[4]),Global::stringToBool(args[5]),args.size() == 7 ? args[6] : ""
  );


  return 0;
}

int MainCmds::runnnbatchingtest(const vector<string>& args) {
  return runModelTest(args,Tests::runNNBatchingTest);
}

int MainCmds::runownershiptests(const vector<string>& args) {
  if(args.size() != 3) {
    cerr << "Must supply exactly two arguments: GTP_CONFIG MODEL_FILE" << endl;
    return 1;
  }
  TestTables tables;

  Tests::runOwnershipTests(
    args[1],
    args[2]
  );

  return 0;
}

int MainCmds::runtinynntests(const vector<string>& args) {
  if(args.size() != 3) {
    cerr << "Must supply exactly two arguments: TMPDIR ERRORTOLFACTOR" << endl;
    return 1;
  }
  TestTables tables;

  double errorTolFactor = Global::stringToDouble(args[2]);
  ConfigParser cfg;
  {
    //Dummy parameters
    int maxVisits = 500;
    int maxPlayouts = 500;
    double maxTime = 1.0;
    double maxPonderTime = 1.0;
    int nnCacheSizePowerOfTwo = 12;
    int nnMutexPoolSizePowerOfTwo = 10;
    int numSearchThreads = 3;
    string cfgStr = GTPConfig::makeConfig(
      Rules(),
      maxVisits,
      maxPlayouts,
      maxTime,
      maxPonderTime,
      std::vector<int>(),
      1,
      -1,
      nnCacheSizePowerOfTwo,
      nnMutexPoolSizePowerOfTwo,
      numSearchThreads
    );
    istringstream in(cfgStr);
    cfg.initialize(in);
    //The ONNX backend requires an explicit provider choice in real configs, so tests set cpu.
    cfg.overrideKey("onnxProvider", "cpu");
  }

  const bool logToStdoutDefault = true;
  Logger logger(&cfg, logToStdoutDefault, /*logToStderrDefault=*/false, /*logTime=*/false);

  TinyModelTest::runTinyModelTest(
    args[1],
    logger,
    cfg,
    /*randFileName=*/false,
    errorTolFactor
  );

  return 0;
}

int MainCmds::runnnevalcanarytests(const vector<string>& args) {
  TestTables tables;

  ConfigParser cfg;
  string modelFile;
  int symmetry;
  {
    KataGoCommandLine cmd("Run neural net eval canary sanity-check tests on a model.");
    cmd.addConfigFileArg("","gtp_example.cfg");
    cmd.addModelFileArg();
    cmd.addOverrideConfigArg();

    cmd.bindValue(symmetry, "symmetry","Symmetry 0-7 to test, or -1 to test all 8 symmetries (default -1).",false,-1,"SYM");

    cmd.parseArgs(args);

    cmd.getConfig(cfg);
    modelFile = cmd.getModelFile();
  }
  if(symmetry < -1 || symmetry > 7) {
    cerr << "symmetry must be -1 (all) or in [0,7]" << endl;
    return 1;
  }

  const bool logToStdoutDefault = true;
  Logger logger(&cfg, logToStdoutDefault, /*logToStderrDefault=*/false, /*logTime=*/false);

  Rand seedRand;

  NNEvaluator* nnEval;
  {
    Setup::initializeSession(cfg);
    nnEval = Setup::LocalModelSetup{cfg,logger,seedRand,1,Setup::SETUP_FOR_GTP}.load(modelFile);
  }

  bool print = true;
  if(symmetry == -1) {
    for(int sym = 0; sym < 8; sym++)
      Tests::runCanaryTests(nnEval,sym,print);
  }
  else {
    Tests::runCanaryTests(nnEval,symmetry,print);
  }
  delete nnEval;

  return 0;
}

int MainCmds::runbeginsearchspeedtest(const vector<string>& args) {
  TestTables tables;

  ConfigParser cfg;
  string modelFile;
  {
    KataGoCommandLine cmd("Begin search speed test");
    cmd.addConfigFileArg("","");
    cmd.addModelFileArg();
    cmd.addOverrideConfigArg();

    cmd.parseArgs(args);

    cmd.getConfig(cfg);
    modelFile = cmd.getModelFile();
  }

  Rand rand;

  Logger logger(&cfg, /*logToStdoutDefault=*/true);

  NNEvaluator* nnEval = NULL;
  Rules rules = Setup::loadSingleRules(cfg,/*loadKomiFromCfg=*/false);
  SearchParams params = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_GTP);
  {
    Setup::initializeSession(cfg);
    nnEval = Setup::LocalModelSetup{cfg,logger,rand,params.numThreads,Setup::SETUP_FOR_GTP}.load(modelFile);
  }
  logger.write("Loaded neural net");
  string searchRandSeed = Global::uint64ToString(rand.nextUInt64());
  AsyncBot* bot = new AsyncBot(params, nnEval, &logger, searchRandSeed);

  Board board = Board::parseBoard(19,19,R"%%(
...................
...................
................o..
...x...........x...
...................
...................
...................
...................
...................
...................
...................
...................
...................
...................
...................
..ooo..........o...
..xx...............
.....x.............
...................
)%%");

  Player nextPla = P_BLACK;
  rules.komi = 6.5;
  BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes());

  bot->setPosition(nextPla,board,hist);

  double time;
  ClockTimer timer;

  Loc moveLoc = bot->genMoveSynchronous(bot->getSearch()->rootPla,TimeControls());
  time = timer.getSeconds();

  Search* search = bot->getSearchStopAndWait();
  PrintTreeOptions options;
  Player perspective = P_WHITE;
  Board::printBoard(cout, board, Board::NULL_LOC, &(hist.moveHistory));
  search->printTree(cout, search->rootNode, options, perspective);

  cout << "Move: " << Location::toString(moveLoc,board) << endl;
  cout << "Time taken for search: " << time << endl;

  timer.reset();
  bot->makeMove(moveLoc,nextPla);
  nextPla = getOpp(nextPla);
  time = timer.getSeconds();
  cout << "Time taken for makeMove: " << time << endl;

  timer.reset();
  bool pondering = false;
  search->beginSearch(pondering);
  time = timer.getSeconds();
  cout << "Time taken for beginSearch: " << time << endl;

  timer.reset();
  // moveLoc = Location::ofString("S16",board);
  moveLoc = Location::ofString("A1",board);
  bot->makeMove(moveLoc,nextPla);
  time = timer.getSeconds();
  cout << "Time taken for makeMove that empties the tree: " << time << endl;
  cout << "Visits left: " << search->getRootVisits() << endl;

  timer.reset();
  pondering = false;
  search->beginSearch(pondering);
  time = timer.getSeconds();
  cout << "Time taken for beginSearch: " << time << endl;

  delete bot;
  delete nnEval;

  return 0;
}

int MainCmds::runownershipspeedtest(const vector<string>& args) {
  TestTables tables;

  ConfigParser cfg;
  string modelFile;
  {
    KataGoCommandLine cmd("Begin search speed test");
    cmd.addConfigFileArg("","");
    cmd.addModelFileArg();
    cmd.addOverrideConfigArg();

    cmd.parseArgs(args);

    cmd.getConfig(cfg);
    modelFile = cmd.getModelFile();
  }

  Rand rand;

  Logger logger(&cfg, /*logToStdoutDefault=*/true);

  NNEvaluator* nnEval = NULL;
  Rules rules = Setup::loadSingleRules(cfg,/*loadKomiFromCfg=*/false);
  SearchParams params = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_GTP);
  {
    Setup::initializeSession(cfg);
    nnEval = Setup::LocalModelSetup{cfg,logger,rand,params.numThreads,Setup::SETUP_FOR_GTP}.load(modelFile);
  }
  logger.write("Loaded neural net");
  string searchRandSeed = Global::uint64ToString(rand.nextUInt64());
  AsyncBot* bot = new AsyncBot(params, nnEval, &logger, searchRandSeed);

  Board board = Board::parseBoard(19,19,R"%%(
...................
...................
...o............o..
...............x...
..x................
...................
...................
...................
...................
...................
...................
...................
...................
...................
...................
...o............x..
..x...........o....
...................
...................
)%%");

  Player nextPla = P_BLACK;
  rules.komi = 7.0;
  BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes());

  bot->setPosition(nextPla,board,hist);
  bot->setAlwaysIncludeOwnerMap(true);

  double time;
  ClockTimer timer;

  Loc moveLoc = bot->genMoveSynchronous(bot->getSearch()->rootPla,TimeControls());
  time = timer.getSeconds();

  Search* search = bot->getSearchStopAndWait();
  PrintTreeOptions options;

  Player perspective = P_WHITE;
  Board::printBoard(cout, board, Board::NULL_LOC, &(hist.moveHistory));
  search->printTree(cout, search->rootNode, options, perspective);

  cout << "Move: " << Location::toString(moveLoc,board) << endl;
  cout << "Time taken for search: " << time << endl;

  double sum;
  std::vector<double> ownership;

  timer.reset();
  ownership = search->getAverageTreeOwnership();
  sum = 0.0;
  for(double o: ownership)
    sum += o;
  time = timer.getSeconds();
  cout << "Time taken for getAverageTreeOwnership: " << time << endl;
  cout << "Avg ownership: " << (sum/ownership.size()) << endl;

  timer.reset();
  ownership = search->getAverageTreeOwnership();
  sum = 0.0;
  for(double o: ownership)
    sum += o;
  time = timer.getSeconds();
  cout << "Time taken for getAverageTreeOwnership: " << time << endl;
  cout << "Avg ownership: " << (sum/ownership.size()) << endl;

  timer.reset();
  std::tuple<std::vector<double>,std::vector<double>> result = search->getAverageAndStandardDeviationTreeOwnership();
  const vector<double>& ownershipStdev = std::get<1>(result);
  sum = 0.0;
  for(double o: ownershipStdev)
    sum += o;
  time = timer.getSeconds();
  cout << "Time taken for getAverageAndStandardDeviationTreeOwnership: " << time << endl;
  cout << "Avg ownership stdev: " << (sum/ownershipStdev.size()) << endl;

  delete bot;
  delete nnEval;

  return 0;
}

int MainCmds::runsleeptest(const vector<string>& /*args*/) {
  ClockTimer timer;
  {
    cout << "Attempting to sleep for 5 seconds" << endl;
    timer.reset();
    std::this_thread::sleep_for(std::chrono::duration<double>(5));
    double elapsed = timer.getSeconds();
    cout << "Time slept: " << elapsed << endl;
  }
  {
    cout << "Attempting to sleep for 1.5 seconds" << endl;
    timer.reset();
    std::this_thread::sleep_for(std::chrono::duration<double>(1.5));
    double elapsed = timer.getSeconds();
    cout << "Time slept: " << elapsed << endl;
  }
  {
    cout << "Attempting to sleep for 0.5 seconds" << endl;
    timer.reset();
    std::this_thread::sleep_for(std::chrono::duration<double>(0.5));
    double elapsed = timer.getSeconds();
    cout << "Time slept: " << elapsed << endl;
  }
  {
    cout << "Attempting to sleep for 0.05 seconds" << endl;
    timer.reset();
    std::this_thread::sleep_for(std::chrono::duration<double>(0.05));
    double elapsed = timer.getSeconds();
    cout << "Time slept: " << elapsed << endl;
  }
  {
    cout << "Attempting to sleep for 0.0 seconds" << endl;
    timer.reset();
    std::this_thread::sleep_for(std::chrono::duration<double>(0.0));
    double elapsed = timer.getSeconds();
    cout << "Time slept: " << elapsed << endl;
  }
  return 0;

}

int MainCmds::runconfigtests(const vector<string>& args) {
  Tests::runConfigTests(args);
  Tests::runParseAllConfigsTest();
  return 0;
}

