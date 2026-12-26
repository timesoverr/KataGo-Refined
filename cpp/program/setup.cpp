#include "../program/setup.h"

#include "../core/datetime.h"
#include "../core/test.h"
#include "../core/makedir.h"
#include "../core/fileutils.h"
#include "../neuralnet/nninterface.h"
#include "../search/patternbonustable.h"

using namespace std;

void Setup::initializeSession(ConfigParser& /*cfg*/) {
  NeuralNet::globalInitialize();
}

PrintTreeOptions Setup::defaultLogSearchTreeOptions() {
  return PrintTreeOptions().maxDepth(1).maxChildrenToShow(10);
}

PrintTreeOptions Setup::loadLogSearchTreeOptions(ConfigParser& cfg) {
  PrintTreeOptions options = defaultLogSearchTreeOptions();
  if(cfg.contains("logTreeMaxDepth"))
    options = options.maxDepth(cfg.getInt("logTreeMaxDepth",1,1000000));
  if(cfg.contains("logTreeMaxChildrenToShow"))
    options = options.maxChildrenToShow(cfg.getInt("logTreeMaxChildrenToShow",1,1000000));
  if(cfg.contains("logTreeMinVisitsToShow"))
    options = options.minVisitsToShow(cfg.getInt64("logTreeMinVisitsToShow",(int64_t)0,(int64_t)1 << 50));
  if(cfg.contains("logTreeMinVisitsToExpand"))
    options = options.minVisitsToExpand(cfg.getInt64("logTreeMinVisitsToExpand",(int64_t)1,(int64_t)1 << 50));
  if(cfg.contains("logTreeMaxPVDepth"))
    options = options.maxPVDepth(cfg.getInt("logTreeMaxPVDepth",1,1000));
  if(cfg.contains("logTreeShowAllRootChildren"))
    options = options.showAllRootChildren(cfg.getBool("logTreeShowAllRootChildren"));
  return options;
}

std::vector<std::string> Setup::getBackendPrefixes() {
  std::vector<std::string> prefixes;
  prefixes.push_back("cuda");
  prefixes.push_back("trt");
  prefixes.push_back("metal");
  prefixes.push_back("opencl");
  prefixes.push_back("rocm");
  prefixes.push_back("eigen");
  prefixes.push_back("onnx");
  prefixes.push_back("dummybackend");
  return prefixes;
}

NNEvaluator* Setup::initializeNNEvaluator(
  const string& nnModelName,
  const string& nnModelFile,
  const string& expectedSha256,
  ConfigParser& cfg,
  Logger& logger,
  Rand& seedRand,
  int expectedConcurrentEvals,
  int defaultNNXLen,
  int defaultNNYLen,
  MaxBatchSizeRequest maxBatchSizeRequest,
  bool defaultRequireExactNNLen,
  bool disableFP16,
  setup_for_t setupFor,
  bool warmupForTiming
) {
  LoadedNNEvaluators nnEvals =
    initializeNNEvaluators(
      {nnModelName},
      {nnModelFile},
      {expectedSha256},
      cfg,
      logger,
      seedRand,
      expectedConcurrentEvals,
      defaultNNXLen,
      defaultNNYLen,
      maxBatchSizeRequest,
      defaultRequireExactNNLen,
      disableFP16,
      setupFor,
      warmupForTiming
    );
  testAssert(nnEvals.distinct.size() == 1);
  return nnEvals.distinct[0];
}

static string getCurrentBackendPrefix() {
  #if defined(USE_CUDA_BACKEND)
  return "cuda";
  #elif defined(USE_TENSORRT_BACKEND)
  return "trt";
  #elif defined(USE_METAL_BACKEND)
  return "metal";
  #elif defined(USE_OPENCL_BACKEND)
  return "opencl";
  #elif defined(USE_ROCM_BACKEND)
  return "rocm";
  #elif defined(USE_EIGEN_BACKEND)
  return "eigen";
  #elif defined(USE_ONNX_BACKEND)
  return "onnx";
  #else
  return "dummybackend";
  #endif
}

void Setup::checkNNBufferFitsBoardSize(const NNEvaluator* nnEval, int maxBoardXSizeUsed, int maxBoardYSizeUsed) {
  if(nnEval->getNNXLen() < maxBoardXSizeUsed || nnEval->getNNYLen() < maxBoardYSizeUsed)
    throw StringError(
      "Neural net buffer size " + Global::intToString(nnEval->getNNXLen()) + "x" + Global::intToString(nnEval->getNNYLen()) +
      " for " + nnEval->getModelName() + " is smaller than the largest board size " +
      Global::intToString(maxBoardXSizeUsed) + "x" + Global::intToString(maxBoardYSizeUsed) +
      " in bSizes, start positions, or hint positions. Increase maxBoardSizeForNNBuffer or remove it from the config."
    );
}

Setup::LoadedNNEvaluators Setup::initializeNNEvaluators(
  const vector<string>& nnModelNames,
  const vector<string>& nnModelFiles,
  const vector<string>& expectedSha256s,
  ConfigParser& cfg,
  Logger& logger,
  Rand& seedRand,
  int expectedConcurrentEvals,
  int defaultNNXLen,
  int defaultNNYLen,
  MaxBatchSizeRequest maxBatchSizeRequest,
  bool defaultRequireExactNNLen,
  bool disableFP16,
  setup_for_t setupFor,
  bool warmupForTiming
) {
  testAssert(nnModelNames.size() == nnModelFiles.size());
  testAssert(expectedSha256s.size() == 0 || expectedSha256s.size() == nnModelFiles.size());
  const int numIdxs = (int)nnModelFiles.size();
  auto getExpectedSha256 = [&](int idx) { return expectedSha256s.size() > 0 ? expectedSha256s[idx] : string(); };

  //Group the used config indices by model file, so that each model file is loaded once.
  vector<int> usedIdxs;
  vector<vector<int>> idxsByDistinct;
  vector<int> distinctByIdx(numIdxs, -1);
  for(int idx = 0; idx<numIdxs; idx++) {
    if(nnModelFiles[idx].empty())
      continue;
    usedIdxs.push_back(idx);
    for(size_t d = 0; d<idxsByDistinct.size(); d++) {
      if(int firstIdx = idxsByDistinct[d][0]; nnModelFiles[firstIdx] == nnModelFiles[idx]) {
        if(nnModelNames[firstIdx] != nnModelNames[idx] || getExpectedSha256(firstIdx) != getExpectedSha256(idx))
          throw StringError("Model file " + nnModelFiles[idx] + " was given with different names or expected hashes");
        distinctByIdx[idx] = (int)d;
        break;
      }
    }
    if(distinctByIdx[idx] < 0) {
      distinctByIdx[idx] = (int)idxsByDistinct.size();
      idxsByDistinct.push_back(vector<int>());
    }
    idxsByDistinct[distinctByIdx[idx]].push_back(idx);
  }

  //A config key to look up for a model. A per-model candidate stands for the keys prefix + idx + suffix, one for each
  //config index idx. Any other candidate is the single key prefix, which applies to all models.
  struct KeyCandidate {
    string prefix;
    string suffix;
    bool perModel;
    KeyCandidate(const char* key): prefix(key), suffix(), perModel(false) {}
    KeyCandidate(const string& key): prefix(key), suffix(), perModel(false) {}
    KeyCandidate(const string& p, const string& s, bool isPerModel): prefix(p), suffix(s), perModel(isPerModel) {}
  };
  //Returns the key to read for the evaluator shared by sharedIdxs: the first candidate that is set in the config, or the
  //empty string if none are. Only that key is read, so that the other candidates are still reported as unused if set.
  //A per-model candidate counts as set if it is set for any used index. Since config indices may share an evaluator,
  //it must then be set for all used indices, with the same value for indices sharing an evaluator.
  auto findFirstSetKey = [&](const vector<int>& sharedIdxs, const vector<KeyCandidate>& candidates) -> string {
    for(const KeyCandidate& candidate: candidates) {
      if(!candidate.perModel) {
        if(cfg.contains(candidate.prefix))
          return candidate.prefix;
        continue;
      }
      auto keyFor = [&](int idx) { return candidate.prefix + Global::intToString(idx) + candidate.suffix; };
      //Keys for unused indices, such as bots in a match that play no games, are fine to have and are ignored.
      for(int idx = 0; idx<numIdxs; idx++) {
        if(nnModelFiles[idx].empty() && cfg.contains(keyFor(idx)))
          cfg.markKeyUsed(keyFor(idx));
      }
      bool anySet = false;
      for(int idx: usedIdxs) {
        if(cfg.contains(keyFor(idx)))
          anySet = true;
      }
      if(!anySet)
        continue;
      for(int idx: usedIdxs) {
        if(!cfg.contains(keyFor(idx)))
          throw StringError(
            "Config sets " + candidate.prefix + "<i>" + candidate.suffix + " for some model indices but not " + keyFor(idx) +
            ". When there are multiple models, such as one per bot in a match, per-model keys must be set for all or none of them."
          );
      }
      const string value = Global::trim(cfg.getString(keyFor(sharedIdxs[0])));
      for(int idx: sharedIdxs) {
        if(Global::trim(cfg.getString(keyFor(idx))) != value)
          throw StringError(
            "Config sets " + keyFor(sharedIdxs[0]) + " and " + keyFor(idx) + " to different values, but they use the same " +
            "model file, which is loaded only once. They must have the same value."
          );
      }
      return keyFor(sharedIdxs[0]);
    }
    return string();
  };

  string backendPrefix = getCurrentBackendPrefix();

  //Automatically flag keys that are for other backends as used so that we don't warn about unused keys
  //for those options
  for(const string& prefix: getBackendPrefixes()) {
    if(prefix != backendPrefix)
      cfg.markAllKeysUsedWithPrefix(prefix);
  }

  LoadedNNEvaluators result;
  for(size_t d = 0; d<idxsByDistinct.size(); d++) {
    const vector<int>& sharedIdxs = idxsByDistinct[d];
    auto modelKey = [](const string& prefix, const string& suffix = string()) {
      return KeyCandidate(prefix, suffix, true);
    };
    auto firstSetKey = [&](const vector<KeyCandidate>& candidates) {
      return findFirstSetKey(sharedIdxs, candidates);
    };
    string idxsStr;
    for(size_t k = 0; k<sharedIdxs.size(); k++)
      idxsStr += (k > 0 ? "," : "") + Global::intToString(sharedIdxs[k]);
    const string& nnModelName = nnModelNames[sharedIdxs[0]];
    const string& nnModelFile = nnModelFiles[sharedIdxs[0]];
    const string expectedSha256 = getExpectedSha256(sharedIdxs[0]);

    bool debugSkipNeuralNetDefault = (nnModelFile == "/dev/null");
    bool debugSkipNeuralNet =
      setupFor == SETUP_FOR_DISTRIBUTED ? debugSkipNeuralNetDefault :
      cfg.getBoolOr("debugSkipNeuralNet",debugSkipNeuralNetDefault);

    int nnXLen = std::max(defaultNNXLen,2);
    int nnYLen = std::max(defaultNNYLen,2);
    if(setupFor != SETUP_FOR_DISTRIBUTED) {
      const string xLenKey = firstSetKey({
        modelKey("maxBoardXSizeForNNBuffer"), "maxBoardXSizeForNNBuffer", modelKey("maxBoardSizeForNNBuffer"), "maxBoardSizeForNNBuffer"
      });
      if(xLenKey.size() > 0)
        nnXLen = cfg.getInt(xLenKey, 2, NNPos::MAX_BOARD_LEN);
      const string yLenKey = firstSetKey({
        modelKey("maxBoardYSizeForNNBuffer"), "maxBoardYSizeForNNBuffer", modelKey("maxBoardSizeForNNBuffer"), "maxBoardSizeForNNBuffer"
      });
      if(yLenKey.size() > 0)
        nnYLen = cfg.getInt(yLenKey, 2, NNPos::MAX_BOARD_LEN);
    }

    bool requireExactNNLen = defaultRequireExactNNLen;
    if(setupFor != SETUP_FOR_DISTRIBUTED) {
      const string requireKey = firstSetKey({modelKey("requireMaxBoardSize"), "requireMaxBoardSize"});
      if(requireKey.size() > 0)
        requireExactNNLen = cfg.getBool(requireKey);
    }

    //ROCm defaults to NHWC inputs like CUDA: its compute layout is NHWC in the default FP16 path
    //(transformers always, convnets on the archs where NHWC is faster), and unlike cuDNN, MIOpen
    //cannot consume mismatched input/compute layouts for free - it costs a device transpose.
    bool inputsUseNHWC = backendPrefix == "opencl" || backendPrefix == "trt" || backendPrefix == "metal" || backendPrefix == "onnx" ? false : true;
    const string nhwcKey = firstSetKey({
      modelKey(backendPrefix+"InputsUseNHWC"), modelKey("inputsUseNHWC"), backendPrefix+"InputsUseNHWC", "inputsUseNHWC"
    });
    if(nhwcKey.size() > 0)
      inputsUseNHWC = cfg.getBool(nhwcKey);

    bool nnRandomize =
      setupFor == SETUP_FOR_DISTRIBUTED ? true :
      cfg.getBoolOr("nnRandomize",true);

    const string nnRandSeedKey = setupFor == SETUP_FOR_DISTRIBUTED ? string() : firstSetKey({modelKey("nnRandSeed"), "nnRandSeed"});
    const string nnRandSeed = nnRandSeedKey.size() > 0 ? cfg.getString(nnRandSeedKey) : Global::uint64ToString(seedRand.nextUInt64());
    logger.write("nnRandSeed" + idxsStr + " = " + nnRandSeed);

#ifndef USE_EIGEN_BACKEND
    cfg.markAllKeysUsedWithPrefix("numEigenThreadsPerModel");
    int numNNServerThreadsPerModel =
      cfg.getIntOr("numNNServerThreadsPerModel",1,1024,1);
#else
    cfg.markAllKeysUsedWithPrefix("numNNServerThreadsPerModel");
    int numNNServerThreadsPerModel =
      cfg.contains("numEigenThreadsPerModel") ? cfg.getInt("numEigenThreadsPerModel",1,1024) :
      computeDefaultEigenBackendThreads(expectedConcurrentEvals,logger);
#endif

    vector<int> gpuIdxByServerThread;
    for(int j = 0; j<numNNServerThreadsPerModel; j++) {
      const string threadStr = "Thread" + Global::intToString(j);
      const string gpuKey = firstSetKey({
        modelKey(backendPrefix+"DeviceToUseModel", threadStr), modelKey(backendPrefix+"GpuToUseModel", threadStr),
        modelKey("deviceToUseModel", threadStr), modelKey("gpuToUseModel", threadStr),
        modelKey(backendPrefix+"DeviceToUseModel"), modelKey(backendPrefix+"GpuToUseModel"),
        modelKey("deviceToUseModel"), modelKey("gpuToUseModel"),
        backendPrefix+"DeviceToUse"+threadStr, backendPrefix+"GpuToUse"+threadStr, "deviceToUse"+threadStr, "gpuToUse"+threadStr,
        backendPrefix+"DeviceToUse", backendPrefix+"GpuToUse", "deviceToUse", "gpuToUse"
      });
      gpuIdxByServerThread.push_back(gpuKey.size() > 0 ? cfg.getInt(gpuKey,0,1023) : -1);
    }

    string homeDataDirOverride = loadHomeDataDirOverride(cfg);

    // Backend-specific options (e.g. openclTunerFile, cudaDisableGraphSDPA) are read directly by the
    // relevant compute backend off of cfg (see createComputeContext). Because they follow the backend
    // prefix convention, the getBackendPrefixes() loop above already marks them used for the backends
    // that don't read them, so no explicit mark-used is needed here.

    enabled_t useFP16Mode = enabled_t::Auto;
    const string fp16Key = firstSetKey({modelKey(backendPrefix+"UseFP16-"), modelKey("useFP16-"), backendPrefix+"UseFP16", "useFP16"});
    if(fp16Key.size() > 0)
      useFP16Mode = cfg.getEnabled(fp16Key);

    int forcedSymmetry = -1;
    if(setupFor != SETUP_FOR_DISTRIBUTED && cfg.contains("nnForcedSymmetry"))
      forcedSymmetry = cfg.getInt("nnForcedSymmetry",0,SymmetryHelpers::NUM_SYMMETRIES-1);

    logger.write(
      "After dedups: nnModelFile" + idxsStr + " = " + nnModelFile
      + " useFP16 " + useFP16Mode.toString()
    );

    int nnCacheSizePowerOfTwo =
      cfg.contains("nnCacheSizePowerOfTwo") ? cfg.getInt("nnCacheSizePowerOfTwo", -1, 48) :
      setupFor == SETUP_FOR_GTP ? 20 :
      setupFor == SETUP_FOR_BENCHMARK ? 20 :
      setupFor == SETUP_FOR_BENCHMARKNN ? 16 :
      setupFor == SETUP_FOR_DISTRIBUTED ? 19 :
      setupFor == SETUP_FOR_MATCH ? 21 :
      setupFor == SETUP_FOR_ANALYSIS ? 23 :
      cfg.getInt("nnCacheSizePowerOfTwo", -1, 48);

    int nnMutexPoolSizePowerOfTwo =
      cfg.contains("nnMutexPoolSizePowerOfTwo") ? cfg.getInt("nnMutexPoolSizePowerOfTwo", -1, 24) :
      setupFor == SETUP_FOR_GTP ? 16 :
      setupFor == SETUP_FOR_BENCHMARK ? 16 :
      setupFor == SETUP_FOR_BENCHMARKNN ? 12 :
      setupFor == SETUP_FOR_DISTRIBUTED ? 16 :
      setupFor == SETUP_FOR_MATCH ? 17 :
      setupFor == SETUP_FOR_ANALYSIS ? 17 :
      cfg.getInt("nnMutexPoolSizePowerOfTwo", -1, 24);

    // Turn what the caller knows (maxBatchSizeRequest) into a batch size the way this backend wants
    // it (NeuralNet::getBatchPolicy), rather than having every call site bake in a formula that is
    // only right for GPU backends.
    const NeuralNet::BatchPolicy batchPolicy = NeuralNet::getBatchPolicy(cfg);

    int nnMaxBatchSize;
    if(maxBatchSizeRequest.kind == MaxBatchSizeRequest::EXPLICIT_SIZE) {
      // The caller already has an exact batch size in hand (a benchmark or test tool's own number),
      // so no policy transform applies - not even CpuLocal's fixed size, since these tools exist
      // precisely to measure or exercise a specific batch size.
      nnMaxBatchSize = maxBatchSizeRequest.size;
      if(nnMaxBatchSize <= 0 || nnMaxBatchSize > 65535)
        throw StringError("Invalid explicit max batch size: " + Global::intToString(nnMaxBatchSize));
    }
    else if(batchPolicy == NeuralNet::BatchPolicy::CpuLocal) {
      // Batching doesn't help this backend (see BatchPolicy::CpuLocal), so fix a small size that
      // saves memory, ignoring both the request and anything the user specified for GPUs.
      nnMaxBatchSize = 2;
      cfg.markAllKeysUsedWithPrefix("nnMaxBatchSize");
    }
    else if(maxBatchSizeRequest.kind == MaxBatchSizeRequest::REQUIRE_FROM_CONFIG) {
      // No default to fall back on, so the config has to say. Callers using this always pass a
      // setupFor that does not force the request, so there is nothing to force here.
      nnMaxBatchSize = cfg.getInt("nnMaxBatchSize", 1, 65535);
    }
    else {
      int derived;
      if(batchPolicy == NeuralNet::BatchPolicy::FixedShape) {
        // Every batch gets padded up to this size, so overshooting wastes real arithmetic on every
        // evaluation. Server threads sharing a device share its concurrency, hence dividing by the
        // number of distinct devices rather than by the thread count.
        const int numDevices = NeuralNet::getNumEffectiveDevices(cfg, gpuIdxByServerThread);
        derived = computeFixedShapeMaxBatchSize(expectedConcurrentEvals, numDevices);
      }
      else if(maxBatchSizeRequest.kind == MaxBatchSizeRequest::FROM_CONCURRENCY_STRICT) {
        // The caller means exactly the concurrency it gave.
        derived = std::max(1, expectedConcurrentEvals);
      }
      else {
        // Any batch size is fine here and larger ones amortize per-call overhead, so round up and
        // keep a floor.
        derived = std::max(8, ((expectedConcurrentEvals + 3) / 4) * 4);
      }
      // Same cap as an explicit nnMaxBatchSize, which the backends' kernels require.
      derived = std::min(derived, 65535);

      const bool forceRequest =
        setupFor == SETUP_FOR_BENCHMARK || setupFor == SETUP_FOR_BENCHMARKNN || setupFor == SETUP_FOR_DISTRIBUTED;
      nnMaxBatchSize =
        (!forceRequest && cfg.contains("nnMaxBatchSize")) ? cfg.getInt("nnMaxBatchSize", 1, 65535) :
        derived;
    }

    int defaultSymmetry = forcedSymmetry >= 0 ? forcedSymmetry : 0;
    if(disableFP16)
      useFP16Mode = enabled_t::False;

    NNEvaluator* nnEval = new NNEvaluator(
      nnModelName,
      nnModelFile,
      expectedSha256,
      &logger,
      nnMaxBatchSize,
      nnXLen,
      nnYLen,
      requireExactNNLen,
      inputsUseNHWC,
      nnCacheSizePowerOfTwo,
      nnMutexPoolSizePowerOfTwo,
      debugSkipNeuralNet,
      homeDataDirOverride,
      useFP16Mode,
      numNNServerThreadsPerModel,
      gpuIdxByServerThread,
      nnRandSeed,
      (forcedSymmetry >= 0 ? false : nnRandomize),
      defaultSymmetry,
      cfg
    );

    nnEval->setWarmupForTiming(warmupForTiming);

    // benchmarkPureForward drives compute handles itself, without server threads.
    if(setupFor != SETUP_FOR_BENCHMARKNN)
      nnEval->spawnServerThreads();

    result.distinct.push_back(nnEval);
  }

  result.byIdx.resize(numIdxs, NULL);
  for(int idx = 0; idx<numIdxs; idx++) {
    if(distinctByIdx[idx] >= 0)
      result.byIdx[idx] = result.distinct[distinctByIdx[idx]];
  }
  return result;
}

int Setup::computeFixedShapeMaxBatchSize(int expectedConcurrentEvals, int numDevices) {
  numDevices = std::max(1, numDevices);
  const int perDevice = (expectedConcurrentEvals + numDevices - 1) / numDevices;
  // The ONNX backend uses a floor of 2 rather than 1: batch size 1 makes OpenVINO's NPU inference
  // produce nonfinite policy outputs (a provider bug, observed with OpenVINO 2026.2.1), and a 2-row
  // batch costs low-thread-count configurations only a little on the other providers. On Metal a
  // floor of 2 would pad every single evaluation to 2 rows when one or two search threads run,
  // which costs much more there.
#ifdef USE_ONNX_BACKEND
  const int minBatchSize = 2;
#else
  const int minBatchSize = 1;
#endif
  return std::max(minBatchSize, (perDevice + 1) / 2);
}

int Setup::computeDefaultEigenBackendThreads(int expectedConcurrentEvals, Logger& logger) {
  auto getNumCores = [&logger]() {
    int numCores = (int)std::thread::hardware_concurrency();
    if(numCores <= 0) {
      logger.write("Could not determine number of cores on this machine, choosing eigen backend threads as if it were 8");
      numCores = 8;
    }
    return numCores;
  };
  return std::min(expectedConcurrentEvals,getNumCores());
}

string Setup::loadHomeDataDirOverride(
  ConfigParser& cfg
){
  string homeDataDirOverride;
  if(cfg.contains("homeDataDir"))
    homeDataDirOverride = cfg.getString("homeDataDir");
  return homeDataDirOverride;
}

SearchParams Setup::loadSingleParams(
  ConfigParser& cfg,
  setup_for_t setupFor
) {
  return loadSingleParams(cfg,setupFor,/*hasHumanModel=*/false);
}
SearchParams Setup::loadSingleParams(
  ConfigParser& cfg,
  setup_for_t setupFor,
  bool hasHumanModel
) {
  vector<SearchParams> paramss = loadParams(cfg, setupFor, hasHumanModel, /*loadSingleConfigOnly=*/true);
  if(paramss.size() != 1)
    throw StringError("Config contains parameters for multiple bot configurations, but this KataGo command only supports a single configuration");
  return paramss[0];
}

static Player parsePlayer(const char* field, const string& s) {
  Player pla = C_EMPTY;
  if(!PlayerIO::tryParsePlayer(s,pla))
    throw StringError("Could not parse player in field " + string(field) + ", should be BLACK or WHITE");
  return pla;
}

vector<SearchParams> Setup::loadParams(
  ConfigParser& cfg,
  setup_for_t setupFor
) {
  return loadParams(cfg,setupFor,/*hasHumanModel=*/false,/*loadSingleConfigOnly=*/false);
}

vector<SearchParams> Setup::loadParams(
  ConfigParser& cfg,
  setup_for_t setupFor,
  bool hasHumanModel
) {
  return loadParams(cfg,setupFor,hasHumanModel,/*loadSingleConfigOnly=*/false);
}

vector<SearchParams> Setup::loadParams(
  ConfigParser& cfg,
  setup_for_t setupFor,
  bool hasHumanModel,
  bool loadSingleConfigOnly
) {

  const int numBots = cfg.getIntOr("numBots",1,MAX_BOT_PARAMS_FROM_CFG,1);
  if(loadSingleConfigOnly && numBots != 1)
    throw ConfigParsingError("The config for this command cannot have numBots > 1");

  constexpr int64_t maxVisitsLimit = int64_t{1} << 50;
  const bool useModernDefaults = setupFor != SETUP_FOR_DISTRIBUTED && setupFor != SETUP_FOR_OTHER;
  const bool analysisOrGTP = setupFor == SETUP_FOR_ANALYSIS || setupFor == SETUP_FOR_GTP;
  vector<SearchParams> paramss;
  paramss.reserve(numBots);
  for(int i = 0; i<numBots; i++) {
    SearchParams params;

    // Prefer a bot-specific key. The common key is only marked as used if
    // selected. Keep the original key in all parse errors.
    const string suffix = loadSingleConfigOnly ? "" : Global::intToString(i);
    auto key = [&](const string& name) {
      if(!suffix.empty()) {
        string local = name + suffix;
        if(cfg.contains(local))
          return local;
      }
      return name;
    };
    auto player = [&](const char* name) -> Player {
      const string k = key(name);
      return cfg.contains(k) ? parsePlayer(name,cfg.getString(k)) : C_EMPTY;
    };

    params.maxPlayouts = cfg.getInt64Or(key("maxPlayouts"), 1, maxVisitsLimit, params.maxPlayouts);
    params.maxVisits = cfg.getInt64Or(key("maxVisits"), 1, maxVisitsLimit, params.maxVisits);
    params.maxTime = cfg.getDoubleOr(key("maxTime"), 0.0, 1.0e20, params.maxTime);

    params.maxPlayoutsPondering = cfg.getInt64Or(key("maxPlayoutsPondering"), 1, maxVisitsLimit, maxVisitsLimit);
    params.maxVisitsPondering = cfg.getInt64Or(key("maxVisitsPondering"), 1, maxVisitsLimit, maxVisitsLimit);
    params.maxTimePondering = cfg.getDoubleOr(key("maxTimePondering"), 0.0, 1.0e20, 1.0e20);

    params.lagBuffer = cfg.getDoubleOr(key("lagBuffer"), 0.0, 3600.0, 0.0);

    params.searchFactorAfterOnePass =
      cfg.getDoubleOr(key("searchFactorAfterOnePass"), 0.0, 1.0, params.searchFactorAfterOnePass);
    params.searchFactorAfterTwoPass =
      cfg.getDoubleOr(key("searchFactorAfterTwoPass"), 0.0, 1.0, params.searchFactorAfterTwoPass);

    params.numThreads = cfg.getInt(key("numSearchThreads"), 1, 4096);
    params.minPlayoutsPerThread = cfg.getDoubleOr(key("minPlayoutsPerThread"), 0.0, 1.0e20, analysisOrGTP ? 8.0 : 0.0);

    params.winLossUtilityFactor = cfg.getDoubleOr(key("winLossUtilityFactor"), 0.0, 1.0, 1.0);
    params.staticScoreUtilityFactor = cfg.getDoubleOr(key("staticScoreUtilityFactor"), 0.0, 1.0, 0.1);
    params.dynamicScoreUtilityFactor = cfg.getDoubleOr(key("dynamicScoreUtilityFactor"), 0.0, 1.0, 0.3);
    params.noResultUtilityForWhite = cfg.getDoubleOr(key("noResultUtilityForWhite"), -1.0, 1.0, 0.0);
    params.drawEquivalentWinsForWhite = cfg.getDoubleOr(key("drawEquivalentWinsForWhite"), 0.0, 1.0, 0.5);

    params.dynamicScoreCenterZeroWeight = cfg.getDoubleOr(key("dynamicScoreCenterZeroWeight"), 0.0, 1.0, 0.20);
    params.dynamicScoreCenterScale = cfg.getDoubleOr(key("dynamicScoreCenterScale"), 0.2, 5.0, 0.75);

    params.cpuctExploration = cfg.getDoubleOr(key("cpuctExploration"), 0.0, 10.0, 1.0);
    params.cpuctExplorationLog = cfg.getDoubleOr(key("cpuctExplorationLog"), 0.0, 10.0, 0.45);
    params.cpuctExplorationBase = cfg.getDoubleOr(key("cpuctExplorationBase"), 10.0, 100000.0, 500.0);

    params.cpuctUtilityStdevPrior = cfg.getDoubleOr(key("cpuctUtilityStdevPrior"), 1e-8, 10.0, 0.40);
    params.cpuctUtilityStdevPriorWeight = cfg.getDoubleOr(key("cpuctUtilityStdevPriorWeight"), 0.0, 100.0, 2.0);
    params.cpuctUtilityStdevScale =
      cfg.getDoubleOr(key("cpuctUtilityStdevScale"), 0.0, 1.0, useModernDefaults ? 0.85 : 0.0);

    params.fpuReductionMax = cfg.getDoubleOr(key("fpuReductionMax"), 0.0, 2.0, 0.2);
    params.fpuLossProp = cfg.getDoubleOr(key("fpuLossProp"), 0.0, 1.0, 0.0);
    params.fpuParentWeightByVisitedPolicy =
      cfg.getBoolOr(key("fpuParentWeightByVisitedPolicy"), setupFor != SETUP_FOR_DISTRIBUTED);
    //The search uses only one of these two, depending on fpuParentWeightByVisitedPolicy. Both are read regardless, so
    //that either can be set, for example via kata-set-param, before switching to it.
    params.fpuParentWeightByVisitedPolicyPow =
      cfg.getDoubleOr(key("fpuParentWeightByVisitedPolicyPow"), 0.0, 5.0, 2.0);
    params.fpuParentWeight = cfg.getDoubleOr(key("fpuParentWeight"), 0.0, 1.0, 0.0);

    params.policyOptimism = cfg.getDoubleOr(key("policyOptimism"), 0.0, 1.0, useModernDefaults ? 1.0 : 0.0);

    params.valueWeightExponent = cfg.getDoubleOr(key("valueWeightExponent"), 0.0, 1.0, 0.25);
    params.useNoisePruning = cfg.getBoolOr(key("useNoisePruning"), useModernDefaults);
    params.noisePruneUtilityScale = cfg.getDoubleOr(key("noisePruneUtilityScale"), 0.001, 10.0, 0.15);
    params.noisePruningCap = cfg.getDoubleOr(key("noisePruningCap"), 0.0, 1e50, 1e50);

    params.useUncertainty = cfg.getBoolOr(key("useUncertainty"), useModernDefaults);
    params.uncertaintyCoeff = cfg.getDoubleOr(key("uncertaintyCoeff"), 0.0001, 1.0, 0.25);
    params.uncertaintyExponent = cfg.getDoubleOr(key("uncertaintyExponent"), 0.0, 2.0, 1.0);
    params.uncertaintyMaxWeight = cfg.getDoubleOr(key("uncertaintyMaxWeight"), 1.0, 100.0, 8.0);

    params.useGraphSearch = cfg.getBoolOr(key("useGraphSearch"), setupFor != SETUP_FOR_DISTRIBUTED);
    params.graphSearchRepBound = cfg.getIntOr(key("graphSearchRepBound"), 3, 50, 11);
    params.graphSearchCatchUpLeakProb = cfg.getDoubleOr(key("graphSearchCatchUpLeakProb"), 0.0, 1.0, 0.0);

    params.rootNoiseEnabled = cfg.getBoolOr(key("rootNoiseEnabled"), false);
    params.rootDirichletNoiseTotalConcentration =
      cfg.getDoubleOr(key("rootDirichletNoiseTotalConcentration"), 0.001, 10000.0, 10.83);
    params.rootDirichletNoiseWeight = cfg.getDoubleOr(key("rootDirichletNoiseWeight"), 0.0, 1.0, 0.25);

    params.rootPolicyTemperature = cfg.getDoubleOr(key("rootPolicyTemperature"), 0.01, 100.0, 1.0);
    params.rootPolicyTemperatureEarly =
      cfg.getDoubleOr(key("rootPolicyTemperatureEarly"), 0.01, 100.0, params.rootPolicyTemperature);
    params.rootFpuReductionMax =
      cfg.getDoubleOr(key("rootFpuReductionMax"), 0.0, 2.0, params.rootNoiseEnabled ? 0.0 : 0.1);
    params.rootFpuLossProp = cfg.getDoubleOr(key("rootFpuLossProp"), 0.0, 1.0, params.fpuLossProp);
    params.rootNumSymmetriesToSample =
      cfg.getIntOr(key("rootNumSymmetriesToSample"), 1, SymmetryHelpers::NUM_SYMMETRIES, 1);
    params.rootSymmetryPruning = cfg.getBoolOr(key("rootSymmetryPruning"), analysisOrGTP);

    params.rootDesiredPerChildVisitsCoeff = cfg.getDoubleOr(key("rootDesiredPerChildVisitsCoeff"), 0.0, 100.0, 0.0);

    params.rootPolicyOptimism =
      cfg.getDoubleOr(key("rootPolicyOptimism"), 0.0, 1.0,
        useModernDefaults ? std::min(params.policyOptimism, 0.2) : 0.0);

    params.chosenMoveTemperature = cfg.getDoubleOr(key("chosenMoveTemperature"), 0.0, 5.0, 0.1);
    params.chosenMoveTemperatureEarly = cfg.getDoubleOr(key("chosenMoveTemperatureEarly"), 0.0, 5.0, 0.5);
    params.chosenMoveTemperatureHalflife = cfg.getDoubleOr(key("chosenMoveTemperatureHalflife"), 0.1, 100000.0, 19);
    params.chosenMoveTemperatureOnlyBelowProb =
      cfg.getDoubleOr(key("chosenMoveTemperatureOnlyBelowProb"), 0.0, 1.0, 1.0);
    params.chosenMoveSubtract = cfg.getDoubleOr(key("chosenMoveSubtract"), 0.0, 1.0e10, 0.0);
    params.chosenMovePrune = cfg.getDoubleOr(key("chosenMovePrune"), 0.0, 1.0e10, 1.0);

    params.useLcbForSelection = cfg.getBoolOr(key("useLcbForSelection"), true);
    params.lcbStdevs = cfg.getDoubleOr(key("lcbStdevs"), 1.0, 12.0, 5.0);
    params.minVisitPropForLCB = cfg.getDoubleOr(key("minVisitPropForLCB"), 0.0, 1.0, 0.15);
    //For distributed and selfplay, we default to buggy LCB for the moment since it has effects on the policy training target.
    params.useNonBuggyLcb = cfg.getBoolOr(key("useNonBuggyLcb"), useModernDefaults);

    params.rootEndingBonusPoints = cfg.getDoubleOr(key("rootEndingBonusPoints"), -1.0, 1.0, 0.5);
    params.rootPruneUselessMoves = cfg.getBoolOr(key("rootPruneUselessMoves"), true);
    params.conservativePass = cfg.getBoolOr(key("conservativePass"), false);
    params.fillDameBeforePass = cfg.getBoolOr(key("fillDameBeforePass"), false);
    params.alwaysComputePassAliveUnderSuicideRules =
      cfg.getEnabledOr(key("alwaysComputePassAliveUnderSuicideRules"), enabled_t::Auto);
    params.excludeTerritoryAdjacentToAtari = cfg.getEnabledOr(key("excludeTerritoryAdjacentToAtari"), enabled_t::Auto);
    //Controlled by GTP directly, not used in any other mode
    params.avoidMYTDaggerHackPla = C_EMPTY;
    params.wideRootNoise =
      cfg.getDoubleOr(key("wideRootNoise"), 0.0, 5.0,
        setupFor == SETUP_FOR_ANALYSIS ? Setup::DEFAULT_ANALYSIS_WIDE_ROOT_NOISE : 0.0);

    params.enablePassingHacks = cfg.getBoolOr(key("enablePassingHacks"), analysisOrGTP);

    params.enableMorePassingHacks = cfg.getBoolOr(key("enableMorePassingHacks"), analysisOrGTP);

    params.playoutDoublingAdvantage = cfg.getDoubleOr(key("playoutDoublingAdvantage"), -3.0, 3.0, 0.0);
    params.playoutDoublingAdvantagePla = player("playoutDoublingAdvantagePla");

    {
      const string k = key("visitCapContempt");
      params.visitCapContempt = cfg.getInt64Or(k, 0, maxVisitsLimit, 0);
      if(params.visitCapContempt == 1)
        throw StringError(k + " must be 0 or at least 2");
    }
    params.visitCapContemptPla = player("visitCapContemptPla");

    params.avoidRepeatedPatternUtility = cfg.getDoubleOr(key("avoidRepeatedPatternUtility"), -3.0, 3.0, 0.0);

    params.nnPolicyTemperature = cfg.getFloatOr(key("nnPolicyTemperature"), 0.01f, 5.0f, 1.0f);

    params.antiMirror = cfg.getBoolOr(key("antiMirror"), false);

    params.ignorePreRootHistory =
      cfg.getBoolOr(key("ignorePreRootHistory"),
        setupFor == SETUP_FOR_ANALYSIS && Setup::DEFAULT_ANALYSIS_IGNORE_PRE_ROOT_HISTORY);
    params.ignoreAllHistory = cfg.getBoolOr(key("ignoreAllHistory"), false);

    params.subtreeValueBiasFactor = cfg.getDoubleOr(key("subtreeValueBiasFactor"), 0.0, 1.0, 0.45);
    params.subtreeValueBiasFreeProp = cfg.getDoubleOr(key("subtreeValueBiasFreeProp"), 0.0, 1.0, 0.8);
    params.subtreeValueBiasWeightExponent = cfg.getDoubleOr(key("subtreeValueBiasWeightExponent"), 0.0, 1.0, 0.85);

    params.useEvalCache = cfg.getBoolOr(key("useEvalCache"), false);

    params.evalCacheMinVisits = cfg.getInt64Or(key("evalCacheMinVisits"), 1, maxVisitsLimit, 100);

    params.nodeTableShardsPowerOfTwo = cfg.getIntOr(key("nodeTableShardsPowerOfTwo"), 8, 24, 16);
    params.numVirtualLossesPerThread = cfg.getDoubleOr(key("numVirtualLossesPerThread"), 0.01, 1000.0, 1.0);

    params.treeReuseCarryOverTimeFactor = cfg.getDoubleOr(key("treeReuseCarryOverTimeFactor"), 0.0, 1.0, 0.0);
    params.overallocateTimeFactor = cfg.getDoubleOr(key("overallocateTimeFactor"), 0.01, 100.0, 1.0);
    params.midgameTimeFactor = cfg.getDoubleOr(key("midgameTimeFactor"), 0.01, 100.0, 1.0);
    params.midgameTurnPeakTime = cfg.getDoubleOr(key("midgameTurnPeakTime"), 0.0, 1000.0, 130.0);
    params.endgameTurnTimeDecay = cfg.getDoubleOr(key("endgameTurnTimeDecay"), 0.0, 1000.0, 100.0);
    params.obviousMovesTimeFactor = cfg.getDoubleOr(key("obviousMovesTimeFactor"), 0.01, 1.0, 1.0);
    params.obviousMovesPolicyEntropyTolerance =
      cfg.getDoubleOr(key("obviousMovesPolicyEntropyTolerance"), 0.001, 2.0, 0.30);
    params.obviousMovesPolicySurpriseTolerance =
      cfg.getDoubleOr(key("obviousMovesPolicySurpriseTolerance"), 0.001, 2.0, 0.15);
    params.futileVisitsThreshold = cfg.getDoubleOr(key("futileVisitsThreshold"), 0.01, 1.0, 0.0);

    // This does NOT require a separate human model like the parameters below that expect a second model
    // because the user might be providing the human model as the MAIN model. In which case humanSLProfile is still a
    // valid param but the others are not.
    if(setupFor != SETUP_FOR_DISTRIBUTED)
      params.humanSLProfile = SGFMetadata::getProfile(cfg.getStringOr(key("humanSLProfile"), ""));

    auto humanKey = [&](const string& name) {
      string k = key(name);
      if(!hasHumanModel && cfg.contains(k))
        throw ConfigParsingError(
          "Provided parameter " + k + " but no human model was specified (e.g -human-model b18c384nbt-humanv0.bin.gz)"
        );
      return k;
    };
    params.humanSLCpuctExploration = cfg.getDoubleOr(humanKey("humanSLCpuctExploration"), 0.0, 1000.0, 1.0);
    params.humanSLCpuctPermanent = cfg.getDoubleOr(humanKey("humanSLCpuctPermanent"), 0.0, 1000.0, 0.0);
    params.humanSLRootExploreProbWeightless =
      cfg.getDoubleOr(humanKey("humanSLRootExploreProbWeightless"), 0.0, 1.0, 0.0);
    params.humanSLRootExploreProbWeightful =
      cfg.getDoubleOr(humanKey("humanSLRootExploreProbWeightful"), 0.0, 1.0, 0.0);
    params.humanSLPlaExploreProbWeightless =
      cfg.getDoubleOr(humanKey("humanSLPlaExploreProbWeightless"), 0.0, 1.0, 0.0);
    params.humanSLPlaExploreProbWeightful = cfg.getDoubleOr(humanKey("humanSLPlaExploreProbWeightful"), 0.0, 1.0, 0.0);
    params.humanSLOppExploreProbWeightless =
      cfg.getDoubleOr(humanKey("humanSLOppExploreProbWeightless"), 0.0, 1.0, 0.0);
    params.humanSLOppExploreProbWeightful = cfg.getDoubleOr(humanKey("humanSLOppExploreProbWeightful"), 0.0, 1.0, 0.0);
    params.humanSLChosenMoveProp = cfg.getDoubleOr(humanKey("humanSLChosenMoveProp"), 0.0, 1.0, 0.0);
    params.humanSLChosenMoveIgnorePass = cfg.getBoolOr(humanKey("humanSLChosenMoveIgnorePass"), false);
    params.humanSLChosenMovePiklLambda =
      cfg.getDoubleOr(humanKey("humanSLChosenMovePiklLambda"), 0.0, 1000000000.0, 1000000000.0);

    //On distributed, tolerate reading mutexPoolSize since older version configs use it.
    if(setupFor == SETUP_FOR_DISTRIBUTED)
      cfg.markAllKeysUsedWithPrefix("mutexPoolSize");

    paramss.push_back(params);
  }

  return paramss;
}


bool Setup::maybeWarnHumanSLParams(
  const SearchParams& params,
  const NNEvaluator* nnEval,
  const NNEvaluator* humanEval,
  std::ostream& out,
  Logger* logger
) {
  if(params.humanSLProfile.initialized) {
    bool hasAnySGFMetaUse =
      (nnEval != NULL && nnEval->requiresSGFMetadata()) ||
      (humanEval != NULL && humanEval->requiresSGFMetadata());
    if(!hasAnySGFMetaUse) {
      string modelNames;
      if(nnEval != NULL)
        modelNames += nnEval->getModelName();
      if(humanEval != NULL) {
        if(modelNames.size() > 0)
          modelNames += " and ";
        modelNames += humanEval->getModelName();
      }
      if(logger != NULL)
        logger->write("WARNING: humanSLProfile is specified as config param but model(s) don't use it: " + modelNames);
      out << "WARNING: humanSLProfile is specified as config param but model(s) don't use it: " << modelNames << endl;
      return true;
    }
  }
  return false;
}


Player Setup::parseReportAnalysisWinrates(
  ConfigParser& cfg, Player defaultPerspective
) {
  if(!cfg.contains("reportAnalysisWinratesAs"))
    return defaultPerspective;

  string sOrig = cfg.getString("reportAnalysisWinratesAs");
  string s = Global::toLower(sOrig);
  if(s == "b" || s == "black")
    return P_BLACK;
  else if(s == "w" || s == "white")
    return P_WHITE;
  else if(s == "sidetomove")
    return C_EMPTY;

  throw StringError("Could not parse config value for reportAnalysisWinratesAs: " + sOrig);
}

Rules Setup::loadSingleRules(
  ConfigParser& cfg,
  bool loadKomi
) {
  Rules rules;

  if(cfg.contains("rules")) {
    if(cfg.contains("koRule")) throw StringError("Cannot both specify 'rules' and individual rules like koRule");
    if(cfg.contains("scoringRule")) throw StringError("Cannot both specify 'rules' and individual rules like scoringRule");
    if(cfg.contains("multiStoneSuicideLegal")) throw StringError("Cannot both specify 'rules' and individual rules like multiStoneSuicideLegal");
    if(cfg.contains("hasButton")) throw StringError("Cannot both specify 'rules' and individual rules like hasButton");
    if(cfg.contains("taxRule")) throw StringError("Cannot both specify 'rules' and individual rules like taxRule");
    if(cfg.contains("whiteHandicapBonus")) throw StringError("Cannot both specify 'rules' and individual rules like whiteHandicapBonus");
    if(cfg.contains("friendlyPassOk")) throw StringError("Cannot both specify 'rules' and individual rules like friendlyPassOk");
    if(cfg.contains("whiteBonusPerHandicapStone")) throw StringError("Cannot both specify 'rules' and individual rules like whiteBonusPerHandicapStone");

    rules = Rules::parseRules(cfg.getString("rules"));
  }
  else {
    string koRule = cfg.getString("koRule", Rules::koRuleStrings());
    string scoringRule = cfg.getString("scoringRule", Rules::scoringRuleStrings());
    bool multiStoneSuicideLegal = cfg.getBool("multiStoneSuicideLegal");
    bool hasButton = cfg.getBoolOr("hasButton",false);
    float komi = 7.5f;

    rules.koRule = Rules::parseKoRule(koRule);
    rules.scoringRule = Rules::parseScoringRule(scoringRule);
    rules.multiStoneSuicideLegal = multiStoneSuicideLegal;
    rules.hasButton = hasButton;
    rules.komi = komi;

    if(cfg.contains("taxRule")) {
      string taxRule = cfg.getString("taxRule", Rules::taxRuleStrings());
      rules.taxRule = Rules::parseTaxRule(taxRule);
    }
    else {
      rules.taxRule = (rules.scoringRule == Rules::SCORING_TERRITORY ? Rules::TAX_SEKI : Rules::TAX_NONE);
    }

    if(rules.hasButton && rules.scoringRule != Rules::SCORING_AREA)
      throw StringError("Config specifies hasButton=true on a scoring system other than AREA");

    //Also handles parsing of legacy option whiteBonusPerHandicapStone
    if(cfg.contains("whiteBonusPerHandicapStone") && cfg.contains("whiteHandicapBonus"))
      throw StringError("May specify only one of whiteBonusPerHandicapStone and whiteHandicapBonus in config");
    else if(cfg.contains("whiteHandicapBonus"))
      rules.whiteHandicapBonusRule = Rules::parseWhiteHandicapBonusRule(cfg.getString("whiteHandicapBonus", Rules::whiteHandicapBonusRuleStrings()));
    else if(cfg.contains("whiteBonusPerHandicapStone")) {
      int whiteBonusPerHandicapStone = cfg.getInt("whiteBonusPerHandicapStone",0,1);
      rules.whiteHandicapBonusRule = whiteBonusPerHandicapStone == 0 ? Rules::WHB_ZERO : Rules::WHB_N;
    }
    else
      rules.whiteHandicapBonusRule = Rules::WHB_ZERO;

    if(cfg.contains("friendlyPassOk")) {
      rules.friendlyPassOk = cfg.getBool("friendlyPassOk");
    }

    //Drop default komi to 6.5 for territory rules, and to 7.0 for button
    if(rules.scoringRule == Rules::SCORING_TERRITORY)
      rules.komi = 6.5f;
    else if(rules.hasButton)
      rules.komi = 7.0f;
  }

  if(loadKomi) {
    rules.komi = cfg.getFloat("komi",Rules::MIN_USER_KOMI,Rules::MAX_USER_KOMI);
    if(!Rules::komiIsIntOrHalfInt(rules.komi))
      throw IOError("komi must be an integer or half-integer in config file " + cfg.getFileName());
  }

  return rules;
}

bool Setup::loadDefaultBoardXYSize(
  ConfigParser& cfg,
  Logger& logger,
  int& defaultBoardXSizeRet,
  int& defaultBoardYSizeRet
) {
  const int defaultBoardXSize =
    cfg.contains("defaultBoardXSize") ? cfg.getInt("defaultBoardXSize",2,Board::MAX_LEN) :
    cfg.getIntOr("defaultBoardSize",2,Board::MAX_LEN,-1);
  const int defaultBoardYSize =
    cfg.contains("defaultBoardYSize") ? cfg.getInt("defaultBoardYSize",2,Board::MAX_LEN) :
    cfg.getIntOr("defaultBoardSize",2,Board::MAX_LEN,-1);
  if((defaultBoardXSize == -1) != (defaultBoardYSize == -1))
    logger.write("Warning: Config specified only one of defaultBoardXSize or defaultBoardYSize and no other board size parameter, ignoring it");

  if(defaultBoardXSize == -1 || defaultBoardYSize == -1) {
    return false;
  }
  defaultBoardXSizeRet = defaultBoardXSize;
  defaultBoardYSizeRet = defaultBoardYSize;
  return true;
}

vector<pair<set<string>,set<string>>> Setup::getMutexKeySets() {
  vector<pair<set<string>,set<string>>> mutexKeySets = {
    std::make_pair<set<string>,set<string>>(
    {"rules"},{"koRule","scoringRule","multiStoneSuicideLegal","taxRule","hasButton","whiteBonusPerHandicapStone","friendlyPassOk","whiteHandicapBonus"}
    ),
    //The analysis engine accepts numSearchThreadsPerAnalysisThread as an alias for numSearchThreads
    std::make_pair<set<string>,set<string>>(
    {"numSearchThreads"},{"numSearchThreadsPerAnalysisThread"}
    ),
    //whiteBonusPerHandicapStone is the legacy form of whiteHandicapBonus
    std::make_pair<set<string>,set<string>>(
    {"whiteHandicapBonus"},{"whiteBonusPerHandicapStone"}
    ),
  };
  return mutexKeySets;
}

std::vector<std::unique_ptr<PatternBonusTable>> Setup::loadAvoidSgfPatternBonusTables(ConfigParser& cfg, Logger& logger) {
  int numBots = 1;
  if(cfg.contains("numBots"))
    numBots = cfg.getInt("numBots",1,MAX_BOT_PARAMS_FROM_CFG);

  std::vector<std::unique_ptr<PatternBonusTable>> tables;
  for(int i = 0; i<numBots; i++) {
    //Indexes different bots, such as in a match config
    const string idxStr = Global::intToString(i);

    std::unique_ptr<PatternBonusTable> patternBonusTable = nullptr;
    for(int j = 1; j<100000; j++) {
      //Indexes different sets of params for different sets of files, to combine into one bot.
      const string setStr = j == 1 ? string() : Global::intToString(j);
      const string prefix = "avoidSgf"+setStr;

      //Tries to find prefix+suffix+optional index
      //E.g. "avoidSgf"+"PatternUtility"+(optional integer indexing which bot for match)
      auto contains = [&cfg,&idxStr,&prefix](const string& suffix) {
        return cfg.containsAny({prefix+suffix+idxStr,prefix+suffix});
      };
      auto find = [&cfg,&idxStr,&prefix](const string& suffix) {
        return cfg.firstFoundOrFail({prefix+suffix+idxStr,prefix+suffix});
      };

      if(contains("PatternUtility")) {
        double penalty = cfg.getDouble(find("PatternUtility"),-3.0,3.0);
        double lambda = contains("PatternLambda") ? cfg.getDouble(find("PatternLambda"),0.0,1.0) : 1.0;
        int minTurnNumber = contains("PatternMinTurnNumber") ? cfg.getInt(find("PatternMinTurnNumber"),0,1000000) : 0;
        size_t maxFiles = contains("PatternMaxFiles") ? (size_t)cfg.getInt(find("PatternMaxFiles"),1,1000000) : 1000000;
        vector<string> allowedPlayerNames = contains("PatternAllowedNames") ? cfg.getStringsNonEmptyTrim(find("PatternAllowedNames")) : vector<string>();
        vector<string> sgfDirs = cfg.getStrings(find("PatternDirs"));
        if(patternBonusTable == nullptr)
          patternBonusTable = std::make_unique<PatternBonusTable>();
        string logSource = "bot " + idxStr;
        patternBonusTable->avoidRepeatedSgfMoves(sgfDirs,penalty,lambda,minTurnNumber,maxFiles,allowedPlayerNames,logger,logSource);
      }
    }
    tables.push_back(std::move(patternBonusTable));
  }
  return tables;
}

static string boardSizeToStr(int boardXSize, int boardYSize) {
  return Global::intToString(boardXSize) + "x" + Global::intToString(boardYSize);
}

static int getAutoPatternIntParam(ConfigParser& cfg, const string& param, int boardXSize, int boardYSize, int min, int max) {
  if(cfg.contains(param + boardSizeToStr(boardXSize,boardYSize)))
    return cfg.getInt(param + boardSizeToStr(boardXSize,boardYSize), min, max);
  if(!cfg.contains(param))
    throw ConfigParsingError(param + " was not specified in the config");
  return cfg.getInt(param, min, max);
}
static int64_t getAutoPatternInt64Param(ConfigParser& cfg, const string& param, int boardXSize, int boardYSize, int64_t min, int64_t max) {
  if(cfg.contains(param + boardSizeToStr(boardXSize,boardYSize)))
    return cfg.getInt64(param + boardSizeToStr(boardXSize,boardYSize), min, max);
  if(!cfg.contains(param))
    throw ConfigParsingError(param + " was not specified in the config");
  return cfg.getInt64(param, min, max);
}
static double getAutoPatternDoubleParam(ConfigParser& cfg, const string& param, int boardXSize, int boardYSize, double min, double max) {
  if(cfg.contains(param + boardSizeToStr(boardXSize,boardYSize)))
    return cfg.getDouble(param + boardSizeToStr(boardXSize,boardYSize), min, max);
  if(!cfg.contains(param))
    throw ConfigParsingError(param + " was not specified in the config");
  return cfg.getDouble(param, min, max);
}

bool Setup::saveAutoPatternBonusData(const std::vector<Sgf::PositionSample>& genmoveSamples, ConfigParser& cfg, Logger& logger, Rand& rand) {
  if(genmoveSamples.size() <= 0)
    return false;
  if(!cfg.contains("autoAvoidRepeatDir"))
    return false;

  string autoAvoidPatternsDir = cfg.getString("autoAvoidRepeatDir");
  MakeDir::make(autoAvoidPatternsDir);

  std::map<std::pair<int,int>, std::unique_ptr<ofstream>> outByBoardSize;
  string fileName = Global::uint64ToHexString(rand.nextUInt64()) + "_poses.txt";
  for(const Sgf::PositionSample& sampleToWrite : genmoveSamples) {
    int boardXSize = sampleToWrite.board.x_size;
    int boardYSize = sampleToWrite.board.y_size;
    std::pair<int,int> boardSize = std::make_pair(boardXSize, boardYSize);

    int minTurnNumber = getAutoPatternIntParam(cfg,"autoAvoidRepeatMinTurnNumber",boardXSize,boardYSize,0,1000000);
    int maxTurnNumber = getAutoPatternIntParam(cfg,"autoAvoidRepeatMaxTurnNumber",boardXSize,boardYSize,0,1000000);
    if(sampleToWrite.initialTurnNumber < minTurnNumber || sampleToWrite.initialTurnNumber > maxTurnNumber)
      continue;
    assert(sampleToWrite.moves.size() == 0);
    if(!contains(outByBoardSize,boardSize)) {
      MakeDir::make(autoAvoidPatternsDir + "/" + boardSizeToStr(boardXSize, boardYSize));
      outByBoardSize[boardSize] = std::make_unique<ofstream>();
      string filePath = autoAvoidPatternsDir + "/" + boardSizeToStr(boardXSize, boardYSize) + "/" + fileName;
      if(!FileUtils::tryOpen(*(outByBoardSize[boardSize]), filePath)) {
        logger.write("ERROR: could not open " + filePath);
        return false;
      }
    }
    *(outByBoardSize[boardSize]) << Sgf::PositionSample::toJsonLine(sampleToWrite) << "\n";
  }
  for(auto iter = outByBoardSize.begin(); iter != outByBoardSize.end(); ++iter) {
    iter->second->close();
  }
  logger.write("Saved " + Global::uint64ToString(genmoveSamples.size()) + " avoid poses to " + autoAvoidPatternsDir);
  return true;
}

std::unique_ptr<PatternBonusTable> Setup::loadAndPruneAutoPatternBonusTables(ConfigParser& cfg, Logger& logger) {
  std::unique_ptr<PatternBonusTable> patternBonusTable = nullptr;

  if(cfg.contains("autoAvoidRepeatDir")) {
    string baseDir = cfg.getString("autoAvoidRepeatDir");
    std::vector<string> boardSizeDirs = FileUtils::listFiles(baseDir);

    patternBonusTable = std::make_unique<PatternBonusTable>();

    for(const string& dirName: boardSizeDirs) {
      std::vector<string> pieces = Global::split(dirName,'x');
      if(pieces.size() != 2)
        continue;
      int boardXSize;
      int boardYSize;
      if(!(Global::tryStringToInt(pieces[0],boardXSize) && Global::tryStringToInt(pieces[1],boardYSize)))
        continue;
      if(boardXSize < 2 || boardXSize > Board::MAX_LEN || boardYSize < 2 || boardYSize > Board::MAX_LEN)
        continue;

      string dirPath = baseDir + "/" + dirName;
      if(!FileUtils::isDirectory(dirPath))
        continue;

      double penalty = getAutoPatternDoubleParam(cfg,"autoAvoidRepeatUtility",boardXSize,boardYSize,-3.0,3.0);
      double lambda = getAutoPatternDoubleParam(cfg,"autoAvoidRepeatLambda",boardXSize,boardYSize,0.0,1.0);
      int minTurnNumber = getAutoPatternIntParam(cfg,"autoAvoidRepeatMinTurnNumber",boardXSize,boardYSize,0,1000000);
      int maxTurnNumber = getAutoPatternIntParam(cfg,"autoAvoidRepeatMaxTurnNumber",boardXSize,boardYSize,0,1000000);
      size_t maxPoses = getAutoPatternInt64Param(cfg,"autoAvoidRepeatMaxPoses",boardXSize,boardYSize,0,(int64_t)1000000000000LL);

      const string& logSource = dirPath;
      patternBonusTable->avoidRepeatedPosMovesAndDeleteExcessFiles({baseDir + "/" + dirName},penalty,lambda,minTurnNumber,maxTurnNumber,maxPoses,logger,logSource);
    }


    cfg.markAllKeysUsedWithPrefix("autoAvoidRepeatUtility");
    cfg.markAllKeysUsedWithPrefix("autoAvoidRepeatLambda");
    cfg.markAllKeysUsedWithPrefix("autoAvoidRepeatMinTurnNumber");
    cfg.markAllKeysUsedWithPrefix("autoAvoidRepeatMaxTurnNumber");
    cfg.markAllKeysUsedWithPrefix("autoAvoidRepeatMaxPoses");
    cfg.markAllKeysUsedWithPrefix("autoAvoidRepeatSaveChunkSize");
  }
  return patternBonusTable;
}
