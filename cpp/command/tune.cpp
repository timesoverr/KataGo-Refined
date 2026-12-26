#include "../core/global.h"
#include "../core/config_parser.h"
#include "../core/commontypes.h"
#include "../core/timer.h"
#include "../core/makedir.h"
#include "../command/commandline.h"
#include "../main.h"

#ifdef USE_OPENCL_BACKEND
#include "../program/setup.h"
#include "../neuralnet/opencltuner.h"
#endif

using namespace std;

int MainCmds::tuner(const vector<string>& args) {
#ifndef USE_OPENCL_BACKEND
  cout << "Currently this command only does anything for the OpenCL version of KataGo" << endl;
  (void)args;
  return 0;
#else

  ConfigParser cfg;
  string modelFile;
  string outputFileFromArg;
  string gpuIdxsStr;
  vector<int> gpuIdxs;
  int nnXLen;
  int nnYLen;
  string testFP16Str;
  string testFP16StorageStr;
  string testFP16ComputeStr;
  string testFP16TensorCoresStr;
  enabled_t testFP16Mode;
  enabled_t testFP16StorageMode;
  enabled_t testFP16ComputeMode;
  enabled_t testFP16TensorCoresMode;
  int batchSize;
  bool full;
  bool verboseErrors;
  bool verboseTuner;
  {
    KataGoCommandLine cmd("Perform GPU tuning for OpenCL.");
    cmd.addConfigFileArg(KataGoCommandLine::defaultGtpConfigFileName(),"gtp_example.cfg");
    cmd.addModelFileArg();

    cmd.setShortUsageArgLimit();
    cmd.addOverrideConfigArg();

    cmd.bindValue(outputFileFromArg, "output","Filename to output tuning configration to",false,string(),"FILE");
    cmd.bindValue(gpuIdxsStr, "gpus","Specific GPU/device number(s) to tune, comma-separated (default all)",false,string(),"GPUS");
    cmd.bindValue(nnXLen, "xsize","Width of board to tune for",false,OpenCLTuner::DEFAULT_X_SIZE,"INT");
    cmd.bindValue(nnYLen, "ysize","Height of board to tune for",false,OpenCLTuner::DEFAULT_Y_SIZE,"INT");
    cmd.bindValue(testFP16Str, "testFP16","Test FP16? true|false|auto (default auto)",false,"auto","BOOL_OR_AUTO");
    cmd.bindValue(testFP16StorageStr, "testFP16Storage","Test FP16 storage? true|false|auto (default auto)",false,"auto","BOOL_OR_AUTO");
    cmd.bindValue(testFP16ComputeStr, "testFP16Compute","Test FP16 compute? true|false|auto (default auto)",false,"auto","BOOL_OR_AUTO");
    cmd.bindValue(testFP16TensorCoresStr, "testFP16TensorCores","Test FP16 tensor cores? true|false|auto (default auto)",false,"auto","BOOL_OR_AUTO");
    cmd.bindValue(batchSize, "batchsize","Batch size to tune for",false,OpenCLTuner::DEFAULT_BATCH_SIZE,"INT");
    cmd.bindSwitch(full, "full","Test more possible configurations");
    cmd.bindSwitch(verboseErrors, "verboseErrors","Verbosely print out errors for configurations that fail");
    cmd.bindSwitch(verboseTuner, "verboseTuner","Verbosely print out tuner results even if they don't improve the best");
    cmd.parseArgs(args);

    modelFile = cmd.getModelFile();

    if(!enabled_t::tryParse(testFP16Str,testFP16Mode)) {
      cerr << "Error: Could not parse -testFP16 as bool or auto: " << testFP16Str << endl;
      return 1;
    }
    if(!enabled_t::tryParse(testFP16StorageStr,testFP16StorageMode)) {
      cerr << "Error: Could not parse -testFP16Storage as bool or auto: " << testFP16StorageStr << endl;
      return 1;
    }
    if(!enabled_t::tryParse(testFP16ComputeStr,testFP16ComputeMode)) {
      cerr << "Error: Could not parse -testFP16Compute as bool or auto: " << testFP16ComputeStr << endl;
      return 1;
    }
    if(!enabled_t::tryParse(testFP16TensorCoresStr,testFP16TensorCoresMode)) {
      cerr << "Error: Could not parse -testFP16TensorCores as bool or auto: " << testFP16TensorCoresStr << endl;
      return 1;
    }

    if(gpuIdxsStr.size() > 0) {
      vector<string> pieces = Global::split(gpuIdxsStr,',');
      int parsed;
      for(int i = 0; i<pieces.size(); i++) {
        if(!Global::tryStringToInt(Global::trim(pieces[i]),parsed)) {
          cerr << "Error: Could not parse -gpus as a comma-separated integer list: " << gpuIdxsStr << endl;
          return 1;
        }
        if(parsed < 0) {
          cerr << "Error: Provided negative value for -gpus: " << parsed << endl;
          return 1;
        }
        if(contains(gpuIdxs,parsed)) {
          cerr << "Error: Provided duplicate value for -gpus: " << parsed << endl;
          return 1;
        }
        gpuIdxs.push_back(parsed);
      }
    }

    cmd.getConfigAllowEmpty(cfg);
  }

  string homeDataDirOverride = Setup::loadHomeDataDirOverride(cfg);

  Logger logger(&cfg, /*logToStdoutDefault=*/true);

  logger.write("Loading model...");
  ModelDesc modelDesc;
  string expectedSha256 = "";
  ModelDesc::loadFromFileMaybeGZipped(modelFile, modelDesc, expectedSha256);
  OpenCLTuner::ModelInfoForTuning modelInfo = OpenCLTuner::ModelInfoForTuning::ofDesc(&modelDesc);

  logger.write("Querying system devices...");
  vector<DeviceInfo> allDeviceInfos = DeviceInfo::getAllDeviceInfosOnSystem(&logger);

  //If none provided, by default tune everything
  if(gpuIdxs.size() == 0) {
    for(int i = 0; i<allDeviceInfos.size(); i++) {
      gpuIdxs.push_back(allDeviceInfos[i].gpuIdx);
    }
  }

  //Each GPU model is tuned separately, but -output names a single file, and openclTunerFile uses a single file for
  //all GPUs. So with -output, tuning a second model would start from and then overwrite the first model's results.
  if(outputFileFromArg != "") {
    set<string> gpuNames;
    for(int gpuIdx: gpuIdxs) {
      for(const DeviceInfo& info: allDeviceInfos) {
        if(info.gpuIdx == gpuIdx)
          gpuNames.insert(info.name);
      }
    }
    if(gpuNames.size() > 1) {
      cerr << "Error: -output can only be used when tuning GPUs of a single model, but the GPUs to tune include: "
           << Global::concat(gpuNames, ", ") << endl;
      cerr << "Use -gpus to select GPUs of one model, or omit -output to save each model's results to its own default file." << endl;
      return 1;
    }
  }

  logger.write("Tuner starting...");

  //Avoid tuning a gpu with the same name more than once
  set<string> alreadyTunedNames;

  for(int gpuIdx: gpuIdxs) {

    bool enableProfiling = true;
    DevicesContext devicesContext(allDeviceInfos, {gpuIdx}, &logger, enableProfiling);

    cout << "==============================================================================" << endl;
    const InitializedDevice* device = devicesContext.findGpuExn(gpuIdx);
    if(contains(alreadyTunedNames, device->info.name)) {
      cout << "Skipping tuning " << gpuIdx << " due to same name as an earlier tuned GPU: " << device->info.name << endl;
      continue;
    }
    alreadyTunedNames.insert(device->info.name);
    cout << "Tuning device " << gpuIdx << ": " << device->info.name << endl;

    string outputFile;
    if(outputFileFromArg == "") {
      string dir = OpenCLTuner::defaultDirectory(true,homeDataDirOverride);
      outputFile = dir + "/" + OpenCLTuner::defaultFileName(device->info.name, nnXLen, nnYLen, modelInfo);
    }
    else {
      outputFile = outputFileFromArg;
    }

    OpenCLTuneParams initialParams;
    try {
      OpenCLTuneParams loadedParams = OpenCLTuneParams::load(outputFile);
      initialParams = loadedParams;
      cout << "Starting from existing parameters in: " + outputFile << endl;
    }
    catch(const StringError& /*e*/) {
      cout << "File does not already exist or unable to parse parameters in: " + outputFile << endl;
      cout << "Starting fresh tuning, saving results to " << outputFile << endl;
    }

    OpenCLTuneParams results;
    OpenCLTuner::tune(
      initialParams,
      allDeviceInfos,
      devicesContext,
      gpuIdx,
      batchSize,
      nnXLen,
      nnYLen,
      testFP16Mode,
      testFP16StorageMode,
      testFP16ComputeMode,
      testFP16TensorCoresMode,
      modelInfo,
      full,
      OpenCLTuner::DEFAULT_WINOGRAD_3X3_TILE_SIZE,
      &logger,
      cout,
      verboseErrors,
      verboseTuner,
      results
    );

    OpenCLTuneParams::save(outputFile, results);
    cout << "Done, results saved to " << outputFile << endl;
  }

  return 0;

#endif
}
