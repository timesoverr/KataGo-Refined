#include "main.h"

#include "core/os.h"
#include "core/mainargs.h"
#include "command/commandline.h"

#ifdef NO_GIT_REVISION
#define GIT_REVISION "<omitted>"
#else
// Angle-bracket (not quoted) include so this resolves ONLY via the -I search
// paths, where the build dir's freshly-generated program/gitinfo.h lives. A
// quoted include would search main.cpp's own directory first and pick up a
// stale in-source cpp/program/gitinfo.h left over from an in-source build.
#include <program/gitinfo.h>
#endif

#ifdef USE_ROCM_BACKEND
#include <hip/hip_version.h>
#endif

#include <sstream>

//------------------------
#include "core/using.h"
//------------------------

static void printHelp(const vector<string>& args) {
  cout << endl;
  if(args.size() >= 1)
    cout << "Usage: " << args[0] << " SUBCOMMAND ";
  else
    cout << "Usage: " << "./katago" << " SUBCOMMAND ";
  cout << endl;

  cout << R"%%(
---Common subcommands------------------

gtp : Runs GTP engine that can be plugged into any standard Go GUI for play/analysis.
benchmark : Test speed with different numbers of search threads.
genconfig : User-friendly interface to generate a config with rules and automatic performance tuning.

contribute : Connect to online distributed KataGo training and run perpetually contributing selfplay games.

match : Run self-play match games based on a config, more efficient than gtp due to batching.
version : Print version and exit.

analysis : Runs an engine designed to analyze entire games in parallel.
tuner : (OpenCL only) Run tuning to find and optimize parameters that work on your GPU.

---Selfplay training subcommands---------

selfplay : Play selfplay games and generate training data.
gatekeeper : Poll directory for new nets and match them against the latest net so far.

---Testing/debugging subcommands-------------
evalsgf : Utility/debug tool, analyze a single position of a game from an SGF file.
searchentropyanalysis : Analyze search entropy across test datasets.
selfplaysurprisedump : Run selfplay games with a fixed model and dump per-position policy/value surprise stats to csv.

benchmarknn : Benchmark raw neural net forward throughput, without search.
testgpuerror : Print the average error of the neural net between current config and fp32 config.
testbackendreference : Test backend absolute outputs against compiled-in blended reference data.
dumponnx : (TensorRT/ONNX only) Write out the ONNX graph KataGo builds for a model.

runtests : Test important board algorithms and datastructures
runnnlayertests : Test a few subcomponents of the current neural net backend
runonnxmodelfiletests : (TensorRT/ONNX only) Test the .onnx model file reader

runnnontinyboardtest : Run neural net on a tiny board and dump result to stdout
runnnsymmetriestest : Run neural net on a hardcoded rectangle board and dump symmetries result
runownershiptests : Run neural net search on some hardcoded positions and print avg ownership

runoutputtests : Run a bunch of things and dump details to stdout
runsearchtests : Run a bunch of things using a neural net and dump details to stdout
runsearchtestsv3 : Run a bunch more things using a neural net and dump details to stdout
runsearchtestsv8 : Run a bunch more things using a neural net and dump details to stdout
runsearchtestsv9 : Run a bunch more things using a neural net and dump details to stdout
runselfplayinittests : Run some tests involving selfplay training init using a neural net and dump details to stdout
runsekitrainwritetests : Run some tests involving seki train output

)%%" << endl;
}

static int handleSubcommand(const string& subcommand, const vector<string>& args) {
  struct Command {
    const char* name;
    int (*run)(const vector<string>&);
  };
  static constexpr Command commands[] = {
    {"analysis",MainCmds::analysis},
    {"benchmark",MainCmds::benchmark},
    {"benchmarknn",MainCmds::benchmarknn},
    {"contribute",MainCmds::contribute},
    {"evalsgf",MainCmds::evalsgf},
    {"gatekeeper",MainCmds::gatekeeper},
    {"gtp",MainCmds::gtp},
    {"tuner",MainCmds::tuner},
    {"match",MainCmds::match},
    {"selfplay",MainCmds::selfplay},
    {"testgpuerror",MainCmds::testgpuerror},
    {"testbackendreference",MainCmds::testbackendreference},
    {"dumponnx",MainCmds::dumponnx},
    {"runtests",MainCmds::runtests},
    {"runnnlayertests",MainCmds::runnnlayertests},
    {"runnnontinyboardtest",MainCmds::runnnontinyboardtest},
    {"runnnsymmetriestest",MainCmds::runnnsymmetriestest},
    {"runownershiptests",MainCmds::runownershiptests},
    {"runoutputtests",MainCmds::runoutputtests},
    {"runsearchtests",MainCmds::runsearchtests},
    {"runsearchtestsv3",MainCmds::runsearchtestsv3},
    {"runsearchtestsv8",MainCmds::runsearchtestsv8},
    {"runsearchtestsv9",MainCmds::runsearchtestsv9},
    {"runselfplayinittests",MainCmds::runselfplayinittests},
    {"runselfplayinitstattests",MainCmds::runselfplayinitstattests},
    {"runsekitrainwritetests",MainCmds::runsekitrainwritetests},
    {"runnnonmanyposestest",MainCmds::runnnonmanyposestest},
    {"runnnbatchingtest",MainCmds::runnnbatchingtest},
    {"runtinynntests",MainCmds::runtinynntests},
    {"runnnevalcanarytests",MainCmds::runnnevalcanarytests},
    {"runonnxmodelfiletests",MainCmds::runonnxmodelfiletests},
    {"runconfigtests",MainCmds::runconfigtests},
    {"samplesgfs",MainCmds::samplesgfs},
    {"dataminesgfs",MainCmds::dataminesgfs},
    {"genbook",MainCmds::genbook},
    {"writebook",MainCmds::writebook},
    {"checkbook",MainCmds::checkbook},
    {"booktoposes",MainCmds::booktoposes},
    {"comparebooks",MainCmds::comparebooks},
    {"findbookbottlenecks",MainCmds::findbookbottlenecks},
    {"mergebookreeval",MainCmds::mergebookreeval},
    {"trystartposes",MainCmds::trystartposes},
    {"viewstartposes",MainCmds::viewstartposes},
    {"checksgfhintpolicy",MainCmds::checksgfhintpolicy},
    {"genposesfromselfplayinit",MainCmds::genposesfromselfplayinit},
    {"writetrainingdata",MainCmds::writetrainingdata},
    {"sampleinitializations",MainCmds::sampleinitializations},
    {"evalrandominits",MainCmds::evalrandominits},
    {"searchentropyanalysis",MainCmds::searchentropyanalysis},
    {"selfplaysurprisedump",MainCmds::selfplaysurprisedump},
    {"runbeginsearchspeedtest",MainCmds::runbeginsearchspeedtest},
    {"runownershipspeedtest",MainCmds::runownershipspeedtest},
    {"runsleeptest",MainCmds::runsleeptest},
    {"printclockinfo",MainCmds::printclockinfo},
  };

  if(subcommand == "sandbox")
    return MainCmds::sandbox();
  if(subcommand == "version") {
    cout << Version::getKataGoVersionFullInfo() << std::flush;
    return 0;
  }
  vector<string> subArgs(args.begin()+1,args.end());
  if(subcommand == "genconfig")
    return MainCmds::genconfig(subArgs,args[0]);
  for(const auto& cmd: commands) {
    if(subcommand == cmd.name)
      return cmd.run(subArgs);
  }
  cout << "Unknown subcommand: " << subcommand << endl;
  printHelp(args);
  return 1;
}

int main(int argc, const char* const* argv) {
  vector<string> args = MainArgs::getCommandLineArgsUTF8(argc,argv);
  MainArgs::makeCoutAndCerrAcceptUTF8();

  if(args.size() < 2) {
    printHelp(args);
    return 0;
  }
  string cmdArg = string(args[1]);
  if(cmdArg == "-h" || cmdArg == "--h" || cmdArg == "-help" || cmdArg == "--help" || cmdArg == "help") {
    printHelp(args);
    return 0;
  }

  try {
    return handleSubcommand(cmdArg,args);
  }
  catch(TCLAP::ArgException& e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }
#if defined(OS_IS_WINDOWS)
  // Uncaught exceptions reaching the top level are normally silent on Windows.
  catch(const std::exception& e) {
    cerr << "Uncaught exception: " << e.what() << endl;
    return 1;
  }
  catch(...) {
    cerr << "Uncaught exception that is not a std::exception... exiting due to unknown error" << endl;
    return 1;
  }
#endif
}


string Version::getKataGoVersion() {
  return string("1.19.0");
}

string Version::getKataGoVersionForHelp() {
  return string("KataGo v1.19.0");
}

int Version::parseVersionNumberForTrainingData(const string& version) {
  vector<string> pieces = Global::split(version,'.');
  int major, minor, patch;
  if(pieces.size() != 3 ||
     !Global::tryStringToInt(pieces[0],major) || !Global::tryStringToInt(pieces[1],minor) || !Global::tryStringToInt(pieces[2],patch) ||
     major < 0 || minor < 0 || minor >= 100 || patch < 0 || patch >= 100)
    throw StringError("Could not parse KataGo version for training data: " + version);
  return major * 10000 + minor * 100 + patch;
}

int Version::getKataGoVersionNumberForTrainingData() {
  static const int versionNumber = Version::parseVersionNumberForTrainingData(Version::getKataGoVersion());
  return versionNumber;
}

//Codes are permanent once released: never reuse or renumber one, only add new ones.
int Version::getBackendCodeForTrainingData() {
#if defined(USE_CUDA_BACKEND)
  return 1;
#elif defined(USE_TENSORRT_BACKEND)
  return 2;
#elif defined(USE_ROCM_BACKEND)
  return 3;
#elif defined(USE_METAL_BACKEND)
  return 4;
#elif defined(USE_OPENCL_BACKEND)
  return 5;
#elif defined(USE_EIGEN_BACKEND)
  return 6;
#elif defined(USE_ONNX_BACKEND)
  return 7;
#elif defined(USE_DUMMY_BACKEND)
  return 8;
#else
  #error "No training data backend code for this backend, add one to Version::getBackendCodeForTrainingData"
#endif
}

string Version::getKataGoVersionFullInfo() {
  ostringstream out;
  out << Version::getKataGoVersionForHelp() << endl;
  out << "Git revision: " << Version::getGitRevision() << endl;
  out << "Compile Time: " << __DATE__ << " " << __TIME__ << endl;
#if defined(USE_CUDA_BACKEND)
  out << "Using CUDA backend" << endl;
#if defined(CUDA_TARGET_VERSION)
#define STRINGIFY(x) #x
#define STRINGIFY2(x) STRINGIFY(x)
  out << "Compiled with CUDA version " << STRINGIFY2(CUDA_TARGET_VERSION) << endl;
#endif
#elif defined(USE_TENSORRT_BACKEND)
  out << "Using TensorRT backend" << endl;
#elif defined(USE_METAL_BACKEND)
  out << "Using Metal backend" << endl;
#elif defined(USE_OPENCL_BACKEND)
  out << "Using OpenCL backend" << endl;
#elif defined(USE_ROCM_BACKEND)
  out << "Using ROCm backend" << endl;
#if defined(HIP_VERSION_MAJOR) && defined(HIP_VERSION_MINOR) && defined(HIP_VERSION_PATCH)
  out << "Compiled with HIP version " << HIP_VERSION_MAJOR << "." << HIP_VERSION_MINOR << "." << HIP_VERSION_PATCH << endl;
#endif
#elif defined(USE_EIGEN_BACKEND)
  out << "Using Eigen(CPU) backend" << endl;
#elif defined(USE_ONNX_BACKEND)
  out << "Using ONNX Runtime backend" << endl;
#else
  out << "Using dummy backend" << endl;
#endif

#if defined(USE_AVX2)
  out << "Compiled with AVX2 and FMA instructions" << endl;
#endif
#if defined(COMPILE_MAX_BOARD_LEN)
  out << "Compiled to allow boards of size up to " << COMPILE_MAX_BOARD_LEN << endl;
#endif
#if defined(CACHE_TENSORRT_PLAN) && defined(USE_TENSORRT_BACKEND)
  out << "Compiled with TensorRT plan cache" << endl;
#elif defined(BUILD_DISTRIBUTED)
  out << "Compiled to support contributing to online distributed selfplay" << endl;
#endif

  return out.str();
}

string Version::getGitRevision() {
  return string(GIT_REVISION);
}

string Version::getGitRevisionWithBackend() {
  string s = string(GIT_REVISION);

#if defined(USE_CUDA_BACKEND)
  s += "-cuda";
#elif defined(USE_TENSORRT_BACKEND)
  s += "-trt";
#elif defined(USE_ROCM_BACKEND)
  s += "-rocm";
#elif defined(USE_METAL_BACKEND)
  s += "-metal";
#elif defined(USE_OPENCL_BACKEND)
  s += "-opencl";
#elif defined(USE_EIGEN_BACKEND)
  s += "-eigen";
#elif defined(USE_ONNX_BACKEND)
  s += "-onnx";
#else
  s += "-dummy";
#endif
  return s;
}
