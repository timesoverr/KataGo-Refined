#ifndef COMMANDLINE_H_
#define COMMANDLINE_H_

#include <functional>
#include <memory>
#include "../core/config_parser.h"

#define TCLAP_NAMESTARTSTRING "-" //Use single dashes for all flags
#include <tclap/CmdLine.h>

class KataHelpOutput;
class Logger;

class KataGoCommandLine : public TCLAP::CmdLine
{
  std::unique_ptr<TCLAP::ValueArg<std::string>> modelFileArg;
  std::unique_ptr<TCLAP::ValueArg<std::string>> humanModelFileArg;
  std::unique_ptr<TCLAP::MultiArg<std::string>> configFileArg;
  std::unique_ptr<TCLAP::MultiArg<std::string>> overrideConfigArg;
  std::string defaultConfigFileName;
  int numBuiltInArgs;
  std::unique_ptr<KataHelpOutput> helpOutput;

  public:
  KataGoCommandLine(const std::string& message);
  ~KataGoCommandLine();

  static std::string defaultGtpConfigFileName();

  void parseArgs(const std::vector<std::string>& args);

  // Declare an option and its destination together, in help order. The
  // destination must outlive parseArgs, which assigns it after TCLAP succeeds.
  template<class T, class Default>
  void bindValue(T& dest, const std::string& key, const std::string& help, bool required,
                 const Default& initial, const std::string& type) {
    bindOption(dest,std::make_shared<TCLAP::ValueArg<T>>("",key,help,required,initial,type));
  }
  void bindSwitch(bool& dest, const std::string& key, const std::string& help, bool initial = false);
  void bindStrings(std::vector<std::string>& dest, const std::string& key, const std::string& help,
                   bool required, const std::string& type);

  //Args added AFTER calling this will only show up in the long help output, and not the short usage line.
  void setShortUsageArgLimit();

  void addModelFileArg();
  void addHumanModelFileArg();
  //Empty string indicates no default or no example
  void addConfigFileArg(const std::string& defaultConfigFileName, const std::string& exampleConfigFile);
  void addConfigFileArg(const std::string& defaultConfigFileName, const std::string& exampleConfigFile, bool required);
  void addOverrideConfigArg();

  void logOverrides(Logger& logger) const;
  //Log the command line arguments, quoting any argument that contains whitespace.
  static void logCommandLine(Logger& logger, const std::vector<std::string>& args);

  //The non-empty -override-config arguments, in the order given.
  std::vector<std::string> getOverrideConfigArgs() const;
  //Write -override-config arguments to a file, one per line. Applying the file with applyOverrideConfigArgsFile
  //to a config loaded from the same config files reproduces the config that was used.
  static void writeOverrideConfigArgsFile(const std::string& path, const std::vector<std::string>& overrideConfigArgs);
  static void applyOverrideConfigArgsFile(ConfigParser& cfg, const std::string& path);

  std::string getModelFile() const;
  bool modelFileIsDefault() const;

  std::string getHumanModelFile() const;

  //cfg must be uninitialized, this will initialize it based on user-provided arguments
  void getConfig(ConfigParser& cfg) const;
  void getConfigAllowEmpty(ConfigParser& cfg) const;

 private:
  // TCLAP stores non-owning pointers. Each callback keeps its option alive.
  std::vector<std::function<void()>> bindings;
  template<class T, class Arg>
  void bindOption(T& dest, const std::shared_ptr<Arg>& arg) {
    add(*arg);
    bindings.emplace_back([&dest,arg]() { dest = arg->getValue(); });
  }

  std::vector<std::string> getConfigFiles() const;
  void maybeApplyOverrideConfigArg(ConfigParser& cfg) const;
  static void applyOverrideConfigArg(ConfigParser& cfg, const std::string& overrideConfig);
};

#endif //COMMANDLINE_H_
