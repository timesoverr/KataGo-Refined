#include "../dataio/files.h"

#include "../core/fileutils.h"

#include <ghc/filesystem.hpp>

using namespace std;
namespace gfs = ghc::filesystem;

static const string sgfSuffix = ".sgf";
static const string sgfSuffix2 = ".SGF";
static const string multiSgfSuffix = ".sgfs";
static const string multiSgfSuffix2 = ".SGFS";
static const string posSuffix = "poses.txt";
static bool sgfFilter(const string& name) {
  return Global::isSuffix(name,sgfSuffix) || Global::isSuffix(name,sgfSuffix2);
}
static bool multiSgfFilter(const string& name) {
  return Global::isSuffix(name,multiSgfSuffix) || Global::isSuffix(name,multiSgfSuffix2);
}
static bool posFilter(const string& name) {
  return Global::isSuffix(name,posSuffix);
}

bool FileHelpers::isMultiSgfs(const string& name) {
  return multiSgfFilter(name);
}

void FileHelpers::collectSgfsFromDir(const std::string& dir, std::vector<std::string>& collected) {
  FileUtils::collectFiles(dir, &sgfFilter, collected);
}
void FileHelpers::collectMultiSgfsFromDir(const std::string& dir, std::vector<std::string>& collected) {
  FileUtils::collectFiles(dir, &multiSgfFilter, collected);
}
void FileHelpers::collectPosesFromDir(const std::string& dir, std::vector<std::string>& collected) {
  FileUtils::collectFiles(dir, &posFilter, collected);
}

static void collectPath(
  const string& path, vector<string>& collected, bool (*accept)(const string&), const char* invalidSuffix
) {
  try {
    if(FileUtils::exists(path) && !FileUtils::isDirectory(path)) {
      if(!accept(path)) {
        const string error = invalidSuffix + path;
        cerr << error << endl;
        throw StringError(error);
      }
      collected.push_back(path);
      return;
    }
  }
  catch(const gfs::filesystem_error& e) {
    cerr << "Error recursively collecting files: " << e.what() << endl;
    throw StringError(string("Error recursively collecting files: ") + e.what());
  }
  FileUtils::collectFiles(path,accept,collected);
}

void FileHelpers::collectSgfsFromDirOrFile(const string& path, vector<string>& collected) {
  collectPath(path,collected,sgfFilter,
    "Error collecting sgf files: File does not end in .sgf or .SGF: ");
}
void FileHelpers::collectMultiSgfsFromDirOrFile(const string& path, vector<string>& collected) {
  collectPath(path,collected,multiSgfFilter,
    "Error collecting sgfs files: File does not end in .sgfs or .SGFS: ");
}
void FileHelpers::collectPosesFromDirOrFile(const string& path, vector<string>& collected) {
  collectPath(path,collected,posFilter,
    "Error collecting pos files: File does not end in poses.txt: ");
}

static void collectPaths(
  const vector<string>& paths, vector<string>& collected, void (*collect)(const string&, vector<string>&)
) {
  for(const string& path : paths) {
    const string trimmed = Global::trim(path);
    if(!trimmed.empty())
      collect(FileUtils::exists(path) ? path : trimmed,collected);
  }
}

void FileHelpers::collectSgfsFromDirs(const vector<string>& paths, vector<string>& collected) {
  collectPaths(paths,collected,collectSgfsFromDir);
}
void FileHelpers::collectMultiSgfsFromDirs(const vector<string>& paths, vector<string>& collected) {
  collectPaths(paths,collected,collectMultiSgfsFromDir);
}
void FileHelpers::collectPosesFromDirs(const vector<string>& paths, vector<string>& collected) {
  collectPaths(paths,collected,collectPosesFromDir);
}

void FileHelpers::collectSgfsFromDirsOrFiles(const vector<string>& paths, vector<string>& collected) {
  collectPaths(paths,collected,collectSgfsFromDirOrFile);
}
void FileHelpers::collectMultiSgfsFromDirsOrFiles(const vector<string>& paths, vector<string>& collected) {
  collectPaths(paths,collected,collectMultiSgfsFromDirOrFile);
}
void FileHelpers::collectPosesFromDirsOrFiles(const vector<string>& paths, vector<string>& collected) {
  collectPaths(paths,collected,collectPosesFromDirOrFile);
}

void FileHelpers::sortNewestToOldest(std::vector<std::string>& files) {
  vector<std::pair<string, gfs::file_time_type>> filesWithTime;
  filesWithTime.reserve(files.size());
  for(size_t i = 0; i<files.size(); i++)
    filesWithTime.emplace_back(files[i], gfs::last_write_time(gfs::u8path(files[i])));

  std::sort(
    filesWithTime.begin(),
    filesWithTime.end(),
    [](const std::pair<string, gfs::file_time_type>& a, const std::pair<string, gfs::file_time_type>& b) -> bool {
      return a.second > b.second;
    }
  );

  for(size_t i = 0; i<files.size(); i++)
    files[i] = filesWithTime[i].first;
}
