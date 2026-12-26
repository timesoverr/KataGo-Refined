#ifndef SEARCH_MUTEXPOOL_H_
#define SEARCH_MUTEXPOOL_H_

#include "../core/global.h"
#include "../core/hash.h"
#include "../core/multithread.h"

class MutexPool {
  std::vector<std::mutex> mutexes;
  uint32_t numMutexes;

 public:
  MutexPool(uint32_t n);
  MutexPool(const MutexPool&) = delete;
  MutexPool& operator=(const MutexPool&) = delete;

  uint32_t getNumMutexes() const { return numMutexes; }
  std::mutex& getMutex(uint32_t idx) { return mutexes[idx]; }

  // Convenience methods that will automatically mod by numMutexes.
  std::mutex& getMutexWithModulo(uint32_t idx) { return mutexes[idx % numMutexes]; }
  std::mutex& getMutexWithModulo(uint64_t idx) { return mutexes[idx % numMutexes]; }
  std::mutex& getMutexWithModulo(Hash128 hash) { return mutexes[hash.hash0 % numMutexes]; }
};

#endif  // SEARCH_MUTEXPOOL_H_
