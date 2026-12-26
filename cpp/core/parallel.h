
#ifndef CORE_PARALLEL_H_
#define CORE_PARALLEL_H_

#include "../core/global.h"
#include "../core/multithread.h"
#include "../core/logger.h"

namespace Parallel {

  // Invoke work once per thread and propagate exceptions after joining.
  void runThreads(int count, const std::function<void(int)>& work);

  void iterRange(int numThreads, size_t size, const std::function<void(int, size_t)>& f);
  void iterRange(int numThreads, size_t size, Logger& logger, const std::function<void(int, size_t)>& f);

}

#endif // CORE_PARALLEL_H_
