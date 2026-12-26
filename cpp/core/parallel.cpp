#include "../core/parallel.h"

#include <exception>

// Keep the lifetime of captured state inside the call, even if starting the
// next thread throws. Worker failures are rethrown after every join.
void Parallel::runThreads(int count, const std::function<void(int)>& work) {
  std::vector<std::exception_ptr> failures(count);
  std::vector<std::thread> threads;
  threads.reserve(count);
  {
    Global::CustomScopeGuard join([&]() {
      for(auto& t: threads)
        t.join();
    });
    for(int i = 0; i<count; i++) {
      threads.emplace_back([&,i]() {
        try { work(i); }
        catch(...) { failures[i] = std::current_exception(); }
      });
    }
  }
  for(const auto& error: failures) {
    if(error)
      std::rethrow_exception(error);
  }
}

static void runRange(int count, size_t size, Logger* logger, const std::function<void(int,size_t)>& f) {
  std::atomic<size_t> counter(0);
  Parallel::runThreads(count,[&](int threadIdx) {
    auto loop = [&]() {
      for(;;) {
        const size_t index = counter.fetch_add(1);
        if(index >= size)
          return;
        f(threadIdx,index);
      }
    };
    if(logger != nullptr)
      Logger::logThreadUncaught("parallel iter range loop",logger,loop);
    else
      loop();
  });
}

void Parallel::iterRange(int count, size_t size, const std::function<void(int,size_t)>& f) {
  runRange(count,size,nullptr,f);
}

void Parallel::iterRange(int count, size_t size, Logger& logger, const std::function<void(int,size_t)>& f) {
  runRange(count,size,&logger,f);
}
