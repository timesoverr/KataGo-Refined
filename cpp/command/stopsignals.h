#ifndef COMMAND_STOPSIGNALS_H_
#define COMMAND_STOPSIGNALS_H_

#include <atomic>
#include <csignal>

// Per-command state: a normal stop and an interrupt have distinct exit messages.
namespace {
  std::atomic<bool> sigReceived{false};
  std::atomic<bool> shouldStop{false};

  void handleStopSignal(int signal) {
    if(signal == SIGINT || signal == SIGTERM) {
      sigReceived.store(true);
      shouldStop.store(true);
    }
  }

  void installStopSignals() {
    std::signal(SIGINT,handleStopSignal);
    std::signal(SIGTERM,handleStopSignal);
  }
}
#endif
