#include "../search/mutexpool.h"

using namespace std;

MutexPool::MutexPool(uint32_t n) : mutexes(n), numMutexes(n) {}
