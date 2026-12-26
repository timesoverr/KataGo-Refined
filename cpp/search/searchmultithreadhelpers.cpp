#include "../search/search.h"

#include "../search/searchnode.h"

//------------------------
#include "../core/using.h"
//------------------------

static void threadTaskLoop(Search* search, int threadIdx) {
  while(true) {
    std::function<void(int)>* task;
    if(!(search->threadTasks[threadIdx-1].waitPop(task)))
      return;

    try {
      (*task)(threadIdx);
      //Don't delete task, the convention is tasks are owned by the joining thread
    }
    catch(const std::exception& e) {
      search->logger->write(string("ERROR: Search thread failed: ") + e.what());
      search->threadTasksRemaining->add(-1);
      throw;
    }
    catch(const string& e) {
      search->logger->write("ERROR: Search thread failed: " + e);
      search->threadTasksRemaining->add(-1);
      throw;
    }
    catch(...) {
      search->logger->write("ERROR: Search thread failed with unexpected throw");
      search->threadTasksRemaining->add(-1);
      throw;
    }
    search->threadTasksRemaining->add(-1);
  }
}

int Search::numAdditionalThreadsToUseForTasks() const {
  return searchParams.numThreads-1;
}

void Search::spawnThreadsIfNeeded() {
  int desiredNumAdditionalThreads = numAdditionalThreadsToUseForTasks();
  if(numThreadsSpawned >= desiredNumAdditionalThreads)
    return;
  killThreads();
  threadTasks = new ThreadSafeQueue<std::function<void(int)>*>[desiredNumAdditionalThreads];
  threadTasksRemaining = new ThreadSafeCounter();
  threads = new std::thread[desiredNumAdditionalThreads];
  for(int i = 0; i<desiredNumAdditionalThreads; i++)
    threads[i] = std::thread(threadTaskLoop,this,i+1);
  numThreadsSpawned = desiredNumAdditionalThreads;
}

void Search::killThreads() {
  if(numThreadsSpawned <= 0)
    return;
  for(int i = 0; i<numThreadsSpawned; i++)
    threadTasks[i].close();
  for(int i = 0; i<numThreadsSpawned; i++)
    threads[i].join();
  delete[] threadTasks;
  delete threadTasksRemaining;
  delete[] threads;
  threadTasks = NULL;
  threadTasksRemaining = NULL;
  threads = NULL;
  numThreadsSpawned = 0;
}

void Search::respawnThreads() {
  killThreads();
  spawnThreadsIfNeeded();
}

void Search::performTaskWithThreads(std::function<void(int)>* task, int capThreads) {
  spawnThreadsIfNeeded();
  int numAdditionalThreadsToUse = std::min(capThreads-1, numAdditionalThreadsToUseForTasks());
  if(numAdditionalThreadsToUse <= 0) {
    (*task)(0);
  }
  else {
    testAssert(numAdditionalThreadsToUse <= numThreadsSpawned);
    threadTasksRemaining->add(numAdditionalThreadsToUse);
    for(int i = 0; i<numAdditionalThreadsToUse; i++)
      threadTasks[i].forcePush(task);
    (*task)(0);
    threadTasksRemaining->waitUntilZero();
  }
}


static void maybeAppendShuffledIntRange(int cap, PCG32* rand, std::vector<int>& randBuf) {
  if(rand != NULL) {
    size_t randBufStart = randBuf.size();
    for(int i = 0; i<cap; i++)
      randBuf.push_back(i);
    for(int i = 1; i<cap; i++) {
      int r = (int)(rand->nextUInt() % (uint32_t)(i+1));
      std::swap(randBuf[randBufStart+i],randBuf[randBufStart+r]);
    }
  }
}

// No other task may mutate the tree during the walk. In postorder a callback
// may modify its completed subtree. In any-order it owns only its node.
// nodeAge marks exactly the visited nodes after all workers finish.
template<bool postOrder>
void Search::walkNodes(const vector<SearchNode*>& roots, std::function<void(SearchNode*,int)>* f) {
  searchNodeAge += 1;
  // Thread zero traverses in index order. Give each other thread its own RNG
  // to reduce contention, drawing the seeds in exactly the same order.
  const int extra = numAdditionalThreadsToUseForTasks();
  std::vector<std::unique_ptr<PCG32>> rands(extra + 1);
  for(int i = 1; i <= extra; i++)
    rands[i] = std::make_unique<PCG32>(nonSearchRand.nextUInt64());

  std::function<void(int)> task = [&](int threadIdx) {
    assert(threadIdx >= 0 && threadIdx < rands.size());
    PCG32* rand = rands[threadIdx].get();
    std::unordered_set<SearchNode*> ancestors;
    std::vector<int> order;

    auto visit = [&](auto& self, SearchNode* node) -> void {
      if(node->nodeAge.load(std::memory_order_acquire) == searchNodeAge || ancestors.count(node))
        return;

      SearchNodeChildrenReference children = node->getChildren();
      const int count = children.iterateAndCountChildren();
      if(count > 0) {
        const size_t start = order.size();
        maybeAppendShuffledIntRange(count,rand,order);
        ancestors.insert(node);
        for(int i = 0; i < count; i++) {
          const int index = rand ? order[start+i] : i;
          self(self,children[index].getIfAllocated());
        }
        order.resize(start);
        ancestors.erase(node);
      }

      if constexpr(postOrder) {
        // Only publish completion after the callback, while holding the node lock.
        std::lock_guard<std::mutex> lock(mutexPool->getMutex(node->mutexIdx));
        if(node->nodeAge.load(std::memory_order_acquire) == searchNodeAge)
          return;
        if(f)
          (*f)(node,threadIdx);
        node->nodeAge.store(searchNodeAge,std::memory_order_release);
      }
      else {
        // Here an atomic claim alone is sufficient. No completion order is promised.
        if(node->nodeAge.exchange(searchNodeAge,std::memory_order_acq_rel) != searchNodeAge && f)
          (*f)(node,threadIdx);
      }
    };
    maybeAppendShuffledIntRange((int)roots.size(),rand,order);
    for(size_t i = 0; i < roots.size(); i++)
      visit(visit,roots[rand ? (size_t)order[i] : i]);
  };
  performTaskWithThreads(&task,0x3fffFFFF);
}

void Search::applyRecursivelyPostOrderMulithreaded(const vector<SearchNode*>& nodes, std::function<void(SearchNode*,int)>* f) {
  walkNodes<true>(nodes,f);
}

void Search::applyRecursivelyAnyOrderMulithreaded(const vector<SearchNode*>& nodes, std::function<void(SearchNode*,int)>* f) {
  walkNodes<false>(nodes,f);
}

//Mainly for testing
std::vector<SearchNode*> Search::enumerateTreePostOrder() {
  std::atomic<int64_t> sizeCounter(0);
  std::function<void(SearchNode*,int)> f = [&](SearchNode* node, int threadIdx) noexcept {
    (void)node;
    (void)threadIdx;
    sizeCounter.fetch_add(1,std::memory_order_relaxed);
  };
  applyRecursivelyPostOrderMulithreaded({rootNode},&f);

  int64_t size = sizeCounter.load(std::memory_order_relaxed);
  std::vector<SearchNode*> nodes(size,NULL);
  std::atomic<int64_t> indexCounter(0);
  std::function<void(SearchNode*,int)> g = [&](SearchNode* node, int threadIdx) noexcept {
    (void)threadIdx;
    int64_t index = indexCounter.fetch_add(1,std::memory_order_relaxed);
    assert(index >= 0 && index < size);
    nodes[index] = node;
  };
  applyRecursivelyPostOrderMulithreaded({rootNode},&g);
  assert(indexCounter.load(std::memory_order_relaxed) == size);
  return nodes;
}
