#include "../program/selfplaymanager.h"

#include "../core/test.h"

using namespace std;

SelfplayManager::ModelData::ModelData(
  const string& name, NNEvaluator* neval, int maxDQueueSize,
  TrainingDataWriter* tdWriter, ofstream* sOut,
  double initialTime,
  bool hasDataLoop
)
  :modelName(name),
   nnEval(neval),
   lastReleaseTime(initialTime),
   hasDataWriteLoop(hasDataLoop),
   finishedGameQueue(maxDQueueSize),
   tdataWriter(tdWriter),
   sgfOut(sOut)
{
}

SelfplayManager::ModelData::~ModelData() {
  delete nnEval;
  delete tdataWriter;
  delete sgfOut;
}

//------------------------------------------------------------------------------------

SelfplayManager::SelfplayManager(
  int maxDQueueSize,
  Logger* lg,
  int64_t logEvery,
  bool autoCleanup
)
  :maxDataQueueSize(maxDQueueSize),
   logger(lg),
   logGamesEvery(logEvery),
   autoCleanupAllButLatestIfUnused(autoCleanup)
{
}

SelfplayManager::~SelfplayManager() {
  std::unique_lock<std::mutex> lock(managerMutex);
  for(size_t i = 0; i<modelDatas.size(); i++) {
    //If a client tries to delete this while something is still acquired, there's something wrong.
    testAssert(modelDatas[i]->acquireCount == 0);
    //Trigger data writing loop to quit once it reaches end of its queue
    modelDatas[i]->finishedGameQueue.setReadOnly();
    totalNumRowsProcessed += modelDatas[i]->nnEval->numRowsProcessed();
    //Data write loop is responsible for deleting ModelData, if it exists
    if(!modelDatas[i]->hasDataWriteLoop)
      delete modelDatas[i];
  }
  modelDatas.clear();
  while(numDataWriteLoopsActive > 0) {
    dataWriteLoopsAreDone.wait(lock);
  }
}

uint64_t SelfplayManager::getTotalNumRowsProcessed() const {
  std::lock_guard<std::mutex> lock(managerMutex);
  uint64_t total = totalNumRowsProcessed;
  for(size_t i = 0; i<modelDatas.size(); i++) {
    total += modelDatas[i]->nnEval->numRowsProcessed();
  }
  return total;
}


static void dataWriteLoop(SelfplayManager* manager, SelfplayManager::ModelData* modelData) {
  manager->runDataWriteLoop(modelData);
}

void SelfplayManager::maybeAutoCleanupAlreadyLocked() {
  if(autoCleanupAllButLatestIfUnused && modelDatas.size() > 0) {
    for(size_t i = 0; i<modelDatas.size()-1; i++) {
      if(ModelData* foundData = modelDatas[i]; foundData->acquireCount <= 0) {
        testAssert(foundData->acquireCount == 0);
        //Trigger data writing loop to quit once it reaches end of its queue
        foundData->finishedGameQueue.setReadOnly();
        totalNumRowsProcessed += foundData->nnEval->numRowsProcessed();
        //Data write loop is responsible for deleting ModelData, if it exists
        if(!foundData->hasDataWriteLoop)
          delete foundData;
        modelDatas.erase(modelDatas.begin()+i);
        i--;
      }
    }
  }
}


void SelfplayManager::cleanupUnusedModelsOlderThan(double seconds) {
  std::vector<ModelData*> toDelete;
  {
    std::lock_guard<std::mutex> lock(managerMutex);
    double now = timer.getSeconds();
    for(size_t i = 0; i<modelDatas.size(); i++) {
      ModelData* foundData = modelDatas[i];
      if(foundData->acquireCount <= 0 && now - foundData->lastReleaseTime > seconds) {
        testAssert(foundData->acquireCount == 0);
        logger->write("Unloading network that hasn't been used in a while: " + foundData->modelName);
        //Trigger data writing loop to quit once it reaches end of its queue
        foundData->finishedGameQueue.setReadOnly();
        totalNumRowsProcessed += foundData->nnEval->numRowsProcessed();
        //Data write loop is responsible for deleting ModelData, if it exists
        if(!foundData->hasDataWriteLoop)
          toDelete.push_back(foundData);
        modelDatas.erase(modelDatas.begin()+i);
        i--;
      }
    }
  }
  //Delete after releasing the lock. Deleting a neural net evaluator can take many seconds while
  //other evaluators keep the GPU busy, and other threads should not block on the manager meanwhile.
  for(ModelData* modelData: toDelete)
    delete modelData;
}

void SelfplayManager::clearUnusedModelCaches() {
  std::lock_guard<std::mutex> lock(managerMutex);
  for(size_t i = 0; i<modelDatas.size(); i++) {
    if(ModelData* foundData = modelDatas[i]; foundData->acquireCount <= 0) {
      foundData->nnEval->clearCache();
    }
  }
}


SelfplayManager::ModelData* SelfplayManager::findAlreadyLocked(const string& name) const {
  for(ModelData* model : modelDatas)
    if(model->modelName == name)
      return model;
  return nullptr;
}

SelfplayManager::ModelData* SelfplayManager::findAlreadyLocked(NNEvaluator* evaluator) const {
  for(ModelData* model : modelDatas)
    if(model->nnEval == evaluator)
      return model;
  return nullptr;
}

void SelfplayManager::loadModelAndStartDataWriting(NNEvaluator* nnEval, TrainingDataWriter* writer, ofstream* out) {
  loadModel(nnEval,writer,out,/*startWriter=*/true);
}

void SelfplayManager::loadModelNoDataWritingLoop(NNEvaluator* nnEval, TrainingDataWriter* writer, ofstream* out) {
  loadModel(nnEval,writer,out,/*startWriter=*/false);
}

void SelfplayManager::loadModel(NNEvaluator* nnEval, TrainingDataWriter* writer, ofstream* out, bool startWriter) {
  const string name = nnEval->getModelName();
  std::lock_guard<std::mutex> lock(managerMutex);
  if(findAlreadyLocked(name))
    throw StringError("SelfplayManager::loadModelAndStartDataWriting: Duplicate model name: " + name);

  ModelData* model = new ModelData(name,nnEval,maxDataQueueSize,writer,out,timer.getSeconds(),startWriter);
  modelDatas.push_back(model);
  if(startWriter) {
    numDataWriteLoopsActive++;
    std::thread(dataWriteLoop,this,model).detach();
  }
  maybeAutoCleanupAlreadyLocked();
}

size_t SelfplayManager::numModels() const {
  std::lock_guard<std::mutex> lock(managerMutex);
  return modelDatas.size();
}

vector<string> SelfplayManager::modelNames() const {
  std::lock_guard<std::mutex> lock(managerMutex);
  vector<string> names;
  names.reserve(modelDatas.size());
  for(size_t i = 0; i<modelDatas.size(); i++)
    names.push_back(modelDatas[i]->modelName);
  return names;
}

string SelfplayManager::getLatestModelName() const {
  std::lock_guard<std::mutex> lock(managerMutex);
  StringError::raiseIf(modelDatas.size() <= 0, "SelfplayManager::getLatestModelName: no models loaded");
  return modelDatas.back()->modelName;
}

bool SelfplayManager::hasModel(const std::string& modelName) const {
  std::lock_guard<std::mutex> lock(managerMutex);
  return findAlreadyLocked(modelName) != nullptr;
}

bool SelfplayManager::makeLatestIfLoaded(const std::string& modelName) {
  std::lock_guard<std::mutex> lock(managerMutex);
  for(size_t i = 0; i<modelDatas.size(); i++) {
    if(modelDatas[i]->modelName == modelName) {
      ModelData* foundData = modelDatas[i];
      modelDatas.erase(modelDatas.begin()+i);
      modelDatas.push_back(foundData);
      maybeAutoCleanupAlreadyLocked();
      return true;
    }
  }
  return false;
}

NNEvaluator* SelfplayManager::acquireModelAlreadyLocked(ModelData* foundData) {
  foundData->acquireCount += 1;
  return foundData->nnEval;
}
void SelfplayManager::releaseAlreadyLocked(ModelData* foundData) {
  if(foundData == nullptr)
    return;
  foundData->lastReleaseTime = timer.getSeconds();
  foundData->acquireCount -= 1;
  maybeAutoCleanupAlreadyLocked();
}

NNEvaluator* SelfplayManager::acquireModel(const string& modelName) {
  std::lock_guard<std::mutex> lock(managerMutex);
  ModelData* foundData = findAlreadyLocked(modelName);
  return foundData != nullptr ? acquireModelAlreadyLocked(foundData) : nullptr;
}

NNEvaluator* SelfplayManager::acquireLatest() {
  std::lock_guard<std::mutex> lock(managerMutex);
  return modelDatas.empty() ? nullptr : acquireModelAlreadyLocked(modelDatas.back());
}

void SelfplayManager::release(const string& modelName) {
  std::lock_guard<std::mutex> lock(managerMutex);
  ModelData* foundData = findAlreadyLocked(modelName);
  releaseAlreadyLocked(foundData);
}

void SelfplayManager::release(NNEvaluator* nnEval) {
  std::lock_guard<std::mutex> lock(managerMutex);
  ModelData* foundData = findAlreadyLocked(nnEval);
  releaseAlreadyLocked(foundData);
}

void SelfplayManager::countOneGameStarted(NNEvaluator* nnEval) {
  std::unique_lock<std::mutex> lock(managerMutex);
  ModelData* foundData = findAlreadyLocked(nnEval);
  if(foundData == NULL)
    throw StringError("SelfplayManager::countOneGameStarted: could not find model. Possible bug - client did not acquire model?");

  foundData->gameStartedCount += 1;
  int64_t gameStartedCount = foundData->gameStartedCount;
  lock.unlock();

  if(logger != NULL && gameStartedCount % logGamesEvery == 0) {
    logger->write("Started " + Global::int64ToString(gameStartedCount) + " games with " + nnEval->getModelName());
  }
  int64_t logNNEvery = logGamesEvery*100 > 1000 ? logGamesEvery*100 : 1000;
  if(logger != NULL && gameStartedCount % logNNEvery == 0) {
    logger->write(nnEval->getModelFileName());
    logger->write("Games finished: " + Global::int64ToString(foundData->gamesFinishedCount.load(std::memory_order_relaxed)));
    logger->write("Moves played: " + Global::int64ToString(foundData->movesPlayedCount.load(std::memory_order_relaxed)));
    if(foundData->tdataWriter != NULL)
      logger->write("Data rows: " + Global::int64ToString(foundData->tdataWriter->numRowsWritten()));
    logger->write("NN rows: " + Global::int64ToString(nnEval->numRowsProcessed()));
    logger->write("NN batches: " + Global::int64ToString(nnEval->numBatchesProcessed()));
    logger->write("NN avg batch size: " + Global::doubleToString(nnEval->averageProcessedBatchSize()));
    logger->write("NN cache hits: " + Global::int64ToString((int64_t)nnEval->numCacheHits()));
  }
}

void SelfplayManager::enqueueDataToWrite(const string& modelName, FinishedGameData* gameData) {
  std::unique_lock<std::mutex> lock(managerMutex);
  ModelData* foundData = findAlreadyLocked(modelName);
  if(foundData == NULL)
    throw StringError("SelfplayManager::enqueueDataToWrite: could not find model. Possible bug - client did not acquire model?");
  testAssert(foundData->hasDataWriteLoop == true);

  //In case it takes a while to push the game on, drop the lock. We're guaranteed as a precondition that
  //the caller has acquired the model as well, so it won't be cleaned up underneath us.
  lock.unlock();
  foundData->finishedGameQueue.waitPush(gameData);
}

void SelfplayManager::enqueueDataToWrite(NNEvaluator* nnEval, FinishedGameData* gameData) {
  std::unique_lock<std::mutex> lock(managerMutex);
  ModelData* foundData = findAlreadyLocked(nnEval);
  if(foundData == NULL)
    throw StringError("SelfplayManager::enqueueDataToWrite: could not find model. Possible bug - client did not acquire model?");

  //In case it takes a while to push the game on, drop the lock. We're guaranteed as a precondition that
  //the caller has acquired the model as well, so it won't be cleaned up underneath us.
  lock.unlock();
  foundData->finishedGameQueue.waitPush(gameData);
}

void SelfplayManager::runDataWriteLoop(ModelData* modelData) {
  Logger::logThreadUncaught("data write loop", logger, [&](){ runDataWriteLoopImpl(modelData); });
}

void SelfplayManager::runDataWriteLoopImpl(ModelData* modelData) {
  if(logger != NULL)
    logger->write("Data write loop starting for neural net: " + modelData->modelName);

  Rand rand;
  while(true) {
    size_t size = modelData->finishedGameQueue.size();
    if(size > maxDataQueueSize / 2 && logger != NULL)
      logger->write(
        "WARNING: Struggling to keep up writing data, " + Global::uint64ToString(size) + " games enqueued out of " +
        Global::intToString(maxDataQueueSize) + " max"
      );

    FinishedGameData* gameData;
    if(!modelData->finishedGameQueue.waitPop(gameData))
      break;

    testAssert(gameData != NULL);

    modelData->tdataWriter->writeGame(*gameData);

    modelData->gamesFinishedCount.fetch_add(1, std::memory_order_relaxed);
    // Moves actually played by search this game (excludes any pre-placed opening/start-position moves).
    testAssert(gameData->startHist.moveHistory.size() <= gameData->endHist.moveHistory.size());
    modelData->movesPlayedCount.fetch_add(
      (int64_t)(gameData->endHist.moveHistory.size() - gameData->startHist.moveHistory.size()),
      std::memory_order_relaxed
    );

    if(modelData->sgfOut != NULL) {
      testAssert(gameData->startHist.moveHistory.size() <= gameData->endHist.moveHistory.size());
      WriteSgf::writeSgf(*modelData->sgfOut,gameData->bName,gameData->wName,gameData->endHist,gameData,false,true);
      (*modelData->sgfOut) << endl;
    }
    delete gameData;
  }

  modelData->tdataWriter->flushIfNonempty();
  if(modelData->sgfOut != NULL)
    modelData->sgfOut->close();

  if(logger != NULL)
    logger->write("Data write loop finishing for neural net: " + modelData->modelName);

  testAssert(modelData->acquireCount == 0);

  string name = modelData->modelName;

  //Lock the manager and do nothing with the lock (except run an assert).
  //The lock is technically necessary for thread-safety - we don't want to delete this modelData until we are
  //absolutely sure that the manager is done removing it from its own tracking in modelDatas, so we lock
  //the manager to make sure that we block until this is the case. While we're at it, we go ahead and assert it too.
  {
    std::lock_guard<std::mutex> lock(managerMutex);
    for(size_t i = 0; i<modelDatas.size(); i++) {
      (void)i;
      testAssert(modelDatas[i] != modelData);
    }
  }

  //Do logging and cleanup while unlocked, so that our freeing and stopping of this neural net doesn't
  //block anyone else
  if(logger != NULL) {
    logger->write("Final cleanup of net: " + modelData->nnEval->getModelFileName());
    logger->write("Final games finished: " + Global::int64ToString(modelData->gamesFinishedCount.load(std::memory_order_relaxed)));
    logger->write("Final moves played: " + Global::int64ToString(modelData->movesPlayedCount.load(std::memory_order_relaxed)));
    logger->write("Final data rows: " + Global::int64ToString(modelData->tdataWriter->numRowsWritten()));
    logger->write("Final NN rows: " + Global::int64ToString(modelData->nnEval->numRowsProcessed()));
    logger->write("Final NN batches: " + Global::int64ToString(modelData->nnEval->numBatchesProcessed()));
    logger->write("Final NN avg batch size: " + Global::doubleToString(modelData->nnEval->averageProcessedBatchSize()));
    logger->write("Final NN cache hits: " + Global::int64ToString((int64_t)modelData->nnEval->numCacheHits()));
  }

  delete modelData;

  if(logger != NULL) {
    logger->write("Data write loop cleaned up and terminating for " + name);
  }

  //Check back in and notify that we're done once done cleaning up.
  std::unique_lock<std::mutex> lock(managerMutex);
  numDataWriteLoopsActive--;
  testAssert(numDataWriteLoopsActive >= 0);
  if(numDataWriteLoopsActive == 0) {
    testAssert(modelDatas.size() == 0);
    dataWriteLoopsAreDone.notify_all();
  }
  lock.unlock();
}

void SelfplayManager::withDataWriters(
  NNEvaluator* nnEval,
  const std::function<void(TrainingDataWriter* tdataWriter, std::ofstream* sgfOut)>& f
) {
  std::lock_guard<std::mutex> lock(managerMutex);
  ModelData* foundData = findAlreadyLocked(nnEval);
  if(foundData == NULL)
    throw StringError("SelfplayManager::withDataWriters: could not find model. Possible bug - client did not acquire model?");
  testAssert(foundData->hasDataWriteLoop == false);

  f(foundData->tdataWriter, foundData->sgfOut);
}
