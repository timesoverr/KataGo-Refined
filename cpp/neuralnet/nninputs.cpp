#include "../neuralnet/nninputs.h"
#include "../neuralnet/modelversion.h"

#include "../core/test.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <optional>

using namespace std;

//-----------------------------------------------------------------------------------------------------------
//-----------------------------------------------------------------------------------------------------------

const Hash128 MiscNNInputParams::ZOBRIST_CONSERVATIVE_PASS =
  Hash128(0x0c2b96f4b8ae2da9ULL, 0x5a14dee208fec0edULL);
const Hash128 MiscNNInputParams::ZOBRIST_FRIENDLY_PASS =
  Hash128(0xe750505a66f7c5c2ULL, 0x7a83139bf632d6c4ULL);
const Hash128 MiscNNInputParams::ZOBRIST_PASSING_HACKS =
  Hash128(0x9c89f4fd3ce5a92cULL, 0x268c9aff79c64d00ULL);
const Hash128 MiscNNInputParams::ZOBRIST_PLAYOUT_DOUBLINGS =
  Hash128(0xa5e6114d380bfc1dULL, 0x4160557f1222f4adULL);
const Hash128 MiscNNInputParams::ZOBRIST_NN_POLICY_TEMP =
  Hash128(0xebcbdfeec6f4334bULL, 0xb85e43ee243b5ad2ULL);
const Hash128 MiscNNInputParams::ZOBRIST_AVOID_MYTDAGGER_HACK =
  Hash128(0x612d22ec402ce054ULL, 0x0db915c49de527aeULL);
const Hash128 MiscNNInputParams::ZOBRIST_POLICY_OPTIMISM =
  Hash128(0x88415c85c2801955ULL, 0x39bdf76b2aaa5eb1ULL);
const Hash128 MiscNNInputParams::ZOBRIST_ZERO_HISTORY =
  Hash128(0x78f02afdd1aa4910ULL, 0xda78d550486fe978ULL);

//-----------------------------------------------------------------------------------------------------------
//-----------------------------------------------------------------------------------------------------------

double ScoreValue::whiteWinsOfWinner(Player winner, double drawEquivalentWinsForWhite) {
  if(winner == P_WHITE)
    return 1.0;
  else if(winner == P_BLACK)
    return 0.0;

  testAssert(winner == C_EMPTY);
  return drawEquivalentWinsForWhite;
}

static const double twoOverPi = 0.63661977236758134308;
static const double piOverTwo = 1.57079632679489661923;

double ScoreValue::whiteScoreDrawAdjust(double finalWhiteMinusBlackScore, double drawEquivalentWinsForWhite, const BoardHistory& hist) {
  return finalWhiteMinusBlackScore + hist.whiteKomiAdjustmentForDraws(drawEquivalentWinsForWhite);
}

double ScoreValue::whiteScoreValueOfScoreSmooth(
  double finalWhiteMinusBlackScore,
  double center,
  double scale,
  double drawEquivalentWinsForWhite,
  double sqrtBoardArea,
  const BoardHistory& hist)
{
  double adjustedScore = finalWhiteMinusBlackScore + hist.whiteKomiAdjustmentForDraws(drawEquivalentWinsForWhite) - center;
  return atan(adjustedScore / (scale * sqrtBoardArea)) * twoOverPi;
}

double ScoreValue::whiteScoreValueOfScoreSmoothNoDrawAdjust(double finalWhiteMinusBlackScore, double center, double scale, double sqrtBoardArea) {
  double adjustedScore = finalWhiteMinusBlackScore - center;
  return atan(adjustedScore / (scale * sqrtBoardArea)) * twoOverPi;
}

double ScoreValue::whiteDScoreValueDScoreSmoothNoDrawAdjust(double finalWhiteMinusBlackScore, double center, double scale, double sqrtBoardArea) {
  double adjustedScore = finalWhiteMinusBlackScore - center;
  double scaleFactor;
  scaleFactor = scale * sqrtBoardArea;
  return scaleFactor / (scaleFactor * scaleFactor + adjustedScore * adjustedScore) * twoOverPi;
}

static double inverse_atan(double x) {
  if(x >= piOverTwo - 1e-6) return 1e6;
  return x <= -piOverTwo + 1e-6 ? -1e6 : tan(x);
}

double ScoreValue::approxWhiteScoreOfScoreValueSmooth(double scoreValue, double center, double scale, double sqrtBoardArea) {
  testAssert(scoreValue >= -1 && scoreValue <= 1);
  double scoreUnscaled = inverse_atan(scoreValue * piOverTwo);
  return scoreUnscaled * (scale * sqrtBoardArea) + center;
}

double ScoreValue::whiteScoreMeanSqOfScoreGridded(double finalWhiteMinusBlackScore, double drawEquivalentWinsForWhite) {
  testAssert((int)(finalWhiteMinusBlackScore * 2) == finalWhiteMinusBlackScore * 2);
  if(!(((int)finalWhiteMinusBlackScore == finalWhiteMinusBlackScore)))
    return finalWhiteMinusBlackScore * finalWhiteMinusBlackScore;

  double lower = finalWhiteMinusBlackScore - 0.5;
  double upper = finalWhiteMinusBlackScore + 0.5;
  double lowerSq = lower * lower;
  double upperSq = upper * upper;

  return lowerSq + (upperSq - lowerSq) * drawEquivalentWinsForWhite;
}


static bool scoreValueTablesInitialized = false;
static double* expectedSVTable = NULL;
static const int svTableAssumedBSize = NNPos::MAX_BOARD_LEN;
static const int svTableMeanRadius = svTableAssumedBSize*svTableAssumedBSize + NNPos::EXTRA_SCORE_DISTR_RADIUS;
static const int svTableMeanLen = svTableMeanRadius*2;
static const int svTableStdevLen = svTableAssumedBSize*svTableAssumedBSize + NNPos::EXTRA_SCORE_DISTR_RADIUS;

void ScoreValue::freeTables() {
  if(scoreValueTablesInitialized) {
    delete[] expectedSVTable;
    expectedSVTable = NULL;
    scoreValueTablesInitialized = false;
  }
}

void ScoreValue::initTables() {
  testAssert(!scoreValueTablesInitialized);
  expectedSVTable = new double[svTableMeanLen*svTableStdevLen];

  //Precompute normal PDF
  const int stepsPerUnit = 10; //Must be divisible by 2. This is both the number of segments that we divide points into, and that we divide stdevs into
  const int boundStdevs = 5;
  int minStdevSteps = -boundStdevs*stepsPerUnit;
  int maxStdevSteps = boundStdevs*stepsPerUnit;
  double* normalPDF = new double[(maxStdevSteps-minStdevSteps)+1];
  for(int i = minStdevSteps; i <= maxStdevSteps; i++) {
    double xInStdevs = (double)i / stepsPerUnit;
    double w = exp(-0.5 * xInStdevs * xInStdevs);
    normalPDF[i-minStdevSteps] = w;
  }
  //Precompute scorevalue at increments of 1/stepsPerUnit points
  int minSVSteps = - (svTableMeanRadius*stepsPerUnit + stepsPerUnit/2 + boundStdevs * svTableStdevLen * stepsPerUnit);
  int maxSVSteps = -minSVSteps;
  double* svPrecomp = new double[(maxSVSteps-minSVSteps)+1];
  for(int i = minSVSteps; i <= maxSVSteps; i++) {
    double mean = (double)i / stepsPerUnit;
    double sv = whiteScoreValueOfScoreSmoothNoDrawAdjust(mean, 0.0, 1.0, svTableAssumedBSize);
    svPrecomp[i-minSVSteps] = sv;
  }

  //Perform numeric integration
  for(int meanIdx = 0; meanIdx < svTableMeanLen; meanIdx++) {
    int meanSteps = (meanIdx - svTableMeanRadius) * stepsPerUnit - stepsPerUnit/2;
    for(int stdevIdx = 0; stdevIdx < svTableStdevLen; stdevIdx++) {
      double wSum = 0.0;
      double wsvSum = 0.0;
      for(int i = minStdevSteps; i <= maxStdevSteps; i++) {
        int xSteps = meanSteps + stdevIdx * i;
        double w = normalPDF[i-minStdevSteps];
        assert(xSteps >= minSVSteps && xSteps <= maxSVSteps);
        double sv = svPrecomp[xSteps-minSVSteps];
        wSum += w;
        wsvSum += w*sv;
      }
      expectedSVTable[meanIdx*svTableStdevLen + stdevIdx] = wsvSum / wSum;
    }
  }

  delete[] normalPDF;
  delete[] svPrecomp;
  scoreValueTablesInitialized = true;
}

double ScoreValue::expectedWhiteScoreValue(double whiteScoreMean, double whiteScoreStdev, double center, double scale, double sqrtBoardArea) {
  testAssert(scoreValueTablesInitialized);

  double scaleFactor = (double)svTableAssumedBSize / (scale * sqrtBoardArea);

  double meanScaled = (whiteScoreMean - center) * scaleFactor;
  double stdevScaled = whiteScoreStdev * scaleFactor;

  double meanRounded = round(meanScaled);
  double stdevFloored = floor(stdevScaled);
  int meanIdx0 = (int)meanRounded + svTableMeanRadius;
  int stdevIdx0 = (int)stdevFloored;
  int meanIdx1 = meanIdx0+1;
  int stdevIdx1 = stdevIdx0+1;

  if(meanIdx0 < 0) { meanIdx0 = 0; meanIdx1 = 0; }
  if(meanIdx1 >= svTableMeanLen) { meanIdx0 = svTableMeanLen-1; meanIdx1 = svTableMeanLen-1; }
  testAssert(stdevIdx0 >= 0);
  if(stdevIdx1 >= svTableStdevLen) { stdevIdx0 = svTableStdevLen-1; stdevIdx1 = svTableStdevLen-1; }

  double lambdaMean = meanScaled - meanRounded + 0.5;
  double lambdaStdev = stdevScaled - stdevFloored;

  double a00 = expectedSVTable[meanIdx0*svTableStdevLen + stdevIdx0];
  double a01 = expectedSVTable[meanIdx0*svTableStdevLen + stdevIdx1];
  double a10 = expectedSVTable[meanIdx1*svTableStdevLen + stdevIdx0];
  double a11 = expectedSVTable[meanIdx1*svTableStdevLen + stdevIdx1];

  double b0 = a00 + lambdaStdev*(a01-a00);
  double b1 = a10 + lambdaStdev*(a11-a10);
  return b0 + lambdaMean*(b1-b0);
}

double ScoreValue::getScoreStdev(double scoreMean, double scoreMeanSq) {
  double variance = scoreMeanSq - scoreMean * scoreMean;
  return variance <= 0.0 ? 0.0 : sqrt(variance);
}

//-----------------------------------------------------------------------------------------------------------
//-----------------------------------------------------------------------------------------------------------

void NNInputs::fillScoring(
  const Board& board,
  const Color* area,
  bool groupTax,
  float* scoring
) {
  if(!groupTax) {
    std::fill(scoring, scoring + Board::MAX_ARR_SIZE, 0.0f);
    Location::forEachPoint(board.x_size,board.y_size,[&](int, int, Loc loc) {
      Color areaColor = area[loc];
      if(areaColor == P_BLACK)
        scoring[loc] = -1.0f;
      else if(areaColor == P_WHITE)
        scoring[loc] = 1.0f;
      else {
        assert(areaColor == C_EMPTY);
        scoring[loc] = 0;
      }
    });
  }
  else {
    bool visited[Board::MAX_ARR_SIZE];
    Loc queue[Board::MAX_ARR_SIZE];

    std::fill(visited, visited + Board::MAX_ARR_SIZE, false);
    std::fill(scoring, scoring + Board::MAX_ARR_SIZE, 0.0f);
    for(int y = 0; y<board.y_size; y++) {
      for(int x = 0; x<board.x_size; x++) {
        Loc loc = Location::getLoc(x,y,board.x_size);
        if(visited[loc])
          continue;
        Color areaColor = area[loc];
        if(areaColor == P_BLACK || areaColor == P_WHITE) {
          float fullValue = areaColor == P_WHITE ? 1.0f : -1.0f;
          int queueHead = 0;
          int queueTail = 1;
          queue[0] = loc;
          visited[loc] = true;

          //First, count how many empty or opp locations there are
          int territoryCount = 0;
          while(queueHead < queueTail) {
            Loc next = queue[queueHead];
            queueHead++;
            if(board.colors[next] != areaColor)
              territoryCount++;
            //Push adjacent locations on to queue
            for(int i = 0; i<4; i++) {
              if(Loc adj = next + board.adj_offsets[i]; area[adj] == areaColor && !visited[adj]) {
                queue[queueTail] = adj;
                queueTail++;
                visited[adj] = true;
              }
            }
          }

          //Then, actually fill values
          float territoryValue = territoryCount <= 2 ? 0.0f : fullValue * (territoryCount - 2.0f) / territoryCount;
          for(int j = 0; j<queueTail; j++) {
            Loc next = queue[j];
            queueHead++;
            scoring[next] = board.colors[next] != areaColor ? territoryValue : fullValue;
          }
        }
        else {
          assert(areaColor == C_EMPTY);
          scoring[loc] = 0;
        }
      }
    }
  }
}


//-----------------------------------------------------------------------------------------------------------
//-----------------------------------------------------------------------------------------------------------


NNOutput::NNOutput()
  :whiteOwnerMap(nullptr),noisedPolicyProbs(nullptr)
{}

// Scalar network heads are averaged independently in input order. Do not
// include policy optimism here: identical values must be preserved exactly.
static constexpr float NNOutput::* outputFields[] = {
  &NNOutput::whiteWinProb, &NNOutput::whiteLossProb, &NNOutput::whiteNoResultProb,
  &NNOutput::whiteScoreMean, &NNOutput::whiteScoreMeanSq, &NNOutput::whiteLead,
  &NNOutput::varTimeLeft, &NNOutput::shorttermWinlossError, &NNOutput::shorttermScoreError,
};

NNOutput::NNOutput(const NNOutput& other) : NNOutput() {
  *this = other;
}

NNOutput& NNOutput::operator=(const NNOutput& other) {
  if(&other == this)
    return *this;

  // Allocate both optional arrays before releasing either current one. If
  // the second allocation throws, the old output is still fully usable.
  auto clone = [](const float* values, size_t count) {
    unique_ptr<float[]> result;
    if(values != nullptr) {
      result.reset(new float[count]);
      std::memcpy(result.get(),values,count*sizeof(float));
    }
    return result;
  };
  auto owner = clone(other.whiteOwnerMap,(size_t)other.nnXLen*other.nnYLen);
  auto noised = clone(other.noisedPolicyProbs,NNPos::MAX_NN_POLICY_SIZE);
  delete[] whiteOwnerMap;
  delete[] noisedPolicyProbs;
  whiteOwnerMap = owner.release();
  noisedPolicyProbs = noised.release();
  nnXLen = other.nnXLen;
  nnYLen = other.nnYLen;
  nnHash = other.nnHash;
  for(auto field: outputFields)
    this->*field = other.*field;
  std::memcpy(policyProbs,other.policyProbs,sizeof(policyProbs));
  policyOptimismUsed = other.policyOptimismUsed;
  return *this;
}

NNOutput::NNOutput(const vector<shared_ptr<NNOutput>>& others) : NNOutput() {
  testAssert(!others.empty() && others.size() < 1000000 && others.front() != nullptr);
  const auto& first = *others.front();
  const float count = (float)others.size();
  nnHash = first.nnHash;
  nnXLen = first.nnXLen;
  nnYLen = first.nnYLen;

  for(auto field: outputFields)
    this->*field = 0.0f;
  std::fill(std::begin(policyProbs),std::end(policyProbs),0.0f);
  int owners = 0;
  bool sameOptimism = true;
  bool legalityMismatch = false;
  for(size_t i = 0; i<others.size(); i++) {
    const auto& ptr = others[i];
    testAssert(ptr != nullptr && ptr->nnHash == nnHash && ptr->nnXLen == nnXLen && ptr->nnYLen == nnYLen);
    const NNOutput& row = *ptr;
    for(auto field: outputFields)
      this->*field += row.*field;
    if(row.whiteOwnerMap != nullptr) {
      if(owners++ == 0)
        whiteOwnerMap = new float[nnXLen*nnYLen]();
      for(int pos = 0; pos<nnXLen*nnYLen; pos++)
        whiteOwnerMap[pos] += row.whiteOwnerMap[pos];
    }
    for(int pos = 0; pos<NNPos::MAX_NN_POLICY_SIZE; pos++) {
      if(i > 0 && (policyProbs[pos] < 0) != (row.policyProbs[pos] < 0))
        legalityMismatch = true;
      policyProbs[pos] += row.policyProbs[pos];
    }
    if(i > 0 && row.policyOptimismUsed != first.policyOptimismUsed)
      sameOptimism = false;
  }
  for(auto field: outputFields)
    this->*field /= count;
  if(owners > 0) {
    for(int pos = 0; pos<nnXLen*nnYLen; pos++)
      whiteOwnerMap[pos] /= (float)owners;
  }

  // In the event of a hash collision, never average legal and illegal moves.
  if(legalityMismatch)
    std::copy(std::begin(first.policyProbs),std::end(first.policyProbs),policyProbs);
  else {
    for(float& p: policyProbs)
      p /= count;
  }
  policyOptimismUsed = first.policyOptimismUsed;
  if(!sameOptimism) {
    policyOptimismUsed = 0.0f;
    for(const auto& row: others)
      policyOptimismUsed += row->policyOptimismUsed / count;
  }
}

NNOutput::~NNOutput() {
  delete[] whiteOwnerMap;
  delete[] noisedPolicyProbs;
}


void NNOutput::debugPrint(ostream& out, const Board& board) const {
  out << "Win " << Global::strprintf("%.2fc",whiteWinProb*100) << endl;
  out << "Loss " << Global::strprintf("%.2fc",whiteLossProb*100) << endl;
  out << "NoResult " << Global::strprintf("%.2fc",whiteNoResultProb*100) << endl;
  out << "ScoreMean " << Global::strprintf("%.2f",whiteScoreMean) << endl;
  out << "ScoreMeanSq " << Global::strprintf("%.1f",whiteScoreMeanSq) << endl;
  out << "Lead " << Global::strprintf("%.2f",whiteLead) << endl;
  out << "VarTimeLeft " << Global::strprintf("%.1f",varTimeLeft) << endl;
  out << "STWinlossError " << Global::strprintf("%.2fc",shorttermWinlossError*100) << endl;
  out << "STScoreError " << Global::strprintf("%.2f",shorttermScoreError) << endl;
  out << "OptimismUsed " << Global::strprintf("%.2f",policyOptimismUsed) << endl;

  out << "Policy" << endl;
  out << "Pass" << Global::strprintf("%4d ", (int)round(policyProbs[NNPos::getPassPos(nnXLen,nnYLen)] * 1000)) << endl;
  for(int y = 0; y<board.y_size; y++) {
    for(int x = 0; x<board.x_size; x++) {
      int pos = NNPos::xyToPos(x,y,nnXLen);
      float prob = policyProbs[pos];
      if(prob < 0)
        out << "   - ";
      else
        out << Global::strprintf("%4d ", (int)round(prob * 1000));
    }
    out << endl;
  }

  if(whiteOwnerMap != NULL) {
    for(int y = 0; y<board.y_size; y++) {
      for(int x = 0; x<board.x_size; x++) {
        int pos = NNPos::xyToPos(x,y,nnXLen);
        float whiteOwn = whiteOwnerMap[pos];
        out << Global::strprintf("%5d ", (int)round(whiteOwn * 1000));
      }
      out << endl;
    }
    out << endl;
  }
}

//-------------------------------------------------------------------------------------------------------------

static void copyWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int cSize, bool useNHWC, int symmetry, bool reverse) {
  bool transpose = (symmetry & 0x4) != 0 && hSize == wSize;
  bool flipX = (symmetry & 0x2) != 0;
  bool flipY = (symmetry & 0x1) != 0;
  if(transpose && !reverse)
    std::swap(flipX,flipY);
  if(useNHWC) {
    int nStride = hSize * wSize * cSize;
    int hStride = wSize * cSize;
    int wStride = cSize;
    int hBaseNew = 0; int hStrideNew = hStride;
    int wBaseNew = 0; int wStrideNew = wStride;

    if(flipY) { hBaseNew = (hSize-1) * hStrideNew; hStrideNew = -hStrideNew; }
    if(flipX) { wBaseNew = (wSize-1) * wStrideNew; wStrideNew = -wStrideNew; }

    if(transpose)
      std::swap(hStrideNew,wStrideNew);

    for(int n = 0; n<nSize; n++) {
      for(int h = 0; h<hSize; h++) {
        int nhOld = n * nStride + h*hStride;
        int nhNew = n * nStride + hBaseNew + h*hStrideNew;
        for(int w = 0; w<wSize; w++) {
          int nhwOld = nhOld + w*wStride;
          int nhwNew = nhNew + wBaseNew + w*wStrideNew;
          for(int c = 0; c<cSize; c++) {
            dst[nhwNew + c] = src[nhwOld + c];
          }
        }
      }
    }
  }
  else {
    int ncSize = nSize * cSize;
    int ncStride = hSize * wSize;
    int hStride = wSize;
    int wStride = 1;
    int hBaseNew = 0; int hStrideNew = hStride;
    int wBaseNew = 0; int wStrideNew = wStride;

    if(flipY) { hBaseNew = (hSize-1) * hStrideNew; hStrideNew = -hStrideNew; }
    if(flipX) { wBaseNew = (wSize-1) * wStrideNew; wStrideNew = -wStrideNew; }

    if(transpose)
      std::swap(hStrideNew,wStrideNew);

    for(int nc = 0; nc<ncSize; nc++) {
      for(int h = 0; h<hSize; h++) {
        int nchOld = nc * ncStride + h*hStride;
        int nchNew = nc * ncStride + hBaseNew + h*hStrideNew;
        for(int w = 0; w<wSize; w++) {
          int nchwOld = nchOld + w*wStride;
          int nchwNew = nchNew + wBaseNew + w*wStrideNew;
          dst[nchwNew] = src[nchwOld];
        }
      }
    }
  }
}


void SymmetryHelpers::copyInputsWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int cSize, bool useNHWC, int symmetry) {
  copyWithSymmetry(src, dst, nSize, hSize, wSize, cSize, useNHWC, symmetry, false);
}

void SymmetryHelpers::copyOutputsWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int symmetry) {
  copyWithSymmetry(src, dst, nSize, hSize, wSize, 1, false, symmetry, true);
}

int SymmetryHelpers::invert(int symmetry) {
  if(symmetry == 5)
    return 6;
  return symmetry == 6 ? 5 : symmetry;
}

int SymmetryHelpers::compose(int firstSymmetry, int nextSymmetry) {
  if(isTranspose(firstSymmetry))
    nextSymmetry = (nextSymmetry & 0x4) | ((nextSymmetry & 0x2) >> 1) | ((nextSymmetry & 0x1) << 1);
  return firstSymmetry ^ nextSymmetry;
}

int SymmetryHelpers::compose(int firstSymmetry, int nextSymmetry, int nextNextSymmetry) {
  return compose(compose(firstSymmetry,nextSymmetry),nextNextSymmetry);
}

Loc SymmetryHelpers::getSymLoc(int x, int y, int xSize, int ySize, int symmetry) {
  bool transpose = (symmetry & 0x4) != 0;
  bool flipX = (symmetry & 0x2) != 0;
  bool flipY = (symmetry & 0x1) != 0;
  if(flipX) { x = xSize - x - 1; }
  if(flipY) { y = ySize - y - 1; }

  if(transpose)
    std::swap(x,y);
  return Location::getLoc(x,y,transpose ? ySize : xSize);
}

Loc SymmetryHelpers::getSymLoc(int x, int y, const Board& board, int symmetry) {
  return getSymLoc(x,y,board.x_size,board.y_size,symmetry);
}

Loc SymmetryHelpers::getSymLoc(Loc loc, const Board& board, int symmetry) {
  if(loc == Board::NULL_LOC || loc == Board::PASS_LOC)
    return loc;
  return getSymLoc(Location::getX(loc,board.x_size), Location::getY(loc,board.x_size), board, symmetry);
}

Loc SymmetryHelpers::getSymLoc(Loc loc, int xSize, int ySize, int symmetry) {
  if(loc == Board::NULL_LOC || loc == Board::PASS_LOC)
    return loc;
  return getSymLoc(Location::getX(loc,xSize), Location::getY(loc,xSize), xSize, ySize, symmetry);
}


Board SymmetryHelpers::getSymBoard(const Board& board, int symmetry) {
  bool transpose = (symmetry & 0x4) != 0;
  bool flipX = (symmetry & 0x2) != 0;
  bool flipY = (symmetry & 0x1) != 0;
  Board symBoard(
    transpose ? board.y_size : board.x_size,
    transpose ? board.x_size : board.y_size
  );
  Loc symKoLoc = Board::NULL_LOC;
  Location::forEachPoint(board.x_size,board.y_size,[&](int x, int y, Loc loc) {
    int symX = flipX ? board.x_size - x - 1 : x;
    int symY = flipY ? board.y_size - y - 1 : y;
    if(transpose)
      std::swap(symX,symY);
    Loc symLoc = Location::getLoc(symX,symY,symBoard.x_size);
    bool suc = symBoard.setStoneFailIfNoLibs(symLoc,board.colors[loc]);
    testAssert(suc);
    if(loc == board.ko_loc)
      symKoLoc = symLoc;
  });
  //Set only at the end because otherwise setStoneFailIfNoLibs clears it.
  if(symKoLoc != Board::NULL_LOC)
    symBoard.setSimpleKoLoc(symKoLoc);
  return symBoard;
}

void SymmetryHelpers::markDuplicateMoveLocs(
  const Board& board,
  const BoardHistory& hist,
  const std::vector<int>* onlySymmetries,
  const std::vector<int>& avoidMoves,
  bool* isSymDupLoc,
  std::vector<int>& validSymmetries
) {
  std::fill(isSymDupLoc, isSymDupLoc + Board::MAX_ARR_SIZE, false);
  validSymmetries.clear();
  validSymmetries.reserve(SymmetryHelpers::NUM_SYMMETRIES);
  validSymmetries.push_back(0);

  //The board should never be considered symmetric if any moves are banned by ko or superko
  if(board.ko_loc != Board::NULL_LOC)
    return;
  for(int y = 0; y < board.y_size; y++) {
    for(int x = 0; x < board.x_size; x++) {
      if(hist.superKoBanned[Location::getLoc(x, y, board.x_size)])
        return;
    }
  }

  //If board has different sizes of x and y, we will not search symmetries involved with transpose.
  int symmetrySearchUpperBound = board.x_size == board.y_size ? SymmetryHelpers::NUM_SYMMETRIES : SymmetryHelpers::NUM_SYMMETRIES_WITHOUT_TRANSPOSE;

  for(int symmetry = 1; symmetry < symmetrySearchUpperBound; symmetry++) {
    if(onlySymmetries != NULL && !contains(*onlySymmetries,symmetry))
      continue;

    bool isBoardSym = true;
    for(int y = 0; y < board.y_size; y++) {
      for(int x = 0; x < board.x_size; x++) {
        Loc loc = Location::getLoc(x, y, board.x_size);
        Loc symLoc = getSymLoc(x, y, board,symmetry);
        bool isStoneSym = (board.colors[loc] == board.colors[symLoc]);
        bool isKoRecapBlockedSym = hist.encorePhase > 0 ? hist.koRecapBlocked[loc] == hist.koRecapBlocked[symLoc] : true;
        bool isSecondEncoreStartColorsSym = hist.encorePhase == 2 ? hist.scoringState.secondEncoreStartColors[loc] == hist.scoringState.secondEncoreStartColors[symLoc] : true;
        if(!isStoneSym || !isKoRecapBlockedSym || !isSecondEncoreStartColorsSym) {
          isBoardSym = false;
          break;
        }
      }
      if(!isBoardSym)
        break;
    }
    if(isBoardSym)
      validSymmetries.push_back(symmetry);
  }

  //The way we iterate is to achieve https://senseis.xmp.net/?PlayingTheFirstMoveInTheUpperRightCorner%2FDiscussion
  //Reverse the iteration order for white, so that natural openings result in white on the left and black on the right
  //as is common now in SGFs
  if(hist.presumedNextMovePla == P_BLACK) {
    for(int x = board.x_size-1; x >= 0; x--) {
      for(int y = 0; y < board.y_size; y++) {
        Loc loc = Location::getLoc(x, y, board.x_size);
        if(avoidMoves.size() > 0 && avoidMoves[loc] > 0)
          continue;
        for(int symmetry: validSymmetries) {
          if(symmetry == 0)
            continue;
          if(Loc symLoc = getSymLoc(x, y, board, symmetry); !isSymDupLoc[loc] && loc != symLoc)
            isSymDupLoc[symLoc] = true;
        }
      }
    }
  }
  else {
    for(int x = 0; x < board.x_size; x++) {
      for(int y = board.y_size-1; y >= 0; y--) {
        Loc loc = Location::getLoc(x, y, board.x_size);
        if(avoidMoves.size() > 0 && avoidMoves[loc] > 0)
          continue;
        for(int symmetry: validSymmetries) {
          if(symmetry == 0)
            continue;
          if(Loc symLoc = getSymLoc(x, y, board, symmetry); !isSymDupLoc[loc] && loc != symLoc)
            isSymDupLoc[symLoc] = true;
        }
      }
    }
  }
}

static double getSymmetryDifference(const Board& board, const Board& other, int symmetry, double maxDifferenceToReport) {
  double thisDifference = 0.0;
  for(int y = 0; y<board.y_size; y++) {
    for(int x = 0; x<board.x_size; x++) {
      Loc loc = Location::getLoc(x, y, board.x_size);
      Loc symLoc = SymmetryHelpers::getSymLoc(x, y, board, symmetry);
      // Difference!
      if(board.colors[loc] != other.colors[symLoc]) {
        // One of them was empty, the other was a stone
        if(board.colors[loc] == C_EMPTY || other.colors[symLoc] == C_EMPTY)
          thisDifference += 1.0;
        // Differing stones - triple the penalty
        else
          thisDifference += 3.0;

        if(thisDifference > maxDifferenceToReport)
          return maxDifferenceToReport;
      }
    }
  }
  return thisDifference;
}


// For each symmetry, return a metric about the "amount" of difference that board would have with other
// if symmetry were applied to board.
void SymmetryHelpers::getSymmetryDifferences(
  const Board& board, const Board& other, double maxDifferenceToReport, double symmetryDifferences[SymmetryHelpers::NUM_SYMMETRIES]
) {
  for(int symmetry = 0; symmetry<SymmetryHelpers::NUM_SYMMETRIES; symmetry++)
    symmetryDifferences[symmetry] = maxDifferenceToReport;

  // Don't bother handling ultra-fancy transpose logic
  if(board.x_size != other.x_size || board.y_size != other.y_size)
    return;

  int numSymmetries = SymmetryHelpers::NUM_SYMMETRIES;
  if(board.x_size != board.y_size)
    numSymmetries = SymmetryHelpers::NUM_SYMMETRIES_WITHOUT_TRANSPOSE;

  for(int symmetry = 0; symmetry<numSymmetries; symmetry++) {
    symmetryDifferences[symmetry] = getSymmetryDifference(board, other, symmetry, maxDifferenceToReport);
  }
}


//-------------------------------------------------------------------------------------------------------------

// Solve each candidate chain once. Stones share their chain's status, but
// only the first stone supplies working moves. All scratch storage is local.
template<typename Callback>
static void iterLadders(const Board& board, int nnXLen, Callback&& mark) {
  enum Status : unsigned char { Unknown, Escaped, Captured };
  Status status[Board::MAX_ARR_SIZE] = {};
  std::optional<Board> copy;
  vector<Loc> buf, workingMoves;
  Location::forEachPoint(board.x_size,board.y_size,[&](int x, int y, Loc loc) {
    if(const Color stone = board.colors[loc]; stone != P_BLACK && stone != P_WHITE)
      return;
    const int libs = board.getNumLiberties(loc);
    if(libs != 1 && libs != 2)
      return;

    Status& result = status[board.chain_head[loc]];
    workingMoves.clear();
    if(result == Unknown) {
      if(!copy)
        copy.emplace(board);
      const bool laddered = libs == 1
        ? copy->searchIsLadderCaptured(loc,true,buf)
        : copy->searchIsLadderCapturedAttackerFirst2Libs(loc,buf,workingMoves);
      result = laddered ? Captured : Escaped;
    }
    if(result == Captured)
      mark(loc,NNPos::xyToPos(x,y,nnXLen),workingMoves);
  });
}

//Currently does NOT depend on history (except for marking ko-illegal spots)
Hash128 NNInputs::getHash(
  const Board& board, const BoardHistory& hist, Player nextPlayer,
  const MiscNNInputParams& nnInputParams
) {
  //Hash using the effective BoardHistoryModes for this eval, which are normally hist's own
  //but may be overridden per-query (e.g. for a secondary net whose declared featurization differs).
  Hash128 hash = BoardHistory::getSituationRulesAndKoHash(
    board, hist, nextPlayer, nnInputParams.drawEquivalentWinsForWhite,
    nnInputParams.getModes(hist)
  );

  //Fold in whether a pass ends this phase.
  if(hist.passWouldEndPhase(board,nextPlayer)) {
    hash ^= Board::ZOBRIST_PASS_ENDS_PHASE;
    //Technically some of the below only apply when passing ends the game, but it's pretty harmless to use the more
    //conservative hashing including them when the phase would end too.

    //And in the case that a pass ends the phase, conservativePass also affects the result for the root node
    if(nnInputParams.conservativePassAndIsRoot)
      hash ^= MiscNNInputParams::ZOBRIST_CONSERVATIVE_PASS;

    //If we're in a ruleset where passing without capturing all the stones is okay, and as a result are suppressing
    //the game end effect of a pass during search, hash this in.
    if(hist.shouldSuppressEndGameFromFriendlyPass(board,nextPlayer))
      hash ^= MiscNNInputParams::ZOBRIST_FRIENDLY_PASS;
  }
  //Passing hacks affect the input features at game or phase end, and also cap the pass policy in every position.
  if(nnInputParams.enablePassingHacks)
    hash ^= MiscNNInputParams::ZOBRIST_PASSING_HACKS;

  //Fold in whether the game is over or not, since this affects how we compute input features
  //but is not a function necessarily of previous hashed values.
  //If the history is in a weird prolonged state, also treat it similarly.
  if(hist.isGameFinished || hist.isPastNormalPhaseEnd)
    hash ^= Board::ZOBRIST_GAME_IS_OVER;

  //Distinguish between forcing the history to always be empty and allow any nonempty amount
  //We already tolerate caching and reusing evals across distinct transpositions with different
  //history, for performance reasons, but the case of no history at all is probably distinct
  //enough that we should distinguish it.
  if(nnInputParams.maxHistory <= 0) {
    hash.hash0 += MiscNNInputParams::ZOBRIST_ZERO_HISTORY.hash0;
    hash.hash1 += MiscNNInputParams::ZOBRIST_ZERO_HISTORY.hash1;
  }

  //Fold in asymmetric playout indicator
  if(nnInputParams.playoutDoublingAdvantage != 0) {
    int64_t playoutDoublingsDiscretized = (int64_t)(nnInputParams.playoutDoublingAdvantage*256.0f);
    hash.hash0 += Hash::splitMix64((uint64_t)playoutDoublingsDiscretized);
    hash.hash1 += Hash::basicLCong((uint64_t)playoutDoublingsDiscretized);
    hash ^= MiscNNInputParams::ZOBRIST_PLAYOUT_DOUBLINGS;
  }

  //Fold in policy temperature
  if(nnInputParams.nnPolicyTemperature != 1.0f) {
    int64_t nnPolicyTemperatureDiscretized = (int64_t)(nnInputParams.nnPolicyTemperature*2048.0f);
    hash.hash0 ^= Hash::basicLCong2((uint64_t)nnPolicyTemperatureDiscretized);
    hash.hash1 = Hash::splitMix64(hash.hash1 + (uint64_t)nnPolicyTemperatureDiscretized);
    hash.hash0 += hash.hash1;
    hash ^= MiscNNInputParams::ZOBRIST_NN_POLICY_TEMP;
  }

  if(nnInputParams.avoidMYTDaggerHack)
    hash ^= MiscNNInputParams::ZOBRIST_AVOID_MYTDAGGER_HACK;

  //Fold in policy optimism
  if(nnInputParams.policyOptimism > 0) {
    hash ^= MiscNNInputParams::ZOBRIST_POLICY_OPTIMISM;
    int64_t policyOptimismDiscretized = (int64_t)(nnInputParams.policyOptimism*1024.0);
    hash.hash0 = Hash::rrmxmx(Hash::splitMix64(hash.hash0) + (uint64_t)policyOptimismDiscretized);
    hash.hash1 = Hash::rrmxmx(hash.hash1 + hash.hash0 + (uint64_t)policyOptimismDiscretized);
  }

  return hash;
}

bool MiscNNInputParams::getAlwaysComputePassAliveUnderSuicideRules(const BoardHistory& hist) const {
  if(passAliveSuicideRulesOverride >= 0)
    return passAliveSuicideRulesOverride != 0;
  return hist.modes.alwaysComputePassAliveUnderSuicideRules;
}

bool MiscNNInputParams::getExcludeTerritoryAdjacentToAtari(const BoardHistory& hist) const {
  if(excludeTerritoryAdjAtariOverride >= 0)
    return excludeTerritoryAdjAtariOverride != 0;
  return hist.modes.excludeTerritoryAdjacentToAtari;
}

BoardHistoryModes MiscNNInputParams::getModes(const BoardHistory& hist) const {
  return BoardHistoryModes(
    getAlwaysComputePassAliveUnderSuicideRules(hist),
    getExcludeTerritoryAdjacentToAtari(hist)
  );
}

bool MiscNNInputParams::getSuicideLegalForPassAlive(const BoardHistory& hist) const {
  return hist.rules.multiStoneSuicideLegal || getAlwaysComputePassAliveUnderSuicideRules(hist);
}

namespace {
// V5 is the reduced feature set. V6 added tax, partial history and pass
// suppression. V7 adds handicap features, a button and wider komi clipping.
// Spatial planes are binary; both tensor layouts use identical feature numbers.
struct InputPlanes {
  float* data;
  int posStride;
  int featureStride;

  void mark(int pos, int feature) const {
    data[pos * posStride + feature * featureStride] = 1.0f;
  }
};

// V3 encodes full area in area scoring, V4 encodes only pass-alive territory.
// V6+ encodes independent life under tax and defers territory until final encore.
// Return whether passing now would fail to win (used by V6+ passing hacks).
bool fillArea(
  int version, const Board& board, const BoardHistory& hist, Player pla, const MiscNNInputParams& params,
  int nnXLen, const InputPlanes& planes, float selfKomi
) {
  const Rules& rules = hist.rules;
  const bool areaScoring = rules.scoringRule == Rules::SCORING_AREA;
  const bool modern = version >= 6;
  if(modern && !areaScoring && hist.encorePhase < 2)
    return false;

  Color area[Board::MAX_ARR_SIZE];
  const bool suicideLegal = params.getSuicideLegalForPassAlive(hist);
  int score = 0;
  if(!modern || (areaScoring && rules.taxRule == Rules::TAX_NONE)) {
    const bool fullArea = version != 4 && areaScoring;
    board.calculateArea(area,fullArea,true,fullArea,suicideLegal);
  }
  else {
    const bool keepTerritories = rules.taxRule == Rules::TAX_NONE;
    int regions = 0;
    board.calculateIndependentLifeArea(
      area,regions,keepTerritories,areaScoring,params.getExcludeTerritoryAdjacentToAtari(hist),suicideLegal
    );
    if(rules.taxRule == Rules::TAX_ALL)
      score = (pla == P_WHITE ? -2 : 2) * regions;
  }

  Location::forEachPoint(board.x_size,board.y_size,[&](int x, int y, Loc loc) {
    Color owner = area[loc];
    // A surviving stone from the start of the second encore also counts.
    if(modern && !areaScoring && owner != pla && owner != getOpp(pla) &&
       board.colors[loc] == hist.scoringState.secondEncoreStartColors[loc])
      owner = board.colors[loc];
    if(owner == pla || owner == getOpp(pla)) {
      planes.mark(NNPos::xyToPos(x,y,nnXLen),owner == pla ? 18 : 19);
      score += owner == pla ? 1 : -1;
    }
  });
  return (float)score + selfKomi <= 0.0f;
}

// Komi near a possible jigo is more valuable. The triangular wave makes this
// period-2 parity effect learnable. Match the score-belief input in model.py.
float komiParity(float komi, int boardArea) {
  const float floorKomi = boardArea % 2 == 0
    ? floor(komi / 2.0f) * 2.0f
    : floor((komi-1.0f) / 2.0f) * 2.0f + 1.0f;
  const float delta = komi - floorKomi;
  assert(delta >= -0.0001f && delta <= 2.0001f);
  const float x = std::clamp(delta,0.0f,2.0f);
  return x < 0.5f ? x : (x < 1.5f ? 1.0f-x : x-2.0f);
}

void fillLadderPlanes(
  const Board& board, const BoardHistory& hist, Player opp, int historyLen,
  int nnXLen, int nnYLen, const InputPlanes& planes
) {
  // Missing history repeats the last available plane. Solve each distinct
  // history depth just once, even if two or three planes share a board.
  const int last = std::min(historyLen,2);
  for(int depth = 0; depth <= last; depth++) {
    const Board& b = depth == 0 ? board : hist.getRecentBoard(depth);
    iterLadders(b,nnXLen,[&](Loc loc, int pos, const vector<Loc>& workingMoves) noexcept {
      assert(b.colors[loc] == P_BLACK || b.colors[loc] == P_WHITE);
      assert(pos >= 0 && pos < NNPos::MAX_BOARD_AREA);
      const int through = depth == last ? 2 : depth;
      for(int d = depth; d <= through; d++)
        planes.mark(pos,14+d);
      if(depth == 0 && b.colors[loc] == opp && b.getNumLiberties(loc) > 1) {
        for(Loc move : workingMoves)
          planes.mark(NNPos::locToPos(move,b.x_size,nnXLen,nnYLen),17);
      }
    });
  }
}
} // namespace

void NNInputs::fillRow(
  int inputsVersion,
  const Board& board, const BoardHistory& hist, Player pla,
  const MiscNNInputParams& params, int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
) {
  assert(board.x_size <= nnXLen && nnXLen <= NNPos::MAX_BOARD_LEN);
  assert(board.y_size <= nnYLen && nnYLen <= NNPos::MAX_BOARD_LEN);
  static_assert(NNModelVersion::latestInputsVersionImplemented == 7, "");
  const auto shape = featureShape(inputsVersion);
  const int nnArea = nnXLen * nnYLen;
  std::fill_n(rowBin,shape.spatial*nnArea,0.0f);
  std::fill_n(rowGlobal,shape.global,0.0f);
  const InputPlanes planes{rowBin,useNHWC ? shape.spatial : 1,useNHWC ? 1 : nnArea};
  const bool reduced = inputsVersion == 5;
  const bool modern = inputsVersion >= 6;
  const int koPlane = reduced ? 3 : 6;
  const int encorePlane = reduced ? 11 : 20;
  const Player opp = getOpp(pla);
  const Rules& rules = hist.rules;
  const bool territory = rules.scoringRule == Rules::SCORING_TERRITORY;
  if(!territory && rules.scoringRule != Rules::SCORING_AREA)
    ASSERT_UNREACHABLE;
  if(modern && rules.taxRule != Rules::TAX_NONE && rules.taxRule != Rules::TAX_SEKI && rules.taxRule != Rules::TAX_ALL)
    ASSERT_UNREACHABLE;

  // Combine board mask, stones, liberties, ko and encore in one traversal.
  // During the encore simple ko is ignored. The third ko plane is reserved.
  Location::forEachPoint(board.x_size,board.y_size,[&](int x, int y, Loc loc) {
    const int pos = NNPos::xyToPos(x,y,nnXLen);
    planes.mark(pos,0);
    if(const Color stone = board.colors[loc]; stone == pla || stone == opp) {
      planes.mark(pos,stone == pla ? 1 : 2);
      if(!reduced) {
        if(const int libs = board.getNumLiberties(loc); libs >= 1 && libs <= 3)
          planes.mark(pos,2+libs);
      }
    }
    if(hist.superKoBanned[loc] || (hist.encorePhase == 0 && loc == board.ko_loc))
      planes.mark(pos,koPlane);
    if(hist.encorePhase > 0 && hist.koRecapBlocked[loc])
      planes.mark(pos,koPlane+1);
    if(hist.encorePhase >= 2) {
      if(const Color start = hist.scoringState.secondEncoreStartColors[loc]; start == pla || start == opp)
        planes.mark(pos,start == pla ? encorePlane : encorePlane+1);
    }
  });

  const float selfKomi = hist.currentSelfKomi(pla,params.drawEquivalentWinsForWhite);
  const bool notWinning = !reduced && fillArea(inputsVersion,board,hist,pla,params,nnXLen,planes,selfKomi);
  const bool ended = hist.isGameFinished || hist.isPastNormalPhaseEnd;
  const bool suppressPass = (!modern && ended) ||
    (hist.passWouldEndGame(board,pla) &&
     (params.conservativePassAndIsRoot || hist.shouldSuppressEndGameFromFriendlyPass(board,pla) ||
      (modern && params.enablePassingHacks && notWinning)));

  // V3-V5 deliberately ignore maxHistory. V6+ also truncate at phase changes
  // and illegal moves, and retain one final pass unless passing is suppressed.
  int limit = suppressPass ? 0 : 5;
  const auto& history = hist.moveHistory;
  if(modern && limit > 0) {
    assert(history.size() >= hist.numApproxValidTurnsThisPhase);
    assert(history.size() >= hist.numConsecValidTurnsThisGame);
    limit = std::min({ended ? 1 : 5,params.maxHistory,hist.numApproxValidTurnsThisPhase,hist.numConsecValidTurnsThisGame});
  }
  int included = 0;
  while(included < limit && (size_t)included < history.size()) {
    const Move& m = history[history.size()-1-included];
    if(m.pla != (included % 2 == 0 ? opp : pla))
      break;
    if(m.loc == Board::PASS_LOC)
      rowGlobal[included] = 1.0f;
    else if(m.loc != Board::NULL_LOC)
      planes.mark(NNPos::locToPos(m.loc,board.x_size,nnXLen,nnYLen),koPlane+3+included);
    included++;
  }
  if(!reduced)
    fillLadderPlanes(board,hist,opp,included,nnXLen,nnYLen,planes);

  const int boardArea = board.x_size * board.y_size;
  const float bound = (float)boardArea + (inputsVersion == 7 ? NNPos::KOMI_CLIP_RADIUS : 1.0f);
  const float clipped = std::clamp(selfKomi,-bound,bound);
  rowGlobal[5] = clipped / (modern ? 20.0f : 15.0f);
  if(rules.koRule != Rules::KO_SIMPLE) {
    if(rules.koRule != Rules::KO_POSITIONAL && rules.koRule != Rules::KO_SPIGHT && rules.koRule != Rules::KO_SITUATIONAL)
      ASSERT_UNREACHABLE;
    rowGlobal[6] = 1.0f;
    rowGlobal[7] = rules.koRule == Rules::KO_SITUATIONAL ? -0.5f : 0.5f;
  }
  rowGlobal[8] = rules.multiStoneSuicideLegal;
  rowGlobal[9] = territory;
  if(modern) {
    rowGlobal[10] = rules.taxRule != Rules::TAX_NONE;
    rowGlobal[11] = rules.taxRule == Rules::TAX_ALL;
  }
  const int phase = modern ? 12 : 10;
  rowGlobal[phase] = hist.encorePhase > 0;
  rowGlobal[phase+1] = hist.encorePhase > 1;
  if(!reduced)
    rowGlobal[phase+2] = !suppressPass && hist.passWouldEndPhase(board,pla);
  if(inputsVersion == 7) {
    // Handicap behavior changes discontinuously at zero.
    if(params.playoutDoublingAdvantage != 0) {
      rowGlobal[15] = 1.0f;
      rowGlobal[16] = (float)(0.5 * params.playoutDoublingAdvantage);
    }
    rowGlobal[17] = hist.scoringState.hasButton;
  }
  if(!reduced && (!territory || hist.encorePhase >= 2))
    rowGlobal[shape.global-1] = komiParity(clipped,boardArea);
}

// Keep the versioned entry points used by training and existing callers.
void NNInputs::fillRowV3(
  const Board& board, const BoardHistory& hist, Player pla, const MiscNNInputParams& params,
  int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
) {
  fillRow(3,board,hist,pla,params,nnXLen,nnYLen,useNHWC,rowBin,rowGlobal);
}
void NNInputs::fillRowV4(
  const Board& board, const BoardHistory& hist, Player pla, const MiscNNInputParams& params,
  int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
) {
  fillRow(4,board,hist,pla,params,nnXLen,nnYLen,useNHWC,rowBin,rowGlobal);
}
void NNInputs::fillRowV5(
  const Board& board, const BoardHistory& hist, Player pla, const MiscNNInputParams& params,
  int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
) {
  fillRow(5,board,hist,pla,params,nnXLen,nnYLen,useNHWC,rowBin,rowGlobal);
}
void NNInputs::fillRowV6(
  const Board& board, const BoardHistory& hist, Player pla, const MiscNNInputParams& params,
  int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
) {
  fillRow(6,board,hist,pla,params,nnXLen,nnYLen,useNHWC,rowBin,rowGlobal);
}
void NNInputs::fillRowV7(
  const Board& board, const BoardHistory& hist, Player pla, const MiscNNInputParams& params,
  int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
) {
  fillRow(7,board,hist,pla,params,nnXLen,nnYLen,useNHWC,rowBin,rowGlobal);
}
