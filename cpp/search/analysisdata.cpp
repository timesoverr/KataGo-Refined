#include "../search/analysisdata.h"

#include "../core/test.h"

AnalysisData::AnalysisData() = default;

AnalysisData::AnalysisData(const AnalysisData&) = default;
AnalysisData::AnalysisData(AnalysisData&&) noexcept = default;
AnalysisData::~AnalysisData() = default;
AnalysisData& AnalysisData::operator=(const AnalysisData&) = default;

// Preserve the PV even if a caller moves an entry onto itself.
AnalysisData& AnalysisData::operator=(AnalysisData&& other) noexcept {
  if(this == &other)
    return *this;
  move = other.move;
  numVisits = other.numVisits;
  playSelectionValue = other.playSelectionValue;
  lcb = other.lcb;
  radius = other.radius;
  utility = other.utility;
  resultUtility = other.resultUtility;
  scoreUtility = other.scoreUtility;
  winLossValue = other.winLossValue;
  noResultValue = other.noResultValue;
  policyPrior = other.policyPrior;
  scoreMean = other.scoreMean;
  scoreStdev = other.scoreStdev;
  lead = other.lead;
  ess = other.ess;
  weightFactor = other.weightFactor;
  weightSum = other.weightSum;
  weightSqSum = other.weightSqSum;
  utilitySqAvg = other.utilitySqAvg;
  scoreMeanSqAvg = other.scoreMeanSqAvg;
  childVisits = other.childVisits;
  childWeightSum = other.childWeightSum;
  order = other.order;
  isSymmetryOf = other.isSymmetryOf;
  symmetry = other.symmetry;
  pv = std::move(other.pv);
  pvVisits = std::move(other.pvVisits);
  pvEdgeVisits = std::move(other.pvEdgeVisits);
  node = other.node;
  return *this;
}

bool operator<(const AnalysisData& a0, const AnalysisData& a1) {
  // Sort all 0-visit moves to the end.
  if(a0.numVisits > 0 && a1.numVisits == 0)
    return true;
  if(a1.numVisits > 0 && a0.numVisits == 0)
    return false;
  // Then sort by play selection value, the normal value for chosing moves to play.
  if(a0.playSelectionValue > a1.playSelectionValue)
    return true;
  if(a0.playSelectionValue < a1.playSelectionValue)
    return false;
  // Then by visits
  if(a0.numVisits > a1.numVisits)
    return true;
  if(a0.numVisits < a1.numVisits)
    return false;
  // Then just by raw policy
  else
    return a0.policyPrior > a1.policyPrior;
}

bool AnalysisData::pvContainsPass() const {
  for(int i = 0; i<pv.size(); i++)
    if(pv[i] == Board::PASS_LOC)
      return true;
  return false;
}

// Includes the move that ends the phase.
int AnalysisData::getPVLenUpToPhaseEnd(const Board& initialBoard, const BoardHistory& initialHist, Player initialPla) const {
  Board board(initialBoard);
  BoardHistory hist(initialHist);
  Player nextPla = initialPla;
  for(int j = 0; j<pv.size(); j++) {
    hist.makeBoardMoveAssumeLegal(board,pv[j],nextPla,NULL);
    nextPla = getOpp(nextPla);
    if(hist.encorePhase != initialHist.encorePhase)
      return j+1;
  }
  return (int)pv.size();
}

int AnalysisData::getPVLenForDisplay(const Board& board, const BoardHistory& hist, Player pla, bool preventEncore) const {
  return (!preventEncore || !pvContainsPass()) ? (int)pv.size() : getPVLenUpToPhaseEnd(board,hist,pla);
}

static void writeMoves(std::ostream& out, const Board& board, const std::vector<Loc>& moves, size_t len) {
  for(size_t j = 0; j < len; j++) {
    if(j > 0)
      out << " ";
    out << Location::toString(moves[j],board);
  }
}

static void writeCounts(std::ostream& out, const std::vector<int64_t>& counts, size_t len) {
  for(size_t j = 0; j < len; j++) {
    if(j > 0)
      out << " ";
    out << counts[j];
  }
}

void AnalysisData::writeGTPPV(
  std::ostream& out, const Board& board, const BoardHistory& hist, Player pla,
  bool preventEncore, bool showVisits, bool showEdgeVisits
) const {
  // All three lists stop at the same move. Replay a pass-containing PV at most once.
  const size_t len = getPVLenForDisplay(board,hist,pla,preventEncore);
  out << " pv ";
  writeMoves(out,board,pv,len);
  if(showVisits) {
    testAssert(pvVisits.size() == pv.size());
    out << " pvVisits ";
    writeCounts(out,pvVisits,len);
  }
  if(showEdgeVisits) {
    testAssert(pvEdgeVisits.size() == pv.size());
    out << " pvEdgeVisits ";
    writeCounts(out,pvEdgeVisits,len);
  }
}

void AnalysisData::writePV(std::ostream& out, const Board& board) const {
  writeMoves(out,board,pv,pv.size());
}

void AnalysisData::writePVVisits(std::ostream& out) const {
  writeCounts(out,pvVisits,pvVisits.size());
}

void AnalysisData::writePVEdgeVisits(std::ostream& out) const {
  writeCounts(out,pvEdgeVisits,pvEdgeVisits.size());
}

void AnalysisData::writePVUpToPhaseEnd(std::ostream& out, const Board& board, const BoardHistory& hist, Player pla) const {
  writeMoves(out,board,pv,getPVLenUpToPhaseEnd(board,hist,pla));
}

void AnalysisData::writePVVisitsUpToPhaseEnd(std::ostream& out, const Board& board, const BoardHistory& hist, Player pla) const {
  testAssert(pv.size() == pvVisits.size());
  writeCounts(out,pvVisits,getPVLenUpToPhaseEnd(board,hist,pla));
}

void AnalysisData::writePVEdgeVisitsUpToPhaseEnd(std::ostream& out, const Board& board, const BoardHistory& hist, Player pla) const {
  testAssert(pv.size() == pvEdgeVisits.size());
  writeCounts(out,pvEdgeVisits,getPVLenUpToPhaseEnd(board,hist,pla));
}
