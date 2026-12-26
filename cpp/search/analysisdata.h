#ifndef SEARCH_ANALYSISDATA_H_
#define SEARCH_ANALYSISDATA_H_

#include "../game/board.h"
#include "../game/boardhistory.h"

struct SearchNode;

struct AnalysisData {
  //Utilities and scores should all be from white's perspective
  Loc move = Board::NULL_LOC;
  int64_t numVisits = 0;
  double playSelectionValue = 0.0; //Similar units to visits, but might have LCB adjustments
  double lcb = 0.0; //In units of utility
  double radius = 0.0; //In units of utility
  double utility = 0.0; //From -1 to 1 or -1.25 to -1.25 or other similar bounds, depending on score utility
  double resultUtility = 0.0; //Utility from winloss result
  double scoreUtility = 0.0; //Utility from score. Summing with resultUtility gives utility.
  double winLossValue = 0.0; //From -1 to 1
  double noResultValue = 0.0; //From 0 to 1
  double policyPrior = 0.0; //From 0 to 1
  double scoreMean = 0.0; //In units of points
  double scoreStdev = 0.0; //In units of points
  double lead = 0.0; //In units of points
  double ess = 0.0; //Effective sample size of the child's values taking into account weighting. Can be smaller than visits due to lopsided weights.
              //Can also be larger than numVisits if the child was also searched via other paths.
  double weightFactor = 0.0; //Due to child value weighting
  double weightSum = 0.0; //Internal value that is used instead of visits for everything
  double weightSqSum = 0.0; //Sum of squares
  double utilitySqAvg = 0.0;
  double scoreMeanSqAvg = 0.0;
  int64_t childVisits = 0; //Visits of the underlying child node
  double childWeightSum = 0.0; //Weight sum of the underlying child node
  int order = 0; //Preference order of the moves, 0 is best
  Loc isSymmetryOf = Board::NULL_LOC; //If not Board::NULL_LOC, this move is a duplicate analysis data reflected from isSymmetryOf
  int symmetry = 0; //The symmetry applied to isSymmetryOf to get move, or 0.
  std::vector<Loc> pv{};
  std::vector<int64_t> pvVisits{};
  std::vector<int64_t> pvEdgeVisits{};

  const SearchNode* node = nullptr; //ONLY valid so long as search is not cleared

  AnalysisData();
  AnalysisData(const AnalysisData& other);
  AnalysisData(AnalysisData&& other) noexcept;
  ~AnalysisData();

  AnalysisData& operator=(const AnalysisData& other);
  AnalysisData& operator=(AnalysisData&& other) noexcept;

  bool pvContainsPass() const;
  int getPVLenForDisplay(const Board& board, const BoardHistory& hist, Player pla, bool preventEncore) const;
  void writeGTPPV(
    std::ostream& out, const Board& board, const BoardHistory& hist, Player pla,
    bool preventEncore, bool showVisits, bool showEdgeVisits
  ) const;
  void writePV(std::ostream& out, const Board& board) const;
  void writePVVisits(std::ostream& out) const;
  void writePVEdgeVisits(std::ostream& out) const;
  void writePVUpToPhaseEnd(std::ostream& out, const Board& initialBoard, const BoardHistory& initialHist, Player initialPla) const;
  void writePVVisitsUpToPhaseEnd(std::ostream& out, const Board& initialBoard, const BoardHistory& initialHist, Player initialPla) const;
  void writePVEdgeVisitsUpToPhaseEnd(std::ostream& out, const Board& initialBoard, const BoardHistory& initialHist, Player initialPla) const;
  int getPVLenUpToPhaseEnd(const Board& initialBoard, const BoardHistory& initialHist, Player initialPla) const;
};

bool operator<(const AnalysisData& a0, const AnalysisData& a1);


#endif  // SEARCH_ANALYSISDATA_H_
