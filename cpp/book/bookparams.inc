// Name, default for a new book, config range, config fallback, legacy book fallback.
// Ordering is also used for config diagnostics. Keep matching entries together.
KG_BOOK_FIELD(errorFactor, 1.0, 0.01, 100.0, required, required)
  // Fixed cost per move
KG_BOOK_FIELD(costPerMove, 1.0, 0.0, 1000000.0, required, required)
  // Cost per 1 unit of winloss value that a move's UCB is worse than the best UCB
  // As well as versions that compare winloss^3 and winloss^7, to emphasize the tails.
KG_BOOK_FIELD(costPerUCBWinLossLoss, 0.0, 0.0, 1000000.0, required, required)
KG_BOOK_FIELD(costPerUCBWinLossLossPow3, 0.0, 0.0, 1000000.0, required, 0.0)
KG_BOOK_FIELD(costPerUCBWinLossLossPow7, 0.0, 0.0, 1000000.0, required, 0.0)
  // Cost per point of score that a move's UCB is better than the best UCB
KG_BOOK_FIELD(costPerUCBScoreLoss, 0.0, 0.0, 1000000.0, required, required)
  // Cost per nat of log policy that a move is less likely than 100%.
KG_BOOK_FIELD(costPerLogPolicy, 0.0, 0.0, 1000000.0, required, required)
  // For expanding new moves - extra penalty per move or move squared already expanded at a node.
KG_BOOK_FIELD(costPerMovesExpanded, 1.0, 0.0, 1000000.0, required, required)
KG_BOOK_FIELD(costPerSquaredMovesExpanded, 0.0, 0.0, 1000000.0, required, required)
  // Cost when pass is the favorite move (helps truncate lines that are solved to the end of game)
KG_BOOK_FIELD(costWhenPassFavored, 0.0, 0.0, 1000000.0, required, required)
  // Bonuses per difference between UCB and LCB
KG_BOOK_FIELD(bonusPerWinLossError, 0.0, 0.0, 1000000.0, required, required)
KG_BOOK_FIELD(bonusPerScoreError, 0.0, 0.0, 1000000.0, required, 0.0)
  // Bonus per point of score difference between sharp score and plain lead
KG_BOOK_FIELD(bonusPerSharpScoreDiscrepancy, 0.0, 0.0, 1000000.0, required, 0.0)
  // Bonus per policy mass that is not expanded at a node, encourage expanding most of the policy mass.
KG_BOOK_FIELD(bonusPerExcessUnexpandedPolicy, 0.0, 0.0, 1000000.0, required, 0.0)
  // Bonus per winloss by which the unexpanded node is better than any of the moves that have been explored.
KG_BOOK_FIELD(bonusPerUnexpandedBestWinLoss, 0.0, 0.0, 1000000.0, required, 0.0)
  // Bonus if a move is the PV in terms of winloss, if that winloss value is near 0, as a cost reduction factor.
KG_BOOK_FIELD(bonusForWLPV1, 0.0, 0.0, 1000000.0, 0.0, 0.0)
  // Bonus if a move is the PV in terms of winloss, if that winloss value is near -0.5 or +0.5, as a cost reduction factor.
KG_BOOK_FIELD(bonusForWLPV2, 0.0, 0.0, 1000000.0, 0.0, 0.0)
  // Interpolate to applying the bonus for WLPV only to the leaf node at the end that is the final PV node, rather than all moves along the way.
KG_BOOK_FIELD(bonusForWLPVFinalProp, 0.5, 0.0, 1.0, 0.5, 0.5)
  // Bonus for the biggest single WL cost on a given path, per unit of cost. (helps favor lines with only 1 mistake but not lines with more than one)
KG_BOOK_FIELD(bonusForBiggestWLCost, 0.0, 0.0, 1.0, 0.0, 0.0)
  // Bonus for moves that are very behind in visits relative to moves that they are near or better than.
KG_BOOK_FIELD(bonusBehindInVisitsScale, 0.0, 0.0, 1000000.0, 0.0, 0.0)
  // Cap on how bad UCBScoreLoss can be.
KG_BOOK_FIELD(scoreLossCap, 10000.0, 0.0, 1000000.0, required, required)
  // Reduce costs near the start of a book. First move costs are reduced by earlyBookCostReductionFactor
  // and this gets multiplied by by earlyBookCostReductionLambda per move deeper.
KG_BOOK_FIELD(earlyBookCostReductionFactor, 0.0, 0.0, 1.0, 0.0, 0.0)
KG_BOOK_FIELD(earlyBookCostReductionLambda, 0.0, 0.0, 1.0, 0.5, 0.0)
  // Affects html rendering - used for integrating score into sorting of moves.
KG_BOOK_FIELD(utilityPerScore, 0.0, 0.0, 1000000.0, required, required)
KG_BOOK_FIELD(policyBoostSoftUtilityScale, 1.0, 0.0, 1000000.0, required, required)
KG_BOOK_FIELD(utilityPerPolicyForSorting, 0.0, 0.0, 1000000.0, required, required)
  // The scale of WL difference at which we are averaging for adjusting visit counts.
KG_BOOK_FIELD(adjustedVisitsWLScale, 0.05, 0.0, 1000000.0, 0.05, 0.05)
  // Allow re-expanding a node if it has <= this many visits
KG_BOOK_FIELD(maxVisitsForReExpansion, 1000.0, 0.0, 1e50, 0.0, 0.0)
  // How many visits such that below this many is considered not many? Used to scale some visit-based cost heuristics.
KG_BOOK_FIELD(visitsScale, 1000.0, 0.0, 0.0, required, 1.0)
  // Same, but notes how many visits are used at leaves of the book.
KG_BOOK_FIELD(visitsScaleLeaves, 100.0, 0.0, 0.0, required, 1.0)
  // When rendering - cap sharp scores that differ by more than this many points from regular score.
KG_BOOK_FIELD(sharpScoreOutlierCap, 10000.0, 0.0, 1000000.0, required, 10000.0)
