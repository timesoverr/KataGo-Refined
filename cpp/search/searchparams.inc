// One source for member order, deterministic defaults, equality, printing,
// and the changeable JSON key. A null key omits that member from changeable
// JSON (see getHash for the extra cache-key fields). Some GTP keys have
// independent handling. This list is intentionally included multiple times.
#define KG_OPTION(type, name, init) KG_SEARCH_FIELD(type, name, init, #name)

//Utility function parameters
KG_OPTION(double, winLossUtilityFactor, 1.0)     //Scaling for [-1,1] value for winning/losing
KG_OPTION(double, staticScoreUtilityFactor, 0.3) //Scaling for a [-1,1] "scoreValue" for having more/fewer points, centered at 0.
KG_OPTION(double, dynamicScoreUtilityFactor, 0.0) //Scaling for a [-1,1] "scoreValue" for having more/fewer points, centered at recent estimated expected score.
KG_OPTION(double, dynamicScoreCenterZeroWeight, 0.0) //Adjust dynamic score center this proportion of the way towards zero, capped at a reasonable amount.
KG_OPTION(double, dynamicScoreCenterScale, 1.0) //Adjust dynamic score scale. 1.0 indicates that score is cared about roughly up to board sizeish.
KG_OPTION(double, noResultUtilityForWhite, 0.0) //Utility of having a no-result game (simple ko rules or nonterminating territory encore)
KG_OPTION(double, drawEquivalentWinsForWhite, 0.5) //Consider a draw to be this many wins and one minus this many losses.

//Search tree exploration parameters
KG_OPTION(double, cpuctExploration, 1.0)  //Constant factor on exploration, should also scale up linearly with magnitude of utility
KG_OPTION(double, cpuctExplorationLog, 0.0) //Constant factor on log-scaling exploration, should also scale up linearly with magnitude of utility
KG_OPTION(double, cpuctExplorationBase, 500) //Scale of number of visits at which log behavior starts having an effect

KG_OPTION(double, cpuctUtilityStdevPrior, 0.25)
KG_OPTION(double, cpuctUtilityStdevPriorWeight, 1.0)
KG_OPTION(double, cpuctUtilityStdevScale, 0.0)

KG_OPTION(double, fpuReductionMax, 0.2)   //Max amount to reduce fpu value for unexplore children
KG_OPTION(double, fpuLossProp, 0.0) //Scale fpu this proportion of the way towards assuming a move is a loss.

KG_OPTION(bool, fpuParentWeightByVisitedPolicy, false) //For fpu, blend between parent average and parent nn value based on proportion of policy visited.
KG_OPTION(double, fpuParentWeightByVisitedPolicyPow, 1.0) //If fpuParentWeightByVisitedPolicy, what power to raise the proportion of policy visited for blending.
KG_OPTION(double, fpuParentWeight, 0.0) //For fpu, 0 = use parent average, 1 = use parent nn value, interpolates between.

KG_OPTION(double, policyOptimism, 0.0) //Interpolate geometrically between raw policy and optimistic policy

//Tree value aggregation parameters
KG_OPTION(double, valueWeightExponent, 0.5) //Amount to apply a downweighting of children with very bad values relative to good ones
KG_OPTION(bool, useNoisePruning, false) //For computation of value, prune out weight that greatly exceeds what is justified by policy prior
KG_OPTION(double, noisePruneUtilityScale, 0.15) //The scale of the utility difference at which useNoisePruning has effect
KG_OPTION(double, noisePruningCap, 1e50) //Maximum amount of weight that noisePruning can remove

//Uncertainty weighting
KG_OPTION(bool, useUncertainty, false) //Weight visits by uncertainty
KG_OPTION(double, uncertaintyCoeff, 0.2) //The amount of visits weight that an uncertainty of 1 utility is.
KG_OPTION(double, uncertaintyExponent, 1.0) //Visits weight scales inversely with this power of the uncertainty
KG_OPTION(double, uncertaintyMaxWeight, 8.0) //Add minimum uncertainty so that the most weight a node can have is this

//Graph search
KG_OPTION(bool, useGraphSearch, false) //Enable graph search instead of tree search?
KG_OPTION(int, graphSearchRepBound, 11) //Rep bound to use for graph search transposition safety. Higher will reduce transpositions but be more safe.
KG_OPTION(double, graphSearchCatchUpLeakProb, 0.0) //Chance to perform a visit to deepen a branch anyways despite being behind on visit count.

//Root parameters
KG_OPTION(bool, rootNoiseEnabled, false)
KG_OPTION(double, rootDirichletNoiseTotalConcentration, 10.83) //Same as alpha * board size, to match alphazero this might be 0.03 * 361, total number of balls in the urn
KG_OPTION(double, rootDirichletNoiseWeight, 0.25) //Policy at root is this weight * noise + (1 - this weight) * nn policy

KG_OPTION(double, rootPolicyTemperature, 1.0) //At the root node, scale policy probs by this power
KG_OPTION(double, rootPolicyTemperatureEarly, 1.0) //At the root node, scale policy probs by this power, early in the game
KG_OPTION(double, rootFpuReductionMax, 0.2) //Same as fpuReductionMax, but at root
KG_OPTION(double, rootFpuLossProp, 0.0) //Same as fpuLossProp, but at root
KG_OPTION(int, rootNumSymmetriesToSample, 1) //For the root node, sample this many random symmetries (WITHOUT replacement) and average the results together.
KG_OPTION(bool, rootSymmetryPruning, false) //For the root node, search only one copy of each symmetrically equivalent move.
//We use the min of these two together, and also excess visits get pruned if the value turns out bad.
KG_OPTION(double, rootDesiredPerChildVisitsCoeff, 0.0) //Funnel sqrt(this * policy prob * total visits) down any given child that receives any visits at all at the root

KG_OPTION(double, rootPolicyOptimism, 0.0) //Interpolate geometrically between raw policy and optimistic policy

//Parameters for choosing the move to play
KG_OPTION(double, chosenMoveTemperature, 0.0) //Make move roughly proportional to visit count ** (1/chosenMoveTemperature)
KG_OPTION(double, chosenMoveTemperatureEarly, 0.0) //Temperature at start of game
KG_OPTION(double, chosenMoveTemperatureHalflife, 19) //Halflife of decay from early temperature to temperature for the rest of the game, scales for board sizes other than 19.
KG_OPTION(double, chosenMoveTemperatureOnlyBelowProb, 1.0) //chosenMoveTemperature only begins dampening moves that pre-temperature are less likely than this.
KG_OPTION(double, chosenMoveSubtract, 0.0) //Try to subtract this many visits from every move prior to applying temperature
KG_OPTION(double, chosenMovePrune, 1.0) //Outright prune moves that have fewer than this many visits

KG_OPTION(bool, useLcbForSelection, false) //Using LCB for move selection?
KG_OPTION(double, lcbStdevs, 4.0) //How many stdevs a move needs to be better than another for LCB selection
KG_OPTION(double, minVisitPropForLCB, 0.05) //Only use LCB override when a move has this proportion of visits as the top move
KG_OPTION(bool, useNonBuggyLcb, false) //LCB was very minorly buggy as of pre-v1.8. Set to true to fix.

//Mild behavior hackery
KG_OPTION(double, rootEndingBonusPoints, 0.0) //Extra bonus (or penalty) to encourage good passing behavior at the end of the game.
KG_OPTION(bool, rootPruneUselessMoves, false) //Prune moves that are entirely useless moves that prolong the game.
KG_OPTION(bool, conservativePass, false) //Never assume one's own pass will end the game.
KG_OPTION(bool, fillDameBeforePass, false) //When territory scoring, heuristically discourage passing before filling the dame.
KG_SEARCH_FIELD(Player, avoidMYTDaggerHackPla, C_EMPTY, nullptr) //Hacky hack to avoid a particular pattern that gives some KG nets some trouble. Should become unnecessary in the future.
KG_OPTION(double, wideRootNoise, 0.0) //Explore at the root more widely
KG_OPTION(bool, enablePassingHacks, false) //Enable some hacks that mitigate rare instances when passing messes up deeper searches.
KG_OPTION(bool, enableMorePassingHacks, false) //Always weightless search passing and non passing moves when a pass would end the phase after a few visits.
//Whether to compute pass-alive areas as if multi-stone suicide were always legal regardless of the actual suicide
//rule, for game end/scoring within the search tree and for nn input featurization.
//Auto = do so if and only if the neural net declares that it expects this. See BoardHistoryModes.
KG_OPTION(enabled_t, alwaysComputePassAliveUnderSuicideRules, enabled_t::Auto)
//Whether territory scoring with TaxRule NONE excludes empty points adjacent to chains in atari (rules version 3),
//for game end/scoring within the search tree and for nn input featurization.
//Auto = do so if and only if the neural net declares that it expects this. See BoardHistoryModes.
KG_OPTION(enabled_t, excludeTerritoryAdjacentToAtari, enabled_t::Auto)

KG_OPTION(double, playoutDoublingAdvantage, 0.0) //Play as if we have this many doublings of playouts vs the opponent
KG_OPTION(Player, playoutDoublingAdvantagePla, C_EMPTY) //Negate playoutDoublingAdvantage when making a move for the opponent of this player. If empty, opponent of the root player.

//Opponent modeling. One player in the search is modeled as searching with only this many visits per node.
//Once a node where the capped player is to move reaches this many visits, we take a snapshot of the child weight distribution
//and all further visits at that node are allocated to keep the child weight distribution as close as possible to the snapshot
//rather than following PUCT.
//The snapshot fixes how visits are distributed, but not how the node's value is computed from its children.
//useNoisePruning and valueWeightExponent still reweight the children by their current values, so for strict modeling,
//disabling those features for the whole search may be preferred.
//Equals 0 when there is no cap. 1 is not allowed, since a node with 1 visit has no child visits to take a distribution from.
KG_OPTION(int64_t, visitCapContempt, 0)
//The player capped by visitCapContempt, or the opponent of Search::plaThatSearchIsFor if empty.
KG_OPTION(Player, visitCapContemptPla, C_EMPTY)

KG_SEARCH_FIELD(double, avoidRepeatedPatternUtility, 0.0, nullptr) //Have the root player avoid repeating similar shapes, penalizing this much utility per instance.

KG_OPTION(float, nnPolicyTemperature, 1.0f) //Scale neural net policy probabilities by this temperature, applies everywhere in the tree
KG_SEARCH_FIELD(bool, antiMirror, false, nullptr) //Enable anti-mirroring logic

//Ignore history prior to the root of the search. This is enforced strictly only for the root node of the
//search. Deeper nodes may see history prior to the root of the search if searches were performed from earlier positions
//and those gamestates were also reached by those earlier searches with the nn evals cached.
//This is true even without tree reuse.
KG_OPTION(bool, ignorePreRootHistory, false)
KG_OPTION(bool, ignoreAllHistory, false) //Always ignore history entirely

KG_OPTION(double, subtreeValueBiasFactor, 0.0) //Dynamically adjust neural net utilties based on empirical stats about their errors in search
KG_OPTION(int32_t, subtreeValueBiasTableNumShards, 65536) //Number of shards for subtreeValueBiasFactor for initial hash lookup and mutexing
KG_OPTION(double, subtreeValueBiasFreeProp, 0.8) //When a node is no longer part of the relevant search tree, only decay this proportion of the weight.
KG_OPTION(double, subtreeValueBiasWeightExponent, 0.5) //When computing empiricial bias, weight subtree results by childvisits to this power.

KG_SEARCH_FIELD(bool, useEvalCache, false, nullptr)
KG_SEARCH_FIELD(int64_t, evalCacheMinVisits, 100, nullptr)

//Threading-related
KG_SEARCH_FIELD(int, nodeTableShardsPowerOfTwo, 16, nullptr) //Controls number of shards of node table for graph search transposition lookup
KG_OPTION(double, numVirtualLossesPerThread, 3.0) //Number of virtual losses for one thread to add

//Asyncbot
KG_SEARCH_FIELD(int, numThreads, 1, "numSearchThreads") //Number of threads
KG_OPTION(double, minPlayoutsPerThread, 0.0) //If the number of playouts to perform per thread is smaller than this, cap the number of threads used.
KG_OPTION(int64_t, maxVisits, ((int64_t)1) << 50) //Max number of playouts from the root to think for, counting earlier playouts from tree reuse
KG_OPTION(int64_t, maxPlayouts, ((int64_t)1) << 50) //Max number of playouts from the root to think for, not counting earlier playouts from tree reuse
KG_OPTION(double, maxTime, 1.0e20) //Max number of seconds to think for

//Same caps but when pondering
KG_OPTION(int64_t, maxVisitsPondering, ((int64_t)1) << 50)
KG_OPTION(int64_t, maxPlayoutsPondering, ((int64_t)1) << 50)
KG_OPTION(double, maxTimePondering, 1.0e20)

//Amount of time to reserve for lag when using a time control
KG_OPTION(double, lagBuffer, 0.0)

//Human-friendliness
KG_OPTION(double, searchFactorAfterOnePass, 1.0) //Multiply playouts and visits and time by this much after a pass by the opponent
KG_OPTION(double, searchFactorAfterTwoPass, 1.0) //Multiply playouts and visits and time by this after two passes by the opponent

//Time control
KG_OPTION(double, treeReuseCarryOverTimeFactor, 0.0) //Assume we gain this much "time" on the next move purely from % tree preserved * time spend on that tree.
KG_OPTION(double, overallocateTimeFactor, 1.0) //Prefer to think this factor longer than recommended by base level time control
KG_OPTION(double, midgameTimeFactor, 1.0) //Think this factor longer in the midgame, proportional to midgame weight
KG_OPTION(double, midgameTurnPeakTime, 130.0) //The turn considered to have midgame weight 1.0, rising up from 0.0 in the opening, for 19x19
KG_OPTION(double, endgameTurnTimeDecay, 100.0) //The scale of exponential decay of midgame weight back to 1.0, for 19x19
KG_OPTION(double, obviousMovesTimeFactor, 1.0) //Think up to this factor longer on obvious moves, weighted by obviousness
KG_OPTION(double, obviousMovesPolicyEntropyTolerance, 0.30) //What entropy does the policy need to be at most to be (1/e) obvious?
KG_OPTION(double, obviousMovesPolicySurpriseTolerance, 0.15) //What logits of surprise does the search result need to be at most to be (1/e) obvious?

KG_OPTION(double, futileVisitsThreshold, 0.0) //If a move would not be able to match this proportion of the max visits move in the time or visit or playout cap remaining, prune it.

//Human SL network
KG_SEARCH_FIELD(SGFMetadata, humanSLProfile, SGFMetadata(), nullptr)  //For any human SL model, make the net predict this rank / source / profile of player.
KG_OPTION(double, humanSLCpuctExploration, 1.0)  //Use this cpuct for -human-model. This divided by sqrt(visits) is the utility diff to majorly affect the posterior.
KG_OPTION(double, humanSLCpuctPermanent, 0.0)    //Same, but multiplied by sqrt(visits). This is the utility diff to majorly affect the posterior.

//Probability that a playout selects a move using the human SL net instead of the main net.
//Weightless - search the move to better judge it but do NOT weight that playout for the parent's value.
//Weightful - search the move and DO weight that playout for the parent's value. (Note: consider disabling useNoisePruning, which uses katago's policy).
KG_OPTION(double, humanSLRootExploreProbWeightless, 0.0)
KG_OPTION(double, humanSLRootExploreProbWeightful, 0.0)
KG_OPTION(double, humanSLPlaExploreProbWeightless, 0.0)
KG_OPTION(double, humanSLPlaExploreProbWeightful, 0.0)
KG_OPTION(double, humanSLOppExploreProbWeightless, 0.0)
KG_OPTION(double, humanSLOppExploreProbWeightful, 0.0)

//These three are PRIOR to the normal chosenMoveTemperature.
KG_OPTION(double, humanSLChosenMoveProp, 0.0) //Proportion of final move selection probability using human SL policy
KG_OPTION(bool, humanSLChosenMoveIgnorePass, false) //If true, ignore human SL pass probability and use KataGo's passing logic
KG_OPTION(double, humanSLChosenMovePiklLambda, 1000000000.0) //Shift the final move selection significantly in response to utility differences this large.

#undef KG_OPTION
