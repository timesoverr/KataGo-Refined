#ifndef PROGRAM_PLAYSETTINGS_H_
#define PROGRAM_PLAYSETTINGS_H_

#include "../core/config_parser.h"
#include "../search/searchprint.h"

struct PlaySettings {
  //Play a bunch of mostly policy-distributed moves at the start to initialize a game.
  bool initGamesWithPolicy = false;
  double policyInitAreaProp = 0.0; //Avg number of moves is this * board area
  double startPosesPolicyInitAreaProp = 0.0; //Avg number of moves when using a starting position from sgf
  double compensateAfterPolicyInitProb = 0.0; //Chance to adjust komi to cancel the effect of imbalanced init
  double policyInitGammaShape = 1.0; //Controls the shape of policy init
  //Occasionally try some alternative moves and search the responses to them.
  double sidePositionProb = 0.0;

  //Temperature to use for placing handicap stones and for initializing the board position
  double policyInitAreaTemperature = 1.0;
  double handicapTemperature = 1.0;

  //Use this many visits in a short search to estimate the score, for adjusting komi
  int compensateKomiVisits = 20;
  //Matches only, instead of komiAuto. Each bot bids a fair komi, the higher bidder plays black, and komi is the average bid.
  bool komiBidding = false;
  //When NOT compensating komi, set the fair komi for white playing first rather than black playing first.
  double flipKomiProbWhenNoCompensate = 0.0;

  //Use this many visits in a short search to estimate the score, for computing lead
  int estimateLeadVisits = 10;
  //On each train position, estimate the lead in points with this probability
  double estimateLeadProb = 0.0;

  //Occasionally fork an entire new game to try out an experimental move in the opening
  double earlyForkGameProb = 0.0; //Expected number of early forked games per game
  double earlyForkGameExpectedMoveProp = 0.0; //Fork on average within the first board area * this prop moves
  double forkGameProb = 0.0; //Expected number of forked games per game
  int forkGameMinChoices = 1; //Fork between the favorite of this many random legal moves, at minimum
  int earlyForkGameMaxChoices = 1; //Fork between the favorite of this many random legal moves, at maximum
  int forkGameMaxChoices = 1; //Fork between the favorite of this many random legal moves, at maximum

  //Hack to make learning of seki easier - fork positions with different rules when we have sekis
  double sekiForkHackProb = 0.0;
  //Hack to improve learning of very weird komi and very lopsided positions
  bool fancyKomiVarying = false;

  //With this probability, use only this many visits for a move, and record it with only this weight
  double cheapSearchProb = 0;
  int cheapSearchVisits = 0;
  float cheapSearchTargetWeight = 0.0f;

  //Attenuate the number of visits used in positions where one player or the other is extremely winning
  bool reduceVisits = false;
  double reduceVisitsThreshold = 100.0; //When mcts value is more extreme than this
  int reduceVisitsThresholdLookback = 1; //Value must be more extreme over the last this many turns
  int reducedVisitsMin = 0; //Number of visits at the most extreme winrate
  float reducedVisitsWeight = 1.0f; //Amount of weight to put on the training sample at minimum visits winrate.

  //Probabilistically favor samples that had high policy surprise (kl divergence).
  double policySurpriseDataWeight = 0.0;
  //Probabilistically favor samples that had high winLossValue surprise (kl divergence).
  double valueSurpriseDataWeight = 0.0;
  //If true, value surprise (both for valueSurpriseDataWeight and for reanalyze selection) is the KL divergence
  //of this turn's own search value result from the raw neural net value prediction, instead of the KL divergence
  //of the smoothed forward-looking game result from that prediction. The search value surprise depends only on
  //information available at the time of the search, so it does not condition data weighting/selection on the
  //game's realized outcome, at the cost of not noticing surprises that only the actual continuation of the game
  //would reveal. Its typical magnitude is also smaller, so valueSurpriseDataWeight and
  //reanalyzeValueSurpriseWeight may need retuning when enabling this.
  bool useSearchValueSurprise = false;
  //Scale frequency weights for writing data by this
  double scaleDataWeight = 1.0;

  //After the game ends, select some cheap-search positions and redo them with a full search to record
  //as training data, favoring positions whose cheap search was surprising. Replaces the behavior where
  //sufficiently policy-surprising cheap searches would be recorded (at reduced weight) based on the cheap
  //search itself - note that this replaced behavior is disabled for cheap searches whenever useReanalyze is
  //true, even if reanalyzeProp is 0. It remains active for reduced-weight rows that are not cheap searches,
  //i.e. rows whose visits were reduced due to extreme winrates, including reanalyzed rows reduced that way.
  bool useReanalyze = false;
  //Number of positions reanalyzed is binomial with this probability on the number of cheap-search positions.
  double reanalyzeProp = 0.0;
  //Positions are drawn without replacement with probability proportional to
  //(reanalyzePolicySurpriseWeight * policySurprise + reanalyzeValueSurpriseWeight * valueSurprise) ** reanalyzeSurpriseExponent
  //where policySurprise and valueSurprise are those of the original cheap search.
  double reanalyzePolicySurpriseWeight = 1.0;
  double reanalyzeValueSurpriseWeight = 1.0;
  double reanalyzeSurpriseExponent = 1.0;
  //If true, reanalyzed positions are recorded exactly like normal full-search positions. If false, they omit many of the
  //targets derived from the final board and the actual game continuation (ownership, final score, future board
  //positions), but still record policy, lead, and value targets (which as usual blend the searched values of this
  //and later turns with the game outcome). This split is somewhat arbitrary (maybe some of the ownership and future board
  //targets are more specific-move-chosen-dependent).
  bool reanalyzeUseOutcomeTargets = true;

  //Record positions from within the search tree that had at least this many visits, recording only with this weight.
  bool recordTreePositions = false;
  int recordTreeThreshold = 0;
  float recordTreeTargetWeight = 0.0f;

  //Don't stochastically integerify target weights
  bool noResolveTargetWeights = false;

  //Resign conditions
  bool allowResignation = false;
  double resignThreshold = 0.0; //Require that mcts win value is less than this
  double resignConsecTurns = 1; //Require that both players have agreed on it continuously for this many turns, counting both players' turns

  //Enable full data recording and a variety of other minor tweaks applying only for self-play training.
  bool forSelfPlay = false;

  //Asymmetric playouts training
  double handicapAsymmetricPlayoutProb = 0.0; //Probability of asymmetric playouts on handicap games
  double normalAsymmetricPlayoutProb = 0.0; //Probability of asymmetric playouts on normal games
  double maxAsymmetricRatio = 2.0;
  //Minimum probability of makeGameFair for asymmetric games (a larger probability from another setting takes precedence).
  //With komiAuto, asymmetric games always start with komi that offsets the playout advantage, whether or not makeGameFair
  //is chosen. So for asymmetric games without handicap, this only sets how often komi is re-evened after the opening policy moves.
  double minAsymmetricCompensateKomiProb = 0.0;

  //Dynamic komi for matches
  double dynamicSelfKomiBonusMin = 0.0;
  double dynamicSelfKomiBonusMax = 0.0;
  double dynamicSelfKomiWinLossMin = -1.0;
  double dynamicSelfKomiWinLossMax = 1.0;

  //Record time taken per move
  bool recordTimePerMove = false;

  //How much of the search tree to write to the log after each move, when logSearchInfo is on.
  PrintTreeOptions logSearchTreeOptions;

  PlaySettings();
  ~PlaySettings();

  static PlaySettings loadForMatch(ConfigParser& cfg);
  static PlaySettings loadForGatekeeper(ConfigParser& cfg);
  static PlaySettings loadForSelfplay(ConfigParser& cfg, bool isDistributed);
};

#endif // PROGRAM_PLAYSETTINGS_H_
