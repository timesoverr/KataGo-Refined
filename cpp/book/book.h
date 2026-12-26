
#ifndef BOOK_BOOK_H_
#define BOOK_BOOK_H_

#include <atomic>

#include "../core/global.h"
#include "../core/hash.h"
#include "../core/rand.h"
#include "../core/logger.h"
#include "../core/config_parser.h"
#include "../game/boardhistory.h"

struct BookHash {
  Hash128 historyHash;
  Hash128 stateHash;

  BookHash();
  BookHash(Hash128 historyHash, Hash128 situationHash);

  bool operator<(const BookHash& other) const;
  bool operator>(const BookHash& other) const;
  bool operator<=(const BookHash& other) const;
  bool operator>=(const BookHash& other) const;
  bool operator==(const BookHash& other) const;
  bool operator!=(const BookHash& other) const;

  BookHash operator^(const BookHash& other) const;
  BookHash operator|(const BookHash& other) const;
  BookHash operator&(const BookHash& other) const;
  BookHash& operator^=(const BookHash& other);
  BookHash& operator|=(const BookHash& other);
  BookHash& operator&=(const BookHash& other);

  // Get book hash, and the symmetry to apply so that hist aligns with book nodes for its current position, (histspace -> nodespace)
  // and the list of symmetries such that book node is invariant under those symmetries.
  static void getHashAndSymmetry(const BoardHistory& hist, int repBound, BookHash& hashRet, int& symmetryToAlignRet, std::vector<int>& symmetriesRet, int bookVersion);

  friend std::ostream& operator<<(std::ostream& out, const BookHash& other);
  std::string toString() const { return stateHash.toString() + historyHash.toString(); }
  static BookHash ofString(const std::string& s);
};

struct BookMove {
  // If you play *move* from this position, you will reach the child node in some orientation...
  Loc move = Board::NULL_LOC;
  // The symmetry you need to apply to a board aligned with this node so that it aligns with the child node's orientation. (nodespace -> childnodespace)
  int symmetryToAlign = 0;
  // The hash of the child node that you reach.
  BookHash hash{};

  // The policy prior of this move from the neural net.
  double rawPolicy = 0.0;

  // Computed and filled in dynamically when costs are computed/recomputed.
  double costFromRoot = 0.0;
  bool isWLPV = false; // Is this node the best winloss move from its parent?
  double biggestWLCostFromRoot = 0.0; // Largest single cost due to winloss during path from root

  BookMove();
  BookMove(Loc move, int symmetryToAlign, const BookHash& hash, double rawPolicy);

  // Apply symmetry to this BookMove.
  BookMove getSymBookMove(int symmetry, int xSize, int ySize) const;
};

struct BookValues {
  // All values for which the player perspective matters are from white's perspective.
  double winLossValue = 0.0;
  double scoreMean = 0.0;
  double sharpScoreMeanRaw = 0.0;

  // Average short term error of nodes in the search. Probably correlated with the confidence
  // of this node, but not necessarily being a meaningful measure of it directly.
  double winLossError = 0.0;
  double scoreError = 0.0;
  // Stdev to the end of the whole game.
  double scoreStdev = 0.0;

  double maxPolicy = 0.0;
  double weight = 0.0;
  double visits = 0.0;

  // Computed, not saved
  double sharpScoreMeanClamped = 0.0;
  double posteriorPolicy = 0.0;

  double getAdjustedWinLossError(const Rules& rules) const;
  double getAdjustedScoreError(const Rules& rules) const;
};
struct RecursiveBookValues {
  // Recursively computed via minimax
  double winLossValue = 0.0;
  double scoreMean = 0.0;
  double sharpScoreMean = 0.0;
  double winLossLCB = 0.0; // minimaxing winLossValue - winLossError * errorFactor
  double scoreLCB = 0.0;   // minimaxing scoreMean - scoreError * errorFactor
  double scoreFinalLCB = 0.0;   // minimaxing scoreMean - scoreStdev * errorFactor
  double winLossUCB = 0.0; // minimaxing winLossValue + winLossError * errorFactor
  double scoreUCB = 0.0;   // minimaxing scoreMean + scoreError * errorFactor
  double scoreFinalUCB = 0.0;   // minimaxing scoreMean + scoreError * errorFactor

  // Weighted by sum
  double weight = 0.0;
  double visits = 0.0;

  // Count of visits, but downweighting highly nonmonotonic visit counts
  // such as when an unimportant bad move happens to transpose to a variation
  // with a lot more visits
  double adjustedVisits = 0.0;
};

class SymBookNode;
class ConstSymBookNode;
class Book;
class MutexPool;

class BookNode {
  const BookHash hash;
  Book* const book;  // Non-owning pointer to the book that has this node.
  const Player pla;
  const std::vector<int> symmetries; // List of symmetries under which this position is invariant

  // -----------------------------------------------------------------------------------------------------------
  // Values that the book construction algorithm should set
  // -----------------------------------------------------------------------------------------------------------

  // Values based on a search of this node alone, excluding all moves covered by current children.
  // Basically, the book tries to be comprehensive as to its evaluations - not only does it expand the
  // most plausible moves as children and compute/store their values (via `recursiveValues`), but all
  // remaining legal moves that aren't present as children of the node are still "covered" by an explicit
  // search restricted to that set of remaining moves, whose values are recorded here in `thisValuesNotInBook`.
  // At leaf nodes, this will of course be just the value of the node and the same as recursiveValues,
  // since there are no further children to exclude.
  BookValues thisValuesNotInBook{};

  bool canExpand = true; // Set to false to never attempt to add more children to this node.
  bool canReExpand = true; // Set to false to disable reexpansion on this node for this run (not saved for future loads of book).

  // -----------------------------------------------------------------------------------------------------------
  // Values maintained by the book
  // -----------------------------------------------------------------------------------------------------------
  std::map<Loc,BookMove> moves{};
  std::vector<std::pair<BookHash,Loc>> parents{}; // Locations are in the parent's alignment space
  int64_t bestParentIdx = 0; // Lowest cost parent, updated whenever costs are recomputed.

  // RecursiveValues is computed based on minimaxing over the book nodes, i.e. at P_WHITE nodes it maximizes
  // over the recursiveValues of all children together with thisValuesNotInBook, and at P_BLACK nodes it
  // minimizes over all of them.
  RecursiveBookValues recursiveValues{};

  int minDepthFromRoot = 0;    // Minimum number of moves to reach this node from root
  double minCostFromRoot = 0;  // Minimum sum of BookMove cost to reach this node from root
  double thisNodeExpansionCost = 0;  // The cost for picking this node to expand further.
  double minCostFromRootWLPV = 0;  // minCostFromRoot of the cheapest node that this node is the winLoss pv of.
  bool expansionIsWLPV = false; // True if the winloss PV for this node is to expand it, rather than an existing child.
  double biggestWLCostFromRoot = 0; // Largest single cost due to winloss during path from root

  std::atomic<int> visitedFlag{0}; // Used for multithreaded coordination

  BookNode(const BookHash& hash, Book* book, Player pla, const std::vector<int>& symmetries);
  ~BookNode();
  BookNode(const BookNode&) = delete;
  BookNode& operator=(const BookNode&) = delete;
  BookNode(BookNode&& other) = delete;
  BookNode& operator=(BookNode&& other) = delete;

  friend class ConstSymBookNode;
  friend class SymBookNode;
  friend class Book;

public:
  void corruptRecursiveValuesOnlyForTesting(Rand& rand);
  void corruptNodeCostsOnlyForTesting(Rand& rand);
};

class SymBookNode {
  BookNode* node;
  int symmetryOfNode;  // The symmetry applied to node to get this SymBookNode. (nodespace -> symbooknodespace)
  int invSymmetryOfNode;  // The symmetry to apply to SymBookNode locs to convert them to node locs. (symbooknodespace -> nodespace)

  SymBookNode(std::nullptr_t);
  SymBookNode(BookNode* node, int symmetry);

 public:
  SymBookNode();
  SymBookNode(const SymBookNode& other) = default;
  SymBookNode& operator=(const SymBookNode& other) = default;

  bool isNull() const { return node == nullptr; }
  SymBookNode applySymmetry(int symmetry) const;

  bool isMoveInBook(Loc move) const;
  int numUniqueMovesInBook() const;
  std::vector<BookMove> getUniqueMovesInBook() const;
  // Replace the raw policy prior recorded for a move that is in the book, or any move equivalent to it under the
  // node's symmetries. Returns false and changes nothing if the move is not in the book.
  bool setRawPolicyOfMoveInBook(Loc move, double rawPolicy);

  Player pla() const { return node->pla; }
  BookHash hash() const { return node->hash; }
  std::vector<int> getSymmetries() const;

  BookValues& thisValuesNotInBook();
  bool& canExpand();
  bool& canReExpand();
  const RecursiveBookValues& recursiveValues() const;
  int minDepthFromRoot() const;
  double minCostFromRoot() const;
  double totalExpansionCost() const;

  // For testing purposes only - allows direct access to internal node
  BookNode* getNodeForTesting() { return node; }

  // Returns NULL for the root or if somehow a parent is not found
  SymBookNode canonicalParent() const;

  SymBookNode follow(Loc move) const;

  // Returns NULL if the move is not legal OR the move is not in the book.
  SymBookNode playMove(Board& board, BoardHistory& hist, Loc move) const;
  // Returns NULL if the move is not legal. The move *must* not be in the book.
  SymBookNode playAndAddMove(Board& board, BoardHistory& hist, Loc move, double rawPolicy, bool& childIsTransposing);

  // Returns false and does not modify ret if playing the moves in the book to reach here hit an illegal move.
  // Fills moveHistoryRet with the sequence of moves played. If there is an illegal move, includes the illegal move.
  // This should only happen if a book was loaded from disk that is corrupted, or else only astronomically rarely on hash collisions.
  bool getBoardHistoryReachingHere(BoardHistory& ret, std::vector<Loc>& moveHistoryRet) const;
  bool getBoardHistoryReachingHere(BoardHistory& ret, std::vector<Loc>& moveHistoryRet, std::vector<double>& winlossRet) const;

  friend class ConstSymBookNode;
  friend class Book;
};

class ConstSymBookNode {
  const BookNode* node;
  int symmetryOfNode;  // The symmetry applied to node to get this ConstSymBookNode. (nodespace -> symbooknodespace)
  int invSymmetryOfNode;  // The symmetry to apply to ConstSymBookNode locs to convert them to node locs. (symbooknodespace -> nodespace)

  ConstSymBookNode(std::nullptr_t);
  ConstSymBookNode(const BookNode* node, int symmetry);

 public:
  ConstSymBookNode();
  ConstSymBookNode(const SymBookNode& other);
  ConstSymBookNode(const ConstSymBookNode& other) = default;
  ConstSymBookNode& operator=(const SymBookNode& other);
  ConstSymBookNode& operator=(const ConstSymBookNode& other) = default;

  bool isNull() const { return node == nullptr; }
  ConstSymBookNode applySymmetry(int symmetry) const;

  Player pla() const { return node->pla; }
  BookHash hash() const { return node->hash; }
  std::vector<int> getSymmetries() const;

  bool isMoveInBook(Loc move) const;
  int numUniqueMovesInBook() const;
  std::vector<BookMove> getUniqueMovesInBook() const;

  const BookValues& thisValuesNotInBook() const;
  bool canExpand() const;
  bool canReExpand() const;
  const RecursiveBookValues& recursiveValues() const;
  int minDepthFromRoot() const;
  double minCostFromRoot() const;
  double totalExpansionCost() const;

  // Returns NULL for the root or if somehow a parent is not found
  ConstSymBookNode canonicalParent() const;

  ConstSymBookNode follow(Loc move) const;
  // Returns NULL if the move is not legal OR the move is not in the book.
  ConstSymBookNode playMove(Board& board, BoardHistory& hist, Loc move) const;

  // Returns false and does not modify ret if playing the moves in the book to reach here hit an illegal move.
  // This should only happen if a book was loaded from disk that is corrupted, or else only astronomically rarely on hash collisions.
  bool getBoardHistoryReachingHere(BoardHistory& ret, std::vector<Loc>& moveHistoryRet) const;
  bool getBoardHistoryReachingHere(BoardHistory& ret, std::vector<Loc>& moveHistoryRet, std::vector<double>& winlossRet) const;

  friend class Book;
};

struct BookParams {
#define KG_BOOK_FIELD(name, init, low, high, cfg, legacy) double name = init;
#include "bookparams.inc"
#undef KG_BOOK_FIELD

  BookParams() = default;
  ~BookParams() = default;
  BookParams(const BookParams& other) = default;
  BookParams& operator=(const BookParams& other) = default;

  struct Comparison {
    std::string key;
    double configValue;
    double bookValue;
  };
  std::vector<Comparison> compareWithBook(const BookParams& book) const;
  static BookParams loadFromCfg(ConfigParser& cfg, int64_t maxVisits, int64_t maxVisitsForLeaves);

  void randomizeParams(Rand& rand, double stdevFactor);
};

// Book object for storing and minimaxing stats based on deep search, supports full tranposing symmetry handling.
// In the case where initialBoard is non-square, transpose symmetries are disallowed everywhere, so
// every node in the book always agrees on these. The tradeoff is that books don't work for
// rectangular boards in the wrong orientation, it's up to the user to manually do that.
class Book {
  static constexpr size_t NUM_HASH_BUCKETS = 2048;
  static const std::string BOOK_JS1;
  static const std::string BOOK_JS2;
  static const std::string BOOK_JS3;
  static const std::string BOOK_CSS;

 public:
  const int bookVersion;
  const Board initialBoard;
  const Rules initialRules;
  const Player initialPla;
  const int repBound;
  //The BoardHistoryModes under which all histories and hashes of this book are computed.
  //Recorded in the book file per-flag (absent flags = false).
  const BoardHistoryModes historyModes;

 private:
  BookParams params;

  std::map<BookHash,double> bonusByHash;
  std::map<BookHash,double> expandBonusByHash;
  std::map<BookHash,double> visitsRequiredByHash;
  std::map<BookHash,int> branchRequiredByHash;

  int initialSymmetry = 0; // The symmetry that needs to be applied to initialBoard to align it with rootNode. (initialspace -> rootnodespace)
  BookNode* root = nullptr;
  std::vector<BookNode*> nodes;
  std::map<BookHash,int64_t>* nodeIdxMapsByHash = nullptr;
  int64_t nextVisitedDoneValue = 1; // Next value to use for visitedFlag coordination in multithreaded operations
 public:
  Book(
    int bookVersion,
    const Board& board,
    const Rules& rules,
    Player initialPla,
    int repBound,
    const BoardHistoryModes& historyModes,
    BookParams params
  );
  ~Book();

  //Reads just the metadata header of a saved book file to get its recorded BoardHistoryModes
  //without loading the whole book. Absent keys (older book files) = false.
  static BoardHistoryModes readHistoryModesOfFileHeader(const std::string& fileName);
  static BoardHistoryModes readHistoryModesOfHeader(std::istream& in);

  //Versions 3 and 4 are identical to version 2 in format and hashing, except that version 3 may
  //record alwaysComputePassAliveUnderSuicideRules=true and version 4 may additionally record
  //excludeTerritoryAdjacentToAtari=true. A book flagged with a mode requires at least the version
  //that introduced that mode, so that older binaries reject it cleanly ("Unsupported book version")
  //instead of ignoring the unrecognized flag in the header and silently mis-hashing the book into a
  //disconnected mess. Each new mode therefore needs its own version bump.
  //All new books are written as the latest version, so new book files require this version of
  //KataGo or later to load, whether flagged or not.
  static constexpr int LATEST_BOOK_VERSION = 4;

  Book(const Book&) = delete;
  Book& operator=(const Book&) = delete;
  Book(Book&& other) = delete;
  Book& operator=(Book&& other) = delete;

  BoardHistory getInitialHist() const { return getInitialHist(0); }
  // Get the initial history, with symmetry applied
  BoardHistory getInitialHist(int symmetry) const;

  size_t size() const { return nodes.size(); }

  const BookParams& getParams() const;
  void setParams(const BookParams& params);

  std::map<BookHash,double> getBonusByHash() const;
  void setBonusByHash(const std::map<BookHash,double>& d);
  std::map<BookHash,double> getExpandBonusByHash() const;
  void setExpandBonusByHash(const std::map<BookHash,double>& d);
  std::map<BookHash,double> getVisitsRequiredByHash() const;
  void setVisitsRequiredByHash(const std::map<BookHash,double>& d);
  std::map<BookHash,int> getBranchRequiredByHash() const;
  void setBranchRequiredByHash(const std::map<BookHash,int>& d);

  // Gets the root node, in the orientation of the initial board.
  SymBookNode getRoot();
  ConstSymBookNode getRoot() const;

  // Walk down the book following hist and get the final node.
  // Returns a null SymBookNode if hist goes off the end of the book.
  SymBookNode get(const BoardHistory& hist);
  ConstSymBookNode get(const BoardHistory& hist) const;
  SymBookNode getByHash(const BookHash& hash);
  ConstSymBookNode getByHash(const BookHash& hash) const;

  void recompute(const std::vector<SymBookNode>& newAndChangedNodes);
  void recomputeEverything();
  void recomputeMultiThreaded(const std::vector<SymBookNode>& newAndChangedNodes, MutexPool& mutexPool, int numThreads);
  void recomputeEverythingMultiThreaded(MutexPool& mutexPool, int numThreads);

  std::vector<SymBookNode> getNextNToExpand(int n);
  std::vector<SymBookNode> getAllLeaves(double minVisits);
  std::vector<SymBookNode> getAllNodes();

  // Result for computeMinCostToChangeWinLoss
  struct MinCostResult {
    // Returns: minimum total cost and set of nodes (BookHashes) that need to change
    double totalCost;
    std::set<BookHash> nodes;

    MinCostResult() : totalCost(0.0), nodes() {}
    MinCostResult(double cost, const std::set<BookHash>& nodeSet) : totalCost(cost), nodes(nodeSet) {}
  };

  // Computes the minimum cost in PN-search-style for potentially proving a node's winLossValue
  // is at or beyond winLossValueThreshold.
  // costFunc: arbitrary function to compute cost for proving as a function of the
  //   thisValuesNotInBook OR the recursiveValues in case canReExpand and node.recursiveValues().visits <= params.maxVisitsForReExpansion,
  // edgeCost: also attach costs to edges of the book
  // and also gets passed the node as the first arg so it can depend on the node itself too.
  // increasing: true if we are proving >= threshold, false if we are trying to prove <= threshold
  // costCache can be reused across calls with same costFunc
  // resultCache can be reused across calls with same threshold/costFunc/increasing/pruneOverCost
  // pruneOverCost - if the cost is > this, quit early
  MinCostResult computeMinCostToChangeWinLoss(
    ConstSymBookNode node,
    const std::function<double(ConstSymBookNode)>& costFunc,
    const std::function<double(ConstSymBookNode, const BookMove&)>& edgeCost,
    double winLossValueThreshold,
    bool increasing,
    double pruneOverCost,
    std::map<BookHash,double>& costCache,
    std::map<BookHash,MinCostResult>& resultCache
  ) const;

  double getSortingValue(
    double plaFactor,
    double winLossValue,
    double scoreMean,
    double sharpScoreMeanClamped,
    double scoreLCB,
    double scoreUCB,
    double rawPolicy
  ) const;

  // Return the number of files written
  int64_t exportToHtmlDir(
    const std::string& dirName,
    const std::string& rulesLabel,
    const std::string& rulesLink,
    bool devMode,
    double htmlMinVisits,
    Logger& logger
  );

  void saveToFile(const std::string& fileName) const;
  void saveToStream(std::ostream& out) const;
  static Book* loadFromFile(const std::string& fileName, int numThreadsForRecompute=1);
  static Book* loadFromStream(std::istream& in, int numThreadsForRecompute=1);

 private:
  static Book* loadFromStreamHelper(std::istream& in, int numThreadsForRecompute, const std::string& sourceDesc);
  int64_t getIdx(const BookHash& hash) const;
  BookNode* get(const BookHash& hash);
  const BookNode* get(const BookHash& hash) const;
  BookNode* getAssertNotNull(const BookHash& hash);
  const BookNode* getAssertNotNull(const BookHash& hash) const;
  bool add(const BookHash& hash, BookNode* node);

  enum class DFSAction {
    recurse, // Recursively search this node
    skip,    // Don't recurse into this node but keep searching
    abort    // Abort the entire search
  };

  bool reverseDepthFirstSearchWithMoves(
    const BookNode* initialNode,
    bool preferLowCostParents,
    const std::function<DFSAction(const std::vector<const BookNode*>&, const std::vector<Loc>&)>& f
  ) const;

  bool reverseDepthFirstSearchWithPostF(
    BookNode* initialNode,
    const std::function<DFSAction(BookNode*)>& f,
    const std::function<void(BookNode*)>& postF,
    int visitedDoneValue
  );

  void iterateDirtyNodesPostOrder(
    const std::set<BookHash>& dirtyNodes,
    bool allDirty,
    const std::function<void(BookNode* node)>& f,
    Rand* randToShuffle,
    int visitedDoneValue
  );

  void iterateEntireBookPreOrder(
    const std::function<void(BookNode*)>& f,
    Rand* randToShuffle,
    int visitedDoneValue
  );

  void recomputeAdjustedVisits(
    BookNode* node,
    double notInBookVisits,
    double notInBookMaxRawPolicy,
    double notInBookWL,
    double notInBookScoreMean,
    double notInBookSharpScoreMean,
    double notInBookScoreLCB,
    double notInBookScoreUCB
  );

  void recomputeInternal(const std::vector<SymBookNode>* changed, MutexPool* pool, int numThreads);
  void recomputeNodeValues(BookNode* node);
  void recomputeNodeCost(BookNode* node);

  double getUtility(const RecursiveBookValues& values) const {
    return values.winLossValue + values.scoreMean * params.utilityPerScore;
  }

  MinCostResult computeMinCostToChangeWinLossHelper(
    const BookNode* node,
    const std::function<double(ConstSymBookNode)>& costFunc,
    const std::function<double(ConstSymBookNode, const BookMove&)>& edgeCost,
    double winLossValueThreshold,
    bool increasing,
    double pruneOverCost,
    std::map<BookHash,double>& costCache,
    std::map<BookHash,MinCostResult>& resultCache,
    std::set<BookHash>& visited
  ) const;

  friend class BookNode;
  friend class SymBookNode;
  friend class ConstSymBookNode;
};


#endif // BOOK_BOOK_H_
