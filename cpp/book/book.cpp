
#include "../book/book.h"

#include <fstream>
#include <optional>
#include "../core/parallel.h"
#include "../core/makedir.h"
#include "../core/test.h"
#include "../core/fancymath.h"
#include "../core/fileutils.h"
#include "../game/graphhash.h"
#include "../neuralnet/nninputs.h"
#include "../search/mutexpool.h"
#include "../external/nlohmann_json/json.hpp"

//------------------------
#include "../core/using.h"
//------------------------

using nlohmann::json;

static double square(double x) {
  return x * x;
}
static double pow3(double x) {
  return x * x * x;
}
static double pow7(double x) {
  double cube = x * x * x;
  return cube * cube * x;
}

// Clamp the score at contradicting the winloss too much for purposes of sorting
static double clampScoreForSorting(double score, double winLoss) {
  winLoss = std::max(-1.0, std::min(1.0, winLoss));
  double scoreLowerBound = (winLoss - 1.0) / (winLoss + 1.0 + 0.0001) * 2;
  double scoreUpperBound = -(-winLoss - 1.0) / (-winLoss + 1.0 + 0.0001) * 2;
  return std::max(scoreLowerBound, std::min(scoreUpperBound, score));
}

BookHash::BookHash()
:historyHash(),stateHash()
{}

BookHash::BookHash(Hash128 hhash, Hash128 shash)
:historyHash(hhash),stateHash(shash)
{}

bool BookHash::operator==(const BookHash& other) const
{return historyHash == other.historyHash && stateHash == other.stateHash;}

bool BookHash::operator!=(const BookHash& other) const
{return historyHash != other.historyHash || stateHash != other.stateHash;}

bool BookHash::operator>(const BookHash& other) const
{
  if(stateHash > other.stateHash) return true;
  if(stateHash < other.stateHash) return false;
  return historyHash > other.historyHash;
}
bool BookHash::operator>=(const BookHash& other) const
{
  if(stateHash > other.stateHash) return true;
  if(stateHash < other.stateHash) return false;
  return historyHash >= other.historyHash;
}
bool BookHash::operator<(const BookHash& other) const
{
  if(stateHash < other.stateHash) return true;
  if(stateHash > other.stateHash) return false;
  return historyHash < other.historyHash;
}
bool BookHash::operator<=(const BookHash& other) const
{
  if(stateHash < other.stateHash) return true;
  if(stateHash > other.stateHash) return false;
  return historyHash <= other.historyHash;
}

BookHash BookHash::operator^(const BookHash& other) const {
  return BookHash(historyHash ^ other.historyHash, stateHash ^ other.stateHash);
}
BookHash BookHash::operator|(const BookHash& other) const {
  return BookHash(historyHash | other.historyHash, stateHash | other.stateHash);
}
BookHash BookHash::operator&(const BookHash& other) const {
  return BookHash(historyHash & other.historyHash, stateHash & other.stateHash);
}
BookHash& BookHash::operator^=(const BookHash& other) {
  historyHash ^= other.historyHash;
  stateHash ^= other.stateHash;
  return *this;
}
BookHash& BookHash::operator|=(const BookHash& other) {
  historyHash |= other.historyHash;
  stateHash |= other.stateHash;
  return *this;
}
BookHash& BookHash::operator&=(const BookHash& other) {
  historyHash &= other.historyHash;
  stateHash &= other.stateHash;
  return *this;
}

std::ostream& operator<<(std::ostream& out, const BookHash& other)
{
  out << other.stateHash << other.historyHash;
  return out;
}

BookHash BookHash::ofString(const string& s) {
  if(s.size() != 64)
    throw IOError("Could not parse as BookHash: " + s);
  Hash128 stateHash = Hash128::ofString(s.substr(0,32));
  Hash128 historyHash = Hash128::ofString(s.substr(32,32));
  return BookHash(historyHash,stateHash);
}

// Just to fill out the extra 128 bits we have with another independent zobrist
static Hash128 getExtraPosHash(const Board& board) {
  Hash128 hash;
  Location::forEachPoint(board.x_size,board.y_size,[&](int, int, Loc loc) {
    hash ^= Board::ZOBRIST_BOARD_HASH2[loc][board.colors[loc]];
  });
  return hash;
}

void BookHash::getHashAndSymmetry(const BoardHistory& hist, int repBound, BookHash& hashRet, int& symmetryToAlignRet, vector<int>& symmetriesRet, int bookVersion) {
  Board boardsBySym[SymmetryHelpers::NUM_SYMMETRIES];
  BoardHistory histsBySym[SymmetryHelpers::NUM_SYMMETRIES];
  Hash128 accums[SymmetryHelpers::NUM_SYMMETRIES];

  // Make sure the book all matches orientation for rectangular boards.
  // Don't consider symmetries that change the lengths of x and y.
  // This also lets us be fairly lazy in the rest of the book implementation and not have to carefully consider every case whether
  // we need to swap xSize and ySize when passing into getSymLoc.
  int numSymmetries = (hist.getRecentBoard(0).x_size != hist.getRecentBoard(0).y_size) ?
    SymmetryHelpers::NUM_SYMMETRIES_WITHOUT_TRANSPOSE : SymmetryHelpers::NUM_SYMMETRIES;

  for(int symmetry = 0; symmetry < numSymmetries; symmetry++) {
    boardsBySym[symmetry] = SymmetryHelpers::getSymBoard(hist.initialBoard,symmetry);
    //Replay and hash under the same BoardHistoryModes as the history we're hashing.
    histsBySym[symmetry] = BoardHistory(boardsBySym[symmetry], hist.initialPla, hist.rules, hist.initialEncorePhase, hist.modes);
    accums[symmetry] = Hash128();
  }

  for(size_t i = 0; i<hist.moveHistory.size(); i++) {
    for(int symmetry = 0; symmetry < numSymmetries; symmetry++) {
      Loc moveLoc = SymmetryHelpers::getSymLoc(hist.moveHistory[i].loc, boardsBySym[symmetry], symmetry);
      Player movePla = hist.moveHistory[i].pla;
      // Add the next
      Hash128 nextHash;

      if(bookVersion >= 2) {
        constexpr double drawEquivalentWinsForWhite = 0.5;
        nextHash = GraphHash::getStateHash(histsBySym[symmetry],histsBySym[symmetry].presumedNextMovePla,drawEquivalentWinsForWhite);
      }
      // Old less-rigorous hashing
      else
        nextHash = boardsBySym[symmetry].pos_hash ^ Board::ZOBRIST_PLAYER_HASH[movePla];

      accums[symmetry].hash0 += nextHash.hash0;
      accums[symmetry].hash1 += nextHash.hash1;
      // Mix it up
      accums[symmetry].hash0 = Hash::splitMix64(accums[symmetry].hash0);
      accums[symmetry].hash1 = Hash::nasam(accums[symmetry].hash1);

      // Assume legal since we're only replaying moves from another history.
      histsBySym[symmetry].makeBoardMoveAssumeLegal(boardsBySym[symmetry], moveLoc, movePla, nullptr);
      if(boardsBySym[symmetry].simpleRepetitionBoundGt(moveLoc, repBound)) {
        accums[symmetry] = Hash128();
      }
    }
  }

  BookHash hashes[SymmetryHelpers::NUM_SYMMETRIES];
  for(int symmetry = 0; symmetry < numSymmetries; symmetry++) {
    Player nextPlayer = hist.presumedNextMovePla;
    constexpr double drawEquivalentWinsForWhite = 0.5;
    Hash128 stateHash = GraphHash::getStateHash(histsBySym[symmetry],nextPlayer,drawEquivalentWinsForWhite);
    hashes[symmetry] = BookHash(accums[symmetry] ^ getExtraPosHash(boardsBySym[symmetry]), stateHash);
  }

  if(bookVersion >= 2) {
    for(int symmetry = 0; symmetry < numSymmetries; symmetry++) {
      hashes[symmetry].historyHash.hash0 = Hash::murmurMix(hashes[symmetry].historyHash.hash0);
      hashes[symmetry].historyHash.hash1 = Hash::murmurMix(hashes[symmetry].historyHash.hash1);
      hashes[symmetry].stateHash.hash0 = Hash::murmurMix(hashes[symmetry].stateHash.hash0);
      hashes[symmetry].stateHash.hash1 = Hash::murmurMix(hashes[symmetry].stateHash.hash1);
    }
  }

  // Use the smallest symmetry that gives us the same hash
  int smallestSymmetry = 0;
  BookHash smallestHash;
  for(int symmetry = 0; symmetry < numSymmetries; symmetry++) {
    if(symmetry == 0 || hashes[symmetry] < smallestHash) {
      smallestSymmetry = symmetry;
      smallestHash = hashes[symmetry];
    }
  }

  hashRet = smallestHash;
  symmetryToAlignRet = smallestSymmetry;

  // Find all symmetries that preserve the smallestHash.
  symmetriesRet.clear();
  for(int symmetry = 0; symmetry < numSymmetries; symmetry++) {
    if(hashes[SymmetryHelpers::compose(smallestSymmetry,symmetry)] == smallestHash)
      symmetriesRet.push_back(symmetry);
  }
}

double BookValues::getAdjustedWinLossError(const Rules& /*rules*/) const {
  // Handle the problem where old model versions don't support error estimates and just treat as no error.
  return winLossError < 0 ? 0 : winLossError;
}

double BookValues::getAdjustedScoreError(const Rules& rules) const {
  // Handle the problem where old model versions don't support error estimates and just treat as no error.
  if(scoreError < 0)
    return 0;
  if(rules.gameResultWillBeInteger()) {
    double scoreVariance = scoreStdev * scoreStdev;
    // KataGo's formalization of the score variance in draw-allowed games will be systematically too high by 0.25
    // due to blurring of the score on the half-integer gridpoints.
    // Assumes drawEquivalentWinsForWhite = 0.5.
    double adjustedScoreVariance = scoreVariance - 0.25;
    // Make sure we don't go smaller than some tiny values
    if(adjustedScoreVariance < scoreVariance * 0.05)
      adjustedScoreVariance = scoreVariance * 0.05;
    return std::min(sqrt(adjustedScoreVariance),scoreError);
  }
  else {
    return std::min(scoreStdev,scoreError);
  }
}

// -----------------------------------------------------------------------------------------------------------

BookMove::BookMove() = default;

BookMove::BookMove(Loc mv, int s, const BookHash& h, double rp)
  :move(mv),
   symmetryToAlign(s),
   hash(h),
   rawPolicy(rp)
{}

BookMove BookMove::getSymBookMove(int symmetry, int xSize, int ySize) const {
  BookMove ret(
    SymmetryHelpers::getSymLoc(move,xSize,ySize,symmetry),
    // This needs to be the symmetry that transform's retspace -> childspace
    // symmetry is the transform from orig -> ret
    // symmetryToAlign is the transform from orig -> child.
    // Therefore invert(symmetry) + symmetryToAlign is correct.
    SymmetryHelpers::compose(SymmetryHelpers::invert(symmetry),symmetryToAlign),
    hash,
    rawPolicy
  );
  ret.costFromRoot = costFromRoot;
  ret.isWLPV = isWLPV;
  ret.biggestWLCostFromRoot = biggestWLCostFromRoot;
  return ret;
}

// -----------------------------------------------------------------------------------------------------------

BookNode::BookNode(const BookHash& h, Book* b, Player p, const vector<int>& syms)
  :hash(h),
   book(b),
   pla(p),
   symmetries(syms)
{}

BookNode::~BookNode() = default;

void BookNode::corruptRecursiveValuesOnlyForTesting(Rand& rand) {
  recursiveValues.winLossValue = rand.nextDouble(-1, 1);
  recursiveValues.scoreMean = rand.nextGaussian() * 10.0;
  recursiveValues.sharpScoreMean = rand.nextGaussian() * 10.0;
  recursiveValues.winLossLCB = rand.nextDouble(-1, 1);
  recursiveValues.scoreLCB = rand.nextGaussian() * 10.0;
  recursiveValues.scoreFinalLCB = rand.nextGaussian() * 10.0;
  recursiveValues.winLossUCB = rand.nextDouble(-1, 1);
  recursiveValues.scoreUCB = rand.nextGaussian() * 10.0;
  recursiveValues.scoreFinalUCB = rand.nextGaussian() * 10.0;
  recursiveValues.weight = rand.nextDouble(1, 100);
  recursiveValues.visits = rand.nextDouble(1, 100);
  recursiveValues.adjustedVisits = rand.nextDouble(1, 100);
}

void BookNode::corruptNodeCostsOnlyForTesting(Rand& rand) {
  minCostFromRoot = rand.nextDouble(0, 1000);
  thisNodeExpansionCost = rand.nextDouble(0, 1000);
  minCostFromRootWLPV = rand.nextDouble(0, 1000);
  biggestWLCostFromRoot = rand.nextDouble(0, 100);

  for(auto& movePair : moves) {
    movePair.second.costFromRoot = rand.nextDouble(0, 1000);
    movePair.second.biggestWLCostFromRoot = rand.nextDouble(0, 100);
  }
}

// -----------------------------------------------------------------------------------------------------------

SymBookNode::SymBookNode()
  :node(nullptr),
   symmetryOfNode(0),
   invSymmetryOfNode(0)
{}
ConstSymBookNode::ConstSymBookNode()
  :node(nullptr),
   symmetryOfNode(0),
   invSymmetryOfNode(0)
{}
SymBookNode::SymBookNode(std::nullptr_t)
  :node(nullptr),
   symmetryOfNode(0),
   invSymmetryOfNode(0)
{}
ConstSymBookNode::ConstSymBookNode(std::nullptr_t)
  :node(nullptr),
   symmetryOfNode(0),
   invSymmetryOfNode(0)
{}
SymBookNode::SymBookNode(BookNode* n, int s)
  :node(n),
   symmetryOfNode(s),
   invSymmetryOfNode(SymmetryHelpers::invert(s))
{}
ConstSymBookNode::ConstSymBookNode(const BookNode* n, int s)
  :node(n),
   symmetryOfNode(s),
   invSymmetryOfNode(SymmetryHelpers::invert(s))
{}
ConstSymBookNode::ConstSymBookNode(const SymBookNode& other)
  :node(other.node),
   symmetryOfNode(other.symmetryOfNode),
   invSymmetryOfNode(other.invSymmetryOfNode)
{}
ConstSymBookNode& ConstSymBookNode::operator=(const SymBookNode& other) {
  node = other.node;
  symmetryOfNode = other.symmetryOfNode;
  invSymmetryOfNode = other.invSymmetryOfNode;
  return *this;
}

SymBookNode SymBookNode::applySymmetry(int symmetry) const {
  // symmetry is the map from thisspace -> retspace
  // symmetryOfNode is the map from nodespace -> thisspace
  // The constructor will want the map from nodespace -> retspace
  return SymBookNode(node,SymmetryHelpers::compose(symmetryOfNode,symmetry));
}
ConstSymBookNode ConstSymBookNode::applySymmetry(int symmetry) const {
  return ConstSymBookNode(node,SymmetryHelpers::compose(symmetryOfNode,symmetry));
}

vector<int> SymBookNode::getSymmetries() const {
  vector<int> symmetries;
  symmetries.reserve(node->symmetries.size());
  for(int symmetry: node->symmetries)
    symmetries.push_back(SymmetryHelpers::compose(invSymmetryOfNode, symmetry, symmetryOfNode));
  return symmetries;
}
vector<int> ConstSymBookNode::getSymmetries() const {
  vector<int> symmetries;
  symmetries.reserve(node->symmetries.size());
  for(int symmetry: node->symmetries)
    symmetries.push_back(SymmetryHelpers::compose(invSymmetryOfNode, symmetry, symmetryOfNode));
  return symmetries;
}

bool SymBookNode::isMoveInBook(Loc move) const {
  return ConstSymBookNode(*this).isMoveInBook(move);
}
bool ConstSymBookNode::isMoveInBook(Loc move) const {
  assert(node != nullptr);
  for(int symmetry: node->symmetries) {
    // invSymmetryOfNode is the map (symbooknodespace -> nodespace)
    // symmetry is the map nodespace -> nodespace that we should look for alternative versions of a move.
    // There is only one way to compose them, which is to left-compose invSymmetryOfNode, so we left-compose it (and not right-compose it).
    symmetry = SymmetryHelpers::compose(invSymmetryOfNode, symmetry);
    if(contains(node->moves, SymmetryHelpers::getSymLoc(move, node->book->initialBoard, symmetry)))
      return true;
  }
  return false;
}

bool SymBookNode::setRawPolicyOfMoveInBook(Loc move, double rawPolicy) {
  assert(node != nullptr);
  for(int symmetry: node->symmetries) {
    // Same composition as in isMoveInBook.
    symmetry = SymmetryHelpers::compose(invSymmetryOfNode, symmetry);
    auto iter = node->moves.find(SymmetryHelpers::getSymLoc(move, node->book->initialBoard, symmetry));
    if(iter != node->moves.end()) {
      iter->second.rawPolicy = rawPolicy;
      return true;
    }
  }
  return false;
}

int SymBookNode::numUniqueMovesInBook() const {
  return ConstSymBookNode(*this).numUniqueMovesInBook();
}
int ConstSymBookNode::numUniqueMovesInBook() const {
  assert(node != nullptr);
  return (int)(node->moves.size());
}

vector<BookMove> SymBookNode::getUniqueMovesInBook() const {
  return ConstSymBookNode(*this).getUniqueMovesInBook();
}
vector<BookMove> ConstSymBookNode::getUniqueMovesInBook() const {
  assert(node != nullptr);
  vector<BookMove> ret;
  ret.reserve(node->moves.size());
  for(std::pair<Loc,BookMove> kv: node->moves) {
    ret.push_back(kv.second.getSymBookMove(symmetryOfNode, node->book->initialBoard.x_size, node->book->initialBoard.y_size));
  }
  return ret;
}

BookValues& SymBookNode::thisValuesNotInBook() {
  assert(node != nullptr);
  return node->thisValuesNotInBook;
}
const BookValues& ConstSymBookNode::thisValuesNotInBook() const {
  assert(node != nullptr);
  return node->thisValuesNotInBook;
}

bool& SymBookNode::canExpand() {
  assert(node != nullptr);
  return node->canExpand;
}
bool ConstSymBookNode::canExpand() const {
  assert(node != nullptr);
  return node->canExpand;
}
bool& SymBookNode::canReExpand() {
  assert(node != nullptr);
  return node->canReExpand;
}
bool ConstSymBookNode::canReExpand() const {
  assert(node != nullptr);
  return node->canReExpand;
}

const RecursiveBookValues& SymBookNode::recursiveValues() const {
  assert(node != nullptr);
  return node->recursiveValues;
}
const RecursiveBookValues& ConstSymBookNode::recursiveValues() const {
  assert(node != nullptr);
  return node->recursiveValues;
}

int SymBookNode::minDepthFromRoot() const {
  assert(node != nullptr);
  return node->minDepthFromRoot;
}
int ConstSymBookNode::minDepthFromRoot() const {
  assert(node != nullptr);
  return node->minDepthFromRoot;
}
double SymBookNode::minCostFromRoot() const {
  assert(node != nullptr);
  return node->minCostFromRoot;
}
double ConstSymBookNode::minCostFromRoot() const {
  assert(node != nullptr);
  return node->minCostFromRoot;
}
double SymBookNode::totalExpansionCost() const {
  assert(node != nullptr);
  return node->minCostFromRoot + node->thisNodeExpansionCost;
}
double ConstSymBookNode::totalExpansionCost() const {
  assert(node != nullptr);
  return node->minCostFromRoot + node->thisNodeExpansionCost;
}

SymBookNode SymBookNode::canonicalParent() const {
  if(node->parents.size() <= 0)
    return SymBookNode(nullptr);
  int64_t bestParentIdx = node->bestParentIdx;
  if(bestParentIdx < 0 || bestParentIdx >= node->parents.size())
    bestParentIdx = 0;
  BookNode* parent = node->book->get(node->parents[bestParentIdx].first);
  if(parent == nullptr)
    return SymBookNode(nullptr);
  auto iter = parent->moves.find(node->parents[bestParentIdx].second);
  if(iter == parent->moves.end())
    return SymBookNode(nullptr);
  const BookMove& moveFromParent = iter->second;
  // moveFromParent.symmetryToAlign is the map parentspace -> nodespace
  // symmetryOfNode is the map nodespace -> displayspace
  // For the constructor, we need the map parentspace -> displayspace
  return SymBookNode(parent,SymmetryHelpers::compose(moveFromParent.symmetryToAlign,symmetryOfNode));
}
ConstSymBookNode ConstSymBookNode::canonicalParent() const {
  if(node->parents.size() <= 0)
    return ConstSymBookNode(nullptr);
  int64_t bestParentIdx = node->bestParentIdx;
  if(bestParentIdx < 0 || bestParentIdx >= node->parents.size())
    bestParentIdx = 0;
  const BookNode* parent = node->book->get(node->parents[bestParentIdx].first);
  if(parent == nullptr)
    return ConstSymBookNode(nullptr);
  auto iter = parent->moves.find(node->parents[bestParentIdx].second);
  if(iter == parent->moves.end())
    return ConstSymBookNode(nullptr);
  const BookMove& moveFromParent = iter->second;
  // moveFromParent.symmetryToAlign is the map parentspace -> nodespace
  // symmetryOfNode is the map nodespace -> displayspace
  // For the constructor, we need the map parentspace -> displayspace
  return ConstSymBookNode(parent,SymmetryHelpers::compose(moveFromParent.symmetryToAlign,symmetryOfNode));
}

SymBookNode SymBookNode::follow(Loc move) const {
  assert(node != nullptr);
  for(int symmetry: node->symmetries) {
    // Same logic here, invSymmetryOfNode maps symbooknodespace -> nodespace
    symmetry = SymmetryHelpers::compose(invSymmetryOfNode, symmetry);
    auto iter = node->moves.find(SymmetryHelpers::getSymLoc(move, node->book->initialBoard, symmetry));
    if(iter != node->moves.end()) {
      const BookMove& bookMove = iter->second;
      BookNode* child = node->book->get(bookMove.hash);
      // Symmetry maps symbooknodespace -> nodespace orientation in which the move is found.
      // symmetryToAlign maps nodespace -> childspace
      // The constructor for this child SymBookNode expects the map childspace -> symbooknodespace
      // So we need to compose and invert.
      return SymBookNode(child,SymmetryHelpers::invert(SymmetryHelpers::compose(symmetry,bookMove.symmetryToAlign)));
    }
  }
  return SymBookNode(nullptr);
}
ConstSymBookNode ConstSymBookNode::follow(Loc move) const {
  assert(node != nullptr);
  for(int symmetry: node->symmetries) {
    // Same logic here, invSymmetryOfNode maps symbooknodespace -> nodespace
    symmetry = SymmetryHelpers::compose(invSymmetryOfNode, symmetry);
    auto iter = node->moves.find(SymmetryHelpers::getSymLoc(move, node->book->initialBoard, symmetry));
    if(iter != node->moves.end()) {
      const BookMove& bookMove = iter->second;
      const BookNode* child = node->book->get(bookMove.hash);
      // Same logic here, compose and invert.
      return ConstSymBookNode(child,SymmetryHelpers::invert(SymmetryHelpers::compose(symmetry,bookMove.symmetryToAlign)));
    }
  }
  return ConstSymBookNode(nullptr);
}

SymBookNode SymBookNode::playMove(Board& board, BoardHistory& hist, Loc move) const {
  SymBookNode ret = follow(move);
  if(ret.isNull())
    return SymBookNode(nullptr);
  if(!hist.isLegal(board,move,node->pla))
    return SymBookNode(nullptr);
  hist.makeBoardMoveAssumeLegal(board,move,node->pla,nullptr);
  return ret;
}
ConstSymBookNode ConstSymBookNode::playMove(Board& board, BoardHistory& hist, Loc move) const {
  ConstSymBookNode ret = follow(move);
  if(ret.isNull())
    return ConstSymBookNode(nullptr);
  if(!hist.isLegal(board,move,node->pla))
    return ConstSymBookNode(nullptr);
  hist.makeBoardMoveAssumeLegal(board,move,node->pla,nullptr);
  return ret;
}

SymBookNode SymBookNode::playAndAddMove(Board& board, BoardHistory& hist, Loc move, double rawPolicy, bool& childIsTransposing) {
  assert(node != nullptr);
  assert(!isMoveInBook(move));
  childIsTransposing = false;

  if(!hist.isLegal(board,move,node->pla))
    return SymBookNode(nullptr);

  int xSize = node->book->initialBoard.x_size;
  int ySize = node->book->initialBoard.y_size;

  // Transform the move into the space of the node
  Loc symMove = SymmetryHelpers::getSymLoc(move,xSize,ySize,invSymmetryOfNode);

  // Find the symmetry for move that prefers the upper right corner if possible.
  // Maximize x first, then minimize y next
  // Although, this will only work politely for the initial empty board. Past that, it will really be just whatever orientation gets
  // chosen canonically for the board. Which is fine, I guess.
  // Even if the symmetry equivalence code isn't perfect, this should never choose an outright illegal move except for true hash
  // collisions because the state hash accounts for all ko and superko prohibitions, so at worst we'll be
  // just playing the wrong child node out.
  Loc bestLoc = symMove;
  int bestSymmetry = 0;
  for(int symmetry: node->symmetries) {
    if(symmetry == 0)
      continue;
    Loc symLoc = SymmetryHelpers::getSymLoc(symMove,xSize,ySize,symmetry);
    int symX = Location::getX(symLoc,xSize);
    int symY = Location::getY(symLoc,xSize);
    int bestX = Location::getX(bestLoc,xSize);
    if(int bestY = Location::getY(bestLoc,xSize); symX > bestX || (symX == bestX && symY < bestY)) {
      bestLoc = symLoc;
      bestSymmetry = symmetry;
    }
  }

  hist.makeBoardMoveAssumeLegal(board,move,node->pla,nullptr);
  BookHash childHash;
  int symmetryToAlignToChild;
  vector<int> symmetriesOfChild;
  BookHash::getHashAndSymmetry(hist, node->book->repBound, childHash, symmetryToAlignToChild, symmetriesOfChild, node->book->bookVersion);

  // Okay...
  // A: invSymmetryOfNode is the transform from SymBookNode space -> BookNode space
  // B: bestSymmetry is the transform from BookNode space -> polite BookNode space
  // C: symmetryToAlignToChild is the transform from SymBookNode space -> child space
  //
  // We need to fill newBookMove with the transform from polite BookNode space -> child space.
  // So we need to compose invert(B) and invert(A) and C
  // We need to return back to the user for the child SymBookNode the symmetry mapping child space -> SymBookNode space
  // So we need to use invert(C)

  BookNode* child = node->book->get(childHash);
  if(child == nullptr) {
    child = new BookNode(childHash, node->book, hist.presumedNextMovePla, symmetriesOfChild);
    bool suc = node->book->add(childHash,child);
    testAssert(suc);
    childIsTransposing = false;
  }
  else {
    childIsTransposing = true;
  }
  child->parents.emplace_back(node->hash, bestLoc);

  BookMove newBookMove(
    bestLoc,
    SymmetryHelpers::compose(SymmetryHelpers::invert(bestSymmetry),symmetryOfNode,symmetryToAlignToChild),
    childHash,
    rawPolicy
  );
  node->moves[bestLoc] = newBookMove;
  return SymBookNode(child,SymmetryHelpers::invert(symmetryToAlignToChild));
}

bool SymBookNode::getBoardHistoryReachingHere(BoardHistory& ret, vector<Loc>& moveHistoryRet) const {
  vector<double> winLossRet;
  return getBoardHistoryReachingHere(ret,moveHistoryRet,winLossRet);
}
bool ConstSymBookNode::getBoardHistoryReachingHere(BoardHistory& ret, vector<Loc>& moveHistoryRet) const {
  vector<double> winLossRet;
  return getBoardHistoryReachingHere(ret,moveHistoryRet,winLossRet);
}
bool SymBookNode::getBoardHistoryReachingHere(BoardHistory& ret, vector<Loc>& moveHistoryRet, vector<double>& winlossRet) const {
  return ConstSymBookNode(*this).getBoardHistoryReachingHere(ret,moveHistoryRet,winlossRet);
}
bool ConstSymBookNode::getBoardHistoryReachingHere(BoardHistory& ret, vector<Loc>& moveHistoryRet, vector<double>& winlossRet) const {
  assert(node != nullptr);
  const Book* book = node->book;
  vector<const BookNode*> pathFromRoot;
  vector<Loc> movesFromRoot;
  bool suc = node->book->reverseDepthFirstSearchWithMoves(
    node,
    true, // Prefer low cost parents
    [&book,&pathFromRoot,&movesFromRoot](const vector<const BookNode*>& stack, const vector<Loc>& moveStack) {
      if(stack.back() == book->root) {
        pathFromRoot = vector<const BookNode*>(stack.rbegin(),stack.rend());
        movesFromRoot = vector<Loc>(moveStack.rbegin(),moveStack.rend());
        return Book::DFSAction::abort;
      }
      return Book::DFSAction::recurse;
    }
  );
  testAssert(suc);
  testAssert(pathFromRoot.size() >= 1);
  testAssert(movesFromRoot.size() == pathFromRoot.size());

  winlossRet.clear();
  for(const BookNode* pathNode: pathFromRoot)
    winlossRet.push_back(pathNode->recursiveValues.winLossValue);
  winlossRet.push_back(node->recursiveValues.winLossValue);

  // Find the total composed symmetry that we will have to apply as we walk down.
  int symmetryAcc = 0;
  for(size_t i = 0; i < pathFromRoot.size()-1; i++) {
    auto iter = pathFromRoot[i]->moves.find(movesFromRoot[i]);
    testAssert(iter != pathFromRoot[i]->moves.end());
    symmetryAcc = SymmetryHelpers::compose(symmetryAcc,iter->second.symmetryToAlign);
  }
  // At the end, we'll need this symmetry to transform it into SymBookNode space.
  symmetryAcc = SymmetryHelpers::compose(symmetryAcc,symmetryOfNode);
  // Additionally we need to apply the symmetry that maps the book's initial hist into its root node space.
  symmetryAcc = SymmetryHelpers::compose(node->book->initialSymmetry,symmetryAcc);

  // symmetryAcc is the map from initialSpace to desired final histSpace
  // Start out with a board permuted with this symmetry so that the initial stones all end up in the right orientation
  BoardHistory hist = node->book->getInitialHist(symmetryAcc);
  Board board = hist.getRecentBoard(0);
  moveHistoryRet.clear();

  // Invariant: during loop iteration i, symmetryPathNodeToHist is the transform from pathFromRoot[i] space to hist space.
  // symmetryAcc is the map from initialSpace -> histSpace
  // initialSymmetry is the map from initialSpace -> rootSpace.
  // We need to start with the map from rootSpace -> histSpace
  int symmetryPathNodeToHist = SymmetryHelpers::compose(SymmetryHelpers::invert(node->book->initialSymmetry),symmetryAcc);
  for(size_t i = 0; i < pathFromRoot.size()-1; i++) {
    auto iter = pathFromRoot[i]->moves.find(movesFromRoot[i]);
    // Convert move into space of hist and play it
    Loc symMove = SymmetryHelpers::getSymLoc(movesFromRoot[i], node->book->initialBoard, symmetryPathNodeToHist);
    moveHistoryRet.push_back(symMove);

    // Use tolerant rules so that if something weird happens regarding superko in cycles, we just plow through.
    if(board.isKoBanned(symMove) || !hist.isLegalTolerant(board, symMove, pathFromRoot[i]->pla)) {
      // Something is very wrong, probably a corrupted book data structure.
      return false;
    }
    hist.makeBoardMoveAssumeLegal(board, symMove, pathFromRoot[i]->pla, nullptr);

    // Update symmetryPathNodeToHist for the next loop.
    // symmetryPathNodeToHist is currently space[i] -> histSpace, and needs to become space[i+1] -> histSpace
    // symmetryToAlign[i] is space[i] -> space[i+1].
    symmetryPathNodeToHist = SymmetryHelpers::compose(SymmetryHelpers::invert(iter->second.symmetryToAlign), symmetryPathNodeToHist);
  }

  // Yay
  ret = hist;
  return true;
}

static double invSigmoid(double proportion) {
  if(proportion <= 0.0)
    return -std::numeric_limits<double>::infinity();
  double d = 1.0/proportion - 1.0;
  return d <= 0.0 ? std::numeric_limits<double>::infinity() : -log(d);
}
static double sigmoid(double x) {
  if(x >= 50.0)
    return 1.0;
  return x <= -50.0 ? 0.0 : 1.0 / (1.0 + exp(-x));
}

namespace {
using B = BookParams;
struct BookSetting {
  const char* key;
  double BookParams::*member;
  double min;
  double max;
  std::optional<double> configDefault;
  std::optional<double> legacyBookDefault;
};
// Configuration and old books intentionally have different fallback values.
// Keep iteration order stable to preserve which error is reported first.
constexpr auto required = std::nullopt;
constexpr BookSetting bookSettings[] = {
#define KG_BOOK_FIELD(name, init, low, high, cfg, legacy) {#name, &B::name, low, high, cfg, legacy},
#include "bookparams.inc"
#undef KG_BOOK_FIELD
};
}

std::vector<BookParams::Comparison> BookParams::compareWithBook(const BookParams& book) const {
  std::vector<Comparison> comparisons;
  for(const auto& opt : bookSettings)
    comparisons.push_back({opt.key,this->*opt.member,book.*opt.member});
  return comparisons;
}

BookParams BookParams::loadFromCfg(ConfigParser& cfg, int64_t maxVisits, int64_t maxVisitsForLeaves) {
  BookParams cfgParams;
  for(const auto& opt: bookSettings) {
    double& value = cfgParams.*opt.member;
    if(opt.member == &BookParams::visitsScale)
      value = cfg.contains(opt.key) ? cfg.getDouble(opt.key) : (maxVisits+1) / 2;
    else if(opt.member == &BookParams::visitsScaleLeaves)
      value = cfg.contains(opt.key) ? cfg.getDouble(opt.key) : maxVisitsForLeaves;
    else if(opt.configDefault)
      value = cfg.getDoubleOr(opt.key,opt.min,opt.max,*opt.configDefault);
    else
      value = cfg.getDouble(opt.key,opt.min,opt.max);
  }
  return cfgParams;
}

void BookParams::randomizeParams(Rand& rand, double stdev) {
  // Keep the original draw order. Costs use positive multipliers; bounded
  // proportions vary in logit space.
  auto scale = [&](double sigma, std::initializer_list<double*> values) {
    for(double* value: values)
      *value *= exp(sigma * rand.nextGaussianTruncated(3.0));
  };
  const double half = 0.5 * stdev;
  scale(half,{&errorFactor,&costPerMove});
  scale(stdev,{&costPerUCBWinLossLoss,&costPerUCBWinLossLossPow3,&costPerUCBWinLossLossPow7,
               &costPerUCBScoreLoss,&costPerLogPolicy,&costPerMovesExpanded,&costPerSquaredMovesExpanded});
  scale(half,{&bonusPerWinLossError,&bonusPerScoreError,&bonusPerSharpScoreDiscrepancy});
  scale(stdev,{&bonusPerExcessUnexpandedPolicy,&bonusPerUnexpandedBestWinLoss});
  scale(half,{&bonusBehindInVisitsScale,&bonusForWLPV1,&bonusForWLPV2});
  auto adjust = [&](double& p, double sigma) {
    p = sigmoid(invSigmoid(p) + sigma * rand.nextGaussianTruncated(3.0));
  };
  adjust(bonusForWLPVFinalProp,stdev);
  adjust(bonusForBiggestWLCost,half);
  adjust(earlyBookCostReductionFactor,half);
  adjust(earlyBookCostReductionLambda,half);
}

Book::Book(
  int bversion,
  const Board& b,
  const Rules& r,
  Player p,
  int rb,
  const BoardHistoryModes& hModes,
  BookParams bp
)
  :bookVersion(bversion),
   initialBoard(b),
   initialRules(r),
   initialPla(p),
   repBound(rb),
   historyModes(hModes),
   params(bp),
   nodes()
{
  //Older binaries silently mis-hash flagged books rather than erroring, so a book flagged with a
  //mode must use at least the version that introduced that mode, which those binaries reject.
  //See comment on LATEST_BOOK_VERSION.
  if(historyModes.alwaysComputePassAliveUnderSuicideRules && bookVersion < 3)
    throw StringError(
      "Books with alwaysComputePassAliveUnderSuicideRules=true require book version >= 3, got version " +
      Global::intToString(bookVersion)
    );
  if(historyModes.excludeTerritoryAdjacentToAtari && bookVersion < 4)
    throw StringError(
      "Books with excludeTerritoryAdjacentToAtari=true require book version >= 4, got version " +
      Global::intToString(bookVersion)
    );

  nodeIdxMapsByHash = new std::map<BookHash,int64_t>[NUM_HASH_BUCKETS];

  BookHash rootHash;
  int symmetryToAlign;
  vector<int> rootSymmetries;

  BoardHistory initialHist(initialBoard, initialPla, initialRules, /*initialEncorePhase=*/0, historyModes);
  BookHash::getHashAndSymmetry(initialHist, repBound, rootHash, symmetryToAlign, rootSymmetries, bookVersion);

  initialSymmetry = symmetryToAlign;
  root = new BookNode(rootHash, this, initialPla, rootSymmetries);
  nodeIdxMapsByHash[rootHash.stateHash.hash0 % NUM_HASH_BUCKETS][rootHash] = (int64_t)nodes.size();
  nodes.push_back(root);
}

Book::~Book() {
  for(BookNode* node: nodes)
    delete node;
  delete[] nodeIdxMapsByHash;
}

BoardHistory Book::getInitialHist(int symmetry) const {
  return BoardHistory(SymmetryHelpers::getSymBoard(initialBoard,symmetry), initialPla, initialRules, /*initialEncorePhase=*/0, historyModes);
}

const BookParams& Book::getParams() const { return params; }
void Book::setParams(const BookParams& p) { params = p; }
std::map<BookHash,double> Book::getBonusByHash() const { return bonusByHash; }
void Book::setBonusByHash(const std::map<BookHash,double>& d) { bonusByHash = d; }
std::map<BookHash,double> Book::getExpandBonusByHash() const { return expandBonusByHash; }
void Book::setExpandBonusByHash(const std::map<BookHash,double>& d) { expandBonusByHash = d; }
std::map<BookHash,double> Book::getVisitsRequiredByHash() const { return visitsRequiredByHash; }
void Book::setVisitsRequiredByHash(const std::map<BookHash,double>& d) { visitsRequiredByHash = d; }
std::map<BookHash,int> Book::getBranchRequiredByHash() const { return branchRequiredByHash; }
void Book::setBranchRequiredByHash(const std::map<BookHash,int>& d) { branchRequiredByHash = d; }

SymBookNode Book::getRoot() {
  // Invert because SymBookNode needs map from node space -> initial space, but initialSymmetry is map initial space -> node space.
  return SymBookNode(root, SymmetryHelpers::invert(initialSymmetry));
}
ConstSymBookNode Book::getRoot() const {
  return ConstSymBookNode(root, SymmetryHelpers::invert(initialSymmetry));
}

SymBookNode Book::get(const BoardHistory& hist) {
  SymBookNode node = getRoot();
  for(Move move: hist.moveHistory) {
    node = node.follow(move.loc);
    if(node.isNull())
      return node;
  }
  return node;
}
ConstSymBookNode Book::get(const BoardHistory& hist) const {
  ConstSymBookNode node = getRoot();
  for(Move move: hist.moveHistory) {
    node = node.follow(move.loc);
    if(node.isNull())
      return node;
  }
  return node;
}

void Book::recompute(const vector<SymBookNode>& nodesToUpdate) {
  recomputeInternal(&nodesToUpdate,nullptr,1);
}

void Book::recomputeEverything() {
  recomputeInternal(nullptr,nullptr,1);
}

void Book::recomputeMultiThreaded(const vector<SymBookNode>& nodesToUpdate, MutexPool& pool, int numThreads) {
  recomputeInternal(&nodesToUpdate,&pool,numThreads);
}

void Book::recomputeEverythingMultiThreaded(MutexPool& pool, int numThreads) {
  recomputeInternal(nullptr,&pool,numThreads);
}

// A null update list means every node. An empty list still recomputes costs,
// but marks no values dirty. A null mutex pool preserves deterministic DFS.
void Book::recomputeInternal(const vector<SymBookNode>* changed, MutexPool* pool, int numThreads) {
  std::set<BookHash> dirty;
  if(changed != nullptr) {
    auto mark = [&](BookNode* node) {
      return dirty.insert(node->hash).second ? DFSAction::recurse : DFSAction::skip;
    };
    for(const SymBookNode& node: *changed)
      reverseDepthFirstSearchWithPostF(node.node,mark,nullptr,nextVisitedDoneValue++);
  }

  auto update = [&](BookNode* node, bool costs) {
    auto compute = [&]() {
      if(costs)
        recomputeNodeCost(node);
      else
        recomputeNodeValues(node);
    };
    if(pool == nullptr)
      return compute();

    // Lock the node and every dependency in a consistent order. Different
    // book positions may hash to the same mutex, so deduplicate before locking.
    vector<uint32_t> indices;
    indices.reserve(1 + (costs ? node->parents.size() : node->moves.size()));
    auto add = [&](const BookHash& hash) {
      const Hash128 mixed = hash.historyHash ^ hash.stateHash;
      indices.push_back((uint32_t)((mixed.hash0 ^ mixed.hash1) % pool->getNumMutexes()));
    };
    add(node->hash);
    if(costs) {
      for(const auto& parent: node->parents)
        add(parent.first);
    }
    else {
      for(const auto& move: node->moves)
        add(move.second.hash);
    }
    std::sort(indices.begin(),indices.end());
    indices.erase(std::unique(indices.begin(),indices.end()),indices.end());
    vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(indices.size());
    for(uint32_t index: indices)
      locks.emplace_back(pool->getMutex(index));
    compute();
  };

  auto pass = [&](auto visit) {
    const int visited = nextVisitedDoneValue++;
    if(pool == nullptr)
      return visit(nullptr,visited);
    Parallel::runThreads(numThreads,[&](int) {
      Rand rand;
      visit(&rand,visited);
    });
  };
  // Finish all bottom-up value updates before the top-down cost pass.
  pass([&](Rand* rand, int visited) {
    iterateDirtyNodesPostOrder(dirty,changed == nullptr,[&](BookNode* node) { update(node,false); },rand,visited);
  });
  pass([&](Rand* rand, int visited) {
    iterateEntireBookPreOrder([&](BookNode* node) { update(node,true); },rand,visited);
  });
}

vector<SymBookNode> Book::getNextNToExpand(int n) {
  vector<BookNode*> toExpand(n);
  auto end = std::partial_sort_copy(
    nodes.begin(),
    nodes.end(),
    toExpand.begin(),
    toExpand.end(),
    [](const BookNode* n0, const BookNode* n1) {
      return n0->minCostFromRoot + n0->thisNodeExpansionCost < n1->minCostFromRoot + n1->thisNodeExpansionCost;
    }
  );
  toExpand.resize(end-toExpand.begin());

  vector<SymBookNode> ret;
  for(BookNode* node: toExpand) {
    if(node->canExpand)
      ret.push_back(SymBookNode(node,0));
  }
  return ret;
}

vector<SymBookNode> Book::getAllLeaves(double minVisits) {
  vector<SymBookNode> ret;
  for(BookNode* node: nodes) {
    if(node->recursiveValues.visits >= minVisits) {
      bool allChildrenLess = true;
      for(auto iter = node->moves.begin(); iter != node->moves.end(); ++iter) {
        if(const BookNode* child = getAssertNotNull(iter->second.hash); child->recursiveValues.visits >= minVisits) {
          allChildrenLess = false;
          break;
        }
      }
      if(allChildrenLess) {
        ret.push_back(SymBookNode(node,0));
      }
    }
  }
  return ret;
}

std::vector<SymBookNode> Book::getAllNodes() {
  vector<SymBookNode> ret;
  ret.reserve(nodes.size());
  for(BookNode* node: nodes) {
    ret.push_back(SymBookNode(node,0));
  }
  return ret;
}

int64_t Book::getIdx(const BookHash& hash) const {
  std::map<BookHash,int64_t>& nodeIdxMap = nodeIdxMapsByHash[hash.stateHash.hash0 % NUM_HASH_BUCKETS];
  auto iter = nodeIdxMap.find(hash);
  StringError::raiseIf(iter == nodeIdxMap.end(), "Node idx not found for hash");
  return iter->second;
}
BookNode* Book::get(const BookHash& hash) {
  std::map<BookHash,int64_t>& nodeIdxMap = nodeIdxMapsByHash[hash.stateHash.hash0 % NUM_HASH_BUCKETS];
  auto iter = nodeIdxMap.find(hash);
  return iter == nodeIdxMap.end() ? nullptr : nodes[iter->second];
}
const BookNode* Book::get(const BookHash& hash) const {
  const std::map<BookHash,int64_t>& nodeIdxMap = nodeIdxMapsByHash[hash.stateHash.hash0 % NUM_HASH_BUCKETS];
  auto iter = nodeIdxMap.find(hash);
  return iter == nodeIdxMap.end() ? nullptr : nodes[iter->second];
}

BookNode* Book::getAssertNotNull(const BookHash& hash) {
  BookNode* node = get(hash);
  if(node == nullptr)
    throw StringError("getAssertNotNull: No book node found for the given hash " + hash.toString());
  return node;
}

const BookNode* Book::getAssertNotNull(const BookHash& hash) const {
  const BookNode* node = get(hash);
  if(node == nullptr)
    throw StringError("getAssertNotNull: No book node found for the given hash " + hash.toString());
  return node;
}

SymBookNode Book::getByHash(const BookHash& hash) {
  BookNode* node = get(hash);
  return node == nullptr ? SymBookNode(nullptr) : SymBookNode(node,0);
}
ConstSymBookNode Book::getByHash(const BookHash& hash) const {
  const BookNode* node = get(hash);
  return node == nullptr ? ConstSymBookNode(nullptr) : ConstSymBookNode(node,0);
}

bool Book::add(const BookHash& hash, BookNode* node) {
  std::map<BookHash,int64_t>& nodeIdxMap = nodeIdxMapsByHash[hash.stateHash.hash0 % NUM_HASH_BUCKETS];
  if(auto iter = nodeIdxMap.find(hash); iter != nodeIdxMap.end())
    return false;
  nodeIdxMap[hash] = (int64_t)nodes.size();
  nodes.push_back(node);
  return true;
}

// Walk the entire reverse-subtree starting at node, calling f with the current (stack,moveStack) at each step.
// stack is the stack of moves searched. moveStack[i] is the move to make from stack[i] to reach stack[i-1], in stack[i]'s symmetry alignment.
// moveStack[0] is always NULL_LOC.
// Will never walk to any node more than once, if there are backward paths that reverse-transpose or have cycles.
// Stop searching and immediately return true if f ever returns abort.
// Returns false at the end of the whole search if f never aborts.
// Also this particular function supports trying to follow low-cost parents first.
bool Book::reverseDepthFirstSearchWithMoves(
  const BookNode* initialNode,
  bool preferLowCostParents,
  const std::function<Book::DFSAction(const vector<const BookNode*>&, const vector<Loc>&)>& f
) const {
  vector<const BookNode*> stack;
  vector<Loc> moveStack;
  vector<int64_t> nextParentIdxToTry;
  std::set<BookHash> visitedHashes;
  stack.push_back(initialNode);
  Loc nullLoc = Board::NULL_LOC; // Workaround for c++14 wonkiness fixed in c++17
  moveStack.push_back(nullLoc);
  if(preferLowCostParents)
    nextParentIdxToTry.push_back(-1); // -1 encodes "try the best parent" first.
  else
    nextParentIdxToTry.push_back(0);
  visitedHashes.insert(initialNode->hash);

  while(true) {
    // Handle new found node
    DFSAction action = f(stack,moveStack);
    if(action == DFSAction::abort)
      return true;
    else if(action == DFSAction::skip) {
      nextParentIdxToTry.back() = std::numeric_limits<int64_t>::max();
    }

    // Attempt to find the next node
    while(true) {
      // Try walk to next parent
      const BookNode* node = stack.back();
      int64_t nextParentIdx = nextParentIdxToTry.back();
      // -1 encodes "try the best parent" first.
      if(nextParentIdx == -1)
        nextParentIdx = node->bestParentIdx;
      if(nextParentIdx < node->parents.size()) {
        BookHash nextParentHash = node->parents[nextParentIdx].first;
        Loc nextParentLoc = node->parents[nextParentIdx].second;
        nextParentIdxToTry.back() += 1;
        if(!contains(visitedHashes, nextParentHash)) {
          const BookNode* nextParent = get(nextParentHash);
          stack.push_back(nextParent);
          moveStack.push_back(nextParentLoc);
          if(preferLowCostParents)
            nextParentIdxToTry.push_back(-1); // -1 encodes "try the best parent" first.
          else
            nextParentIdxToTry.push_back(0);
          visitedHashes.insert(nextParentHash);
          // Found next node, break out of attempt to find the next node.
          break;
        }
        else {
          // Parent already visited, continue at same node to try next parent.
          continue;
        }
      }
      else {
        // Exhausted all parents at this node, go up one level.
        stack.pop_back();
        moveStack.pop_back();
        nextParentIdxToTry.pop_back();
        // If we go up a level and there's nothing, we're done.
        if(stack.size() <= 0)
          return false;
      }
    }
  }
}

// Walk the entire reverse-subtree starting at node, calling f with the current node at each step.
// Will never walk to any node more than once, if there are backward paths that reverse-transpose or have cycles.
// Stop searching and immediately return true if f ever returns abort.
// Returns false at the end of the whole search if f never aborts.
// If postF is povided, calls postF after returning from a node.
bool Book::reverseDepthFirstSearchWithPostF(
  BookNode* initialNode,
  const std::function<Book::DFSAction(BookNode*)>& f,
  const std::function<void(BookNode*)>& postF,
  int visitedDoneValue
) {
  vector<BookNode*> stack;
  vector<size_t> nextParentIdxToTry;
  std::set<BookHash> visitedHashes;
  stack.push_back(initialNode);
  nextParentIdxToTry.push_back(0);
  visitedHashes.insert(initialNode->hash);

  while(true) {
    // Handle new found node
    DFSAction action = f(stack.back());
    if(action == DFSAction::abort)
      return true;
    else if(action == DFSAction::skip) {
      nextParentIdxToTry.back() = std::numeric_limits<size_t>::max();
    }

    // Attempt to find the next node
    while(true) {
      // Try walk to next parent
      BookNode* node = stack.back();
      size_t nextParentIdx = nextParentIdxToTry.back();
      if(nextParentIdx < node->parents.size()) {
        BookHash nextParentHash = node->parents[nextParentIdx].first;
        nextParentIdxToTry.back() += 1;
        if(!contains(visitedHashes, nextParentHash)) {
          BookNode* nextParent = get(nextParentHash);
          // Skip if already visited by another thread
          if(nextParent->visitedFlag.load(std::memory_order_acquire) == visitedDoneValue) {
            continue;
          }
          stack.push_back(nextParent);
          nextParentIdxToTry.push_back(0);
          visitedHashes.insert(nextParentHash);
          // Found next node, break out of attempt to find the next node.
          break;
        }
        else {
          // Parent already visited, continue at same node to try next parent.
          continue;
        }
      }
      else {
        if(postF)
          postF(stack.back());
        // Mark as visited for other threads
        stack.back()->visitedFlag.store(visitedDoneValue, std::memory_order_release);

        // Exhausted all parents at this node, go up one level.
        stack.pop_back();
        nextParentIdxToTry.pop_back();
        // If we go up a level and there's nothing, we're done.
        if(stack.size() <= 0)
          return false;
      }
    }
  }
}

// Precondition: dirtyNodes has the property that if a node n is in dirtyNodes, all parents of n are in dirtyNodes.
// Calls f on every node in dirtyNodes in an order where all children of any node are called before a node.
// Except if somehow the book has mangaged to be cyclic, in which case the cycle is broken arbitrarily.
// If allDirty is true, ignores dirtyNodes and treats all nodes in the entiry book as dirty.
void Book::iterateDirtyNodesPostOrder(
  const std::set<BookHash>& dirtyNodes,
  bool allDirty,
  const std::function<void(BookNode* node)>& f,
  Rand* randToShuffle,
  int visitedDoneValue
) {
  vector<BookNode*> stack;
  vector<vector<Loc>> nextChildrenToTry;
  std::set<BookHash> visitedHashes;

  if(!allDirty && dirtyNodes.size() <= 0)
    return;
  assert(allDirty || contains(dirtyNodes, root->hash));

  auto fillChildren = [&nextChildrenToTry,randToShuffle](const BookNode* node, size_t stackDepth) {
    if(nextChildrenToTry.size() <= stackDepth) {
      nextChildrenToTry.emplace_back();
    }
    assert(nextChildrenToTry[stackDepth].size() == 0);
    for(auto iter = node->moves.rbegin(); iter != node->moves.rend(); ++iter) {
      nextChildrenToTry[stackDepth].push_back(iter->first);
    }
    if(randToShuffle != NULL) {
      randToShuffle->shuffle(nextChildrenToTry[stackDepth]);
    }
  };

  stack.push_back(root);
  fillChildren(root,stack.size()-1);
  visitedHashes.insert(root->hash);

  while(true) {
    // Attempt to find the next node
    while(true) {
      // Try walk to next parent
      BookNode* node = stack.back();
      size_t stackDepth = stack.size()-1;

      if(nextChildrenToTry[stackDepth].size() > 0) {
        BookHash nextChildHash = node->moves.find(nextChildrenToTry[stackDepth].back())->second.hash;
        nextChildrenToTry[stackDepth].pop_back();
        if(!contains(visitedHashes,nextChildHash) && (allDirty || contains(dirtyNodes,nextChildHash))) {
          BookNode* nextChild = get(nextChildHash);
          // Skip if already visited by another thread
          if(nextChild->visitedFlag.load(std::memory_order_acquire) == visitedDoneValue) {
            continue;
          }
          stack.push_back(nextChild);
          fillChildren(nextChild,stack.size()-1);
          visitedHashes.insert(nextChildHash);
          // Found next node, break out of attempt to find the next node.
          break;
        }
        else {
          // Child already visited, continue at same node to try next child.
          continue;
        }
      }
      else {
        // Exhausted all childs at this node. Call f since postorder is done.
        f(node);
        // Mark as visited for other threads
        node->visitedFlag.store(visitedDoneValue, std::memory_order_release);

        //Then pop up a level.
        stack.pop_back();
        // If we go up a level and there's nothing, we're done.
        if(stack.size() <= 0)
          return;
      }
    }
  }
}

void Book::iterateEntireBookPreOrder(
  const std::function<void(BookNode*)>& f,
  Rand* randToShuffle,
  int visitedDoneValue
) {
  std::set<BookHash> visitedHashes;

  // Make a shallow copy and shuffle if rand is provided
  std::vector<BookNode*> buf;
  std::vector<BookNode*>* nodesToIterate;
  if(randToShuffle != NULL) {
    buf = nodes;
    randToShuffle->shuffle(buf);
    nodesToIterate = &buf;
  } else {
    nodesToIterate = &nodes;
  }

  for(BookNode* initialNode: *nodesToIterate) {
    if(contains(visitedHashes, initialNode->hash))
      continue;
    // Skip if already visited by another thread
    if(initialNode->visitedFlag.load(std::memory_order_acquire) == visitedDoneValue)
      continue;
    reverseDepthFirstSearchWithPostF(
      initialNode,
      [&visitedHashes](const BookNode* node) {
        return contains(visitedHashes, node->hash) ? DFSAction::skip : DFSAction::recurse;
      },
      [&visitedHashes,&f](BookNode* node) {
        if(contains(visitedHashes, node->hash))
          return;
        visitedHashes.insert(node->hash);
        f(node);
      },
      visitedDoneValue
    );
  }
}

void Book::recomputeAdjustedVisits(
  BookNode* node,
  double notInBookVisits,
  double notInBookMaxRawPolicy,
  double notInBookWL,
  double notInBookScoreMean,
  double notInBookSharpScoreMean,
  double notInBookScoreLCB,
  double notInBookScoreUCB
) {
  std::vector<int> sortIdxBuf;
  std::vector<double> sortValuesBuf;
  std::vector<double> childAdjustedVisitsBuf;

  const double plaFactor = node->pla == P_WHITE ? 1.0 : -1.0;

  // Compute the values for sorting all children, AND the not in book values.
  int numItems;
  {
    int i = 0;
    for(auto iter = node->moves.begin(); iter != node->moves.end(); ++iter) {
      const BookNode* child = getAssertNotNull(iter->second.hash);
      const RecursiveBookValues& vals = child->recursiveValues;
      sortIdxBuf.push_back(i);
      sortValuesBuf.push_back(
        getSortingValue(plaFactor,vals.winLossValue,vals.scoreMean,vals.sharpScoreMean,vals.scoreLCB,vals.scoreUCB,iter->second.rawPolicy)
      );
      childAdjustedVisitsBuf.push_back(vals.adjustedVisits);
      i += 1;
    }
    sortIdxBuf.push_back(i);
    sortValuesBuf.push_back(
      getSortingValue(plaFactor,notInBookWL,notInBookScoreMean,notInBookSharpScoreMean,notInBookScoreLCB,notInBookScoreUCB,notInBookMaxRawPolicy)
    );
    childAdjustedVisitsBuf.push_back(notInBookVisits);
    i += 1;
    numItems = i;
  }

  // Sort them from worst to best
  std::sort(
    sortIdxBuf.begin(),sortIdxBuf.end(),
    [&](const int& idx0,
        const int& idx1) {
      return sortValuesBuf[idx0] < sortValuesBuf[idx1];
    }
  );

  // Compute an exponentially weighted moving average of visits, where "time" is measured by the number of
  // units of params.adjustedVisitsWLScale.
  // This blurs a little so that we ignore minor fluctuations if visits are not in ascending order.
  // EWMA is in geometric average space.
  double wsum = 0.0;
  double wvsum = 0.0;
  double prevSortingValue = -1e100;
  std::vector<double> caps;
  for(int i = 0; i<numItems; i++) {
    double timeElapsed = sortValuesBuf[sortIdxBuf[i]] - prevSortingValue;
    prevSortingValue = sortValuesBuf[sortIdxBuf[i]];
    double factor = exp(-timeElapsed);
    wsum *= factor;
    wvsum *= factor;
    wsum += 1.0;
    wvsum += log(1.0 + params.visitsScale*0.05 + childAdjustedVisitsBuf[sortIdxBuf[i]]);
    double ewmaVisits = exp(wvsum / wsum);
    // Count the larger of the actual number of visits and the ewmaVisits
    // Cap all visits of moves worse than this at this amount.
    double adjustedVisitsCap = std::max(ewmaVisits, childAdjustedVisitsBuf[sortIdxBuf[i]]);
    caps.push_back(adjustedVisitsCap);
  }

  // Okay, now iterate through in reverse order and sum up capped visits, allowing for params.visitsScale
  // and other tolerance in the visits so that while visits are small and chunky or the differences aren't
  // relatively that large we don't penalize distributions being weird
  double adjustedVisits = 0;
  double lowestCapSoFar = 1e100;
  for(int i = numItems-1; i>= 0; i--) {
    lowestCapSoFar = std::min(caps[i],lowestCapSoFar);
    adjustedVisits += std::min(4.0 * lowestCapSoFar + params.visitsScale, childAdjustedVisitsBuf[sortIdxBuf[i]]);
  }
  node->recursiveValues.adjustedVisits = adjustedVisits;
}

void Book::recomputeNodeValues(BookNode* node) {
  double winLossValue;
  double scoreMean;
  double sharpScoreMean;
  double winLossLCB;
  double scoreLCB;
  double scoreFinalLCB;
  double winLossUCB;
  double scoreUCB;
  double scoreFinalUCB;
  double weight = 0.0;
  double visits = 0.0;

  {
    BookValues& values = node->thisValuesNotInBook;
    double scoreError = values.getAdjustedScoreError(node->book->initialRules);
    double winLossError = values.getAdjustedWinLossError(node->book->initialRules);
    winLossValue = values.winLossValue;
    scoreMean = values.scoreMean;
    sharpScoreMean = values.sharpScoreMeanRaw;
    winLossLCB = values.winLossValue - params.errorFactor * winLossError;
    scoreLCB = values.scoreMean - params.errorFactor * scoreError;
    scoreFinalLCB = values.scoreMean - params.errorFactor * values.scoreStdev;
    winLossUCB = values.winLossValue + params.errorFactor * winLossError;
    scoreUCB = values.scoreMean + params.errorFactor * scoreError;
    scoreFinalUCB = values.scoreMean + params.errorFactor * values.scoreStdev;
    weight += values.weight;
    visits += values.visits;

    // A quick hack to limit the issue of outliers from sharpScore, and adjust the LCB/UCB to reflect the uncertainty
    // Skip scoreUCB/scoreLCB adjustment if there isn't any error at all, where the net doesn't support it.
    if(scoreError > 0) {
      if(sharpScoreMean > scoreUCB)
        scoreUCB = sharpScoreMean;
      if(sharpScoreMean < scoreLCB)
        scoreLCB = sharpScoreMean;
    }
    if(sharpScoreMean > scoreMean + params.sharpScoreOutlierCap)
      sharpScoreMean = scoreMean + params.sharpScoreOutlierCap;
    if(sharpScoreMean < scoreMean - params.sharpScoreOutlierCap)
      sharpScoreMean = scoreMean - params.sharpScoreOutlierCap;

    values.sharpScoreMeanClamped = sharpScoreMean;
  }

  // Recompute at this point when the all the values are the not-in-book values.
  recomputeAdjustedVisits(
    node,
    visits,
    node->thisValuesNotInBook.maxPolicy,
    winLossValue,
    scoreMean,
    sharpScoreMean,
    scoreLCB,
    scoreUCB
  );

  for(auto iter = node->moves.begin(); iter != node->moves.end(); ++iter) {
    const BookNode* child = getAssertNotNull(iter->second.hash);
    // cout << "pulling values from child " << child << " hash " << child->hash << endl;
    const RecursiveBookValues& values = child->recursiveValues;
    if(node->pla == P_WHITE) {
      winLossValue = std::max(winLossValue, values.winLossValue);
      scoreMean = std::max(scoreMean, values.scoreMean);
      sharpScoreMean = std::max(sharpScoreMean, values.sharpScoreMean);
      winLossLCB = std::max(winLossLCB, values.winLossLCB);
      scoreLCB = std::max(scoreLCB, values.scoreLCB);
      scoreFinalLCB = std::max(scoreFinalLCB, values.scoreFinalLCB);
      winLossUCB = std::max(winLossUCB, values.winLossUCB);
      scoreUCB = std::max(scoreUCB, values.scoreUCB);
      scoreFinalUCB = std::max(scoreFinalUCB, values.scoreFinalUCB);
      weight += values.weight;
      visits += values.visits;
    }
    else {
      winLossValue = std::min(winLossValue, values.winLossValue);
      scoreMean = std::min(scoreMean, values.scoreMean);
      sharpScoreMean = std::min(sharpScoreMean, values.sharpScoreMean);
      winLossLCB = std::min(winLossLCB, values.winLossLCB);
      scoreLCB = std::min(scoreLCB, values.scoreLCB);
      scoreFinalLCB = std::min(scoreFinalLCB, values.scoreFinalLCB);
      winLossUCB = std::min(winLossUCB, values.winLossUCB);
      scoreUCB = std::min(scoreUCB, values.scoreUCB);
      scoreFinalUCB = std::min(scoreFinalUCB, values.scoreFinalUCB);
      weight += values.weight;
      visits += values.visits;
    }
  }

  RecursiveBookValues& values = node->recursiveValues;
  values.winLossValue = winLossValue;
  values.scoreMean = scoreMean;
  values.sharpScoreMean = sharpScoreMean;
  values.winLossLCB = winLossLCB;
  values.scoreLCB = scoreLCB;
  values.scoreFinalLCB = scoreFinalLCB;
  values.winLossUCB = winLossUCB;
  values.scoreUCB = scoreUCB;
  values.scoreFinalUCB = scoreFinalUCB;
  values.weight = weight;
  values.visits = visits;

  // cout << "Setting " << node->hash << " values" << endl;
  // cout << "Values " << values.winLossLCB << " " << values.winLossValue << " " << values.winLossUCB << endl;
  // cout << "Score " << values.scoreLCB << " " << values.scoreMean << " " << values.scoreUCB << endl;
}

Book::MinCostResult Book::computeMinCostToChangeWinLoss(
  ConstSymBookNode node,
  const std::function<double(ConstSymBookNode)>& costFunc,
  const std::function<double(ConstSymBookNode, const BookMove&)>& edgeCost,
  double winLossValueThreshold,
  bool increasing,
  double pruneOverCost,
  std::map<BookHash,double>& costCache,
  std::map<BookHash,MinCostResult>& resultCache
) const {
  if(node.isNull())
    return MinCostResult{0.0, {}};
  std::set<BookHash> visited;
  return computeMinCostToChangeWinLossHelper(node.node, costFunc, edgeCost, winLossValueThreshold, increasing, pruneOverCost, costCache, resultCache, visited);
}

Book::MinCostResult Book::computeMinCostToChangeWinLossHelper(
  const BookNode* node,
  const std::function<double(ConstSymBookNode)>& costFunc,
  const std::function<double(ConstSymBookNode, const BookMove&)>& edgeCost,
  double winLossValueThreshold,
  bool increasing,
  double pruneOverCost,
  std::map<BookHash,double>& costCache,
  std::map<BookHash,MinCostResult>& resultCache,
  std::set<BookHash>& visited
) const {
  // Base case
  double currentWinLoss = node->recursiveValues.winLossValue;
  if(increasing && currentWinLoss >= winLossValueThreshold)
    return MinCostResult{0.0, {}};
  if(!increasing && currentWinLoss <= winLossValueThreshold)
    return MinCostResult{0.0, {}};

  // Check if we already computed this result
  std::map<BookHash,MinCostResult>::iterator resultIter = resultCache.find(node->hash);
  if(resultIter != resultCache.end())
    return resultIter->second;

  // Cycle detection: if already visiting this node, return 0 to avoid infinite loop
  if(contains(visited, node->hash))
    return MinCostResult{0.0, {}};
  visited.insert(node->hash);

  // Evaluate cost of changing this node's thisValuesNotInBook
  double thisNodeWL = node->thisValuesNotInBook.winLossValue;
  if(node->canReExpand && node->recursiveValues.visits <= params.maxVisitsForReExpansion) {
    thisNodeWL = node->recursiveValues.winLossValue;
  }

  MinCostResult thisNodeResult;
  if((increasing && thisNodeWL >= winLossValueThreshold) || (!increasing && thisNodeWL <= winLossValueThreshold)) {
    thisNodeResult = MinCostResult{0.0, {}};
  }
  else {
    std::map<BookHash,double>::iterator cacheIter = costCache.find(node->hash);
    if(cacheIter != costCache.end()) {
      thisNodeResult.totalCost = cacheIter->second;
    }
    else {
      double cost = costFunc(ConstSymBookNode(node,0));
      costCache[node->hash] = cost;
      thisNodeResult.totalCost = cost;
    }
    thisNodeResult.nodes.insert(node->hash);
  }

  MinCostResult result = thisNodeResult;

  if(node->canReExpand && node->recursiveValues.visits <= params.maxVisitsForReExpansion) {
    resultCache[node->hash] = result;
    return result;
  }

  if((node->pla == P_WHITE && increasing) || (node->pla == P_BLACK && !increasing)) {
    // White maximizing, increasing, OR Black minimizing, decreasing: need only ONE child (or this node) to meet threshold
    for(auto iter = node->moves.begin(); iter != node->moves.end(); ++iter) {
      const BookNode* child = get(iter->second.hash);
      MinCostResult childResult = computeMinCostToChangeWinLossHelper(child, costFunc, edgeCost, winLossValueThreshold, increasing, pruneOverCost, costCache, resultCache, visited);

      childResult.totalCost += edgeCost(ConstSymBookNode(node,0), iter->second);
      if(childResult.totalCost < result.totalCost)
        result = childResult;
    }
  }
  else {
    if(thisNodeResult.totalCost > pruneOverCost) {
      resultCache[node->hash] = result;
      return thisNodeResult;
    }

    // White maximizing, decreasing: OR Black minimizing, increasing: need ALL children AND this node to meet threshold
    for(auto iter = node->moves.begin(); iter != node->moves.end(); ++iter) {
      const BookNode* child = get(iter->second.hash);
      MinCostResult childResult = computeMinCostToChangeWinLossHelper(child, costFunc, edgeCost, winLossValueThreshold, increasing, pruneOverCost, costCache, resultCache, visited);
      childResult.totalCost += edgeCost(ConstSymBookNode(node,0), iter->second.getSymBookMove(0, node->book->initialBoard.x_size, node->book->initialBoard.y_size));
      result.totalCost += childResult.totalCost;
      for(const BookHash& hash: childResult.nodes) {
        auto [_,inserted] = result.nodes.insert(hash);
        if(!inserted) {
          // Avoid double counting. Cache is guaranteed to be populated by recursive calls
          std::map<BookHash,double>::const_iterator cacheIter = costCache.find(hash);
          testAssert(cacheIter != costCache.end());
          result.totalCost -= cacheIter->second;
        }
      }

      if(result.totalCost > pruneOverCost) {
        resultCache[node->hash] = result;
        return result;
      }
    }
  }

  resultCache[node->hash] = result;
  return result;
}

void Book::recomputeNodeCost(BookNode* node) {
  // Update this node's minCostFromRoot based on cost for moves from parents.
  if(node == root) {
    node->minDepthFromRoot = 0;
    node->minCostFromRoot = 0.0;
    node->minCostFromRootWLPV = 0.0;
    node->biggestWLCostFromRoot = 0.0;
  }
  else {
    // cout << "Recomputing cost " << node->hash << endl;
    int minDepth = 0x3FFFFFFF;
    double minCost = 1e100;
    double minCostWLPV = 1e100;
    double bestBiggestWLCostFromRoot = 1e100;
    size_t bestParentIdx = 0;
    for(size_t parentIdx = 0; parentIdx<node->parents.size(); parentIdx++) {
      std::pair<BookHash,Loc>& parentInfo = node->parents[parentIdx];
      const BookNode* parent = getAssertNotNull(parentInfo.first);
      auto parentLocAndBookMove = parent->moves.find(parentInfo.second);
      testAssert(parentLocAndBookMove != parent->moves.end());
      int depth = parent->minDepthFromRoot + 1;
      double cost = parentLocAndBookMove->second.costFromRoot;
      double biggestWLCostFromRoot = parentLocAndBookMove->second.biggestWLCostFromRoot;
      if(cost < minCost) {
        minCost = cost;
        bestBiggestWLCostFromRoot = biggestWLCostFromRoot;
        bestParentIdx = parentIdx;
      }
      if(parentLocAndBookMove->second.isWLPV) {
        if(parent->minCostFromRootWLPV < minCostWLPV)
          minCostWLPV = parent->minCostFromRootWLPV;
      }
      if(depth < minDepth)
        minDepth = depth;
    }
    node->minDepthFromRoot = minDepth;
    node->minCostFromRoot = minCost;
    node->minCostFromRootWLPV = minCostWLPV;
    node->biggestWLCostFromRoot = bestBiggestWLCostFromRoot;
    node->bestParentIdx = (int64_t)bestParentIdx;
  }

  // cout << "-----------------------------------------------------------------------" << endl;
  // cout << "Initial min cost from root " << node->minCostFromRoot << endl;

  // Apply user-specified bonuses
  if(contains(bonusByHash, node->hash)) {
    double bonus = bonusByHash[node->hash];
    node->minCostFromRoot -= bonus;

    // cout << "Applying user bonus " << bonus << " cost is now " << node->minCostFromRoot << endl;
  }

  if(contains(visitsRequiredByHash, node->hash)) {
    double visitsRequired = visitsRequiredByHash[node->hash];
    if(node->recursiveValues.visits < visitsRequired ||
       node->recursiveValues.adjustedVisits < 0.5 * visitsRequired / std::max(1.0, pow(visitsRequired / params.visitsScale, 0.1))
    ) {
      node->minCostFromRoot -= 500.0;
    }
  }

  if(node->minCostFromRoot < node->minCostFromRootWLPV)
    node->minCostFromRootWLPV = node->minCostFromRoot;

  double bestWinLossThisPerspective = -1e100;
  Loc bestWinLossMove = Board::NULL_LOC;
  const BookNode* bestWinLossChild = NULL;
  // Find the winloss PV for this node
  {
    for(auto& locAndBookMove: node->moves) {
      locAndBookMove.second.isWLPV = false;
      const BookNode* child = getAssertNotNull(locAndBookMove.second.hash);
      double winLossThisPerspective = (node->pla == P_WHITE ? child->recursiveValues.winLossValue : -child->recursiveValues.winLossValue);
      if(winLossThisPerspective > bestWinLossThisPerspective) {
        bestWinLossThisPerspective = winLossThisPerspective;
        bestWinLossMove = locAndBookMove.first;
        bestWinLossChild = child;
      }
    }
    {
      node->expansionIsWLPV = false;
      double winLossThisPerspective = (node->pla == P_WHITE ? node->thisValuesNotInBook.winLossValue : -node->thisValuesNotInBook.winLossValue);
      if(winLossThisPerspective > bestWinLossThisPerspective) {
        bestWinLossThisPerspective = winLossThisPerspective;
        bestWinLossMove = Board::NULL_LOC;
        bestWinLossChild = NULL;
      }
    }
    if(bestWinLossMove == Board::NULL_LOC)
      node->expansionIsWLPV = true;
    else
      node->moves[bestWinLossMove].isWLPV = true;
  }
  double bestWinLoss = (node->pla == P_WHITE ? bestWinLossThisPerspective : -bestWinLossThisPerspective);

  // Look at other children whose policy is higher, and if this is better than those by a lot
  // softly boost the policy of this move.
  auto boostLogRawPolicy = [&](double logRawPolicy, double childUtility, double rawPolicy) {
    double boostedLogRawPolicy = logRawPolicy;
    for(auto& otherLocAndBookMove: node->moves) {
      if(otherLocAndBookMove.second.rawPolicy <= rawPolicy)
        continue;
      const BookNode* otherChild = getAssertNotNull(otherLocAndBookMove.second.hash);
      double otherChildUtility = getUtility(otherChild->recursiveValues);
      double gainOverOtherChild =
        (node->pla == P_WHITE) ?
        childUtility - otherChildUtility :
        otherChildUtility - childUtility;
      if(gainOverOtherChild <= 0)
        continue;
      double policyBoostFactor = 2.0/(1.0 + exp(-gainOverOtherChild / params.policyBoostSoftUtilityScale)) - 1.0;
      // Explicit shift to make boost factor count a little bit immediately if at all better
      policyBoostFactor = 0.1 + 0.9 * policyBoostFactor;
      double otherLogRawPolicy = log(otherLocAndBookMove.second.rawPolicy + 1e-100);
      if(double p = logRawPolicy + policyBoostFactor * (otherLogRawPolicy - logRawPolicy); p > boostedLogRawPolicy)
        boostedLogRawPolicy = p;
      // cout << "Boosting policy " << logRawPolicy << " " << otherLogRawPolicy << " " << p << " " << gainOverOtherChild << endl;
    }
    return boostedLogRawPolicy;
  };

  // Figure out whether pass is the favored move
  double passPolicy = 0.0;
  double passUtility = node->pla == P_WHITE ? -1e100 : 1e100;
  if(const Loc passLoc = Board::PASS_LOC; node->moves.find(passLoc) != node->moves.end()) {
    passPolicy = node->moves[passLoc].rawPolicy;
    passUtility = getUtility(getAssertNotNull(node->moves[passLoc].hash)->recursiveValues);
  }

  // Update cost for moves for children to reference.
  double smallestCostFromUCB = 1e100;
  for(auto& locAndBookMove: node->moves) {
    const BookNode* child = getAssertNotNull(locAndBookMove.second.hash);
    double ucbWinLossLoss =
      (node->pla == P_WHITE) ?
      node->recursiveValues.winLossUCB - child->recursiveValues.winLossUCB :
      child->recursiveValues.winLossLCB - node->recursiveValues.winLossLCB;
    double ucbWinLossLossPow3 =
      (node->pla == P_WHITE) ?
      pow3(node->recursiveValues.winLossUCB) - pow3(child->recursiveValues.winLossUCB) :
      pow3(child->recursiveValues.winLossLCB) - pow3(node->recursiveValues.winLossLCB);
    double ucbWinLossLossPow7 =
      (node->pla == P_WHITE) ?
      pow7(node->recursiveValues.winLossUCB) - pow7(child->recursiveValues.winLossUCB) :
      pow7(child->recursiveValues.winLossLCB) - pow7(node->recursiveValues.winLossLCB);
    double ucbScoreLoss =
      (node->pla == P_WHITE) ?
      node->recursiveValues.scoreUCB - child->recursiveValues.scoreUCB :
      child->recursiveValues.scoreLCB - node->recursiveValues.scoreLCB;
    if(ucbScoreLoss > params.scoreLossCap)
      ucbScoreLoss = params.scoreLossCap;
    double rawPolicy = locAndBookMove.second.rawPolicy;
    double logRawPolicy = log(rawPolicy + 1e-100);
    double childUtility = getUtility(child->recursiveValues);
    double boostedLogRawPolicy = boostLogRawPolicy(logRawPolicy, childUtility, locAndBookMove.second.rawPolicy);
    bool passFavored = passPolicy > 0.15 && passPolicy > rawPolicy * 0.8 && (
      (node->pla == P_WHITE && passUtility > childUtility - 0.02) ||
      (node->pla == P_BLACK && passUtility < childUtility + 0.02)
    );

    double costFromWL =
      ucbWinLossLoss * params.costPerUCBWinLossLoss
      + ucbWinLossLossPow3 * params.costPerUCBWinLossLossPow3
      + ucbWinLossLossPow7 * params.costPerUCBWinLossLossPow7;
    if(costFromWL > node->biggestWLCostFromRoot)
      costFromWL -= params.bonusForBiggestWLCost * (costFromWL - node->biggestWLCostFromRoot);
    double costFromUCB =
      costFromWL
      + ucbScoreLoss * params.costPerUCBScoreLoss;

    double cost =
      node->minCostFromRoot
      + params.costPerMove
      + costFromUCB
      + (-boostedLogRawPolicy * params.costPerLogPolicy)
      + (passFavored ? params.costWhenPassFavored : 0.0);
    locAndBookMove.second.costFromRoot = cost;
    locAndBookMove.second.biggestWLCostFromRoot = std::max(node->biggestWLCostFromRoot, costFromWL);

    // cout << "Setting child " << (int)locAndBookMove.first << " cost from root, parentMinCostFromRoot " << node->minCostFromRoot
    //      << " costPerMove " << costPerMove
    //      << " costFromUCB " << costFromUCB
    //      << " cost due to log policy (" << rawPolicy << ") " << (-boostedLogRawPolicy * costPerLogPolicy)
    //      << " passFavored " << (passFavored ? costWhenPassFavored : 0.0)
    //      << " total " << cost
    //      << endl;

    if(costFromUCB < smallestCostFromUCB)
      smallestCostFromUCB = costFromUCB;
  }

  if(!node->canExpand) {
    node->thisNodeExpansionCost = 1e100;
    // cout << "Can't expand this node" << endl;
  }
  else if(node->canReExpand && node->recursiveValues.visits <= params.maxVisitsForReExpansion) {
    double m = node->recursiveValues.visits / std::max(1.0, params.maxVisitsForReExpansion);
    node->thisNodeExpansionCost = m * params.costPerMovesExpanded + m * m * params.costPerSquaredMovesExpanded;
    smallestCostFromUCB = 0;
    // cout << "maxVisitsForReExpansion met, this node expansion cost is free" << endl;
  }
  else {
    double scoreError = node->thisValuesNotInBook.getAdjustedScoreError(node->book->initialRules);
    double winLossError = node->thisValuesNotInBook.getAdjustedWinLossError(node->book->initialRules);
    double ucbWinLossLoss =
      (node->pla == P_WHITE) ?
      (node->recursiveValues.winLossUCB - (node->thisValuesNotInBook.winLossValue + params.errorFactor * winLossError)) :
      ((node->thisValuesNotInBook.winLossValue - params.errorFactor * winLossError) - node->recursiveValues.winLossLCB);
    double ucbWinLossLossPow3 =
      (node->pla == P_WHITE) ?
      (pow3(node->recursiveValues.winLossUCB) - pow3(node->thisValuesNotInBook.winLossValue + params.errorFactor * winLossError)) :
      (pow3(node->thisValuesNotInBook.winLossValue - params.errorFactor * winLossError) - pow3(node->recursiveValues.winLossLCB));
    double ucbWinLossLossPow7 =
      (node->pla == P_WHITE) ?
      (pow7(node->recursiveValues.winLossUCB) - pow7(node->thisValuesNotInBook.winLossValue + params.errorFactor * winLossError)) :
      (pow7(node->thisValuesNotInBook.winLossValue - params.errorFactor * winLossError) - pow7(node->recursiveValues.winLossLCB));
    double ucbScoreLoss =
      (node->pla == P_WHITE) ?
      (node->recursiveValues.scoreUCB - (node->thisValuesNotInBook.scoreMean + params.errorFactor * scoreError)) :
      ((node->thisValuesNotInBook.scoreMean - params.errorFactor * scoreError) - node->recursiveValues.scoreLCB);
    if(ucbScoreLoss > params.scoreLossCap)
      ucbScoreLoss = params.scoreLossCap;
    double rawPolicy = node->thisValuesNotInBook.maxPolicy;
    double logRawPolicy = log(rawPolicy + 1e-100);
    double notInBookUtility = node->thisValuesNotInBook.winLossValue + node->thisValuesNotInBook.scoreMean * params.utilityPerScore;
    double boostedLogRawPolicy = boostLogRawPolicy(logRawPolicy, notInBookUtility, node->thisValuesNotInBook.maxPolicy);
    bool passFavored = passPolicy > 0.15 && passPolicy > rawPolicy * 0.8 && (
      (node->pla == P_WHITE && passUtility > notInBookUtility - 0.02) ||
      (node->pla == P_BLACK && passUtility < notInBookUtility + 0.02)
    );

    // For computing moves expanded penalty
    double movesExpanded = (double)node->moves.size();

    // If the proposed expansion is significantly better in utility than most expanded moves, the penalty should not be as large.
    double movesExpandedCap = 0.5;
    for(auto& otherLocAndBookMove: node->moves) {
      if(movesExpandedCap >= movesExpanded)
        break;
      const BookNode* otherChild = getAssertNotNull(otherLocAndBookMove.second.hash);
      double otherChildUtility = getUtility(otherChild->recursiveValues);
      double gainOverOtherChild =
        (node->pla == P_WHITE) ?
        notInBookUtility - otherChildUtility :
        otherChildUtility - notInBookUtility;

      double proportionToNotCount;
      if(gainOverOtherChild <= 0)
        proportionToNotCount = 0.0;
      else {
        // Reuse params.policyBoostSoftUtilityScale for scaling
        proportionToNotCount = 2.0/(1.0 + exp(-gainOverOtherChild / params.policyBoostSoftUtilityScale)) - 1.0;
      }

      movesExpandedCap += 1.5 * (1.0 - proportionToNotCount);
    }
    if(movesExpanded > movesExpandedCap) {
      // cout << "Capping movesExpanded " << movesExpanded << " to " << movesExpandedCap << endl;
      // for(auto& otherLocAndBookMove: node->moves) {
      //   const BookNode* otherChild = getAssertNotNull(otherLocAndBookMove.second.hash);
      //   double otherChildUtility = getUtility(otherChild->recursiveValues);
      //   double gainOverOtherChild =
      //     (node->pla == P_WHITE) ?
      //     notInBookUtility - otherChildUtility :
      //     otherChildUtility - notInBookUtility;
      //   cout << "gainOverOtherChild " << gainOverOtherChild << endl;
      // }
      movesExpanded = movesExpandedCap;
    }

    // If we have more than 1/N of unexpanded policy, we cap the penalty for expanded moves as if we had N.
    if(movesExpanded > 1.0 / (rawPolicy + 1e-30)) {
      movesExpanded = 1.0 / (rawPolicy + 1e-30);
    }

    // cout << "Expansion thisValues " <<
    //   node->thisValuesNotInBook.winLossValue - errorFactor * winLossError << " " <<
    //   node->thisValuesNotInBook.winLossValue << " " <<
    //   node->thisValuesNotInBook.winLossValue + errorFactor * winLossError << endl;
    // cout << "Expansion thisScores " <<
    //   node->thisValuesNotInBook.scoreMean - errorFactor * scoreError << " " <<
    //   node->thisValuesNotInBook.scoreMean << " " <<
    //   node->thisValuesNotInBook.scoreMean + errorFactor * scoreError << endl;
    // cout << "Recursive values " <<
    //   node->recursiveValues.winLossLCB << " " <<
    //   node->recursiveValues.winLossValue << " " <<
    //   node->recursiveValues.winLossUCB << endl;
    // cout << "Recursive scores " <<
    //   node->recursiveValues.scoreLCB << " " <<
    //   node->recursiveValues.scoreMean << " " <<
    //   node->recursiveValues.scoreUCB << endl;
    // cout << "Expansion stats " << ucbWinLossLoss << " " << ucbScoreLoss << " " << rawPolicy << endl;

    double costFromWL =
      ucbWinLossLoss * params.costPerUCBWinLossLoss
      + ucbWinLossLossPow3 * params.costPerUCBWinLossLossPow3
      + ucbWinLossLossPow7 * params.costPerUCBWinLossLossPow7;
    if(costFromWL > node->biggestWLCostFromRoot)
      costFromWL -= params.bonusForBiggestWLCost * (costFromWL - node->biggestWLCostFromRoot);
    double costFromUCB =
      costFromWL
      + ucbScoreLoss * params.costPerUCBScoreLoss;

    node->thisNodeExpansionCost =
      params.costPerMove
      + costFromUCB
      + (-boostedLogRawPolicy * params.costPerLogPolicy)
      + movesExpanded * params.costPerMovesExpanded
      + movesExpanded * movesExpanded * params.costPerSquaredMovesExpanded
      + (passFavored ? params.costWhenPassFavored : 0.0);

    // cout << "Setting this node expansion cost "
    //      << " costPerMove " << costPerMove
    //      << " costFromUCB " << costFromUCB
    //      << " cost due to log policy (" << rawPolicy << ") " << (-boostedLogRawPolicy * costPerLogPolicy)
    //      << " moves expanded cost " << (movesExpanded * costPerMovesExpanded + movesExpanded * movesExpanded * costPerSquaredMovesExpanded)
    //      << " passFavored " << (passFavored ? costWhenPassFavored : 0.0)
    //      << " total " << node->thisNodeExpansionCost
    //      << endl;

    if(costFromUCB < smallestCostFromUCB)
      smallestCostFromUCB = costFromUCB;
  }

  // Partly replenish moves based on ucb cost conficting, since cost conflicting probably means actually the node is
  // interesting for further expansion.
  if(smallestCostFromUCB > 1e-100) {
    // cout << "Replenishing due to smallest cost from UCB " << smallestCostFromUCB << endl;
    for(auto& locAndBookMove: node->moves) {
      // cout << "Child " << (int)locAndBookMove.first
      //      << " cost " << locAndBookMove.second.costFromRoot
      //      << " becomes " <<  (locAndBookMove.second.costFromRoot - 0.8 * smallestCostFromUCB) << endl;
      locAndBookMove.second.costFromRoot -= 0.8 * smallestCostFromUCB;
    }
    // cout << "This node expansion cost " << node->thisNodeExpansionCost
    //      << " becomes " <<  (node->thisNodeExpansionCost - 0.8 * smallestCostFromUCB) << endl;
    node->thisNodeExpansionCost -= 0.8 * smallestCostFromUCB;
  }

  // For each move, in order, if its plain winrate is a lot better than the winrate of other moves, then its cost can't be too much worse.
  for(auto& locAndBookMove: node->moves) {
    const BookNode* child = getAssertNotNull(locAndBookMove.second.hash);
    double winLoss = (node->pla == P_WHITE) ? child->recursiveValues.winLossValue : -child->recursiveValues.winLossValue;
    double bestOtherCostFromRoot = locAndBookMove.second.costFromRoot;
    for(auto& locAndBookMoveOther: node->moves) {
      if(locAndBookMoveOther.second.costFromRoot < bestOtherCostFromRoot) {
        const BookNode* otherChild = getAssertNotNull(locAndBookMoveOther.second.hash);
        double winLossOther = (node->pla == P_WHITE) ? otherChild->recursiveValues.winLossValue : -otherChild->recursiveValues.winLossValue;
        // At least 1.5% better
        if(winLoss > winLossOther + 0.03)
          bestOtherCostFromRoot = locAndBookMoveOther.second.costFromRoot;
      }
    }
    // Reduce 70% of cost towards the move that we're better than.
    if(bestOtherCostFromRoot < locAndBookMove.second.costFromRoot) {
      // cout << "Child " << (int)locAndBookMove.first
      //      << " cost " << locAndBookMove.second.costFromRoot
      //      << " reduced best cost of moves it beats " << bestOtherCostFromRoot
      //      << " becomes " << locAndBookMove.second.costFromRoot + 0.50 * (bestOtherCostFromRoot - locAndBookMove.second.costFromRoot) << endl;
      locAndBookMove.second.costFromRoot += 0.70 * (bestOtherCostFromRoot - locAndBookMove.second.costFromRoot);
    }
  }
  {
    double winLoss = (node->pla == P_WHITE) ? node->thisValuesNotInBook.winLossValue : -node->thisValuesNotInBook.winLossValue;
    double bestOtherCostFromRoot = node->thisNodeExpansionCost + node->minCostFromRoot;
    for(auto& locAndBookMoveOther: node->moves) {
      if(locAndBookMoveOther.second.costFromRoot < bestOtherCostFromRoot) {
        const BookNode* otherChild = getAssertNotNull(locAndBookMoveOther.second.hash);
        double winLossOther = (node->pla == P_WHITE) ? otherChild->recursiveValues.winLossValue : -otherChild->recursiveValues.winLossValue;
        // At least 1.5% better
        if(winLoss > winLossOther + 0.03)
          bestOtherCostFromRoot = locAndBookMoveOther.second.costFromRoot;
      }
    }
    // Reduce 70% of cost towards the move that we're better than.
    if(bestOtherCostFromRoot - node->minCostFromRoot < node->thisNodeExpansionCost) {
      // cout << "This node expansion cost " << node->thisNodeExpansionCost
      //      << " reduced best cost of moves it beats " << bestOtherCostFromRoot - node->minCostFromRoot
      //      << " becomes " << node->thisNodeExpansionCost + 0.50 * (bestOtherCostFromRoot - node->minCostFromRoot - node->thisNodeExpansionCost) << endl;
      node->thisNodeExpansionCost += 0.70 * (bestOtherCostFromRoot - node->minCostFromRoot - node->thisNodeExpansionCost);
    }
  }

  // Apply bonuses to moves now. Apply fully up to 0.75 of the cost.
  for(auto& locAndBookMove: node->moves) {
    const BookNode* child = getAssertNotNull(locAndBookMove.second.hash);
    double winLossError = std::fabs(child->recursiveValues.winLossUCB - child->recursiveValues.winLossLCB) / params.errorFactor / 2.0;
    double scoreError = std::fabs(child->recursiveValues.scoreUCB - child->recursiveValues.scoreLCB) / params.errorFactor / 2.0;
    double sharpScoreDiscrepancy = std::fabs(child->recursiveValues.sharpScoreMean - child->recursiveValues.scoreMean);
    double bonus =
      params.bonusPerWinLossError * winLossError +
      params.bonusPerScoreError * scoreError +
      params.bonusPerSharpScoreDiscrepancy * sharpScoreDiscrepancy;
    if(double bonusCap1 = (locAndBookMove.second.costFromRoot - node->minCostFromRoot) * 0.75; bonus > bonusCap1)
      bonus = bonusCap1;
    // cout << "Child " << (int)locAndBookMove.first
    //      << " cost " << locAndBookMove.second.costFromRoot
    //      << " errors " << winLossError << " " << scoreError << " " << sharpScoreDiscrepancy
    //      << " bonus " << bonus
    //      << " becomes " <<  (locAndBookMove.second.costFromRoot - bonus) << endl;
    locAndBookMove.second.costFromRoot -= bonus;

    if(locAndBookMove.second.isWLPV) {
      double wlPVBonusScale = (locAndBookMove.second.costFromRoot - node->minCostFromRoot) * (1.0-params.bonusForWLPVFinalProp);
      if(wlPVBonusScale > 0.0) {
        double factor1 = std::max(0.0, 1.0 - square(child->recursiveValues.winLossValue));
        double factor2 = 4.0 * std::max(0.0, 0.25 - square(0.5 - std::fabs(child->recursiveValues.winLossValue)));
        double wlPVBonus = wlPVBonusScale * tanh(factor1 * params.bonusForWLPV1 + factor2 * params.bonusForWLPV2);
        // cout << "Child " << (int)locAndBookMove.first
        //      << " cost " << locAndBookMove.second.costFromRoot
        //      << " wlpv factors " << factor1 << " " << factor2
        //      << " becomes " <<  (locAndBookMove.second.costFromRoot - wlPVBonus) << endl;
        locAndBookMove.second.costFromRoot -= wlPVBonus;
      }
    }
  }
  {
    double winLossError = node->thisValuesNotInBook.getAdjustedWinLossError(node->book->initialRules);
    double scoreError = node->thisValuesNotInBook.getAdjustedScoreError(node->book->initialRules);
    double sharpScoreDiscrepancy = std::fabs(node->thisValuesNotInBook.sharpScoreMeanRaw - node->thisValuesNotInBook.scoreMean);

    // If there's an unusually large share of the policy not expanded, add a mild bonus for it.
    // For the final node expansion cost, sharp score discrepancy beyond 1 point is not capped, to encourage expanding the
    // search to better resolve the difference, since sharp score can have some weird outliers.
    double movesExpanded = (double)node->moves.size();
    double excessUnexpandedPolicy = 0.0;
    if(movesExpanded > 0 && node->thisValuesNotInBook.maxPolicy > 1.0 / movesExpanded)
      excessUnexpandedPolicy = node->thisValuesNotInBook.maxPolicy - 1.0 / movesExpanded;
    double bonus =
      params.bonusPerWinLossError * winLossError +
      params.bonusPerScoreError * scoreError +
      params.bonusPerSharpScoreDiscrepancy * std::min(sharpScoreDiscrepancy, 1.0) +
      params.bonusPerExcessUnexpandedPolicy * excessUnexpandedPolicy;
    if(double bonusCap1 = node->thisNodeExpansionCost * 0.75; bonus > bonusCap1)
      bonus = bonusCap1;

    // Sharp score discrepancy is an uncapped bonus at the very final node
    bonus += params.bonusPerSharpScoreDiscrepancy * std::max(0.0, sharpScoreDiscrepancy - 1.0);
    // cout << "This node expansion cost " << node->thisNodeExpansionCost
    //      << " errors " << winLossError << " " << scoreError << " " << sharpScoreDiscrepancy
    //      << " bonus " << bonus
    //      << " becomes " <<  (node->thisNodeExpansionCost - bonus) << endl;
    node->thisNodeExpansionCost -= bonus;

    // bonusPerUnexpandedBestWinLoss is an uncapped bonus
    // Also if a move is better at all we offset it as if it were additionally better by this much
    const double BEST_WINLOSS_OFFSET = 0.02;
    {
      double winLoss = (node->pla == P_WHITE) ? node->thisValuesNotInBook.winLossValue : -node->thisValuesNotInBook.winLossValue;
      bool anyOtherWinLossFound = false;
      double bestOtherWinLoss = 0.0;
      double bestOtherVisits = 0.0;
      double totalOtherVisits = 0.0;
      for(auto& locAndBookMoveOther: node->moves) {
        const BookNode* otherChild = getAssertNotNull(locAndBookMoveOther.second.hash);
        double winLossOther = (node->pla == P_WHITE) ? otherChild->recursiveValues.winLossValue : -otherChild->recursiveValues.winLossValue;
        if(!anyOtherWinLossFound || winLossOther > bestOtherWinLoss) {
          bestOtherWinLoss = winLossOther;
          bestOtherVisits = otherChild->recursiveValues.visits;
          anyOtherWinLossFound = true;
        }
        totalOtherVisits += otherChild->recursiveValues.visits;
      }
      if(anyOtherWinLossFound && winLoss > bestOtherWinLoss) {
        double visitsFactor = 0.5 * (
          std::min(1.0, sqrt(bestOtherVisits / std::max(1.0, params.visitsScale))) +
          std::min(1.0, sqrt(totalOtherVisits / std::max(1.0, params.visitsScale)))
        );
        node->thisNodeExpansionCost -= params.bonusPerUnexpandedBestWinLoss * (winLoss - bestOtherWinLoss + BEST_WINLOSS_OFFSET) * visitsFactor;
      }
    }
    if(node->moves.size() >= 2) {
      // Also things eligible for reexpansion should get a bonus if they are way better than other stuff that has a lot of visits.
      // But it counts 0.75 times as much.
      if(bestWinLossChild != NULL && bestWinLossChild->recursiveValues.visits <= params.maxVisitsForReExpansion) {
        bool anyOtherWinLossFound = false;
        double bestOtherWinLossThisPerspective = 0.0;
        double bestOtherVisits = 0.0;
        double totalOtherVisits = 0.0;
        for(auto& locAndBookMoveOther: node->moves) {
          const BookNode* otherChild = getAssertNotNull(locAndBookMoveOther.second.hash);
          if(otherChild != bestWinLossChild) {
            double winLossOtherThisPerspective =
              (node->pla == P_WHITE) ? otherChild->recursiveValues.winLossValue : -otherChild->recursiveValues.winLossValue;
            if(!anyOtherWinLossFound || winLossOtherThisPerspective > bestOtherWinLossThisPerspective) {
              bestOtherWinLossThisPerspective = winLossOtherThisPerspective;
              bestOtherVisits = otherChild->recursiveValues.visits;
              anyOtherWinLossFound = true;
            }
            totalOtherVisits += otherChild->recursiveValues.visits;
          }
        }

        // The best child has fewer visits than the second best
        if(
          anyOtherWinLossFound && bestWinLossThisPerspective > bestOtherWinLossThisPerspective &&
          bestWinLossChild->recursiveValues.visits < bestOtherVisits
        ) {
          double visitsFactor = 0.5 * (
            std::min(1.0, sqrt(bestOtherVisits / std::max(1.0, params.visitsScale))) +
            std::min(1.0, sqrt(totalOtherVisits / std::max(1.0, params.visitsScale)))
          );
          // Subtract off for what was actually explored
          visitsFactor -= std::min(1.0, sqrt(bestWinLossChild->recursiveValues.visits / std::max(1.0, params.visitsScale)));

          for(auto& locAndBookMove: node->moves) {
            if(const BookNode* child = getAssertNotNull(locAndBookMove.second.hash); child == bestWinLossChild) {
              locAndBookMove.second.costFromRoot -=
                0.75 * params.bonusPerUnexpandedBestWinLoss * (bestWinLossThisPerspective - bestOtherWinLossThisPerspective + BEST_WINLOSS_OFFSET) * visitsFactor;
              break;
            }
          }
        }
      }

      // Look to see if a child has a LOT fewer visits than one that is worse or very close - add a bonus.
      auto behindInVisitsBonus = [&](double childWinLoss, double adjustedVisits) {
        double maxBonus = 0.0;
        for(auto& otherLocAndBookMove: node->moves) {
          const BookNode* otherChild = getAssertNotNull(otherLocAndBookMove.second.hash);
          double otherVisits = otherChild->recursiveValues.adjustedVisits;
          if(otherVisits <= 30.0 * adjustedVisits)
            continue;
          double otherChildWinLoss = otherChild->recursiveValues.winLossValue;
          double gainOverOtherChild =
            (node->pla == P_WHITE) ?
            (childWinLoss + pow3(childWinLoss)) - (otherChildWinLoss + pow3(otherChildWinLoss)) :
            (otherChildWinLoss + pow3(otherChildWinLoss)) - (childWinLoss + pow3(childWinLoss));
          if(gainOverOtherChild <= -2.0 * params.policyBoostSoftUtilityScale)
            continue;
          double thisBonus =
            log10(otherVisits / (30.0 * adjustedVisits))
            - 0.40 * log10(std::max(adjustedVisits,params.visitsScaleLeaves) / params.visitsScaleLeaves);
          if(gainOverOtherChild < 0.0) {
            double factor = (gainOverOtherChild + 2.0 * params.policyBoostSoftUtilityScale) / (2.0 * params.policyBoostSoftUtilityScale + 1e-10);
            thisBonus = thisBonus * factor * factor;
          }
          maxBonus = std::max(maxBonus, thisBonus);
        }
        if(maxBonus <= 0.0)
          return 0.0;

        // Also scale down by how far we are from the best, and scale down by if we are close to losing so nothing matters
        double gainOverBest =
          (node->pla == P_WHITE) ?
          (childWinLoss + pow3(childWinLoss)) - (bestWinLoss + pow3(bestWinLoss)) :
          (bestWinLoss + pow3(bestWinLoss)) - (childWinLoss + pow3(childWinLoss));
        // Just in case
        gainOverBest = std::min(gainOverBest, 0.0);
        double losingScale = std::min(1.0, (node->pla == P_WHITE) ? childWinLoss + 1.0 : 1.0 - childWinLoss);
        return maxBonus * exp(gainOverBest / (3.0 * params.policyBoostSoftUtilityScale)) * losingScale;
      };

      // double anyBehindInVisits = false;
      for(auto& locAndBookMove: node->moves) {
        const BookNode* child = getAssertNotNull(locAndBookMove.second.hash);
        double childWinLoss = child->recursiveValues.winLossValue;
        double adjustedVisits = child->recursiveValues.adjustedVisits;
        double childBonus = behindInVisitsBonus(childWinLoss,adjustedVisits);
        // if(childBonus > 0.25)
        //   anyBehindInVisits = true;
        locAndBookMove.second.costFromRoot -= childBonus * params.bonusBehindInVisitsScale;
      }
      {
        double childWinLoss = node->thisValuesNotInBook.winLossValue;
        double adjustedVisits = node->thisValuesNotInBook.visits;
        double childBonus = behindInVisitsBonus(childWinLoss,adjustedVisits);
        // if(childBonus > 0.25)
        //   anyBehindInVisits = true;
        node->thisNodeExpansionCost -= childBonus * params.bonusBehindInVisitsScale;
      }

      // if(anyBehindInVisits) {
      //   cout << "ANY BEHINDINVISITS" << endl;
      //   for(auto& locAndBookMove: node->moves) {
      //     const BookNode* child = getAssertNotNull(locAndBookMove.second.hash);
      //     double childWinLoss = child->recursiveValues.winLossValue;
      //     double childWinLossPersp = (node->pla == P_WHITE) ? child->recursiveValues.winLossValue : -child->recursiveValues.winLossValue;
      //     double adjustedVisits = child->recursiveValues.adjustedVisits;
      //     double childBonus = behindInVisitsBonus(childWinLoss,adjustedVisits);
      //     cout << "child " << childWinLossPersp << " " << adjustedVisits << " " << childBonus << endl;
      //   }
      //   {
      //     double childWinLoss = node->thisValuesNotInBook.winLossValue;
      //     double childWinLossPersp = (node->pla == P_WHITE) ? node->thisValuesNotInBook.winLossValue : -node->thisValuesNotInBook.winLossValue;
      //     double adjustedVisits = node->thisValuesNotInBook.visits;
      //     double childBonus = behindInVisitsBonus(childWinLoss,adjustedVisits);
      //     cout << "xpand " << childWinLossPersp << " " << adjustedVisits << " " << childBonus << endl;
      //   }
      // }
    }
  }

  // Uncapped
  if(node->expansionIsWLPV || (node->canReExpand && node->recursiveValues.visits <= params.maxVisitsForReExpansion)) {
    double wlPVBonusScale = node->thisNodeExpansionCost + std::max(0.0, node->minCostFromRoot - node->minCostFromRootWLPV) * params.bonusForWLPVFinalProp;
    if(wlPVBonusScale > 0.0) {
      double factor1 = std::max(0.0, 1.0 - square(node->thisValuesNotInBook.winLossValue));
      double factor2 = 4.0 * std::max(0.0, 0.25 - square(0.5 - std::fabs(node->thisValuesNotInBook.winLossValue)));
      double wlPVBonus = wlPVBonusScale * tanh(factor1 * params.bonusForWLPV1 + factor2 * params.bonusForWLPV2);
      // cout << "This node expansion cost " << node->thisNodeExpansionCost
      //      << " wlpv factors " << factor1 << " " << factor2
      //      << " becomes " <<  (node->thisNodeExpansionCost - wlPVBonus) << endl;
      node->thisNodeExpansionCost -= wlPVBonus;
    }
  }

  double depthFromRootFactor = 1.0 - params.earlyBookCostReductionFactor * pow(params.earlyBookCostReductionLambda, node->minDepthFromRoot);
  for(auto& locAndBookMove: node->moves) {
    locAndBookMove.second.costFromRoot = node->minCostFromRoot + (locAndBookMove.second.costFromRoot - node->minCostFromRoot) * depthFromRootFactor;
  }
  {
    node->thisNodeExpansionCost = node->thisNodeExpansionCost * depthFromRootFactor;
  }

  if(contains(expandBonusByHash, node->hash)) {
    double bonus = expandBonusByHash[node->hash];
    node->thisNodeExpansionCost -= bonus;
  }
  if(contains(branchRequiredByHash, node->hash)) {
    int requiredBranch = branchRequiredByHash[node->hash];
    if(node->moves.size() < requiredBranch) {
      node->thisNodeExpansionCost -= 700.0;
    }
    else {
      // If we require branch, also ensure that branching children have enough visits
      int childEnoughVisitsCount = 0;
      for(auto& locAndBookMove: node->moves) {
        const BookNode* child = getAssertNotNull(locAndBookMove.second.hash);
        if(double childVisits = child->recursiveValues.visits; childVisits > params.maxVisitsForReExpansion) {
          childEnoughVisitsCount += 1;
        }
      }
      if(childEnoughVisitsCount < requiredBranch) {
        std::vector<int> sortIdxBuf;
        std::vector<double> sortValuesBuf;
        std::vector<Loc> locBuf;
        const double plaFactor = node->pla == P_WHITE ? 1.0 : -1.0;
        for(auto& locAndBookMove: node->moves) {
          const BookNode* child = getAssertNotNull(locAndBookMove.second.hash);
          const RecursiveBookValues& vals = child->recursiveValues;
          sortIdxBuf.push_back((int)sortIdxBuf.size());
          sortValuesBuf.push_back(
            getSortingValue(plaFactor,vals.winLossValue,vals.scoreMean,vals.sharpScoreMean,vals.scoreLCB,vals.scoreUCB,locAndBookMove.second.rawPolicy)
          );
          locBuf.push_back(locAndBookMove.first);
        }
        // Sort from best to worst
        std::sort(
          sortIdxBuf.begin(),sortIdxBuf.end(),
          [&](const int& idx0,
              const int& idx1) {
            return sortValuesBuf[idx0] > sortValuesBuf[idx1];
          }
        );
        // In order, bonus the costs of the most promising moves
        int numBonused = 0;
        for(const int& idx: sortIdxBuf) {
          if(numBonused + childEnoughVisitsCount >= requiredBranch)
            break;
          Loc loc = locBuf[idx];
          BookMove& bookMove = node->moves[loc];
          const BookNode* child = getAssertNotNull(bookMove.hash);
          if(double childVisits = child->recursiveValues.visits; childVisits <= params.maxVisitsForReExpansion) {
            numBonused += 1;
            bookMove.costFromRoot -= 200.0;
          }
        }
      }
    }
  }

  // cout << "Setting cost " << node->hash << " " << node->minCostFromRoot << " " << node->thisNodeExpansionCost << endl;
  // cout << "TOTAL THIS NODE COST " << node->minCostFromRoot + node->thisNodeExpansionCost << endl;
}

static const string HTML_TEMPLATE = R"%%(
<html>
<header>
<link rel="stylesheet" href="../book.css">
<script>
$$DATA_VARS
</script>
<script type="text/javascript" src="../book.js"></script>
</header>
<body>
</body>
</html>
)%%";

double Book::getSortingValue(
  double plaFactor,
  double winLossValue,
  double scoreMean,
  double sharpScoreMeanClamped,
  double scoreLCB,
  double scoreUCB,
  double rawPolicy
) const {
  double score = 0.5 * (sharpScoreMeanClamped + scoreMean);
  double sortingValue =
    plaFactor * (winLossValue + clampScoreForSorting(score, winLossValue) * params.utilityPerScore * 0.75)
    + plaFactor * clampScoreForSorting(0.5*(plaFactor+1.0) * scoreLCB + 0.5*(1.0-plaFactor) * scoreUCB, winLossValue) * 0.25 * params.utilityPerScore
    + params.utilityPerPolicyForSorting * (0.75 * rawPolicy + 0.5 * log10(rawPolicy + 0.0001)/4.0) * (1.0 + winLossValue*winLossValue);
  return sortingValue;
}

int64_t Book::exportToHtmlDir(
  const string& dirName,
  const string& rulesLabel,
  const string& rulesLink,
  bool devMode,
  double htmlMinVisits,
  Logger& logger
) {
  MakeDir::make(dirName);
  const char* hexChars = "0123456789ABCDEF";
  for(int i = 0; i<16; i++) {
    for(int j = 0; j<16; j++) {
      MakeDir::make(dirName + "/" + hexChars[i] + hexChars[j]);
    }
  }
  MakeDir::make(dirName + "/root");
  {
    std::ofstream out;
    FileUtils::open(out, dirName + "/book.js");
    out << "const rulesLabel = \"" + rulesLabel + "\";\n";
    out << "const rulesLink = \"" + rulesLink + "\";\n";
    out << "const devMode = " + (devMode ? string("true") : string("false")) + ";\n";
    out << "const bSizeX = " + Global::intToString(initialBoard.x_size) + ";\n";
    out << "const bSizeY = " + Global::intToString(initialBoard.y_size) + ";\n";
    out << Book::BOOK_JS1;
    out << Book::BOOK_JS2;
    out << Book::BOOK_JS3;
    out.close();
  }
  {
    std::ofstream out;
    FileUtils::open(out, dirName + "/book.css");
    out << Book::BOOK_CSS;
    out.close();
  }

  char toStringBuf[1024];
  auto doubleToStringFourDigits = [&](double x) {
    std::sprintf(toStringBuf,"%.4f",x);
    return string(toStringBuf);
  };
  auto doubleToStringTwoDigits = [&](double x) {
    std::sprintf(toStringBuf,"%.2f",x);
    return string(toStringBuf);
  };
  auto doubleToStringZeroDigits = [&](double x) {
    std::sprintf(toStringBuf,"%.0f",x);
    return string(toStringBuf);
  };

  auto getFilePath = [&](const BookNode* node, bool relative) {
    string path = relative ? "" : dirName + "/";
    if(node == root)
      path += "root/root";
    else {
      string hashStr = node->hash.toString();
      testAssert(hashStr.size() > 10);
      // Pull from the middle of the string, to avoid the fact that the hashes are
      // biased towards small hashes due to finding the minimum of the 8 symmetries.
      path += hashStr.substr(8,2) + "/" + node->hash.toString();
    }
    path += ".html";
    return path;
  };

  int64_t numFilesWritten = 0;

  std::function<void(BookNode*)> f = [&](BookNode* node) {
    // Entirely omit exporting nodes that are simply leaves, to save on the number of files we have to produce and serve.
    // if(node != root && node->moves.size() == 0)
    //   return;

    // Omit exporting nodes that have too few visits
    if(node->recursiveValues.visits < htmlMinVisits)
      return;

    string filePath = getFilePath(node, false);
    string html = HTML_TEMPLATE;
    auto replace = [&](const string& key, const string& replacement) {
      size_t pos = html.find(key);
      testAssert(pos != string::npos);
      html.replace(pos, key.size(), replacement);
    };

    SymBookNode symNode(node, /*symmetry=*/0);

    BoardHistory hist;
    vector<Loc> moveHistory;
    if(!symNode.getBoardHistoryReachingHere(hist,moveHistory)) {
      logger.write("WARNING: Failed to get board history reaching node when trying to export to html, probably there is some bug");
      logger.write("or else some hash collision or something else is wrong.");
      logger.write("BookHash of node unable to export: " + symNode.hash().toString());
      std::ostringstream movesOut;
      for(Loc move: moveHistory)
        movesOut << Location::toString(move,initialBoard) << " ";
      logger.write("Moves:");
      logger.write(movesOut.str());
      return;
    }

    // Omit exporting nodes that are past the normal game end.
    if(hist.encorePhase > 0)
      return;

    const Board& board = hist.getRecentBoard(0);

    if(contains(rulesLabel,'"') || contains(rulesLabel,'\n'))
      throw StringError("rulesLabel cannot contain quotes or newlines");
    StringError::raiseIf(contains(rulesLink,'"') || contains(rulesLink,'\n'), "rulesLink cannot contain quotes or newlines");
    string dataVarsStr;
    dataVarsStr += "const nextPla = " + Global::intToString(node->pla) + ";\n";
    {
      SymBookNode parent = symNode.canonicalParent();
      if(parent.isNull()) {
        dataVarsStr += "const pLink = '';\n";
        dataVarsStr += "const pSym = 0;\n";
      }
      else {
        string parentPath = getFilePath(parent.node, true);
        dataVarsStr += "const pLink = '../" + parentPath + "';\n";
        dataVarsStr += "const pSym = " + Global::intToString(parent.symmetryOfNode) + ";\n";
      }
    }
    dataVarsStr += "const board = [";
    Location::forEachPoint(board.x_size,board.y_size,[&](int, int, Loc loc) {
      dataVarsStr += Global::intToString(board.colors[loc]) + ",";
    });
    dataVarsStr += "];\n";
    dataVarsStr += "const links = {";
    string linkSymmetriesStr = "const linkSyms = {";
    Location::forEachPoint(board.x_size,board.y_size,[&](int x, int y, Loc loc) {
      SymBookNode child = symNode.follow(loc);
      // Entirely omit linking children that are simply leaves, to save on the number of files we have to produce and serve.
      // if(!child.isNull() && child.node->moves.size() > 0) {
      if(!child.isNull()) {
        // Omit exporting nodes that have too few visits
        if(child.recursiveValues().visits >= htmlMinVisits) {
          string childPath = getFilePath(child.node, true);
          dataVarsStr += Global::intToString(x+y*board.x_size) + ":'../" + childPath + "',";
          linkSymmetriesStr += Global::intToString(x+y*board.x_size) + ":" + Global::intToString(child.symmetryOfNode) + ",";
        }
      }
    });
    // Also handle pass, pass get indexed one after the legal moves
    {
      Loc loc = Board::PASS_LOC;
      // Avoid linking children that would end the phase
      if(!hist.passWouldEndPhase(board,node->pla)) {
        SymBookNode child = symNode.follow(loc);
        // Entirely omit linking children that are simply leaves, to save on the number of files we have to produce and serve.
        // if(!child.isNull() && child.node->moves.size() > 0) {
        if(!child.isNull()) {
          // Omit exporting nodes that have too few visits
          if(child.recursiveValues().visits >= htmlMinVisits) {
            string childPath = getFilePath(child.node, true);
            dataVarsStr += Global::intToString(board.y_size*board.x_size) + ":'../" + childPath + "',";
            linkSymmetriesStr += Global::intToString(board.y_size*board.x_size) + ":" + Global::intToString(child.symmetryOfNode) + ",";
          }
        }
      }
    }
    dataVarsStr += "};\n";
    linkSymmetriesStr += "};\n";
    dataVarsStr += linkSymmetriesStr;

    vector<BookMove> uniqueMovesInBook = symNode.getUniqueMovesInBook();
    vector<RecursiveBookValues> uniqueChildValues;
    vector<double> uniqueChildCosts;
    vector<double> uniqueChildCostsWLPV;
    vector<double> uniqueChildBiggestWLCost;
    vector<size_t> uniqueMoveIdxs;
    vector<double> sortingValues;
    for(BookMove& bookMove: uniqueMovesInBook) {
      SymBookNode child = symNode.follow(bookMove.move);
      uniqueChildValues.push_back(child.node->recursiveValues);
      uniqueChildCosts.push_back(child.node->minCostFromRoot);
      uniqueChildCostsWLPV.push_back(child.node->minCostFromRootWLPV);
      uniqueChildBiggestWLCost.push_back(child.node->biggestWLCostFromRoot);
      uniqueMoveIdxs.push_back(uniqueMoveIdxs.size());

      RecursiveBookValues& vals = child.node->recursiveValues;
      double plaFactor = node->pla == P_WHITE ? 1.0 : -1.0;
      double sortingValue = getSortingValue(plaFactor,vals.winLossValue,vals.scoreMean,vals.sharpScoreMean,vals.scoreLCB,vals.scoreUCB,bookMove.rawPolicy);
      sortingValues.push_back(sortingValue);
    }

    std::sort(
      uniqueMoveIdxs.begin(),uniqueMoveIdxs.end(),
      [&](const size_t& idx0,
          const size_t& idx1) {
        return sortingValues[idx0] > sortingValues[idx1];
      }
    );

    vector<int> equivalentSymmetries = symNode.getSymmetries();
    std::set<Loc> locsHandled;

    dataVarsStr += "const moves = [";
    for(size_t idx: uniqueMoveIdxs) {
      dataVarsStr += "{";
      const Loc passLoc = Board::PASS_LOC;
      if(uniqueMovesInBook[idx].move != passLoc) {
        dataVarsStr += "'xy':[";
        for(int s: equivalentSymmetries) {
          Loc symMove = SymmetryHelpers::getSymLoc(uniqueMovesInBook[idx].move,initialBoard,s);
          if(contains(locsHandled, symMove))
            continue;
          locsHandled.insert(symMove);
          dataVarsStr += "[";
          dataVarsStr += Global::intToString(Location::getX(symMove, initialBoard.x_size));
          dataVarsStr += ",";
          dataVarsStr += Global::intToString(Location::getY(symMove, initialBoard.x_size));
          dataVarsStr += "],";
        }
        dataVarsStr += "],";
      }
      if(uniqueMovesInBook[idx].move == passLoc)
        dataVarsStr += "'move':'" + Location::toString(uniqueMovesInBook[idx].move, initialBoard) + "',";
      dataVarsStr += "'p':" + doubleToStringFourDigits(uniqueMovesInBook[idx].rawPolicy) + ",";
      dataVarsStr += "'wl':" + doubleToStringFourDigits(uniqueChildValues[idx].winLossValue) + ",";
      if(devMode) {
        dataVarsStr += "'wlUCB':" + doubleToStringFourDigits(uniqueChildValues[idx].winLossUCB) + ",";
        dataVarsStr += "'wlLCB':" + doubleToStringFourDigits(uniqueChildValues[idx].winLossLCB) + ",";
        dataVarsStr += "'sM':" + doubleToStringTwoDigits(uniqueChildValues[idx].scoreMean) + ",";
        dataVarsStr += "'ssM':" + doubleToStringTwoDigits(uniqueChildValues[idx].sharpScoreMean) + ",";
        dataVarsStr += "'sUCB':" + doubleToStringTwoDigits(uniqueChildValues[idx].scoreUCB) + ",";
        dataVarsStr += "'sLCB':" + doubleToStringTwoDigits(uniqueChildValues[idx].scoreLCB) + ",";
        //dataVarsStr += "'w':" + doubleToStringZeroDigits(uniqueChildValues[idx].weight) + ",";
        dataVarsStr += "'v':" + doubleToStringZeroDigits(uniqueChildValues[idx].visits) + ",";
        dataVarsStr += "'av':" + doubleToStringZeroDigits(uniqueChildValues[idx].adjustedVisits) + ",";
        dataVarsStr += "'cost':" + doubleToStringFourDigits(uniqueMovesInBook[idx].costFromRoot - node->minCostFromRoot) + ",";
        dataVarsStr += "'costRoot':" + doubleToStringFourDigits(uniqueChildCosts[idx]) + ",";
        dataVarsStr += "'costWLPV':" + doubleToStringFourDigits(uniqueChildCostsWLPV[idx]) + ",";
        dataVarsStr += "'bigWLC':" + doubleToStringFourDigits(uniqueChildBiggestWLCost[idx]) + ",";
      }
      else {
        dataVarsStr += "'ssM':" + doubleToStringTwoDigits(0.5*(uniqueChildValues[idx].scoreMean+uniqueChildValues[idx].sharpScoreMean)) + ",";
        dataVarsStr += "'wlRad':" + doubleToStringFourDigits(0.5*(uniqueChildValues[idx].winLossUCB - uniqueChildValues[idx].winLossLCB)) + ",";
        dataVarsStr += "'sRad':" + doubleToStringTwoDigits(0.5*(uniqueChildValues[idx].scoreUCB - uniqueChildValues[idx].scoreLCB)) + ",";
        dataVarsStr += "'v':" + doubleToStringZeroDigits(uniqueChildValues[idx].visits) + ",";
        dataVarsStr += "'av':" + doubleToStringZeroDigits(uniqueChildValues[idx].adjustedVisits) + ",";
      }
      dataVarsStr += "},";
    }
    {
      BookValues& values = node->thisValuesNotInBook;
      if(values.maxPolicy > 0.0) {
        double scoreError = values.getAdjustedScoreError(node->book->initialRules);
        double winLossError = values.getAdjustedWinLossError(node->book->initialRules);
        double winLossValueUCB = values.winLossValue + params.errorFactor * winLossError;
        double winLossValueLCB = values.winLossValue - params.errorFactor * winLossError;
        double scoreUCB = values.scoreMean + params.errorFactor * scoreError;
        double scoreLCB = values.scoreMean - params.errorFactor * scoreError;
        // double scoreFinalUCB = values.scoreMean + errorFactor * values.scoreStdev;
        // double scoreFinalLCB = values.scoreMean - errorFactor * values.scoreStdev;

        double scoreMean = values.scoreMean;
        // Adjust the LCB/UCB to reflect the uncertainty from sharp score
        // Skip scoreUCB/scoreLCB adjustment if there isn't any error at all, where the net doesn't support it.
        if(scoreError > 0) {
          if(values.sharpScoreMeanRaw > scoreUCB)
            scoreUCB = values.sharpScoreMeanRaw;
          if(values.sharpScoreMeanRaw < scoreLCB)
            scoreLCB = values.sharpScoreMeanRaw;
        }
        double sharpScoreMean = values.sharpScoreMeanClamped;

        dataVarsStr += "{";
        dataVarsStr += "'move':'other',";
        dataVarsStr += "'p':" + doubleToStringFourDigits(values.maxPolicy) + ",";
        dataVarsStr += "'wl':" + doubleToStringFourDigits(values.winLossValue) + ",";
        if(devMode) {
          dataVarsStr += "'wlUCB':" + doubleToStringFourDigits(winLossValueUCB) + ",";
          dataVarsStr += "'wlLCB':" + doubleToStringFourDigits(winLossValueLCB) + ",";
          dataVarsStr += "'sM':" + doubleToStringTwoDigits(scoreMean) + ",";
          dataVarsStr += "'ssM':" + doubleToStringTwoDigits(sharpScoreMean) + ",";
          dataVarsStr += "'sUCB':" + doubleToStringTwoDigits(scoreUCB) + ",";
          dataVarsStr += "'sLCB':" + doubleToStringTwoDigits(scoreLCB) + ",";
          dataVarsStr += "'w':" + doubleToStringZeroDigits(values.weight) + ",";
          dataVarsStr += "'v':" + doubleToStringZeroDigits(values.visits) + ",";
          dataVarsStr += "'av':" + doubleToStringZeroDigits(values.visits) + ",";
          dataVarsStr += "'cost':" + doubleToStringFourDigits(node->thisNodeExpansionCost) + ",";
          dataVarsStr += "'costRoot':" + doubleToStringFourDigits(node->minCostFromRoot + node->thisNodeExpansionCost) + ",";
          dataVarsStr += "'costWLPV':" + doubleToStringFourDigits(node->expansionIsWLPV ? node->minCostFromRootWLPV : node->minCostFromRoot + node->thisNodeExpansionCost) + ",";
          dataVarsStr += "'bigWLC':" + doubleToStringFourDigits(node->biggestWLCostFromRoot) + ",";
        }
        else {
          dataVarsStr += "'ssM':" + doubleToStringTwoDigits(0.5*(scoreMean+sharpScoreMean)) + ",";
          dataVarsStr += "'wlRad':" + doubleToStringFourDigits(0.5*(winLossValueUCB-winLossValueLCB)) + ",";
          dataVarsStr += "'sRad':" + doubleToStringTwoDigits(0.5*(scoreUCB-scoreLCB)) + ",";
          dataVarsStr += "'v':" + doubleToStringZeroDigits(values.visits) + ",";
          dataVarsStr += "'av':" + doubleToStringZeroDigits(values.visits) + ",";
        }
        dataVarsStr += "},";
      }
    }
    dataVarsStr += "];\n";

    replace("$$DATA_VARS",dataVarsStr);

    std::ofstream out;
    FileUtils::open(out, filePath);
    out << html;
    out.close();
    numFilesWritten += 1;
  };
  iterateEntireBookPreOrder(f, NULL, nextVisitedDoneValue++);
  return numFilesWritten;
}

// static const char BOARD_LINE_DELIMITER = '|';

static double roundDouble(double x, double invMinPrec) {
  return round(x * invMinPrec) / invMinPrec;
}

void Book::saveToFile(const string& fileName) const {
  string tmpFileName = fileName + ".tmp";
  std::ofstream out;
  FileUtils::open(out, tmpFileName);
  saveToStream(out);
  out.close();

  // Just in case, avoid any possible racing for file system
  std::this_thread::sleep_for(std::chrono::duration<double>(1));
  FileUtils::rename(tmpFileName,fileName);
}

void Book::saveToStream(std::ostream& out) const {
  {
    json paramsDump;
    paramsDump["version"] = bookVersion;
    paramsDump["initialBoard"] = Board::toJson(initialBoard);
    paramsDump["initialRules"] = initialRules.toJson();
    paramsDump["initialPla"] = PlayerIO::playerToString(initialPla);
    paramsDump["repBound"] = repBound;
    paramsDump["alwaysComputePassAliveUnderSuicideRules"] = historyModes.alwaysComputePassAliveUnderSuicideRules;
    paramsDump["excludeTerritoryAdjacentToAtari"] = historyModes.excludeTerritoryAdjacentToAtari;
    for(const auto& opt: bookSettings)
      paramsDump[opt.key] = params.*opt.member;
    paramsDump["initialSymmetry"] = initialSymmetry;
    out << paramsDump.dump() << endl;
  }

  // Interning of hash specific to this save file, to shorten file size and save/load times
  // We don't rely on nodeIdxs to be constant across different saves and loads, although in practice
  // they might be unless someone manually edits the save files.
  if(bookVersion >= 2) {
    out << nodes.size() << "\n";
    for(size_t nodeIdx = 0; nodeIdx<nodes.size(); nodeIdx++) {
      out << nodes[nodeIdx]->hash.toString() << "\n";
    }
  }
  out << std::flush;

  for(size_t nodeIdx = 0; nodeIdx<nodes.size(); nodeIdx++) {
    const BookNode* node = nodes[nodeIdx];
    json nodeData = json::object();
    if(bookVersion >= 2) {
      nodeData["id"] = nodeIdx;
      nodeData["pla"] = PlayerIO::playerToStringShort(node->pla);
      nodeData["syms"] = node->symmetries;
      nodeData["wl"] = roundDouble(node->thisValuesNotInBook.winLossValue, 100000000);
      nodeData["sM"] = roundDouble(node->thisValuesNotInBook.scoreMean, 1000000);
      nodeData["ssM"] = roundDouble(node->thisValuesNotInBook.sharpScoreMeanRaw, 1000000);
      nodeData["wlE"] = roundDouble(node->thisValuesNotInBook.winLossError, 100000000);
      nodeData["sE"] = roundDouble(node->thisValuesNotInBook.scoreError, 1000000);
      nodeData["sStd"] = roundDouble(node->thisValuesNotInBook.scoreStdev, 1000000);
      nodeData["maxP"] = node->thisValuesNotInBook.maxPolicy;
      nodeData["w"] = roundDouble(node->thisValuesNotInBook.weight, 1000);
      nodeData["v"] = node->thisValuesNotInBook.visits;
      nodeData["cEx"] = node->canExpand;
      // Don't record reexpansion prohibition, since this can change with the user's multi-ply search settings
      // nodeData["cRx"] = node->canReExpand;
    }
    else {
      nodeData["hash"] = node->hash.toString();
      nodeData["pla"] = PlayerIO::playerToString(node->pla);
      nodeData["symmetries"] = node->symmetries;
      nodeData["winLossValue"] = node->thisValuesNotInBook.winLossValue;
      nodeData["scoreMean"] = node->thisValuesNotInBook.scoreMean;
      nodeData["sharpScoreMean"] = node->thisValuesNotInBook.sharpScoreMeanRaw;
      nodeData["winLossError"] = node->thisValuesNotInBook.winLossError;
      nodeData["scoreError"] = node->thisValuesNotInBook.scoreError;
      nodeData["scoreStdev"] = node->thisValuesNotInBook.scoreStdev;
      nodeData["maxPolicy"] = node->thisValuesNotInBook.maxPolicy;
      nodeData["weight"] = node->thisValuesNotInBook.weight;
      nodeData["visits"] = node->thisValuesNotInBook.visits;
      nodeData["canExpand"] = node->canExpand;
    }

    if(bookVersion >= 2) {
      nodeData["mvs"] = json::array();
      for(auto& locAndBookMove: node->moves) {
        json moveData;
        moveData["m"] = Location::toString(locAndBookMove.second.move,initialBoard);
        moveData["sym"] = locAndBookMove.second.symmetryToAlign;
        moveData["id"] = getIdx(locAndBookMove.second.hash);
        moveData["rP"] = locAndBookMove.second.rawPolicy;
        nodeData["mvs"].push_back(moveData);
      }
    }
    else {
      nodeData["moves"] = json::array();
      for(auto& locAndBookMove: node->moves) {
        json moveData;
        moveData["move"] = Location::toString(locAndBookMove.second.move,initialBoard);
        moveData["symmetryToAlign"] = locAndBookMove.second.symmetryToAlign;
        moveData["hash"] = locAndBookMove.second.hash.toString();
        moveData["rawPolicy"] = locAndBookMove.second.rawPolicy;
        nodeData["moves"].push_back(moveData);
      }
    }

    if(bookVersion >= 2) {
      nodeData["par"] = json::array();
      for(auto& hashAndLoc: node->parents) {
        json parentData;
        parentData["id"] = getIdx(hashAndLoc.first);
        parentData["loc"] = Location::toString(hashAndLoc.second,initialBoard);
        nodeData["par"].push_back(parentData);
      }
    }
    else {
      nodeData["parents"] = json::array();
      for(auto& hashAndLoc: node->parents) {
        json parentData;
        parentData["hash"] = hashAndLoc.first.toString();
        parentData["loc"] = Location::toString(hashAndLoc.second,initialBoard);
        nodeData["parents"].push_back(parentData);
      }
    }

    out << nodeData << "\n";
  }
  out << std::flush;
}

BoardHistoryModes Book::readHistoryModesOfFileHeader(const std::string& fileName) {
  std::ifstream in;
  FileUtils::open(in, fileName);
  try {
    return readHistoryModesOfHeader(in);
  }
  catch(const std::exception& e) {
    throw IOError("When parsing book file " + fileName + ": " + e.what());
  }
}

BoardHistoryModes Book::readHistoryModesOfHeader(std::istream& in) {
  std::string line;
  getline(in,line);
  if(!in)
    throw IOError("Could not load initial metadata line from book data");
  json params = json::parse(line);
  BoardHistoryModes modes;
  if(params.contains("alwaysComputePassAliveUnderSuicideRules"))
    modes.alwaysComputePassAliveUnderSuicideRules = params["alwaysComputePassAliveUnderSuicideRules"].get<bool>();
  if(params.contains("excludeTerritoryAdjacentToAtari"))
    modes.excludeTerritoryAdjacentToAtari = params["excludeTerritoryAdjacentToAtari"].get<bool>();
  return modes;
}

Book* Book::loadFromFile(const std::string& fileName, int numThreadsForRecompute) {
  std::ifstream in;
  FileUtils::open(in, fileName);
  return loadFromStreamHelper(in, numThreadsForRecompute, "book file " + fileName);
}

Book* Book::loadFromStream(std::istream& in, int numThreadsForRecompute) {
  return loadFromStreamHelper(in, numThreadsForRecompute, "book data");
}

Book* Book::loadFromStreamHelper(std::istream& in, int numThreadsForRecompute, const std::string& sourceDesc) {
  std::string line;
  Book* ret = NULL;
  try {
    getline(in,line);
    if(!in)
      throw IOError("Could not load initial metadata line");
    auto assertContains = [&](const json& data, const string& key) {
      if(!data.contains(key))
        throw IOError("Could not parse json or find expected key " + key);
    };

    std::unique_ptr<Book> book;
    {
      json params = json::parse(line);
      assertContains(params,"version");
      int bookVersion = params["version"].get<int>();
      if(bookVersion != 1 && bookVersion != 2 && bookVersion != 3 && bookVersion != 4)
        throw IOError("Unsupported book version: " + Global::intToString(bookVersion));

      assertContains(params,"initialBoard");
      Board initialBoard = Board::ofJson(params["initialBoard"]);
      assertContains(params,"initialRules");
      Rules initialRules = Rules::parseRules(params["initialRules"].dump());
      Player initialPla = PlayerIO::parsePlayer(params["initialPla"].get<string>());
      int repBound = params["repBound"].get<int>();

      BookParams bookParams;
      for(const auto& opt: bookSettings) {
        bookParams.*opt.member = opt.legacyBookDefault && !params.contains(opt.key) ?
          *opt.legacyBookDefault : params[opt.key].get<double>();
      }

      //Absent flags in older book files = false
      BoardHistoryModes historyModes;
      historyModes.alwaysComputePassAliveUnderSuicideRules =
        params.contains("alwaysComputePassAliveUnderSuicideRules") ? params["alwaysComputePassAliveUnderSuicideRules"].get<bool>() : false;
      historyModes.excludeTerritoryAdjacentToAtari =
        params.contains("excludeTerritoryAdjacentToAtari") ? params["excludeTerritoryAdjacentToAtari"].get<bool>() : false;

      book = std::make_unique<Book>(
        bookVersion,
        initialBoard,
        initialRules,
        initialPla,
        repBound,
        historyModes,
        bookParams
      );

      if(int initialSymmetry = params["initialSymmetry"].get<int>(); book->initialSymmetry != initialSymmetry)
        throw IOError("Inconsistent initial symmetry with initialization");
    }

    std::vector<BookHash> hashDict;
    if(book->bookVersion >= 2) {
      getline(in,line);
      if(!in)
        throw IOError("Could not load book hash list size");
      size_t hashDictSize = Global::stringToUInt64(line);
      for(size_t nodeIdx = 0; nodeIdx<hashDictSize; nodeIdx++) {
        getline(in,line);
        if(!in)
          throw IOError("Book hash list ended early");
        // Strip extra whitespace (e.g. carriage returns from windows)
        hashDict.push_back(BookHash::ofString(Global::trim(line)));
      }
    }

    while(getline(in,line)) {
      if(line.size() <= 0)
        break;
      json nodeData = json::parse(line);

      BookHash hash;
      Player pla;
      vector<int> symmetries;

      if(book->bookVersion >= 2) {
        size_t nodeIdx = nodeData["id"].get<size_t>();
        hash = hashDict[nodeIdx];
        pla = PlayerIO::parsePlayer(nodeData["pla"].get<string>());
        symmetries = nodeData["syms"].get<vector<int>>();
      }
      else {
        hash = BookHash::ofString(nodeData["hash"].get<string>());
        pla = PlayerIO::parsePlayer(nodeData["pla"].get<string>());
        symmetries = nodeData["symmetries"].get<vector<int>>();
      }

      BookNode* node = book->get(hash);
      if(node != NULL) {
        if(node->hash != hash) throw IOError("Inconsistent hash for root node with initialization");
        if(node->pla != pla) throw IOError("Inconsistent pla for root node with initialization");
        if(node->symmetries != symmetries) throw IOError("Inconsistent symmetries for root node with initialization");
      }
      else {
        node = new BookNode(hash, book.get(), pla, symmetries);
        book->add(hash, node);
      }

      if(book->bookVersion >= 2) {
        node->thisValuesNotInBook.winLossValue = nodeData["wl"].get<double>();
        node->thisValuesNotInBook.scoreMean = nodeData["sM"].get<double>();
        node->thisValuesNotInBook.sharpScoreMeanRaw = nodeData["ssM"].get<double>();
        node->thisValuesNotInBook.sharpScoreMeanClamped = node->thisValuesNotInBook.sharpScoreMeanRaw;
        node->thisValuesNotInBook.winLossError = nodeData["wlE"].get<double>();
        node->thisValuesNotInBook.scoreError = nodeData["sE"].get<double>();
        node->thisValuesNotInBook.scoreStdev = nodeData["sStd"].get<double>();
        node->thisValuesNotInBook.maxPolicy = nodeData["maxP"].get<double>();
        node->thisValuesNotInBook.weight = nodeData["w"].get<double>();
        node->thisValuesNotInBook.visits = nodeData["v"].get<double>();
      }
      else {
        node->thisValuesNotInBook.winLossValue = nodeData["winLossValue"].get<double>();
        node->thisValuesNotInBook.scoreMean = nodeData["scoreMean"].get<double>();
        node->thisValuesNotInBook.sharpScoreMeanRaw = nodeData["sharpScoreMean"].get<double>();
        node->thisValuesNotInBook.sharpScoreMeanClamped = node->thisValuesNotInBook.sharpScoreMeanRaw;
        node->thisValuesNotInBook.winLossError = nodeData["winLossError"].get<double>();
        node->thisValuesNotInBook.scoreError = nodeData["scoreError"].get<double>();
        node->thisValuesNotInBook.scoreStdev = nodeData["scoreStdev"].get<double>();
        node->thisValuesNotInBook.maxPolicy = nodeData["maxPolicy"].get<double>();
        node->thisValuesNotInBook.weight = nodeData["weight"].get<double>();
        node->thisValuesNotInBook.visits = nodeData["visits"].get<double>();
      }

      // Older versions had some buggy conditions under which they would set this incorrectly, and nodes would be stuck not expanding.
      // So force it true on old versions.
      // Parameter changes can alter whether a node is expandable or not (e.g. whether it's considered done given all its visits)
      // But it's not much harm to set a node as non-expandable, since except for error cases this only happens when a node
      // has explored all possible legal moves, in which case we might as well not use this node either for reexpansions,
      // if reexpansions can only target child nodes, that's fine.
      if(book->bookVersion >= 2)
        node->canExpand = nodeData["cEx"].get<bool>();
      else
        node->canExpand = true;

      // Don't record reexpansion prohibition, since this can change with the user's multi-ply search settings
      // node->canReExpand = nodeData.find("cRx") != nodeData.end() ? nodeData["cRx"].get<bool>() : true;

      if(book->bookVersion >= 2) {
        for(json& moveData: nodeData["mvs"]) {
          BookMove move;
          move.move = Location::ofString(moveData["m"].get<string>(),book->initialBoard);
          move.symmetryToAlign = moveData["sym"].get<int>();
          size_t nodeIdx = moveData["id"].get<size_t>();
          move.hash = hashDict[nodeIdx];
          move.rawPolicy = moveData["rP"].get<double>();
          node->moves[move.move] = move;
        }
      }
      else {
        for(json& moveData: nodeData["moves"]) {
          BookMove move;
          move.move = Location::ofString(moveData["move"].get<string>(),book->initialBoard);
          move.symmetryToAlign = moveData["symmetryToAlign"].get<int>();
          move.hash = BookHash::ofString(moveData["hash"].get<string>());
          move.rawPolicy = moveData["rawPolicy"].get<double>();
          node->moves[move.move] = move;
        }
      }

      if(book->bookVersion >= 2) {
        for(json& parentData: nodeData["par"]) {
          size_t nodeIdx = parentData["id"].get<size_t>();
          BookHash parentHash = hashDict[nodeIdx];
          Loc loc = Location::ofString(parentData["loc"].get<string>(),book->initialBoard);
          node->parents.emplace_back(parentHash,loc);
        }
      }
      else {
        for(json& parentData: nodeData["parents"]) {
          BookHash parentHash = BookHash::ofString(parentData["hash"].get<string>());
          Loc loc = Location::ofString(parentData["loc"].get<string>(),book->initialBoard);
          node->parents.emplace_back(parentHash,loc);
        }
      }
    }

    MutexPool mutexPool(1 << 16);
    book->recomputeEverythingMultiThreaded(mutexPool, numThreadsForRecompute);
    ret = book.release();
  }
  catch(const std::exception& e) {
    throw IOError("When parsing " + sourceDesc + ": " + e.what() + "\nFurthest line read was:\n" + line.substr(0,10000));
  }
  return ret;
}


