// Whole-turn win search for RingRift (square8 and hex8, two players).
//
// A compiled second copy of the rules in app/_game_engine_legacy.py and
// app/rules/*, used only by app/ai/fast_turn_search.py. The Python GameEngine
// stays the authority: every win found here is replayed through it before it
// is used, and tests/unit/ai/test_fast_turn_search.py walks positions and
// compares moves and resulting states at every node. When a rule changes in
// the Python engine, change it here too or make the wrapper decline the state.
//
// Anything not modelled returns UNSUPPORTED, never a verdict.
//
// Conventions: players are 1 and 2 at the interface and index 0 and 1 inside.
// A stack is a bit string, bit 0 = bottom ring, bit set = ring of player 2.
// Stacks and markers keep the insertion order of the Python dicts, so moves
// come out in exactly the order the Python generators produce them.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__APPLE__) && !defined(TURN_SEARCH_PLAIN)  // PLAIN: as on Linux, for a comparison
#define TURN_SEARCH_BLAS 1
#include <Accelerate/Accelerate.h>
#endif

typedef uint64_t u64;
typedef uint8_t u8;

namespace {

const int UNSUPPORTED = -1;
const u8 NONE = 255;
const int LINE_LENGTH = 4;  // both boards with two players (RR-CANON-R120)
const int MAX_ROWS = 12;    // explicit-v2 turn evidence: 2 * rounds + 1
const int MAX_HEIGHT = 60;
const int MAX_DEPTH = 400;
const int LPS_TURNS = 8;   // turns kept in one open round; encode allows 4

enum Phase { PLACEMENT, MOVEMENT, CAPTURE, CHAIN, LINE, TERRITORY, FORCED, GAME_OVER };

enum Type {
  PLACE_RING, SKIP_PLACEMENT, NO_PLACEMENT, MOVE_STACK, OVERTAKING, CONTINUE_CAPTURE,
  SKIP_CAPTURE, NO_MOVEMENT, RECOVERY_SLIDE, SKIP_RECOVERY, PROCESS_LINE, CHOOSE_LINE,
  NO_LINE, ELIMINATE, CHOOSE_TERRITORY, SKIP_TERRITORY, NO_TERRITORY, FORCED_ELIMINATION,
  OTHER_TYPE
};

enum ElimContext { CTX_LINE = 1, CTX_TERRITORY = 2, CTX_RECOVERY = 3 };
enum RecoveryMode { REC_LINE = 1, REC_FALLBACK = 2, REC_STRIKE = 3 };
// rules/leave_ring.py: when a stack may leave its top or bottom ring instead of a marker, and what it leaves.
enum LeaveRing { MARKERS_ONLY, WHEN_JUMPING, ALWAYS };
enum Leaves { A_MARKER, TOP_RING, BOTTOM_RING };

inline int popc(u64 x) { return __builtin_popcountll(x); }
inline int low(u64 x) { return __builtin_ctzll(x); }
inline u64 bit(int c) { return 1ULL << c; }

}  // namespace

extern "C" {

// Mirrored by ctypes.Structure classes in app/ai/fast_turn_search.py.
struct RtMove {
  u8 type, player, from, to, target, count, mode, option;  // mode of a move or jump: what stays behind (Leaves)
  u64 cells;     // line cells or region cells
  u64 collapse;  // cells a line or recovery choice collapses
};

// app/rules/lps_counts.LpsCount: last-player-standing rounds that start at one seat.
struct RtLpsTurn { u8 player, real; };
struct RtLps {
  u8 seat, player, spent, n;
  RtLpsTurn turns[8];
  int32_t rounds;
};

struct RtState {
  u64 stack_rings[64];
  u64 collapsed[2];
  u64 pending_region;  // cells of the region just claimed, when a payment is due
  u8 stack_cell[64], stack_height[64], marker_cell[64], marker_owner[64];
  int32_t board, n_stacks, n_markers;
  int32_t hand[2], eliminated[2], territory[2];
  int32_t phase, player, completed, winner;
  int32_t must_move, chain_at, pending_line;
  int32_t last_type, last_player, last_to;
  int32_t streak_player, streak_recovery, streak_change, last_actor;
  int32_t swap_enabled, p1_moved, p2_moved, swapped;
  int32_t lps_round, lps_first, lps_present, lps_real, lps_completed, lps_count, lps_player;
  int32_t victory_threshold, territory_minimum, ring_cap, lps_required, explicit_v2, stack_strike;
  int32_t points_target, keep_stack;  // points_target 0: rings win, not points
  int32_t points[2], ring_start;       // eliminated rings of the player to move when the turn began
  int32_t n_rows;
  int32_t rows[MAX_ROWS][6];
  int32_t n_lps;
  RtLps lps[2];  // in the order of the engine's dict
  // rulesOptions.realMoves and its count: seats as bits, a player or 0, turns, and what the open turn is (TurnKind).
  int32_t real_moves, real_idle, real_solo, real_solo_turns, real_turn;
  int32_t leave_ring, left_safe;  // rulesOptions.leaveRing (LeaveRing) and leftRings 'safe'
  u64 left;                       // board.leftRings: cells of rings left in the open turn that cannot be jumped
};

// One end-of-turn position of rt_turns; its moves are line[at .. at + length).
struct RtTurn {
  u64 key;  // equal keys: the same position
  int32_t rings, territory, completed, winner, at, length;
  float value;  // static, for the player whose turn it was
};

const int RT_TERMS = 24;  // 8 for the ring race, 16 more for games with points
struct RtThink {
  float value;  // for the player to move, in log-odds; +-1000 is exact
  int32_t exact, expansions, plan_turns, deepest, root_turns, root_complete, judged, safe;
  int64_t nodes, bytes;  // bytes: memory held by the list and the tree
  int64_t rated;         // positions the network judged; 0 without one
};

}  // extern "C"

namespace {

// ---------------------------------------------------------------- geometry

struct Ray { u8 n; u8 cell[8]; };

struct Geometry {
  int cells, dirs;
  int x[64], y[64], z[64];
  Ray ray[64][8];      // BoardManager._get_all_directions order
  u64 near[64];        // cells one step away along any ray
  u64 border[64];      // territory adjacency: 4 sides on square, 6 on hex
  u64 between[64][64];  // cells strictly between two cells on one ray
  int line_dir[4][2], line_dirs;  // ray indices (forward, backward)
  u8 placement[64];    // cell order of _board_cells
  bool square;
};

struct Boards {
  Geometry g[2];
  Boards() { build(g[0], true); build(g[1], false); }

  static void build(Geometry& G, bool square) {
    std::memset(&G, 0, sizeof G);
    G.square = square;
    int at[9][9];
    std::memset(at, -1, sizeof at);
    int off = square ? 0 : 4;
    if (square) {
      for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) {
        int c = G.cells++;
        G.x[c] = x; G.y[c] = y; at[x][y] = c;
      }
    } else {
      for (int x = -4; x <= 4; x++) for (int y = -4; y <= 4; y++) {
        if (std::abs(x + y) > 4) continue;
        int c = G.cells++;
        G.x[c] = x; G.y[c] = y; G.z[c] = -x - y; at[x + 4][y + 4] = c;
      }
    }
    int n = 0, span = square ? 8 : 9;
    for (int x = 0; x < span; x++) for (int y = 0; y < span; y++) if (at[x][y] >= 0) G.placement[n++] = (u8)at[x][y];

    static const int SQ[8][2] = {{-1,-1},{-1,0},{-1,1},{0,-1},{0,1},{1,-1},{1,0},{1,1}};
    static const int HX[6][2] = {{1,0},{0,1},{-1,1},{-1,0},{0,-1},{1,-1}};
    static const int SQL[4][2] = {{1,0},{1,1},{0,1},{1,-1}};
    static const int HXL[3][2] = {{1,0},{1,-1},{0,-1}};
    const int (*dir)[2] = square ? SQ : HX;
    G.dirs = square ? 8 : 6;
    G.line_dirs = square ? 4 : 3;
    auto index = [&](int dx, int dy) {
      for (int d = 0; d < G.dirs; d++) if (dir[d][0] == dx && dir[d][1] == dy) return d;
      return -1;
    };
    for (int i = 0; i < G.line_dirs; i++) {
      int dx = square ? SQL[i][0] : HXL[i][0], dy = square ? SQL[i][1] : HXL[i][1];
      G.line_dir[i][0] = index(dx, dy);
      G.line_dir[i][1] = index(-dx, -dy);
    }
    for (int c = 0; c < G.cells; c++) for (int d = 0; d < G.dirs; d++) {
      Ray& r = G.ray[c][d];
      u64 passed = 0;
      for (int k = 1;; k++) {
        int px = G.x[c] + dir[d][0] * k + off, py = G.y[c] + dir[d][1] * k + off;
        if (px < 0 || py < 0 || px >= span || py >= span || at[px][py] < 0) break;
        int t = at[px][py];
        G.between[c][t] = passed;
        passed |= bit(t);
        r.cell[r.n++] = (u8)t;
      }
      if (r.n) {
        G.near[c] |= bit(r.cell[0]);
        if (!square || dir[d][0] == 0 || dir[d][1] == 0) G.border[c] |= bit(r.cell[0]);
      }
    }
  }
};

const Boards BOARDS;

// ------------------------------------------------------------------- state

struct Config {
  const Geometry* g;
  int threshold, territory_minimum, ring_cap, lps_required;
  bool explicit_v2, stack_strike, swap_enabled;
  int points_target;  // rulesOptions.scoring 'multiplier'; 0 without it
  bool keep_stack;    // rulesOptions.territoryClaim 'keep-a-stack'
  bool real_moves;    // rulesOptions.realMoves 'played'
  int leave_ring;     // LeaveRing
  bool left_safe;     // a ring just left cannot be jumped again in the same turn
};

// Insertion-ordered set of cells: the key order of a Python dict.
struct Order {
  u8 next[65], prev[65];
  void clear() { next[64] = prev[64] = 64; }
  void append(int c) { u8 t = prev[64]; next[t] = (u8)c; prev[c] = t; next[c] = 64; prev[64] = (u8)c; }
  void remove(int c) { next[prev[c]] = next[c]; prev[next[c]] = prev[c]; }
};

struct State {
  u64 rings[64];
  u8 height[64];
  Order sorder, morder;
  u64 ctrl[2], mark[2], coll[2], pending_region, left;
  int16_t hand[2], elim[2], terr[2];
  int16_t ring_start;
  int32_t points[2];
  u8 phase, cur, completed, winner;
  u8 must, chain, pending_line;
  u8 last_type, last_player, last_to;
  u8 streak_player, streak_recovery, streak_change, last_actor;
  u8 p1_moved, p2_moved, swapped;
  int32_t lps_round, lps_count;
  u8 lps_first, lps_present, lps_real, lps_completed, lps_player, n_lps;
  RtLps lps[2];
  u8 n_rows;
  int8_t rows[MAX_ROWS][6];
  u8 real_idle, real_solo, real_turn;
  int32_t real_solo_turns;

  u64 stacks() const { return ctrl[0] | ctrl[1]; }
  u64 markers() const { return mark[0] | mark[1]; }
  u64 collapsed() const { return coll[0] | coll[1]; }
  u64 blocked() const { return stacks() | collapsed(); }
};

typedef std::vector<RtMove> Moves;

inline int top_of(u64 rings, int h) { return (int)((rings >> (h - 1)) & 1); }

inline int cap_of(u64 rings, int h) {
  u64 x = top_of(rings, h) ? ~rings : rings;  // rings unlike the top become 1
  x <<= (64 - h);
  return x ? __builtin_clzll(x) : h;
}

inline int own_rings(u64 rings, int h, int p) { int two = popc(rings); return p ? two : h - two; }

inline int buried(u64 rings, int h, int p) { return own_rings(rings, h, p) - (top_of(rings, h) == p ? 1 : 0); }

// Bottommost ring of p, or -1.
inline int first_ring(u64 rings, int h, int p) {
  u64 mine = (p ? rings : ~rings) & ((h >= 64) ? ~0ULL : (bit(h) - 1));
  return mine ? low(mine) : -1;
}

void set_stack(State& s, int c, u64 rings, int h) {
  u64 b = bit(c);
  bool had = (s.stacks() & b) != 0;
  s.ctrl[0] &= ~b;
  s.ctrl[1] &= ~b;
  if (h <= 0) {
    if (had) s.sorder.remove(c);
    s.rings[c] = 0;
    s.height[c] = 0;
    return;
  }
  s.rings[c] = rings;
  s.height[c] = (u8)h;
  s.ctrl[top_of(rings, h)] |= b;
  if (!had) s.sorder.append(c);
}

void remove_marker(State& s, int c) {
  u64 b = bit(c);
  if (s.markers() & b) {
    s.mark[0] &= ~b;
    s.mark[1] &= ~b;
    s.morder.remove(c);
  }
}

void put_marker(State& s, int c, int p) {
  if (!(s.markers() & bit(c))) s.morder.append(c);
  s.mark[p] |= bit(c);
  s.mark[p ^ 1] &= ~bit(c);
}

void collapse(State& s, u64 cells, int p) {
  s.coll[p] |= cells;
  s.coll[p ^ 1] &= ~cells;
  for (u64 m = cells & s.markers(); m; m &= m - 1) remove_marker(s, low(m));
}

// GameEngine._eliminate_top_ring_at
void eliminate_top(State& s, int c, int credited) {
  int h = s.height[c];
  if (!h) return;
  s.elim[credited]++;
  set_stack(s, c, s.rings[c] & ~bit(h - 1), h - 1);
}

int rings_on_board(const State& s, int p) {
  int n = 0;
  for (u64 m = s.stacks(); m; m &= m - 1) { int c = low(m); n += own_rings(s.rings[c], s.height[c], p); }
  return n;
}

bool has_any_rings(const State& s, int p) {
  if (s.hand[p] > 0 || s.ctrl[p]) return true;
  return rings_on_board(s, p) > 0;
}

// ------------------------------------------------- movement and capture rays

// A stack of this height and cap standing on c can move or capture (R081).
bool can_act(const Geometry& G, const State& s, int c, int h, int cap) {
  u64 stacks = s.stacks(), coll = s.collapsed(), blocked = stacks | coll;
  for (int d = 0; d < G.dirs; d++) {
    const Ray& r = G.ray[c][d];
    int i = 0;
    while (i < r.n && !(blocked & bit(r.cell[i]))) if (++i >= h) return true;
    if (i >= r.n || (coll & bit(r.cell[i]))) continue;
    int t = r.cell[i];
    if (cap < cap_of(s.rings[t], s.height[t]) || (s.left & bit(t))) continue;
    for (int j = i + 1; j < r.n && !(blocked & bit(r.cell[j])); j++) if (j + 1 >= h) return true;
  }
  return false;
}

inline bool stack_can_act(const Geometry& G, const State& s, int c) {
  return can_act(G, s, c, s.height[c], cap_of(s.rings[c], s.height[c]));
}

inline RtMove make(int type, int p) {
  RtMove m;
  std::memset(&m, 0, sizeof m);
  m.type = (u8)type;
  m.player = (u8)(p + 1);
  m.from = m.to = m.target = NONE;
  return m;
}

// leave_ring.with_rings_to_leave: a step with a marker, then with each ring that may stay instead.
void list_step(const Config& C, const State& s, RtMove m, Moves& out) {
  out.push_back(m);
  int h = s.height[m.from];
  if (h < 2 || C.leave_ring < (m.type == MOVE_STACK ? ALWAYS : WHEN_JUMPING)) return;
  m.mode = TOP_RING;
  out.push_back(m);
  if (cap_of(s.rings[m.from], h) == h) return;  // one colour: both ends are the same
  m.mode = BOTTOM_RING;
  out.push_back(m);
}

// capture_chain.enumerate_capture_moves_py. With out == nullptr only reports existence.
bool captures_from(const Config& C, const State& s, int p, int c, int type, Moves* out) {
  const Geometry& G = *C.g;
  if (!(s.ctrl[p] & bit(c))) return false;
  u64 coll = s.collapsed(), blocked = s.stacks() | coll;
  int h = s.height[c], cap = cap_of(s.rings[c], h);
  bool any = false;
  for (int d = 0; d < G.dirs; d++) {
    const Ray& r = G.ray[c][d];
    int i = 0;
    while (i < r.n && !(blocked & bit(r.cell[i]))) i++;
    if (i >= r.n || (coll & bit(r.cell[i]))) continue;
    int t = r.cell[i];
    if (cap < cap_of(s.rings[t], s.height[t]) || (s.left & bit(t))) continue;
    for (int j = i + 1; j < r.n && !(blocked & bit(r.cell[j])); j++) {
      if (j + 1 < h) continue;
      if (!out) return true;
      RtMove m = make(type, p);
      m.from = (u8)c; m.target = (u8)t; m.to = r.cell[j];
      list_step(C, s, m, *out);
      any = true;
    }
  }
  return any;
}

// --------------------------------------------------------------- placements

// placement.short_landing_height: longest clear run, at most 3.
int short_landing(const Geometry& G, int c, u64 blocked) {
  int best = 0;
  for (int d = 0; d < G.dirs; d++) {
    const Ray& r = G.ray[c][d];
    if (r.n <= best) continue;
    for (int i = 0; i < r.n && !(blocked & bit(r.cell[i])); i++) {
      if (i == 2) return 3;
      if (i + 1 > best) best = i + 1;
    }
  }
  return best;
}

// GameEngine._get_ring_placement_moves. With out == nullptr only reports existence.
bool placements(const Config& C, const State& s, int p, Moves* out) {
  if (s.hand[p] <= 0) return false;
  int room = std::min(C.ring_cap - rings_on_board(s, p), (int)s.hand[p]);
  if (room <= 0) return false;
  const Geometry& G = *C.g;
  u64 blocked = s.blocked(), closed = s.collapsed() | s.markers();
  bool any = false;
  for (int i = 0; i < G.cells; i++) {
    int c = G.placement[i];
    if (closed & bit(c)) continue;
    int old = s.height[c];
    int most = old ? 1 : std::min(3, room);
    int reach = short_landing(G, c, blocked);
    int oldcap = old && top_of(s.rings[c], old) == p ? cap_of(s.rings[c], old) : 0;
    for (int n = 1; n <= most; n++) {
      if (old + n > reach && !can_act(G, s, c, old + n, oldcap + n)) continue;
      if (!out) return true;
      RtMove m = make(PLACE_RING, p);
      m.to = (u8)c; m.count = (u8)n; m.option = old ? 1 : 0;
      out->push_back(m);
      any = true;
    }
  }
  return any;
}

// ----------------------------------------------------------------- recovery

int buried_rings(const State& s, int p) {  // core.count_buried_rings
  int n = 0;
  for (u64 m = s.stacks() & ~s.ctrl[p]; m; m &= m - 1) { int c = low(m); n += buried(s.rings[c], s.height[c], p); }
  return n;
}

bool recovery_eligible(const State& s, int p) {  // core.is_eligible_for_recovery
  return !s.ctrl[p] && s.mark[p] && buried_rings(s, p) >= 1;
}

// recovery.has_any_recovery_move
bool has_recovery(const Config& C, const State& s, int p) {
  if (!recovery_eligible(s, p)) return false;
  u64 bad = s.collapsed() | s.markers() | (C.stack_strike ? 0 : s.stacks());
  for (u64 m = s.mark[p]; m; m &= m - 1) if (C.g->near[low(m)] & ~bad) return true;
  return false;
}

struct Run { int n; u8 cell[17]; u64 cells; };

// Cells of p's markers in a row through c (c itself always counts).
Run run_through(const Geometry& G, u64 mine, int c, int line) {
  Run out;
  u8 back[8];
  int b = 0;
  const Ray& rb = G.ray[c][G.line_dir[line][1]];
  while (b < rb.n && (mine & bit(rb.cell[b]))) { back[b] = rb.cell[b]; b++; }
  out.n = 0;
  out.cells = 0;
  while (b) out.cell[out.n++] = back[--b];
  out.cell[out.n++] = (u8)c;
  const Ray& rf = G.ray[c][G.line_dir[line][0]];
  for (int i = 0; i < rf.n && (mine & bit(rf.cell[i])); i++) out.cell[out.n++] = rf.cell[i];
  for (int i = 0; i < out.n; i++) out.cells |= bit(out.cell[i]);
  return out;
}

// The line a slide from `from` to `to` completes, kept in one place because
// a slide that completes several lines is the player's choice of line
// (RR-CANON-R112). That choice is not modelled: such a slide is UNSUPPORTED.
// Returns the number of completed lines; `best` is the line that collapses.
int slide_lines(const Geometry& G, const State& s, int p, int from, int to, Run& best) {
  u64 mine = s.mark[p] & ~bit(from) & ~s.blocked();
  int lines = 0;
  best.n = 0;
  for (int i = 0; i < G.line_dirs; i++) {
    Run r = run_through(G, mine, to, i);
    if (r.n < LINE_LENGTH) continue;
    lines++;
    if (r.n > best.n) best = r;
  }
  return lines;
}

// recovery.get_expanded_recovery_moves; false when a slide is not modelled.
bool recovery_moves(const Config& C, const State& s, int p, Moves& out) {
  if (!recovery_eligible(s, p)) return true;
  const Geometry& G = *C.g;
  struct Slide { u8 from, to; };
  std::vector<Slide> slides, strikes;
  std::vector<std::pair<Slide, Run> > lined;
  u64 closed = s.collapsed() | s.markers(), stacks = s.stacks();
  for (int m = s.morder.next[64]; m != 64; m = s.morder.next[m]) {
    if (!(s.mark[p] & bit(m))) continue;
    for (int d = 0; d < G.dirs; d++) {
      const Ray& r = G.ray[m][d];
      if (!r.n || (closed & bit(r.cell[0]))) continue;
      Slide sl = {(u8)m, r.cell[0]};
      if (stacks & bit(sl.to)) { if (C.stack_strike) strikes.push_back(sl); continue; }
      slides.push_back(sl);
      Run best;
      int lines = slide_lines(G, s, p, m, sl.to, best);
      if (lines > 1) return false;
      if (lines) lined.push_back(std::make_pair(sl, best));
    }
  }
  u8 pay[64];
  int pays = 0;
  for (int c = s.sorder.next[64]; c != 64; c = s.sorder.next[c]) {
    // enumerate_eligible_extraction_stacks: p's bottommost ring is not the top ring.
    int i = first_ring(s.rings[c], s.height[c], p);
    if (i >= 0 && i != s.height[c] - 1) pay[pays++] = (u8)c;
  }
  size_t before = out.size();
  auto emit = [&](const Slide& sl, int mode, const Run* line) {
    RtMove m = make(RECOVERY_SLIDE, p);
    m.from = sl.from; m.to = sl.to; m.mode = (u8)mode;
    if (line && line->n > LINE_LENGTH) {
      for (int i = 0; i + LINE_LENGTH <= line->n; i++) {
        u64 seg = 0;
        for (int k = 0; k < LINE_LENGTH; k++) seg |= bit(line->cell[i + k]);
        if (!(seg & bit(sl.to))) continue;
        m.option = 2; m.collapse = seg;
        out.push_back(m);
      }
    }
    m.option = line ? 1 : 0;
    m.collapse = 0;  // option 1 collapses the whole line
    for (int i = 0; i < pays; i++) { m.target = pay[i]; out.push_back(m); }
  };
  if (!lined.empty()) {
    for (size_t i = 0; i < lined.size(); i++) emit(lined[i].first, REC_LINE, &lined[i].second);
  } else {
    for (size_t i = 0; i < slides.size(); i++) emit(slides[i], REC_FALLBACK, nullptr);
    for (size_t i = 0; i < strikes.size(); i++) emit(strikes[i], REC_STRIKE, nullptr);
  }
  if (out.size() > before) out.push_back(make(SKIP_RECOVERY, p));
  return true;
}

// recovery.apply_recovery_slide
bool apply_recovery(const Config& C, State& s, const RtMove& m, int p) {
  int cost = 1;
  if (m.mode == REC_STRIKE) {
    remove_marker(s, m.from);
    eliminate_top(s, m.to, p);
  } else {
    Run line;
    line.n = 0;
    if (m.mode == REC_LINE && slide_lines(*C.g, s, p, m.from, m.to, line) != 1) return false;
    remove_marker(s, m.from);
    put_marker(s, m.to, p);
    if (m.mode == REC_LINE) {
      u64 cells = m.option == 2 ? m.collapse : line.cells;
      s.terr[p] += (int16_t)popc(cells & ~s.collapsed());
      collapse(s, cells, p);
      cost = m.option == 2 ? 0 : 1;
    }
  }
  if (cost) {
    if (m.target == NONE) return false;
    int h = s.height[m.target];
    int i = h ? first_ring(s.rings[m.target], h, p) : -1;
    if (i >= 0) {
      u64 r = s.rings[m.target], below = bit(i) - 1;
      s.elim[p]++;
      set_stack(s, m.target, (r & below) | ((r >> 1) & ~below), h - 1);
    }
  }
  return true;
}

// -------------------------------------------------------------------- lines

// LineGenerator._enumerate_line_decisions. With out == nullptr only reports existence.
bool line_moves(const Geometry& G, const State& s, int p, Moves* out) {
  u64 mine = s.mark[p] & ~s.blocked();
  if (popc(mine) < LINE_LENGTH) return false;
  std::vector<u64> seen;
  for (int c = s.morder.next[64]; c != 64; c = s.morder.next[c]) {
    if (!(mine & bit(c))) continue;
    for (int i = 0; i < G.line_dirs; i++) {
      Run r = run_through(G, mine, c, i);
      if (r.n < LINE_LENGTH) continue;
      if (!out) return true;
      if (std::find(seen.begin(), seen.end(), r.cells) != seen.end()) continue;
      seen.push_back(r.cells);
      RtMove m = make(r.n == LINE_LENGTH ? PROCESS_LINE : CHOOSE_LINE, p);
      m.to = r.cell[0];
      m.cells = m.collapse = r.cells;
      out->push_back(m);
      if (r.n == LINE_LENGTH) continue;
      for (int k = 0; k + LINE_LENGTH <= r.n; k++) {
        m.collapse = 0;
        for (int j = 0; j < LINE_LENGTH; j++) m.collapse |= bit(r.cell[k + j]);
        out->push_back(m);
      }
    }
  }
  return !seen.empty();
}

bool line_phase_moves(const Geometry& G, const State& s, int p, Moves* out) {
  if (!s.pending_line) return line_moves(G, s, p, out);
  if (out) for (int c = s.sorder.next[64]; c != 64; c = s.sorder.next[c]) {
    if (!(s.ctrl[p] & bit(c))) continue;
    RtMove m = make(ELIMINATE, p);
    m.to = (u8)c; m.mode = CTX_LINE; m.count = 1;
    out->push_back(m);
  }
  return s.ctrl[p] != 0;
}

// ---------------------------------------------------------------- territory

struct Region { u64 cells; int owner; };

u64 flood(const Geometry& G, int start, u64 open) {
  u64 seen = bit(start), front = seen;
  while (front) {
    int c = low(front);
    front &= front - 1;
    u64 add = G.border[c] & open & ~seen;
    seen |= add;
    front |= add;
  }
  return seen;
}

// territory_cache.find_disconnected_regions_fast
int find_regions(const Geometry& G, const State& s, Region* out) {
  int active = 0, n = 0;
  for (int p = 0; p < 2; p++) if (s.ctrl[p] || rings_on_board(s, p) > 0) active |= 1 << p;
  if (!active) return 0;
  u64 all = G.cells == 64 ? ~0ULL : bit(G.cells) - 1;
  for (int border = 0; border < 3; border++) {  // markers of 1, markers of 2, no markers
    if (border < 2 && !s.mark[border]) continue;
    u64 open = all & ~s.collapsed() & (border < 2 ? ~s.mark[border] : ~0ULL);
    for (u64 left = open; left;) {
      u64 cells = flood(G, low(left), open);
      left &= ~cells;
      int seen = ((s.ctrl[0] & cells) ? 1 : 0) | ((s.ctrl[1] & cells) ? 2 : 0);
      if (seen == active) continue;
      int owner = border < 2 ? border + 1 : (seen == 1 || seen == 2 ? seen : 0);
      int i = 0;
      while (i < n && out[i].cells != cells) i++;
      if (i == n) { out[n].cells = cells; n++; }
      out[i].owner = owner;
    }
  }
  return n;
}

u64 payers(const State& s, int p, bool recovery) {
  if (!recovery) return s.ctrl[p];
  u64 out = 0;
  for (u64 m = s.stacks(); m; m &= m - 1) { int c = low(m); if (buried(s.rings[c], s.height[c], p) > 0) out |= bit(c); }
  return out;
}

inline bool turn_had_recovery(const State& s, int p) { return s.streak_player == p + 1 && s.streak_recovery; }

// TerritoryGenerator.generate. With out == nullptr only reports existence.
bool territory_moves(const Config& C, const State& s, int p, Moves* out) {
  const Geometry& G = *C.g;
  bool recovery = turn_had_recovery(s, p);
  u64 pay = payers(s, p, recovery);
  if (s.last_type == CHOOSE_TERRITORY && s.last_player == p + 1 && s.pending_region) {
    pay &= ~s.pending_region;
    if (out) for (int c = s.sorder.next[64]; c != 64; c = s.sorder.next[c]) {
      if (!(pay & bit(c))) continue;
      RtMove m = make(ELIMINATE, p);
      m.to = (u8)c;
      m.mode = recovery ? CTX_RECOVERY : CTX_TERRITORY;
      m.count = recovery ? 1 : (u8)cap_of(s.rings[c], s.height[c]);
      out->push_back(m);
    }
    return pay != 0;
  }
  if (!pay || popc(s.collapsed()) + popc(s.markers()) < 2) return false;
  Region regions[192];
  int n = find_regions(G, s, regions);
  bool any = false;
  for (int i = 0; i < n; i++) {
    u64 outside = pay & ~regions[i].cells;
    if (!outside || (C.keep_stack && !recovery && popc(outside) < 2)) continue;
    any = true;
    if (!out) return true;
    RtMove m = make(CHOOSE_TERRITORY, p);
    m.cells = regions[i].cells;
    m.mode = (u8)(regions[i].owner ? regions[i].owner : p + 1);
    out->push_back(m);
  }
  if (any) out->push_back(make(SKIP_TERRITORY, p));
  return any;
}

// GameEngine._apply_territory_claim
void apply_claim(const Geometry& G, State& s, u64 cells, int p) {
  u64 rim = 0;
  for (u64 m = cells; m; m &= m - 1) rim |= G.border[low(m)];
  rim &= ~cells & s.markers();
  for (u64 m = cells & s.stacks(); m; m &= m - 1) {
    int c = low(m);
    s.elim[p] += s.height[c];
    set_stack(s, c, 0, 0);
  }
  collapse(s, cells | rim, p);
  s.terr[p] += (int16_t)(popc(cells) + popc(rim));
}

// ------------------------------------------------- availability and endings

bool any_stack_acts(const Geometry& G, const State& s, int p) {
  for (u64 m = s.ctrl[p]; m; m &= m - 1) if (stack_can_act(G, s, low(m))) return true;
  return false;
}

// GameEngine._has_real_action_for_player. The must-move key is always clear here.
bool has_real_action(const Config& C, const State& s, int p) {
  return any_stack_acts(*C.g, s, p) || placements(C, s, p, nullptr);
}

bool has_valid_action(const Config& C, const State& s, int p) {  // _has_valid_actions
  return has_real_action(C, s, p) || has_recovery(C, s, p);
}

void finish(State& s, int winner) {
  s.completed = 1;
  s.winner = (u8)winner;
  s.cur = (u8)(winner - 1);
  s.phase = GAME_OVER;
}

// rules/core.territory_winner: the player, or 0.
int territory_winner(const Config& C, const State& s) {
  int land[2] = {popc(s.coll[0]), popc(s.coll[1])};
  for (int p = 0; p < 2; p++) if (land[p] >= C.territory_minimum && land[p] > land[p ^ 1]) return p + 1;
  return 0;
}

// GameEngine._stalemate_winner; false when the Python engine would raise.
bool finish_by_ladder(State& s, bool hands) {
  int score[2][3];
  for (int p = 0; p < 2; p++) {
    score[p][0] = popc(s.coll[p]);
    score[p][1] = s.elim[p] + (hands ? s.hand[p] : 0);
    score[p][2] = popc(s.mark[p]);
  }
  for (int k = 0; k < 3; k++) if (score[0][k] != score[1][k]) { finish(s, score[0][k] > score[1][k] ? 1 : 2); return true; }
  if (!s.last_actor) return false;
  finish(s, s.last_actor);
  return true;
}

// GameEngine._check_victory; false when the Python engine would raise.
bool check_victory(const Config& C, State& s) {
  if (!C.points_target) for (int p = 0; p < 2; p++) if (s.elim[p] >= C.threshold) { finish(s, p + 1); return true; }
  if (int winner = territory_winner(C, s)) { finish(s, winner); return true; }
  if (s.stacks()) {
    if (s.ctrl[0] && s.ctrl[1]) return true;
    // Otherwise the last player with rings still needs three rounds (RR-CANON-R172).
    int p = s.ctrl[0] ? 0 : 1;
    if (C.explicit_v2 && !has_any_rings(s, p ^ 1)) finish(s, p + 1);
    return true;
  }
  bool hands = s.hand[0] > 0 || s.hand[1] > 0;
  if (hands) {
    // _has_any_legal_placement_on_bare_board: a free cell next to an uncollapsed one.
    u64 all = C.g->cells == 64 ? ~0ULL : bit(C.g->cells) - 1, open = all & ~s.collapsed();
    for (u64 m = open & ~s.markers(); m; m &= m - 1) if (C.g->near[low(m)] & open) return true;
  }
  return finish_by_ladder(s, hands);
}

// GameEngine._update_lps_round_tracking_for_current_player, with
// app/rules/lps_counts.advance_counts and reported_seat.
void update_lps(const Config& C, State& s) {
  if (s.completed) return;
  int active = (has_any_rings(s, 0) ? 1 : 0) | (has_any_rings(s, 1) ? 2 : 0);
  int me = s.cur + 1;
  auto in = [&](int player) { return player && (active & (1 << (player - 1))); };
  if (!in(me)) return;
  RtLpsTurn turn = {(u8)me, (u8)has_real_action(C, s, s.cur)};
  RtLps next[2] = {};
  int n = 0;
  bool mine = false;
  for (int i = 0; i < s.n_lps; i++) {
    RtLps c = s.lps[i];
    if (c.spent) continue;
    if (c.seat == me && c.n) {
      int actors = 0;
      for (int k = 0; k < c.n; k++) if (c.turns[k].real) actors |= c.turns[k].player;
      int sole = actors == 1 || actors == 2 ? actors : 0;
      c.rounds = !sole ? 0 : sole == c.player ? c.rounds + 1 : 1;
      c.player = (u8)sole;
      c.n = 0;
    }
    if (!in(c.seat)) {
      bool seen = false;
      for (int k = 0; k < c.n; k++) seen |= c.turns[k].player == c.player;
      if (!in(c.player) || seen) continue;
      c.n = 0;
      c.spent = c.player == me;
    } else {
      if (c.player && !in(c.player)) { c.rounds = 0; c.player = 0; }
      if (c.n == LPS_TURNS) std::memmove(c.turns, c.turns + 1, sizeof(RtLpsTurn) * --c.n);
      c.turns[c.n++] = turn;
    }
    mine |= c.seat == me;
    next[n++] = c;
  }
  if (!mine) {
    RtLps c = {};
    c.seat = (u8)me;
    c.n = 1;
    c.turns[0] = turn;
    next[n++] = c;
  }
  // The first of equals, in the order of the engine's dict.
  auto better = [&](const RtLps& a, const RtLps& b) {
    if ((a.player == me) != (b.player == me)) return a.player == me;
    if (a.rounds != b.rounds) return a.rounds > b.rounds;
    return a.seat == s.lps_first && b.seat != s.lps_first;
  };
  const RtLps& shown = n == 2 && better(next[1], next[0]) ? next[1] : next[0];
  if (shown.seat != s.lps_first || shown.seat == me) s.lps_round++;
  s.lps_first = shown.seat;
  s.lps_present = s.lps_real = 0;
  for (int k = 0; k < shown.n; k++) {
    u8 p = shown.turns[k].player;
    s.lps_present |= p;
    s.lps_real = (u8)(shown.turns[k].real ? s.lps_real | p : s.lps_real & ~p);
  }
  s.lps_completed = s.lps_player = shown.player;
  s.lps_count = shown.rounds;
  s.n_lps = (u8)n;
  std::memcpy(s.lps, next, sizeof next);
}

// GameEngine._maybe_apply_lps_victory_at_turn_start
void maybe_lps_win(const Config& C, State& s) {
  if (s.completed || s.lps_count < C.lps_required || !s.lps_player || s.cur + 1 != s.lps_player) return;
  int p = s.cur, q = p ^ 1;
  if (!has_real_action(C, s, p)) return;
  if (has_any_rings(s, q) && has_real_action(C, s, q)) return;
  finish(s, p + 1);
}

// GameEngine._end_turn
void end_turn(const Config& C, State& s) {
  if (s.completed) return;
  s.chain = NONE;
  s.must = NONE;
  s.phase = PLACEMENT;
  int next = has_any_rings(s, s.cur ^ 1) ? s.cur ^ 1 : (has_any_rings(s, s.cur) ? s.cur : -1);
  if (next < 0) return;
  s.cur = (u8)next;
  if (C.explicit_v2) return;
  if (!C.real_moves) update_lps(C, s);
  maybe_lps_win(C, s);
}

inline bool changed_board(const State& s) { return s.streak_player == s.cur + 1 && s.streak_change; }

inline void enter_line_phase(State& s) { s.chain = NONE; s.must = NONE; s.left = 0; s.phase = LINE; }

// phase_machine._on_line_processing_complete
void lines_done(const Config& C, State& s) {
  if (s.pending_line) return;
  bool stuck = !changed_board(s) && !C.explicit_v2 && s.ctrl[s.cur];
  s.phase = stuck && !territory_moves(C, s, s.cur, nullptr) ? FORCED : TERRITORY;
}

// phase_machine._on_territory_processing_complete
bool territory_done(const Config& C, State& s) {
  if (!changed_board(s) && s.ctrl[s.cur]) { s.phase = FORCED; return true; }
  if (!check_victory(C, s)) return false;
  end_turn(C, s);
  return true;
}

// ---------------------------------------- explicit-v2 rounds (completed_turns)

void masks(const Config& C, const State& s, int& rotation, int& available) {
  rotation = available = 0;
  for (int p = 0; p < 2; p++) if (has_any_rings(s, p)) {
    rotation |= 1 << p;
    if (has_real_action(C, s, p)) available |= 1 << p;
  }
}

int completed_round_winner(const int8_t rows[][6], int n, int required) {
  for (int start = 0; start <= n - required; start++) {
    int winner = 0, rounds = 0, pending = 0, blocked = 0;
    bool acted_in_round = false;
    for (int i = start; i < n; i++) {
      int actor = rows[i][0], rotation = rows[i][1], available = rows[i][2], acted = rows[i][3];
      int remaining = rows[i][4], following = rows[i][5];
      if (remaining < 0 || actor < 1) break;
      int seat = 1 << (actor - 1);
      if (!pending) pending = rotation;
      if (!(pending & seat) || !(rotation & seat) || (i > start && rows[i - 1][4] != rotation)) break;
      if (i > start) {
        int before = 1 << (rows[i - 1][0] - 1);
        int higher = rotation & ~((before << 1) - 1);
        int candidates = higher ? higher : rotation;
        if (seat != (candidates & -candidates) || available != rows[i - 1][5]) break;
      }
      if (available & seat) {
        if (!acted || (winner && winner != actor)) break;
        winner = actor;
        acted_in_round = true;
      } else {
        if (acted || winner == actor) break;
        blocked |= seat;
      }
      if ((blocked & following) || (winner && !(remaining & (1 << (winner - 1))))) break;
      pending &= remaining & ~seat;
      if (!pending) {
        if (!acted_in_round) break;
        acted_in_round = false;
        if (++rounds == required) {
          if (i == n - 1 && !(following & ~(1 << (winner - 1)))) return winner;
          break;
        }
      }
    }
  }
  return 0;
}

// completed_turns.record_explicit_action; false when the Python engine would raise.
bool record_turn(const Config& C, const State& before, const RtMove& m, State& s) {
  int limit = 2 * C.lps_required, actor = before.cur + 1;
  int skip = std::max(0, (int)before.n_rows - (limit + 1));
  int n = before.n_rows - skip;
  std::memmove(s.rows, before.rows + skip, (size_t)n * 6);
  int rotation, available, acted;
  if (n && s.rows[n - 1][4] == -1) {
    n--;
    if (s.rows[n][0] != actor) return false;
    rotation = s.rows[n][1]; available = s.rows[n][2]; acted = s.rows[n][3];
  } else {
    if (before.phase != PLACEMENT) return false;
    masks(C, before, rotation, available);
    acted = 0;
  }
  if (m.type == PLACE_RING || m.type == MOVE_STACK || m.type == OVERTAKING || m.type == CONTINUE_CAPTURE) acted = 1;
  bool open = s.cur + 1 == actor && s.phase != PLACEMENT;
  int remaining = -1, following = -1;
  if (!open) masks(C, s, remaining, following);
  const int row[6] = {actor, rotation, available, acted, remaining, following};
  for (int i = 0; i < 6; i++) s.rows[n][i] = (int8_t)row[i];
  n++;
  if (open) { s.n_rows = (u8)n; return true; }
  if (n > limit) { std::memmove(s.rows, s.rows + (n - limit), (size_t)limit * 6); n = limit; }
  s.n_rows = (u8)n;
  int winner = completed_round_winner(s.rows, n, C.lps_required);
  if (winner) finish(s, winner);
  return true;
}

// -------------------------------------------------------------- move list

// GameEngine.get_valid_moves, then the bookkeeping move turn_tactics._moves_for
// synthesizes for an empty list. False when the position is not modelled.
bool generate(const Config& C, const State& s, Moves& out) {
  const Geometry& G = *C.g;
  out.clear();
  if (s.completed) return true;
  int p = s.cur;
  switch (s.phase) {
    case PLACEMENT: {
      // The pie-rule choice (_should_offer_swap_sides) is not modelled.
      if (C.swap_enabled && p == 1 && s.p1_moved && !s.p2_moved && !s.swapped) return false;
      if (placements(C, s, p, &out)) {
        // _get_skip_placement_moves: hand and a legal placement are established.
        if (s.ctrl[p] ? any_stack_acts(G, s, p) : recovery_eligible(s, p)) out.push_back(make(SKIP_PLACEMENT, p));
      }
      if (out.empty()) out.push_back(make(NO_PLACEMENT, p));
      return true;
    }
    case MOVEMENT: {
      u64 blocked = s.blocked();
      for (int pass = 0; pass < 2; pass++) for (int c = s.sorder.next[64]; c != 64; c = s.sorder.next[c]) {
        if (!(s.ctrl[p] & bit(c)) || (s.must != NONE && s.must != c)) continue;
        if (pass) { captures_from(C, s, p, c, OVERTAKING, &out); continue; }
        int h = s.height[c];
        for (int d = 0; d < G.dirs; d++) {
          const Ray& r = G.ray[c][d];
          for (int i = 0; i < r.n && !(blocked & bit(r.cell[i])); i++) {
            if (i + 1 < h) continue;
            RtMove m = make(MOVE_STACK, p);
            m.from = (u8)c; m.to = r.cell[i];
            list_step(C, s, m, out);
          }
        }
      }
      if (!recovery_moves(C, s, p, out)) return false;
      if (out.empty()) out.push_back(make(NO_MOVEMENT, p));
      return true;
    }
    case CAPTURE:
      if (s.last_to == NONE) return false;
      captures_from(C, s, p, s.last_to, OVERTAKING, &out);
      out.push_back(make(SKIP_CAPTURE, p));
      return true;
    case CHAIN:
      if (s.chain == NONE) return false;
      captures_from(C, s, p, s.chain, CONTINUE_CAPTURE, &out);
      return true;
    case LINE:
      line_phase_moves(G, s, p, &out);
      if (out.empty()) { if (s.pending_line) return false; out.push_back(make(NO_LINE, p)); }
      return true;
    case TERRITORY:
      territory_moves(C, s, p, &out);
      if (out.empty()) {
        if (s.last_type == CHOOSE_TERRITORY && s.last_player == p + 1 && s.pending_region) return false;
        out.push_back(make(NO_TERRITORY, p));
      }
      return true;
    case FORCED: {
      if (!s.ctrl[p] || has_valid_action(C, s, p)) return false;  // the Python engine raises
      for (int c = s.sorder.next[64]; c != 64; c = s.sorder.next[c]) if (s.ctrl[p] & bit(c)) {
        RtMove m = make(FORCED_ELIMINATION, p);
        m.to = (u8)c; m.count = (u8)cap_of(s.rings[c], s.height[c]);
        out.push_back(m);
      }
      std::stable_sort(out.begin(), out.end(), [](const RtMove& a, const RtMove& b) { return a.count < b.count; });
      return true;
    }
  }
  return false;
}

// -------------------------------------------------------------- apply_move

void walk_markers(State& s, u64 path, int p) {  // _process_markers_along_path
  u64 mine = path & s.mark[p], theirs = path & s.mark[p ^ 1];
  if (mine) { collapse(s, mine, p); s.terr[p] += (int16_t)popc(mine); }
  s.mark[p] |= theirs;
  s.mark[p ^ 1] &= ~theirs;
}

void land(State& s, int c, u64 rings, int h, int p) {
  bool marker = (s.markers() & bit(c)) != 0;
  if (marker) remove_marker(s, c);
  set_stack(s, c, rings, h);
  if (marker) eliminate_top(s, c, p);
}

// GameEngine._leave_behind: a marker of player p on the cell c that a stack just left, or one of its
// rings, which then is no longer part of it. `r`, `h`: the stack that goes on.
void leave_behind(const Config& C, State& s, int c, int leaves, int p, u64& r, int& h) {
  if (leaves == A_MARKER) { put_marker(s, c, p); return; }
  h--;
  u64 ring = leaves == TOP_RING ? r >> h & 1 : r & 1;
  r = leaves == TOP_RING ? r & (bit(h) - 1) : r >> 1;
  set_stack(s, c, ring, 1);
  if (C.left_safe) s.left |= bit(c);
}

bool is_turn_action(int t) {  // victory_type.STALEMATE_TURN_ACTIONS
  switch (t) {
    case PLACE_RING: case MOVE_STACK: case OVERTAKING: case CONTINUE_CAPTURE: case RECOVERY_SLIDE:
    case PROCESS_LINE: case CHOOSE_LINE: case CHOOSE_TERRITORY: case ELIMINATE: case FORCED_ELIMINATION:
      return true;
  }
  return false;
}

bool changes_board(int t) {  // phase_machine._NO_BOARD_STATE_CHANGE_MOVES, negated
  switch (t) {
    case NO_PLACEMENT: case NO_MOVEMENT: case NO_LINE: case NO_TERRITORY:
    case SKIP_PLACEMENT: case SKIP_TERRITORY: case SKIP_CAPTURE: case SKIP_RECOVERY:
      return false;
  }
  return true;
}

// rules/multiplier_scoring.score_move, for player p's move of this type.
void score(const Config& C, State& s, int p, int type) {
  if (!s.completed && s.cur == p && s.phase != PLACEMENT) return;
  if (type != FORCED_ELIMINATION) s.points[p] += (s.elim[p] - s.ring_start) * popc(s.ctrl[p]);
  bool by_land = territory_winner(C, s) != 0;
  int next = s.cur;
  if (s.completed && (by_land || !s.stacks()))  // _next_to_move
    next = type != FORCED_ELIMINATION || (!has_any_rings(s, p ^ 1) && has_any_rings(s, p)) ? p : p ^ 1;
  s.ring_start = s.elim[next];
  if (by_land) return;
  for (int q = 0; q < 2; q++) if (s.points[q] >= C.points_target) { finish(s, q + 1); return; }
}

// ------------------------------------- real moves (app/rules/real_moves.py)

enum TurnKind { NO_TURN, REAL, RECOVERED, FORCED_TURN, LOST, LOST_BY_CHOICE };

// A single ring placed on the empty cell c could move there without being lost, or capture.
bool keeps_ring(const Geometry& G, const State& s, int c) {
  u64 stacks = s.stacks(), coll = s.collapsed(), markers = s.markers();
  for (int d = 0; d < G.dirs; d++) {
    const Ray& r = G.ray[c][d];
    for (int i = 0; i < r.n; i++) {
      u64 at = bit(r.cell[i]);
      if (coll & at) break;
      if (!(stacks & at)) {
        if (markers & at) continue;
        return true;
      }
      if (cap_of(s.rings[r.cell[i]], s.height[r.cell[i]]) == 1 && i + 1 < r.n && !((stacks | coll) & bit(r.cell[i + 1]))) return true;
      break;
    }
  }
  return false;
}

bool has_real_move(const Config& C, const State& s, int p) {
  if (any_stack_acts(*C.g, s, p)) return true;
  Moves moves;
  placements(C, s, p, &moves);
  for (const RtMove& m : moves) if (m.count > 1 || m.option || keeps_ring(*C.g, s, m.to)) return true;
  return false;
}

// turn_after: what the open turn of player p is once m was played.
int turn_kind(const Config& C, const State& before, const RtMove& m, int p) {
  int turn = before.real_turn;
  switch (m.type) {
    case MOVE_STACK: {
      if (before.must != m.from || before.height[m.from] != 1 || !(before.markers() & bit(m.to))) return REAL;
      State start = before;  // of this turn, before the ring was placed
      set_stack(start, m.from, 0, 0);
      start.hand[p]++;
      return has_real_move(C, start, p) ? LOST_BY_CHOICE : LOST;
    }
    case OVERTAKING: case CONTINUE_CAPTURE: return REAL;
    case PROCESS_LINE: case CHOOSE_LINE: return turn == LOST || turn == LOST_BY_CHOICE ? REAL : turn;
    case CHOOSE_TERRITORY: return turn == RECOVERED ? turn : REAL;
    case RECOVERY_SLIDE: return RECOVERED;
    case FORCED_ELIMINATION: return FORCED_TURN;
  }
  return turn;
}

// count_real_moves; false when the Python engine would raise.
bool count_real_moves(const Config& C, const State& before, const RtMove& m, State& s) {
  int p = before.cur, me = p + 1, turn = turn_kind(C, before, m, p);
  if (!s.completed && s.cur == p && s.phase != PLACEMENT) { s.real_turn = (u8)turn; return true; }
  s.real_turn = NO_TURN;
  if (turn == REAL) {
    s.real_solo_turns = s.real_solo == me ? std::min(s.real_solo_turns + 1, C.lps_required) : 1;
    s.real_solo = (u8)me;
    s.real_idle = 0;
  } else {
    if (s.real_solo == me) s.real_solo = 0, s.real_solo_turns = 0;
    s.real_idle = turn == FORCED_TURN || turn == LOST_BY_CHOICE ? 0 : (u8)(s.real_idle | 1 << p);
  }
  if (s.completed) return true;
  int playing = (has_any_rings(s, 0) ? 1 : 0) | (has_any_rings(s, 1) ? 2 : 0);
  if (s.real_idle && playing && !(playing & ~s.real_idle)) return finish_by_ladder(s, true);
  if (s.real_solo == s.cur + 1 && s.real_solo_turns >= C.lps_required && has_real_move(C, s, s.cur)) finish(s, s.cur + 1);
  return true;
}

// GameEngine.apply_move for a move that generate() returned. False when not modelled.
bool apply(const Config& C, const State& before, const RtMove& m, State& s) {
  const Geometry& G = *C.g;
  s = before;
  int p = s.cur;
  switch (m.type) {
    case PLACE_RING: {
      int h = s.height[m.to];
      u64 r = s.rings[m.to];
      if (h + m.count > MAX_HEIGHT) return false;
      if (p) r |= (bit(m.count) - 1) << h;
      set_stack(s, m.to, r, h + m.count);
      s.hand[p] = (int16_t)(s.hand[p] - m.count);
      break;
    }
    case MOVE_STACK: {
      u64 r = s.rings[m.from];
      int h = s.height[m.from];
      set_stack(s, m.from, 0, 0);
      leave_behind(C, s, m.from, m.mode, p, r, h);
      walk_markers(s, G.between[m.from][m.to], p);
      land(s, m.to, r, h, p);
      break;
    }
    case OVERTAKING: case CONTINUE_CAPTURE: {
      u64 r = s.rings[m.from], tr = s.rings[m.target];
      int h = s.height[m.from], th = s.height[m.target];
      if (h + 1 > MAX_HEIGHT) return false;
      set_stack(s, m.from, 0, 0);
      leave_behind(C, s, m.from, m.mode, p, r, h);
      walk_markers(s, G.between[m.from][m.target], p);
      walk_markers(s, G.between[m.target][m.to], p);
      u64 ring = (u64)top_of(tr, th);
      set_stack(s, m.target, tr & ~bit(th - 1), th - 1);
      land(s, m.to, (r << 1) | ring, h + 1, p);
      s.chain = m.to;
      break;
    }
    case PROCESS_LINE: case CHOOSE_LINE:
      if (m.collapse & s.stacks()) return false;
      collapse(s, m.collapse, p);
      s.terr[p] += (int16_t)popc(m.collapse);
      if (m.collapse == m.cells && s.ctrl[p]) s.pending_line = 1;
      break;
    case ELIMINATE:
      if (m.mode == CTX_RECOVERY) {
        int h = s.height[m.to], i = first_ring(s.rings[m.to], h, p);
        if (i < 0 || i >= h - 1) return false;
        u64 r = s.rings[m.to], below = bit(i) - 1;
        s.elim[p]++;
        set_stack(s, m.to, (r & below) | ((r >> 1) & ~below), h - 1);
      } else {
        int n = m.mode == CTX_LINE ? 1 : cap_of(s.rings[m.to], s.height[m.to]);
        while (n--) eliminate_top(s, m.to, p);
        if (m.mode == CTX_LINE) s.pending_line = 0;
      }
      break;
    case CHOOSE_TERRITORY: apply_claim(G, s, m.cells, p); break;
    case FORCED_ELIMINATION: {
      int n = cap_of(s.rings[m.to], s.height[m.to]);
      while (n--) eliminate_top(s, m.to, p);
      break;
    }
    case RECOVERY_SLIDE: if (!apply_recovery(C, s, m, p)) return false; break;
    default: break;
  }

  // Move history, reduced to what the rules read back from it.
  // rules/turn_history.py: a turn starts with one of these, also when the same player moves again.
  bool opens = m.type == PLACE_RING || m.type == SKIP_PLACEMENT || m.type == NO_PLACEMENT;
  if (opens || s.streak_player != p + 1) { s.streak_player = (u8)(p + 1); s.streak_recovery = s.streak_change = 0; }
  if (m.type == RECOVERY_SLIDE) s.streak_recovery = 1;
  if (changes_board(m.type)) s.streak_change = 1;
  if (is_turn_action(m.type)) s.last_actor = (u8)(p + 1);
  if (p == 0) s.p1_moved = 1;
  else s.p2_moved = 1;
  s.last_type = m.type;
  s.last_player = (u8)(p + 1);
  s.last_to = m.to;
  s.pending_region = m.type == CHOOSE_TERRITORY ? m.cells : 0;

  if (m.type == PLACE_RING) s.must = m.to;
  else if (s.must != NONE && m.from == s.must && (m.type == MOVE_STACK || m.type == OVERTAKING || m.type == CONTINUE_CAPTURE)) s.must = m.to;

  // phase_machine.advance_phases
  switch (m.type) {
    case PLACE_RING: case SKIP_PLACEMENT: case NO_PLACEMENT: s.phase = MOVEMENT; break;
    case MOVE_STACK:
      s.chain = NONE;
      if (captures_from(C, s, p, m.to, OVERTAKING, nullptr)) s.phase = CAPTURE;
      else enter_line_phase(s);
      break;
    case OVERTAKING: case CONTINUE_CAPTURE:
      if (captures_from(C, s, p, m.to, CONTINUE_CAPTURE, nullptr)) s.phase = CHAIN;
      else enter_line_phase(s);
      break;
    case NO_MOVEMENT: case SKIP_CAPTURE: case RECOVERY_SLIDE: case SKIP_RECOVERY: enter_line_phase(s); break;
    case PROCESS_LINE: case CHOOSE_LINE:
      if (line_phase_moves(G, s, p, nullptr)) s.phase = LINE;
      else lines_done(C, s);
      break;
    case NO_LINE: lines_done(C, s); break;
    case ELIMINATE:
      if (m.mode == CTX_LINE) { s.phase = LINE; break; }
      if (territory_moves(C, s, p, nullptr)) s.phase = TERRITORY;
      else if (!territory_done(C, s)) return false;
      break;
    case CHOOSE_TERRITORY:
      if (territory_moves(C, s, p, nullptr)) s.phase = TERRITORY;
      else if (!territory_done(C, s)) return false;
      break;
    case SKIP_TERRITORY: case NO_TERRITORY: if (!territory_done(C, s)) return false; break;
    case FORCED_ELIMINATION: end_turn(C, s); break;
    default: return false;
  }

  // Victory waits for the turn boundary. The Python engine repeats the check
  // on a finished game too, so this does as well.
  bool mid_turn = s.cur == p && s.phase >= MOVEMENT && s.phase <= FORCED;
  if (!mid_turn && !check_victory(C, s)) return false;
  // _resolve_anm_for_current_player can only act in the forced phase: at a turn
  // start it repeats the check above, and in the other phases it does nothing.
  // Entering that phase with another action available is not modelled.
  if (!s.completed && s.phase == FORCED && has_valid_action(C, s, s.cur)) return false;
  if (C.explicit_v2 && !s.completed && !record_turn(C, before, m, s)) return false;
  if (C.points_target) score(C, s, p, m.type);
  return !C.real_moves || count_real_moves(C, before, m, s);
}

// ----------------------------------------------------------------- search

// turn_tactics.attack_order
void attack_order(const Geometry& G, const State& s, int player, Moves& moves) {
  if (moves.size() <= 1) return;
  struct Keyed { int a, b, c; RtMove m; };
  std::vector<Keyed> keyed;
  keyed.reserve(moves.size());
  u64 targets = s.stacks() & ~s.ctrl[player];
  auto near = [&](int c) {
    int best = 99;
    for (int cx = 0; cx < 8; cx += 7) for (int cy = 0; cy < 8; cy += 7)
      best = std::min(best, std::max(std::abs(G.x[c] - cx), std::abs(G.y[c] - cy)));
    return best;
  };
  auto aligned = [&](int c) {
    int n = 0;
    for (u64 m = targets; m; m &= m - 1) { int q = low(m); n += G.x[c] == G.x[q] || G.y[c] == G.y[q] || G.z[c] == G.z[q]; }
    return n;
  };
  for (const RtMove& m : moves) {
    Keyed k = {1, 0, 0, m};
    if (m.type == OVERTAKING || m.type == CONTINUE_CAPTURE) k.a = 0;
    else if (m.type == PLACE_RING) {
      if (G.square) { k.b = near(m.to); k.c = m.count; }
      else { k.b = -(int)m.count; k.c = -aligned(m.to); }
    } else if (m.type == MOVE_STACK) {
      if (G.square) k.b = near(m.to);
      else k.c = -aligned(m.to);
    }
    keyed.push_back(k);
  }
  std::stable_sort(keyed.begin(), keyed.end(), [](const Keyed& x, const Keyed& y) {
    return x.a != y.a ? x.a < y.a : x.b != y.b ? x.b < y.b : x.c < y.c;
  });
  for (size_t i = 0; i < moves.size(); i++) moves[i] = keyed[i].m;
}

typedef std::chrono::steady_clock Clock;

// Set by the caller from another thread to cancel the search of this thread. Read
// directly: asking Python would wait for its interpreter lock each time.
thread_local const int* cancel = nullptr;

struct Cancellable {
  explicit Cancellable(const int* flag) { cancel = flag; }
  ~Cancellable() { cancel = nullptr; }
};

// The time to compare with a deadline: once cancelled, every deadline has passed.
Clock::time_point clock_now() {
  return cancel && __atomic_load_n(cancel, __ATOMIC_RELAXED) ? Clock::time_point::max() : Clock::now();
}

enum Verdict { NO_WIN = 0, WIN = 1, UNKNOWN = 2 };

struct Search {
  const Config& C;
  int player;
  bool ordered;
  int64_t limit, nodes;
  Clock::time_point end;
  struct Frame { State state; Moves moves; };
  std::vector<std::unique_ptr<Frame> > frames;
  std::vector<RtMove> line;

  Search(const Config& c, int p, bool o, int64_t n, double seconds)
      : C(c), player(p), ordered(o), limit(n), nodes(0) {
    double capped = std::min(seconds, 1e6);
    end = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(capped));
  }

  Frame& frame(size_t d) {
    while (frames.size() <= d) frames.push_back(std::unique_ptr<Frame>(new Frame));
    return *frames[d];
  }

  int run(size_t d) {
    if (d >= (size_t)MAX_DEPTH) return UNKNOWN;
    Frame& here = frame(d);
    Frame& there = frame(d + 1);
    if (!generate(C, here.state, here.moves)) return UNSUPPORTED;
    if (ordered) attack_order(*C.g, here.state, player, here.moves);
    for (size_t i = 0; i < here.moves.size(); i++) {
      if (++nodes > limit) return UNKNOWN;
      if ((nodes & 63) == 0 && clock_now() > end) return UNKNOWN;
      const RtMove& m = here.moves[i];
      if (!apply(C, here.state, m, there.state)) return UNSUPPORTED;
      int found = NO_WIN;
      if (there.state.completed) found = there.state.winner == player + 1 ? WIN : NO_WIN;
      else if (there.state.cur == player) found = run(d + 1);
      if (found == WIN) line.push_back(m);
      if (found != NO_WIN) return found;
    }
    return NO_WIN;
  }
};

// For each first step of a turn: can the turn still end without handing the
// opponent a win in its next turn?
struct Guard {
  enum { LOSES = 0, SAFE = 1, OPEN = 2, WINS = 3 };
  const Config& C;
  int me;
  Search reply;  // the opponent's next turn; also holds the deadline
  std::vector<std::unique_ptr<Search::Frame> > frames;
  std::vector<std::vector<RtMove> > refuted_by;  // opponent wins found so far, latest first
  Moves scratch;
  int64_t nodes, ends_left;

  Guard(const Config& c, int p, double seconds)
      : C(c), me(p), reply(c, 1 - p, true, INT64_MAX, seconds), nodes(0), ends_left(0) {}

  void remember(const std::vector<RtMove>& line) {
    refuted_by.insert(refuted_by.begin(), line);
    if (refuted_by.size() > 6) refuted_by.pop_back();
  }

  bool late() const { return clock_now() > reply.end; }

  Search::Frame& frame(size_t d) {
    while (frames.size() <= d) frames.push_back(std::unique_ptr<Search::Frame>(new Search::Frame));
    return *frames[d];
  }

  // Does a line that beat another ending win here too? 1 yes, 0 no.
  int replay(const State& from, const std::vector<RtMove>& line) {
    State now = from, next;
    for (size_t i = 0; i < line.size(); i++) {
      if (now.completed || now.cur != 1 - me) return 0;
      if (!generate(C, now, scratch)) return UNSUPPORTED;
      bool legal = false;
      for (size_t k = 0; k < scratch.size() && !legal; k++) legal = !std::memcmp(&scratch[k], &line[i], sizeof(RtMove));
      if (!legal) return 0;
      if (!apply(C, now, line[i], next)) return UNSUPPORTED;
      nodes++;
      now = next;
    }
    return now.completed && now.winner == 2 - me;
  }

  int judge(const State& s) {  // the turn is over
    if (s.completed) return s.winner == me + 1 ? WINS : s.winner ? LOSES : SAFE;
    if (ends_left-- <= 0 || late()) return OPEN;
    for (size_t i = 0; i < refuted_by.size(); i++) {
      int r = replay(s, refuted_by[i]);
      if (r < 0) return r;
      if (r) {
        std::rotate(refuted_by.begin(), refuted_by.begin() + i, refuted_by.begin() + i + 1);
        return LOSES;
      }
    }
    reply.nodes = 0;
    reply.line.clear();
    reply.frame(0).state = s;
    int found = reply.run(0);
    nodes += reply.nodes;
    if (found == UNSUPPORTED) return found;
    if (found == UNKNOWN) return OPEN;
    if (found == NO_WIN) return SAFE;
    remember(std::vector<RtMove>(reply.line.rbegin(), reply.line.rend()));
    return LOSES;
  }

  int run(size_t d) {  // frame(d).state: SAFE or WINS as soon as one way to finish the turn is
    Search::Frame& here = frame(d);
    if (here.state.completed || here.state.cur != me) return judge(here.state);
    if (d >= (size_t)MAX_DEPTH) return OPEN;
    if (!generate(C, here.state, here.moves)) return UNSUPPORTED;
    int all = LOSES;
    for (size_t i = 0; i < here.moves.size(); i++) {
      if (ends_left <= 0 || late()) return OPEN;
      nodes++;
      if (!apply(C, here.state, here.moves[i], frame(d + 1).state)) return UNSUPPORTED;
      int r = run(d + 1);
      if (r == SAFE || r == WINS || r < 0) return r;
      if (r == OPEN) all = OPEN;
    }
    return all;
  }
};

// ------------------------------------------------------------- whole turns

inline u64 scramble(u64 x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Everything the rest of the game depends on, except the order moves are listed in.
u64 position_key(const State& s) {
  u64 h = 0;
  for (u64 m = s.stacks(); m; m &= m - 1) {
    int c = low(m);
    h += scramble(s.rings[c] + scramble(((u64)c << 8 | s.height[c]) + 0x9e3779b97f4a7c15ULL));
  }
  auto add = [&](u64 v) { h = scramble(h + 0x9e3779b97f4a7c15ULL) ^ scramble(v + 0x632be59bd9b4e019ULL); };
  add(s.mark[0]); add(s.mark[1]); add(s.coll[0]); add(s.coll[1]);
  add((u64)(uint16_t)s.hand[0] | (u64)(uint16_t)s.hand[1] << 16 | (u64)(uint16_t)s.elim[0] << 32 | (u64)(uint16_t)s.elim[1] << 48);
  add((u64)s.phase | (u64)s.cur << 8 | (u64)s.completed << 16 | (u64)s.winner << 24 | (u64)s.must << 32 | (u64)s.chain << 40 |
      (u64)s.pending_line << 48 | (u64)s.last_actor << 56);
  add((u64)(uint32_t)s.points[0] | (u64)(uint32_t)s.points[1] << 32);
  add((u64)(uint16_t)s.ring_start);
  bool mine = s.streak_player == s.cur + 1;
  add((u64)(s.phase == CAPTURE ? s.last_to : 0) | (u64)(mine && s.streak_recovery) << 8 | (u64)(mine && s.streak_change) << 16 |
      (u64)s.p1_moved << 24 | (u64)s.p2_moved << 32);
  bool paying = s.last_type == CHOOSE_TERRITORY && s.last_player == s.cur + 1;
  add(paying ? s.pending_region : 0);
  add((u64)paying | (u64)s.lps_first << 8 | (u64)s.lps_player << 16 | (u64)(uint32_t)s.lps_count << 32);
  for (int i = 0; i < s.n_lps; i++) {
    const RtLps& c = s.lps[i];
    u64 v = (u64)c.seat | (u64)c.player << 4 | (u64)c.spent << 8 | (u64)(uint32_t)c.rounds << 32;
    for (int k = 0; k < c.n; k++) v = scramble(v) + c.turns[k].player * 2 + c.turns[k].real + 1;
    add(v);
  }
  for (int i = 0; i < s.n_rows; i++) for (int k = 0; k < 6; k++) add((u64)(uint8_t)s.rows[i][k] + 7);
  if (s.left) add(s.left);
  if (s.real_idle || s.real_solo || s.real_turn)
    add((u64)s.real_idle | (u64)s.real_solo << 8 | (u64)s.real_turn << 16 | (u64)(uint32_t)s.real_solo_turns << 32);
  return h;
}

// The terms of points_value.py, in its order. That file says what they mean and
// holds the weights; test_turn_race.py keeps both the same.
void points_terms(const Config& C, const State& s, float* f) {
  float v[2][16];
  int h[2] = {0, 0}, caps[2] = {0, 0}, tall[2] = {0, 0}, own[2] = {0, 0}, under[2] = {0, 0};
  for (u64 m = s.stacks(); m; m &= m - 1) {
    int c = low(m), top = s.ctrl[0] >> c & 1 ? 0 : 1, all = s.height[c];
    int mine = own_rings(s.rings[c], all, top);
    h[top]++;
    caps[top] += cap_of(s.rings[c], all);
    tall[top] = std::max(tall[top], all);
    own[top] += mine;
    own[top ^ 1] += all - mine;
    under[top ^ 1] += all - mine;
  }
  float half = (float)C.territory_minimum;
  for (int p = 0; p < 2; p++) {
    int pts = s.points[p];
    if (p == s.cur && !s.completed && s.phase != PLACEMENT && s.phase != FORCED) pts += (s.elim[p] - s.ring_start) * h[p];
    float won = std::min(1.0f, (float)pts / C.points_target), held = popc(s.coll[p]) / half;
    float x[16] = {won, won * won, held, held * held, popc(s.mark[p]) / half, (float)s.hand[p] / C.ring_cap,
                   (float)own[p] / C.ring_cap, s.hand[p] == 0 ? 1.0f : 0.0f, h[p] >= 1 ? 1.0f : 0.0f,
                   h[p] >= 2 ? 1.0f : 0.0f, h[p] >= 3 ? 1.0f : 0.0f, std::max(0, h[p] - 3) / 4.0f, caps[p] / 10.0f,
                   tall[p] / 10.0f, under[p] / 10.0f, h[p] == 0 && s.hand[p] == 0 ? 1.0f : 0.0f};
    std::copy(x, x + 16, v[p]);
  }
  for (int i = 0; i < 16; i++) f[i] = v[s.cur][i] - v[s.cur ^ 1][i];
}

// Static value of a position at the start of a turn, for the player to move:
// weights times these terms, each the mover's number minus the opponent's.
void terms(const Config& C, const State& s, float* f) {
  float v[2][RT_TERMS];
  for (int p = 0; p < 2; p++) {
    float* x = v[p];
    // Rings removed: the ring race. With points, these on the scale of the rings that would win.
    float e = C.points_target ? (float)s.points[p] * C.threshold / C.points_target : s.elim[p];
    x[1] = e;
    x[2] = e * e / C.threshold;      // the last ones count for more
    x[3] = s.hand[p];                // rings still to place
    x[4] = (float)popc(s.ctrl[p]);   // stacks: pay for claims, targets for the opponent
    x[5] = (float)popc(s.mark[p]);   // markers: lines, borders, landing places
    int caps = 0;
    for (u64 m = s.ctrl[p]; m; m &= m - 1) caps += cap_of(s.rings[low(m)], s.height[low(m)]);
    x[6] = (float)caps;              // rings a payment can remove, and capture strength
    x[7] = s.ctrl[p] ? 0.0f : 1.0f;  // nothing on the board
  }
  int me = s.cur;
  f[0] = 1.0f;                       // having the move
  for (int i = 1; i < 8; i++) f[i] = v[me][i] - v[me ^ 1][i];
  for (int i = 8; i < RT_TERMS; i++) f[i] = 0;
  if (C.points_target) points_terms(C, s, f + 8);
}

float static_value(const Config& C, const State& s, const float* w) {
  float f[RT_TERMS], x = 0;
  terms(C, s, f);
  for (int i = 0; i < RT_TERMS; i++) x += w[i] * f[i];
  return x;
}

// ---------------------------------------------------------------- network

// A small network that judges a position at the start of a turn: 12 planes and
// 18 numbers in, the chance that the player to move wins out, in log-odds. For
// games with points and two players, on square8 or hex8. The file holds channels, layers,
// hidden units, then the weights, but not its board: that is the caller's to
// know. Spaces beyond the edge count as empty. Each layer joins a space with those
// around it: 3 x 3 rows on square8; on hex8 itself, then `Geometry::ray` order.
struct Net {
  enum { PLANES = 12, NUMBERS = 18, CELLS = 64 };
  int channels, layers, hidden;
  std::vector<float> w;
  const float *in, *in_bias, *numbers, *h1, *h1_bias, *h2, *h2_bias;
  std::vector<const float*> layer, bias;
  int near[2][CELLS][9];         // square8, hex8

  struct Input { u8 plane[PLANES][CELLS]; float number[NUMBERS]; };

  bool load(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    int32_t head[3] = {0, 0, 0};
    bool ok = std::fread(head, 4, 3, f) == 3 && head[0] > 0 && head[0] <= 512 && head[1] >= 0 && head[1] <= 64 &&
              head[2] > 0 && head[2] <= 4096;
    if (ok) {
      channels = head[0]; layers = head[1]; hidden = head[2];
      size_t c = channels, h = hidden, n = 9 * PLANES * c + c + NUMBERS * c + layers * (9 * c * c + c) +
                                           (2 * c + NUMBERS) * h + h + h + 1;
      w.resize(n);
      ok = std::fread(w.data(), 4, n, f) == n && std::fgetc(f) == EOF;
      const float* p = w.data();
      auto take = [&](size_t k) { const float* q = p; p += k; return q; };
      in = take(9 * PLANES * c); in_bias = take(c); numbers = take(NUMBERS * c);
      for (int i = 0; i < layers; i++) { layer.push_back(take(9 * c * c)); bias.push_back(take(c)); }
      h1 = take((2 * c + NUMBERS) * h); h1_bias = take(h); h2 = take(h); h2_bias = take(1);
    }
    std::fclose(f);
    for (int c = 0; c < CELLS; c++) for (int k = 0; k < 9; k++) {
      int x = c % 8 + k % 3 - 1, y = c / 8 + k / 3 - 1;
      near[0][c][k] = x < 0 || x > 7 || y < 0 || y > 7 ? -1 : y * 8 + x;
      const Geometry& G = BOARDS.g[1];
      near[1][c][k] = c >= G.cells || k > G.dirs ? -1 : !k ? c : G.ray[c][k - 1].n ? G.ray[c][k - 1].cell[0] : -1;
    }
    return ok;
  }

  static bool covers(const Config& C) { return C.points_target > 0; }

  static void read(const Config& C, const State& s, Input& f) {
    std::memset(&f, 0, sizeof f);
    int me = s.cur, held[2] = {0, 0}, on[2] = {0, 0};
    for (int c = 0; c < CELLS; c++) for (int p = 0; p < 2; p++) {
      f.plane[p][c] = s.mark[me ^ p] >> c & 1;
      f.plane[2 + p][c] = s.coll[me ^ p] >> c & 1;
    }
    for (u64 m = s.stacks(); m; m &= m - 1) {
      int c = low(m), side = s.ctrl[me] >> c & 1 ? 0 : 1, all = s.height[c], cap = cap_of(s.rings[c], all);
      int mine = own_rings(s.rings[c], all, me), theirs = all - mine;
      held[side]++; on[0] += mine; on[1] += theirs;
      f.plane[4 + side][c] = 1;
      f.plane[6 + side][c] = (u8)std::min(cap, 15);
      f.plane[8 + side][c] = (u8)std::min(all, 24);
      f.plane[10][c] = (u8)std::min(mine - (side ? 0 : cap), 15);
      f.plane[11][c] = (u8)std::min(theirs - (side ? cap : 0), 15);
    }
    float rings = (float)C.ring_cap, target = (float)C.points_target, cells = (float)C.g->cells;
    float half = (float)(C.g->cells / 2 + 1);  // of the land, which wins
    int used = popc(s.stacks() | s.coll[0] | s.coll[1] | s.mark[0] | s.mark[1]);
    float x[NUMBERS] = {s.points[me] / target, s.points[me ^ 1] / target, popc(s.coll[me]) / half, popc(s.coll[me ^ 1]) / half,
                        s.hand[me] / rings, s.hand[me ^ 1] / rings, on[0] / rings, on[1] / rings, held[0] / 8.0f, held[1] / 8.0f,
                        target / 72, rings / 36, 0.0f, C.keep_stack ? 1.0f : 0.0f, popc(s.mark[me]) / 20.0f, popc(s.mark[me ^ 1]) / 20.0f,
                        (cells - used) / cells, 1.0f};
    for (int i = 0; i < NUMBERS; i++) f.number[i] = std::min(x[i], 2.0f);
  }

  // out = a x b: rows x inner times inner x columns.
  static void multiply(int rows, int columns, int inner, const float* a, const float* b, float* out) {
#ifdef TURN_SEARCH_BLAS
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, columns, inner, 1, a, inner, b, columns, 0, out, columns);
#pragma clang diagnostic pop
#else
    std::fill(out, out + (size_t)rows * columns, 0.0f);
    for (int r = 0; r < rows; r++) for (int i = 0; i < inner; i++) {
      float v = a[(size_t)r * inner + i];
      if (v == 0) continue;  // most inputs of the first layer, and many later ones
      const float* q = b + (size_t)i * columns;
      float* o = out + (size_t)r * columns;
      for (int c = 0; c < columns; c++) o[c] += v * q[c];
    }
#endif
  }

  void rate(const Geometry& G, const Input* f, int n, float* out) const {
    const int (*near)[9] = this->near[G.square ? 0 : 1];
    static const float SCALE[PLANES] = {1, 1, 1, 1, 1, 1, 1 / 3.0f, 1 / 3.0f, 1 / 6.0f, 1 / 6.0f, 1 / 3.0f, 1 / 3.0f};
    static thread_local std::vector<float> a, x, y, g, z, h;
    int c = channels, wide = 2 * c + NUMBERS;
    size_t cells = (size_t)n * CELLS;
    a.resize(cells * 9 * std::max(c, (int)PLANES)); x.resize(cells * c); y.resize(cells * c); g.resize((size_t)n * c);
    float* r = a.data();
    for (int b = 0; b < n; b++) for (int e = 0; e < CELLS; e++) for (int k = 0; k < 9; k++) for (int p = 0; p < PLANES; p++)
      *r++ = near[e][k] < 0 ? 0.0f : f[b].plane[p][near[e][k]] * SCALE[p];
    multiply((int)cells, c, 9 * PLANES, a.data(), in, x.data());
    z.resize((size_t)n * std::max(wide, (int)NUMBERS));
    for (int b = 0; b < n; b++) std::copy(f[b].number, f[b].number + NUMBERS, &z[(size_t)b * NUMBERS]);
    multiply(n, c, NUMBERS, z.data(), numbers, g.data());
    for (size_t i = 0; i < cells; i++) for (int k = 0; k < c; k++) {
      float& v = x[i * c + k];
      v = std::max(0.0f, v + in_bias[k] + g[i / CELLS * c + k]);
    }
    for (int l = 0; l < layers; l++) {
      r = a.data();
      for (size_t i = 0; i < cells; i++) for (int k = 0; k < 9; k++, r += c) {
        int from = near[i % CELLS][k];
        if (from < 0) std::fill(r, r + c, 0.0f);
        else std::memcpy(r, &x[(i / CELLS * CELLS + from) * c], c * sizeof(float));
      }
      multiply((int)cells, c, 9 * c, a.data(), layer[l], y.data());
      for (size_t i = 0; i < cells; i++) for (int k = 0; k < c; k++) x[i * c + k] += std::max(0.0f, y[i * c + k] + bias[l][k]);
    }
    h.resize((size_t)n * hidden);
    for (int b = 0; b < n; b++) {
      float* q = &z[(size_t)b * wide];
      std::fill(q, q + c, 0.0f); std::fill(q + c, q + 2 * c, -1e9f);
      for (int e = 0; e < G.cells; e++) for (int k = 0; k < c; k++) {
        float v = x[((size_t)b * CELLS + e) * c + k];
        q[k] += v / G.cells;
        q[c + k] = std::max(q[c + k], v);
      }
      std::copy(f[b].number, f[b].number + NUMBERS, q + 2 * c);
    }
    multiply(n, hidden, wide, z.data(), h1, h.data());
    for (int b = 0; b < n; b++) {
      float v = *h2_bias;
      for (int k = 0; k < hidden; k++) v += std::max(0.0f, h[(size_t)b * hidden + k] + h1_bias[k]) * h2[k];
      out[b] = v;
    }
  }
};

const float WON = 1000.0f;   // exact, minus the number of turns it takes
const float LOSING = -5.0f;  // every turn looked at loses, but not all were
inline bool exact(float v) { return std::fabs(v) > 500.0f; }

// Of a position at the end of a turn, for `me`.
float end_value(const Config& C, const State& s, int me, const float* w) {
  if (s.completed) return s.winner ? s.winner == me + 1 ? WON : -WON : 0;
  float v = std::max(-300.0f, std::min(300.0f, static_value(C, s, w)));
  return s.cur == me ? v : -v;
}

// A set of position keys that costs 8 bytes a slot and is emptied quickly.
struct Seen {
  std::vector<u64> slot;
  size_t count;
  Seen() : slot(1024, 0), count(0) {}
  void clear() { std::fill(slot.begin(), slot.end(), 0); count = 0; }
  static bool put(std::vector<u64>& to, u64 key) {
    size_t mask = to.size() - 1;
    for (size_t i = key & mask;; i = (i + 1) & mask) {
      if (to[i] == key) return false;
      if (!to[i]) { to[i] = key; return true; }
    }
  }
  bool insert(u64 key) {
    if (!key) key = 1;
    if (!put(slot, key)) return false;
    if (++count * 10 > slot.size() * 7) {
      std::vector<u64> larger(slot.size() * 2, 0);
      for (u64 k : slot) if (k) put(larger, k);
      slot.swap(larger);
    }
    return true;
  }
};

// The distinct positions at the end of the mover's turn.
//
// Positions met twice are followed once. While no limit (nodes, time, room) is
// reached the list is complete. When one is, the list is a sample: the position
// to follow next is about half the time drawn at random from all open ones, and
// otherwise at random from the open ones that have removed the most rings so
// far. So every way to continue can turn up, and turns that remove many rings
// do so early.
//
// Only the step into a position and its static value are kept, 32 bytes; the
// position itself is played again from the root when it is needed.
struct Turns {
  struct Node { RtMove move; int32_t parent; float value; };  // value: at the end of a turn, for the mover
  const Config& C;
  const float* w;
  size_t room;                 // most positions held
  State root;
  std::vector<Node> pool;
  std::vector<int> open[16];
  size_t n_open;
  Seen seen;
  std::vector<int> ends;
  Moves moves, only;
  bool complete, won;
  int win;
  int64_t nodes;
  u64 rng;

  Turns(const Config& c, const float* weights, size_t most)
      : C(c), w(weights), room(most), n_open(0), complete(false), won(false), win(-1), nodes(0), rng(1) {}

  u64 draw(u64 n) { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return (rng >> 33) % n; }

  void line(int end, std::vector<RtMove>& out) const {
    out.clear();
    for (int n = end; pool[n].parent >= 0; n = pool[n].parent) out.push_back(pool[n].move);
    std::reverse(out.begin(), out.end());
  }

  void position(int n, State& out) const {
    int path[MAX_DEPTH], steps = 0;
    for (; pool[n].parent >= 0; n = pool[n].parent) path[steps++] = n;
    State a = root, b;
    State *now = &a, *next = &b;
    while (steps) {
      apply(C, *now, pool[path[--steps]].move, *next);  // it succeeded before
      std::swap(now, next);
    }
    out = *now;
  }

  // False when the core does not model something on the way.
  bool run(const State& from, int64_t limit, Clock::time_point until, bool stop_at_win) {
    pool.clear();
    for (auto& o : open) o.clear();
    seen.clear(); ends.clear();
    complete = won = false; win = -1; nodes = 0;
    root = from;
    int me = root.cur, base = root.elim[me];
    Node first;
    first.parent = -1;
    pool.reserve(room + 20000);
    pool.push_back(first);
    open[0].push_back(0); n_open = 1;
    State here, a, b;
    while (n_open) {
      if (nodes >= limit || pool.size() >= room || clock_now() > until) return true;
      std::vector<int>* list = nullptr;
      size_t at = 0;
      if (nodes & 1) {
        for (int k = 15; k >= 0; k--) if (!open[k].empty()) { list = &open[k]; break; }
        at = draw(list->size());
      } else {
        size_t k = draw(n_open);
        for (int o = 15; o >= 0; o--) { if (k < open[o].size()) { list = &open[o]; at = k; break; } k -= open[o].size(); }
      }
      int cur = (*list)[at];
      (*list)[at] = list->back(); list->pop_back(); n_open--;
      position(cur, here);
      if (!generate(C, here, moves)) return false;
      for (size_t i = 0; i < moves.size(); i++) {
        size_t held = pool.size();
        const State* before = &here;
        State *now = &a, *spare = &b;
        Node n;
        n.parent = cur; n.move = moves[i]; n.value = 0;
        for (;;) {  // steps without a choice are played on at once
          if (!apply(C, *before, n.move, *now)) return false;
          nodes++;
          pool.push_back(n);
          bool over = now->completed || now->cur != me || now->phase == PLACEMENT;
          if (!over && (now->phase == LINE || now->phase == TERRITORY)) {
            if (!generate(C, *now, only)) return false;
            if (only.size() == 1 && pool.size() - held < (size_t)MAX_DEPTH / 2) {
              n.parent = (int)pool.size() - 1; n.move = only[0];
              before = now;
              std::swap(now, spare);
              continue;
            }
          }
          int last = (int)pool.size() - 1;
          if (!seen.insert(position_key(*now))) { pool.resize(held); break; }
          if (over) {
            ends.push_back(last);
            pool[last].value = end_value(C, *now, me, w);
            if (now->completed && now->winner == me + 1) { won = true; win = last; if (stop_at_win) return true; }
          } else {
            open[std::max(0, std::min(15, now->elim[me] - base))].push_back(last);
            n_open++;
          }
          break;
        }
      }
    }
    complete = true;
    return true;
  }
};

// A State without its zero words. Exact, and about 500 bytes instead of 1,000.
struct Packed {
  enum { WORDS = (sizeof(State) + 7) / 8, MAPS = (WORDS + 63) / 64 };
  std::vector<u64> data;
  size_t put(const State& s) {
    u64 word[WORDS] = {0};
    std::memcpy(word, &s, sizeof s);
    size_t at = data.size();
    data.resize(at + MAPS, 0);
    for (int i = 0; i < WORDS; i++) if (word[i]) { data[at + i / 64] |= bit(i % 64); data.push_back(word[i]); }
    return at;
  }
  void get(size_t at, State& s) const {
    u64 word[WORDS] = {0};
    size_t from = at + MAPS;
    for (int k = 0; k < MAPS; k++) for (u64 m = data[at + k]; m; m &= m - 1) word[k * 64 + low(m)] = data[from++];
    std::memcpy(static_cast<void*>(&s), word, sizeof s);
  }
};

// Memory: a search holds at most MOST_LISTED listed positions (32 bytes, and
// 8 to 16 for their keys), MOST_NODES tree nodes (56 bytes) and MOST_PACKED
// words of positions, about 110 MB in all.
const size_t MOST_LISTED = 700000;
const size_t MOST_RELISTED = 100000;
const size_t MOST_ROOT = 100000;
const size_t MOST_NODES = 250000;
const size_t MOST_PACKED = 6000000;

// Best-first minimax over whole turns. A node is a position at the start of a
// turn. Expanding one lists the mover's turns (a sample beyond `inner_nodes`
// steps), and keeps the best by static value; the first `width` of these that
// are not proved lost take part in the search, so a lost turn makes room for
// the next. When all kept turns lose but there are others, the node is
// listed again with more steps and more turns kept.
//
// A value is exact only by proof: won needs one winning turn, lost needs every
// turn of a complete list to lose.
//
// The root's turns are all listed. One is played only after a full search of
// the opponent's next turn found no win there, if there is such a turn.
//
// `style` chooses among five classic ways to spend the time on that tree. All
// share the lists, the judgement, the proofs and the check of the turn played:
// BEST_FIRST follows the best line, with a bonus for lines seldom visited.
// MONTE_CARLO does the same by average chances instead of the best value (UCT).
// DESCENT follows the best line without a bonus, to the end of the game each time.
// ALPHA_BETA looks one turn deeper after the other, skipping what cannot matter.
// GUMBEL shares the time evenly among the root's CANDIDATES best turns, then drops
// the worse half, and so on until two are left (sequential halving); below the
// root it visits in proportion to the judgement and the average chances. As
// Gumbel MuZero (Danihelka et al. 2022), with the judgement in the place of a
// policy network, and without the noise, which is for training.
//
// With a network, the turns of a list that look best by static value (`net_root`
// at the root, `net_inner` elsewhere) are judged by it instead, and come first.
struct Player {
  enum Style { BEST_FIRST, MONTE_CARLO, DESCENT, ALPHA_BETA, GUMBEL };
  struct Node {
    size_t at;                   // the position: in `packed`, or a node of root_turns for the root's turns
    u64 key;
    float value;                 // for the player to move here
    float total;                 // MONTE_CARLO, GUMBEL: sum of the chances found below, for the player to move here
    float prior;                 // GUMBEL: the judgement when listed, for the player to move at the parent
    int visits, parent, first, count;
    int16_t depth;
    u8 cur, over, lists;         // player to move, game over, times listed
    bool expanded, whole;        // whole: the children are all the turns there are
    bool judged;                 // root's turns: the opponent's next turn holds no win
  };
  struct Options { float explore; int64_t inner_nodes; int root_width, width, style; const Net* net; int net_root, net_inner; };
  enum { KEPT = 5, LISTS = 3, NARROW = 10, ENOUGH = 12, CANDIDATES = 16, STAGES = 4 };  // turns kept: KEPT times `width`; lists of one node at most

  const Config& C;
  const float* w;
  Options opt;
  Clock::time_point until, stop;
  State root;
  std::vector<Node> tree;
  Packed packed;
  Turns turns;                   // working space
  Turns root_turns;              // kept for the line played
  std::vector<std::pair<float, int> > ranked;
  std::unique_ptr<Guard> guard;
  std::vector<Net::Input> inputs;
  std::vector<float> rates;
  int64_t nodes, rated;
  int picked;                    // ALPHA_BETA: the root's turn chosen by the last look, or -1
  std::vector<int> field;        // GUMBEL: the root's turns still in the running
  int stage;                     // GUMBEL: times the field was halved
  bool cut;                      // ALPHA_BETA: this look ran out of time
  int expansions, deepest, judged, safe, lost;  // lost: root's turns after which the opponent can win at once

  Player(const Config& c, const float* weights, Options o, double seconds, u64 seed)
      : C(c), w(weights), opt(o), turns(c, weights, MOST_RELISTED), root_turns(c, weights, MOST_LISTED),
        nodes(0), rated(0), picked(-1), stage(0), cut(false), expansions(0), deepest(0), judged(0), safe(0), lost(0) {
    Clock::duration d = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(std::min(seconds, 1e6)));
    until = Clock::now() + d;
    stop = Clock::now() + d / 10 * 8;  // the rest is for judging the turn to play
    turns.rng = root_turns.rng = scramble(seed + 1) | 1;
    // Set aside at once, so that growing never needs a second copy. Unused pages take no memory.
    tree.reserve(MOST_NODES + 10000);
    packed.data.reserve(MOST_PACKED + 500000);
  }

  bool full() const { return tree.size() >= MOST_NODES || packed.data.size() >= MOST_PACKED; }
  float held() const { return std::max((float)tree.size() / MOST_NODES, (float)packed.data.size() / MOST_PACKED); }

  int64_t bytes() const {
    int64_t n = tree.size() * sizeof(Node) + packed.data.size() * 8 + ranked.capacity() * 8;
    const Turns* both[2] = {&turns, &root_turns};
    for (const Turns* t : both) {
      n += t->pool.size() * sizeof(Turns::Node) + t->seen.slot.capacity() * 8 + t->ends.capacity() * 4;
      for (auto& o : t->open) n += o.capacity() * 4;
    }
    return n;
  }

  void position(int i, State& out) const {
    if (i == 0) out = root;
    else if (tree[i].parent == 0) root_turns.position((int)tree[i].at, out);
    else packed.get(tree[i].at, out);
  }

  // The first `most` of `ranked` judged by the network, best first. Finished games keep their value.
  void rate(const Turns& t, int me, size_t most) {
    enum { BATCH = 64 };
    inputs.resize(BATCH); rates.resize(BATCH);
    State s;
    std::vector<int> at;
    std::vector<int> sign;
    for (size_t k = 0; k <= most; k++) {
      if (at.size() == BATCH || (k == most && !at.empty())) {
        opt.net->rate(*C.g, inputs.data(), (int)at.size(), rates.data());
        rated += at.size();
        for (size_t i = 0; i < at.size(); i++) ranked[at[i]].first = -sign[i] * std::max(-300.0f, std::min(300.0f, rates[i]));
        at.clear(); sign.clear();
        if (clock_now() > until) return;
      }
      if (k == most || exact(ranked[k].first)) continue;
      t.position(ranked[k].second, s);
      if (s.completed) continue;
      Net::read(C, s, inputs[at.size()]);
      at.push_back((int)k); sign.push_back(s.cur == me ? 1 : -1);
    }
    std::sort(ranked.begin(), ranked.begin() + most);
  }

  void add_children(int parent, const Turns& t, size_t most) {
    int me = tree[parent].cur;
    ranked.clear();
    for (size_t i = 0; i < t.ends.size(); i++) ranked.push_back(std::make_pair(-t.pool[t.ends[i]].value, t.ends[i]));
    most = std::min(most, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + most, ranked.end());
    if (opt.net) rate(t, me, std::min(most, (size_t)(parent ? opt.net_inner : opt.net_root)));
    std::vector<std::pair<u64, float> > proved;  // from an earlier, shorter list
    for (int k = 0; k < tree[parent].count; k++) {
      const Node& c = tree[tree[parent].first + k];
      if (exact(c.value)) proved.push_back(std::make_pair(c.key, c.value));
    }
    std::sort(proved.begin(), proved.end());
    int first = (int)tree.size();
    State s;
    for (size_t k = 0; k < most; k++) {
      t.position(ranked[k].second, s);
      Node n;
      n.at = parent ? packed.put(s) : (size_t)ranked[k].second;
      n.key = position_key(s);
      n.cur = s.cur;
      n.over = s.completed;
      n.value = s.cur == me ? -ranked[k].first : ranked[k].first;
      n.visits = n.first = n.count = 0;
      n.total = 0;
      n.prior = -ranked[k].first;
      n.parent = parent;
      n.depth = (int16_t)(tree[parent].depth + 1);
      n.lists = 0;
      n.expanded = n.whole = s.completed;
      n.judged = false;
      auto old = std::lower_bound(proved.begin(), proved.end(), std::make_pair(n.key, -2 * WON));
      if (old != proved.end() && old->first == n.key) { n.value = old->second; n.expanded = n.whole = true; }
      tree.push_back(n);
      deepest = std::max(deepest, (int)n.depth);
    }
    tree[parent].first = first;
    tree[parent].count = (int)most;
    tree[parent].whole = t.won || (t.complete && most == t.ends.size());
    tree[parent].expanded = true;
  }

  // The child's value for the player to move at n; a win one turn later is worth one less.
  float child_value(const Node& n, const Node& c) const {
    float v = c.cur == n.cur ? c.value : -c.value;
    return exact(v) ? (v > 0 ? v - 1 : v + 1) : v;
  }

  void expand(int i) {
    static const int MORE[LISTS] = {1, 10, 100};
    int more = MORE[tree[i].lists++];
    State s;
    position(i, s);
    bool known = turns.run(s, opt.inner_nodes * more, until, true);
    nodes += turns.nodes;
    expansions++;
    if (!known) tree[i].lists = LISTS;  // something there is not modelled
    if (!turns.ends.empty() && known) add_children(i, turns, (size_t)opt.width * KEPT * more);
    else if (tree[i].lists >= LISTS) tree[i].expanded = true;  // nothing to add, and not listed again: keep the static value
    back_up(i);
  }

  int width(const Node& n) const { return n.parent < 0 ? opt.root_width : opt.width; }

  // ALPHA_BETA brings its values up itself.
  void back_up(int i) {
    int from = i;
    for (; i >= 0; i = opt.style == ALPHA_BETA ? -1 : tree[i].parent) {
      refresh(i);
      Node& n = tree[i];
      n.visits++;
      float p = chance(tree[from].value);
      n.total += n.cur == tree[from].cur ? p : 1.0f - p;
    }
  }

  // The node's value from its children's.
  void refresh(int i) {
    Node& n = tree[i];
    if (!n.count) return;
    float best = -2 * WON;
    for (int k = 0, in = 0; k < n.count && in < width(n); k++) {
      float v = child_value(n, tree[n.first + k]);
      best = std::max(best, v);
      in += v > -500.0f;
    }
    if (best < -500.0f && !n.whole) {  // no proof: turns were left out, so look at more of them
      best = LOSING;
      if (n.parent >= 0 && n.lists < LISTS) n.expanded = false;
    }
    n.value = best;
  }

  static float chance(float v) { return 1.0f / (1.0f + std::exp(-v)); }

  // The mean chance found below a child, for the player to move at n; its static chance before the first visit.
  static float average(const Node& n, const Node& c, float v) {
    if (!c.visits) return chance(v);
    float p = c.total / c.visits;
    return c.cur == n.cur ? p : 1.0f - p;
  }

  // Most of the root's turns lose at once: then only those known to be safe are searched.
  bool narrow() const { return lost >= NARROW && lost > 4 * safe; }

  // GUMBEL: the judgement and the chances found so far, as one score in log-odds. The more visits, the more the chances weigh.
  float merit(const Node& n, const Node& c, int most) const {
    return std::max(-20.0f, std::min(20.0f, c.prior)) + (50.0f + most) * average(n, c, child_value(n, c));
  }

  int most_visits(const Node& n) const {
    int most = 0;
    for (int k = 0; k < n.count; k++) most = std::max(most, tree[n.first + k].visits);
    return most;
  }

  // GUMBEL, below the root: the child whose share of the visits is furthest below its share of the merit.
  int select_by_merit(const Node& n) const {
    int most = most_visits(n), best = -1, sum = 0;
    float high = -1e9f, all = 0, top = -1e9f;
    std::vector<std::pair<int, float> > open;
    for (int k = 0, in = 0; k < n.count && in < width(n); k++) {
      const Node& c = tree[n.first + k];
      float v = child_value(n, c);
      if (exact(v)) { if (v > 0) return -1; continue; }
      in++;
      if (c.over) continue;
      open.push_back(std::make_pair(n.first + k, merit(n, c, most)));
      high = std::max(high, open.back().second);
      sum += c.visits;
    }
    for (auto& o : open) all += o.second = std::exp(o.second - high);
    for (auto& o : open) {
      float u = o.second / all - tree[o.first].visits / (1.0f + sum);
      if (u > top) { top = u; best = o.first; }
    }
    return best;
  }

  // GUMBEL, at the root: the least visited of the turns in the running, or -1. `done`: the share used of the time, or of the memory: the search ends with either.
  int select_in_field(float done) {
    const Node& n = tree[0];
    if (exact(n.value) && n.value > 0) return -1;
    int most = most_visits(n);
    auto out = [&](int i) { return tree[i].over || exact(child_value(n, tree[i])); };
    auto better = [&](int a, int b) { return merit(n, tree[a], most) > merit(n, tree[b], most); };
    field.erase(std::remove_if(field.begin(), field.end(), out), field.end());
    for (; stage < STAGES - 1 && done * STAGES >= stage + 1; stage++) {
      std::stable_sort(field.begin(), field.end(), better);
      field.resize(std::min(field.size(), (size_t)(CANDIDATES >> (stage + 1))));
    }
    // Lost turns make room for the next at the first stage, and whenever none is left.
    if (!stage || field.empty())
      for (int k = 0; k < n.count && field.size() < (size_t)(CANDIDATES >> stage); k++) {
        int i = n.first + k;
        if (!out(i) && std::find(field.begin(), field.end(), i) == field.end()) field.push_back(i);
      }
    int best = -1;
    for (int i : field) if (best < 0 || tree[i].visits < tree[best].visits) best = i;
    return best;
  }

  int select(const Node& n) const {  // a child that is not settled, or -1
    if (opt.style == GUMBEL && n.parent >= 0) return select_by_merit(n);
    int best = -1;
    bool only_safe = n.parent < 0 && safe && narrow();
    float top = -10, spread = opt.explore * std::sqrt(std::log((float)n.visits + 2.0f));
    for (int k = 0, in = 0; k < n.count && in < width(n); k++) {
      const Node& c = tree[n.first + k];
      if (only_safe && !c.judged) continue;
      float v = child_value(n, c);
      if (exact(v)) { if (v > 0) return -1; continue; }
      in++;
      if (c.over) continue;
      float u = (opt.style == MONTE_CARLO ? average(n, c, v) : chance(v)) + spread / std::sqrt((float)c.visits + 1.0f);
      if (u > top) { top = u; best = n.first + k; }
    }
    return best;
  }

  // Can the opponent win right after the root's turn i? False: not settled.
  bool judge(int i) {
    State s;
    position(i, s);
    int r = guard->judge(s);  // the faster of the two, but it goes through turns that meet again more than once
    if (r == Guard::OPEN && turns.run(s, INT64_MAX, until, true)) {
      nodes += turns.nodes;
      if (turns.won) {
        r = Guard::LOSES;
        std::vector<RtMove> line;
        turns.line(turns.win, line);
        guard->remember(line);
      } else if (turns.complete) {
        r = Guard::SAFE;
      }
    }
    judged++;
    if (r == Guard::SAFE) { tree[i].judged = true; safe++; }
    if (r == Guard::LOSES) {
      lost++;
      tree[i].value = WON - 1;
      tree[i].expanded = tree[i].whole = true;
      tree[i].count = 0;
      back_up(i);
    }
    return r == Guard::SAFE || r == Guard::LOSES;
  }

  // The best searched turn, or the best static one if none was searched. `only_safe`: judged ones only, or -1.
  int choice(bool only_safe) const {
    const Node& n = tree[0];
    int best = -1, most = opt.style == GUMBEL ? most_visits(n) : 0;
    float top = -1e9f;
    for (int k = 0; k < n.count; k++) {
      const Node& c = tree[n.first + k];
      if (only_safe && !c.judged) continue;
      float v = child_value(n, c);
      float x = exact(v) ? v * 100 : c.expanded || c.visits ? v : v - 5000.0f;
      if (!exact(v) && c.visits && (opt.style == MONTE_CARLO || opt.style == DESCENT)) x = c.visits + chance(v);
      if (!exact(v) && opt.style == GUMBEL && c.visits)
        x = merit(n, c, most) + (std::find(field.begin(), field.end(), n.first + k) == field.end() ? 0.0f : 5000.0f);
      if (!exact(v) && n.first + k == picked) x += 5000.0f;
      if (x > top) { top = x; best = n.first + k; }
    }
    return best;
  }

  // The value of node i for its player, `depth` turns deep; a bound where that is enough.
  float look(int i, int depth, float low, float high) {
    if (tree[i].over || exact(tree[i].value) || !depth) return tree[i].value;
    if (clock_now() > stop || full()) { cut = true; return tree[i].value; }
    if (!tree[i].expanded) expand(i);
    if (exact(tree[i].value) || !tree[i].count) return tree[i].value;
    std::vector<std::pair<float, int> > order;
    int first = tree[i].first;  // the children stay where they are; the node may move
    for (int k = 0, in = 0; k < tree[i].count && in < width(tree[i]); k++) {
      float v = child_value(tree[i], tree[first + k]);
      order.push_back(std::make_pair(-v, first + k));
      in += v > -500.0f;
    }
    std::stable_sort(order.begin(), order.end());
    float best = -2 * WON;
    for (size_t k = 0; k < order.size(); k++) {
      int c = order[k].second;
      bool same = tree[c].cur == tree[i].cur;
      float old = tree[c].value;
      tree[c].value = same ? look(c, depth - 1, low, high) : look(c, depth - 1, -high, -low);
      if (cut && !exact(tree[c].value)) { tree[c].value = old; return best > -2 * WON ? best : tree[i].value; }
      float v = child_value(tree[i], tree[c]);
      if (i == 0 && tree[c].cur != tree[0].cur && !tree[c].judged && !exact(v) && v > best && k < 8) {
        judge(c);  // never choose a turn that loses at once
        v = child_value(tree[0], tree[c]);
      }
      if (v > best) { best = v; if (i == 0) picked = c; }
      low = std::max(low, best);
      if (low >= high) break;
    }
    if (best < -500.0f && !tree[i].whole) refresh(i);
    else tree[i].value = best;
    return tree[i].value;
  }

  // Returns the node of root_turns that ends the turn to play, or -1: not modelled.
  int think(const State& s, int max_expansions, RtThink& out) {
    std::memset(&out, 0, sizeof out);
    root = s;
    // Listing the root may use at most half of the time.
    Clock::time_point half = Clock::now() + (until - Clock::now()) / 2;
    if (!root_turns.run(s, INT64_MAX, half, true)) return -1;
    nodes += root_turns.nodes;
    out.root_turns = (int)root_turns.ends.size();
    out.root_complete = root_turns.complete;
    if (root_turns.ends.empty()) return -1;
    if (root_turns.won) {
      out.value = WON; out.exact = 1; out.plan_turns = 1; out.nodes = nodes; out.bytes = bytes();
      return root_turns.win;
    }
    Node first;
    std::memset(&first, 0, sizeof first);
    first.parent = -1;
    first.cur = s.cur;
    tree.push_back(first);
    add_children(0, root_turns, MOST_ROOT);
    guard.reset(new Guard(C, s.cur, 1e6));
    guard->ends_left = INT64_MAX;
    guard->reply.end = until;
    guard->reply.limit = 1000000;
    // A turn is judged when it is met again, or at once where the opponent's
    // win is hard to stop: a win found before is replayed far faster than a list is made.
    // Where nearly all turns lose, the safe ones are seldom those of the best
    // static value, so turns drawn from all of them are judged as well.
    int idle = 0;
    Clock::time_point begun = Clock::now();
    if (opt.style == ALPHA_BETA) {
      for (int depth = 2; depth < 40 && !cut && expansions < max_expansions && !exact(tree[0].value); depth++) {
        int before = expansions + judged;
        look(0, depth, -2 * WON, 2 * WON);
        if (expansions + judged == before) break;  // everything within the width is settled
      }
      idle = 1000;
    }
    while (expansions < max_expansions && !full() && idle < 1000 && clock_now() < (narrow() && !safe ? until : stop)) {
      if (narrow() && safe < ENOUGH && (!safe || root_turns.draw(4))) {
        int k = tree[0].first + (int)root_turns.draw(tree[0].count);
        if (tree[k].cur != s.cur && !tree[k].judged && !tree[k].over && !exact(tree[k].value)) judge(k);
        else idle++;
        continue;
      }
      int i;
      if (opt.style == GUMBEL && !(narrow() && safe)) {
        float time = std::chrono::duration<float>(clock_now() - begun) / std::chrono::duration<float>(stop - begun);
        i = select_in_field(std::max(std::max(time, held()), (float)expansions / max_expansions));
      } else {
        i = select(tree[0]);
      }
      if (i < 0) break;
      if (tree[i].cur != s.cur && !tree[i].judged && tree[i].visits == (lost >= 5 ? 0 : 1)) {
        judge(i);
        if (exact(tree[i].value)) continue;
      }
      while (tree[i].expanded) {
        int next = select(tree[i]);
        if (next < 0) break;
        i = next;
      }
      if (tree[i].expanded) { back_up(i); idle++; continue; }  // nothing left to learn there
      idle = 0;
      expand(i);
      for (int k = 0; opt.style == DESCENT && k < 60 && expansions < max_expansions && !full() && clock_now() < stop; k++) {
        int next = tree[i].expanded ? select(tree[i]) : i;  // on to the end of the game
        if (next < 0) break;
        i = next;
        if (!tree[i].expanded) expand(i);
      }
      lost += tree[i].parent == 0 && exact(tree[i].value);
    }
    int best = choice(false);
    auto unsure = [&]() {
      const Node& n = tree[best];
      return !n.judged && n.cur != s.cur && !n.over && !exact(n.value);
    };
    while (unsure() && clock_now() < until && judge(best)) best = choice(false);
    if (unsure() && choice(true) >= 0) best = choice(true);  // out of time: rather one known to be safe
    const Node& top = tree[0];
    out.value = child_value(top, tree[best]);
    // Every turn losing is only known when all were listed.
    out.exact = exact(out.value) && (out.value > 0 || top.whole);
    out.expansions = expansions;
    out.deepest = deepest;
    out.judged = judged;
    out.safe = safe;
    out.nodes = nodes + guard->nodes;
    out.rated = rated;
    out.bytes = bytes();
    out.plan_turns = 1;
    for (int i = best; tree[i].count; out.plan_turns++) {
      const Node& n = tree[i];
      int b = n.first;
      for (int k = 0, in = 0; k < n.count && in < width(n); k++) {
        float v = child_value(n, tree[n.first + k]);
        in += v > -500.0f;
        if (v > child_value(n, tree[b])) b = n.first + k;
      }
      i = b;
    }
    return (int)tree[best].at;
  }
};

// -------------------------------------------------------------- interface

bool load(const RtState& in, Config& C, State& s) {
  if (in.board < 0 || in.board > 1) return false;
  C.g = &BOARDS.g[in.board];
  C.threshold = in.victory_threshold;
  C.territory_minimum = in.territory_minimum;
  C.ring_cap = in.ring_cap;
  C.lps_required = in.lps_required;
  C.explicit_v2 = in.explicit_v2 != 0;
  C.stack_strike = in.stack_strike != 0;
  C.swap_enabled = in.swap_enabled != 0;
  C.points_target = in.points_target;
  C.keep_stack = in.keep_stack != 0;
  C.real_moves = in.real_moves != 0;
  if (in.leave_ring < MARKERS_ONLY || in.leave_ring > ALWAYS) return false;
  C.leave_ring = in.leave_ring;
  C.left_safe = in.left_safe != 0;
  if (C.explicit_v2 && (C.lps_required < 1 || 2 * C.lps_required + 1 > MAX_ROWS - 1)) return false;
  std::memset(&s, 0, sizeof s);
  s.sorder.clear();
  s.morder.clear();
  int cells = C.g->cells;
  u64 all = cells == 64 ? ~0ULL : bit(cells) - 1;
  if ((in.collapsed[0] & in.collapsed[1]) || ((in.collapsed[0] | in.collapsed[1]) & ~all)) return false;
  s.coll[0] = in.collapsed[0];
  s.coll[1] = in.collapsed[1];
  if (in.n_stacks < 0 || in.n_stacks > cells || in.n_markers < 0 || in.n_markers > cells) return false;
  for (int i = 0; i < in.n_stacks; i++) {
    int c = in.stack_cell[i], h = in.stack_height[i];
    if (c >= cells || h < 1 || h > MAX_HEIGHT || (in.stack_rings[i] >> h) || (s.blocked() & bit(c))) return false;
    set_stack(s, c, in.stack_rings[i], h);
  }
  for (int i = 0; i < in.n_markers; i++) {
    int c = in.marker_cell[i], o = in.marker_owner[i];
    if (c >= cells || o < 1 || o > 2 || ((s.blocked() | s.markers()) & bit(c))) return false;
    put_marker(s, c, o - 1);
  }
  for (int p = 0; p < 2; p++) {
    s.hand[p] = (int16_t)in.hand[p];
    s.elim[p] = (int16_t)in.eliminated[p];
    s.terr[p] = (int16_t)in.territory[p];
    s.points[p] = in.points[p];
  }
  s.ring_start = (int16_t)in.ring_start;
  auto cell = [&](int c) { return c >= 0 && c < cells ? (u8)c : NONE; };
  if (in.phase < PLACEMENT || in.phase > GAME_OVER || in.player < 1 || in.player > 2) return false;
  s.phase = (u8)in.phase;
  s.cur = (u8)(in.player - 1);
  s.completed = in.completed != 0;
  s.winner = (u8)in.winner;
  s.must = cell(in.must_move);
  s.chain = cell(in.chain_at);
  s.pending_line = in.pending_line != 0;
  s.pending_region = in.pending_region;
  s.last_type = (u8)in.last_type;
  s.last_player = (u8)in.last_player;
  s.last_to = cell(in.last_to);
  s.streak_player = (u8)in.streak_player;
  s.streak_recovery = in.streak_recovery != 0;
  s.streak_change = in.streak_change != 0;
  s.last_actor = (u8)in.last_actor;
  s.p1_moved = in.p1_moved != 0;
  s.p2_moved = in.p2_moved != 0;
  s.swapped = in.swapped != 0;
  s.lps_round = in.lps_round;
  s.lps_first = (u8)in.lps_first;
  s.lps_present = (u8)in.lps_present;
  s.lps_real = (u8)in.lps_real;
  s.lps_completed = (u8)in.lps_completed;
  s.lps_count = in.lps_count;
  s.lps_player = (u8)in.lps_player;
  if (in.n_lps < 0 || in.n_lps > 2) return false;
  s.n_lps = (u8)in.n_lps;
  for (int i = 0; i < in.n_lps; i++) {
    if (in.lps[i].n > LPS_TURNS) return false;
    s.lps[i] = in.lps[i];
  }
  if (in.n_rows < 0 || in.n_rows > MAX_ROWS - 1) return false;
  s.n_rows = (u8)in.n_rows;
  for (int i = 0; i < in.n_rows; i++) for (int k = 0; k < 6; k++) s.rows[i][k] = (int8_t)in.rows[i][k];
  if ((in.real_idle & ~3) || in.real_solo < 0 || in.real_solo > 2 || in.real_turn < NO_TURN || in.real_turn > LOST_BY_CHOICE) return false;
  s.real_idle = (u8)in.real_idle;
  s.real_solo = (u8)in.real_solo;
  s.real_solo_turns = in.real_solo_turns;
  s.real_turn = (u8)in.real_turn;
  if (in.left & ~s.stacks()) return false;
  s.left = in.left;
  return true;
}

void save(const RtState& like, const State& s, RtState& out) {
  RtState r = like;  // keeps the per-game settings
  r.n_stacks = r.n_markers = 0;
  std::memset(r.stack_rings, 0, sizeof r.stack_rings);
  for (int c = s.sorder.next[64]; c != 64; c = s.sorder.next[c]) {
    r.stack_cell[r.n_stacks] = (u8)c;
    r.stack_height[r.n_stacks] = s.height[c];
    r.stack_rings[r.n_stacks++] = s.rings[c];
  }
  for (int c = s.morder.next[64]; c != 64; c = s.morder.next[c]) {
    r.marker_cell[r.n_markers] = (u8)c;
    r.marker_owner[r.n_markers++] = (s.mark[1] & bit(c)) ? 2 : 1;
  }
  for (int p = 0; p < 2; p++) {
    r.collapsed[p] = s.coll[p]; r.hand[p] = s.hand[p]; r.eliminated[p] = s.elim[p]; r.territory[p] = s.terr[p];
    r.points[p] = s.points[p];
  }
  r.ring_start = s.ring_start;
  auto cell = [](u8 c) { return c == NONE ? -1 : (int)c; };
  r.pending_region = s.pending_region;
  r.phase = s.phase; r.player = s.cur + 1; r.completed = s.completed; r.winner = s.winner;
  r.must_move = cell(s.must); r.chain_at = cell(s.chain); r.pending_line = s.pending_line;
  r.last_type = s.last_type; r.last_player = s.last_player; r.last_to = cell(s.last_to);
  r.streak_player = s.streak_player; r.streak_recovery = s.streak_recovery; r.streak_change = s.streak_change;
  r.last_actor = s.last_actor;
  r.p1_moved = s.p1_moved; r.p2_moved = s.p2_moved; r.swapped = s.swapped;
  r.lps_round = s.lps_round; r.lps_first = s.lps_first; r.lps_present = s.lps_present; r.lps_real = s.lps_real;
  r.lps_completed = s.lps_completed; r.lps_count = s.lps_count; r.lps_player = s.lps_player;
  r.n_lps = s.n_lps;
  std::memset(r.lps, 0, sizeof r.lps);
  for (int i = 0; i < s.n_lps; i++) r.lps[i] = s.lps[i];
  r.n_rows = s.n_rows;
  std::memset(r.rows, 0, sizeof r.rows);
  for (int i = 0; i < s.n_rows; i++) for (int k = 0; k < 6; k++) r.rows[i][k] = s.rows[i][k];
  r.real_idle = s.real_idle; r.real_solo = s.real_solo; r.real_solo_turns = s.real_solo_turns; r.real_turn = s.real_turn;
  r.left = s.left;
  out = r;
}

}  // namespace

extern "C" {

#ifndef TURN_SEARCH_SOURCE
#define TURN_SEARCH_SOURCE "unknown"
#endif
// Hash of this file, set by build.py. The wrapper refuses a library built from
// another version of the source.
const char* rt_source() { return TURN_SEARCH_SOURCE; }
int rt_state_size() { return (int)sizeof(RtState); }
int rt_move_size() { return (int)sizeof(RtMove); }

// For tests: the move list at a position, or -1 when it is not modelled.
int rt_generate(const RtState* in, RtMove* out, int room) {
  try {
    Config C;
    State s;
    Moves moves;
    if (!load(*in, C, s) || !generate(C, s, moves) || (int)moves.size() > room) return UNSUPPORTED;
    std::copy(moves.begin(), moves.end(), out);
    return (int)moves.size();
  } catch (...) { return UNSUPPORTED; }
}

// For tests: the position after a move from rt_generate. 0, or -1 when not modelled.
int rt_apply(const RtState* in, const RtMove* move, RtState* out) {
  try {
    Config C;
    State s, next;
    if (!load(*in, C, s) || !apply(C, s, *move, next)) return UNSUPPORTED;
    save(*in, next, *out);
    return 0;
  } catch (...) { return UNSUPPORTED; }
}

// Can `player`, who is to move, win before the turn passes? 1 yes (moves in
// `line`), 0 no after a complete search, 2 out of time or nodes, -1 not modelled.
int rt_search(const RtState* in, int player, double seconds, int64_t node_limit, int ordered,
              RtMove* line, int room, int* length, int64_t* nodes) {
  *length = 0;
  *nodes = 0;
  try {
    Config C;
    State s;
    if (!load(*in, C, s)) return UNSUPPORTED;
    if (s.completed || s.cur != player - 1) return NO_WIN;
    Search search(C, player - 1, ordered != 0, node_limit, seconds);
    search.frame(0).state = s;
    int found = search.run(0);
    *nodes = search.nodes;
    if (found == WIN) {
      if ((int)search.line.size() > room) return UNSUPPORTED;
      std::reverse_copy(search.line.begin(), search.line.end(), line);
      *length = (int)search.line.size();
    }
    return found;
  } catch (...) { return UNSUPPORTED; }
}

// One verdict per move of rt_generate, in its order: 0 every way to finish the
// turn after it lets the opponent win next turn, 1 a way exists that does not,
// 2 not settled in time, 3 a way exists that wins now. Returns the number of
// moves, or -1 when not modelled.
int rt_guard(const RtState* in, int player, double seconds, uint8_t* verdicts, int room, int64_t* nodes) {
  *nodes = 0;
  try {
    Config C;
    State s;
    if (!load(*in, C, s) || s.completed || s.cur != player - 1) return UNSUPPORTED;
    Guard guard(C, player - 1, seconds);
    Moves moves;
    if (!generate(C, s, moves) || (int)moves.size() > room) return UNSUPPORTED;
    std::memset(verdicts, Guard::OPEN, moves.size());
    // A few endings of every move first, so that a hard one cannot use all the time.
    const int64_t rounds[] = {4, 64, INT64_MAX};
    for (int64_t ends : rounds) {
      for (size_t i = 0; i < moves.size() && !guard.late(); i++) {
        if (verdicts[i] != Guard::OPEN) continue;
        guard.ends_left = ends;
        if (!apply(C, s, moves[i], guard.frame(0).state)) return UNSUPPORTED;
        int r = guard.run(0);
        if (r < 0) return UNSUPPORTED;
        verdicts[i] = (uint8_t)r;
      }
    }
    *nodes = guard.nodes;
    return (int)moves.size();
  } catch (...) { return UNSUPPORTED; }
}

// The distinct end-of-turn positions of the player to move, as `turns`, with a
// line that leads to each in `line`. Returns how many, or -1 when not modelled
// or out of room. *complete is 0 when the node or time limit made it a sample.
int rt_turns(const RtState* in, double seconds, int64_t node_limit, uint64_t seed, const float* weights,
             RtTurn* turns, int room, RtMove* line, int line_room, int* complete, int64_t* nodes) {
  try {
    Config C;
    State s;
    if (!load(*in, C, s) || s.completed) return UNSUPPORTED;
    std::unique_ptr<Turns> t(new Turns(C, weights, MOST_LISTED));
    t->rng = scramble(seed + 1) | 1;
    Clock::time_point until =
        Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(std::min(seconds, 1e6)));
    if (!t->run(s, node_limit, until, false) || (int)t->ends.size() > room) return UNSUPPORTED;
    int at = 0, me = s.cur;
    std::vector<RtMove> steps;
    for (size_t i = 0; i < t->ends.size(); i++) {
      State end;
      t->position(t->ends[i], end);
      t->line(t->ends[i], steps);
      if (at + (int)steps.size() > line_room) return UNSUPPORTED;
      std::copy(steps.begin(), steps.end(), line + at);
      RtTurn& r = turns[i];
      r.key = position_key(end);
      r.rings = end.elim[me] - s.elim[me];
      r.territory = popc(end.coll[me]) - popc(s.coll[me]);
      r.completed = end.completed;
      r.winner = end.winner;
      r.at = at;
      r.length = (int)steps.size();
      r.value = t->pool[t->ends[i]].value;
      at += r.length;
    }
    *complete = t->complete;
    *nodes = t->nodes;
    return (int)t->ends.size();
  } catch (...) { return UNSUPPORTED; }
}

// The terms of the static value of a position, for fitting the weights.
int rt_terms(const RtState* in, float* out) {
  Config C;
  State s;
  if (!load(*in, C, s)) return UNSUPPORTED;
  terms(C, s, out);
  return RT_TERMS;
}

// A network from a file, for good; null when the file is not one.
const void* rt_net_load(const char* path) {
  try {
    std::unique_ptr<Net> net(new Net());
    return net->load(path) ? net.release() : nullptr;
  } catch (...) { return nullptr; }
}

// The network's judgement of `n` positions of one board at the start of a turn, for the player to move, in log-odds.
int rt_net_rate(const void* net, const RtState* in, int n, float* out) {
  try {
    std::vector<Net::Input> f(n);
    for (int i = 0; i < n; i++) {
      Config C;
      State s;
      if (!load(in[i], C, s) || s.completed || !Net::covers(C) || in[i].board != in[0].board) return UNSUPPORTED;
      Net::read(C, s, f[i]);
    }
    if (n) ((const Net*)net)->rate(BOARDS.g[in[0].board], f.data(), n, out);
    return n;
  } catch (...) { return UNSUPPORTED; }
}

// Chooses a whole turn for the player to move. Returns the number of steps
// written to `line`, or -1 when not modelled. `cancelled` may be null; once it
// is not 0 the search ends, and its turn is not worth playing.
// `net`: from rt_net_load, or null.
int rt_think(const RtState* in, double seconds, int max_expansions, uint64_t seed, const float* weights,
             double explore, int64_t inner_nodes, int root_width, int width, int style, RtMove* line, int room, RtThink* out,
             RtState* after, const int* cancelled, const void* net, int net_root, int net_inner) {
  Cancellable scope(cancelled);
  try {
    Config C;
    State s;
    if (!load(*in, C, s) || s.completed) return UNSUPPORTED;
    if (style < Player::BEST_FIRST || style > Player::GUMBEL) return UNSUPPORTED;
    Player::Options o = {style == Player::DESCENT ? 0.0f : (float)explore, inner_nodes, root_width, width, style,
                         (const Net*)net, std::max(0, net_root), std::max(0, net_inner)};
    if (net && !Net::covers(C)) return UNSUPPORTED;
    std::unique_ptr<Player> player(new Player(C, weights, o, seconds, seed));
    int node = player->think(s, max_expansions, *out);
    if (node < 0) return UNSUPPORTED;
    std::vector<RtMove> steps;
    player->root_turns.line(node, steps);
    if ((int)steps.size() > room) return UNSUPPORTED;
    std::copy(steps.begin(), steps.end(), line);
    if (after) {
      player->root_turns.position(node, s);
      save(*in, s, *after);
    }
    return (int)steps.size();
  } catch (...) { return UNSUPPORTED; }
}

}  // extern "C"
