/**
 * findDisconnectedRegions must return exactly what the pre-change
 * implementation returned (same regions, same order, same fields) for every
 * state of every recorded differential game, for every moving player and 0,
 * and for seeded random boards of every board type. The REFERENCE section is
 * a frozen verbatim copy of the pre-change territoryDetection.ts (only the
 * import path and export names differ).
 */
import { isDeepStrictEqual } from 'util';
import { games } from '../utils/differentialRecords';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import {
  findDisconnectedRegions,
  matchesLegacyIslandLabel,
} from '../../src/shared/engine/territoryDetection';
import { BOARD_CONFIGS, positionToString, stringToPosition } from '../../src/shared/types/game';
import type {
  BoardState,
  BoardType,
  GameState,
  Position,
  RingStack,
  Territory,
} from '../../src/shared/types/game';

const stats = {
  states: 0,
  stateCalls: 0,
  stateWith1: 0,
  stateWith2: 0,
  boards: 0,
  boardCalls: 0,
  boardWith1: 0,
  boardWith2: 0,
  labelChecks: 0,
  freshChecks: 0,
  refMs: 0,
  newMs: 0,
};

const FULL = process.env.TERRITORY_EQUIV_FULL === '1';
const inDefaultSet = (g: { board: string; players: number }) =>
  FULL || g.board === 'square8' || g.board === 'hex8' || g.players === 2;
const randomBoardCount = (bt: string) =>
  FULL ? 2000 : bt === 'square19' || bt === 'hexagonal' ? 250 : 500;

function collectPositions(regions: Territory[]): Position[] {
  return regions.flatMap((r) => r.spaces);
}

/** Returned Positions must be fresh objects: never shared within or across calls. */
function assertFresh(board: BoardState, movingPlayer: number, label: string): void {
  const first = findDisconnectedRegions(board, movingPlayer);
  const second = findDisconnectedRegions(board, movingPlayer);
  const seen = new Set<Position>();
  for (const pos of [...collectPositions(first), ...collectPositions(second)]) {
    if (seen.has(pos)) throw new Error(`shared Position object: ${label}`);
    seen.add(pos);
  }
  const snapshot = JSON.stringify(second);
  for (const pos of collectPositions(first)) {
    pos.x += 1000;
    pos.y += 1000;
    if (pos.z !== undefined) pos.z += 1000;
  }
  if (JSON.stringify(findDisconnectedRegions(board, movingPlayer)) !== snapshot) {
    throw new Error(`mutating a returned Position changed a later call: ${label}`);
  }
  stats.freshChecks++;
}

function compare(
  board: BoardState,
  movingPlayer: number,
  label: string,
  kind: 'state' | 'board',
  checkLabels = true,
  reuseExpected?: Territory[]
) {
  let t = performance.now();
  const expected = reuseExpected ?? referenceFindDisconnectedRegions(board, movingPlayer);
  stats.refMs += performance.now() - t;
  t = performance.now();
  const actual = findDisconnectedRegions(board, movingPlayer);
  stats.newMs += performance.now() - t;
  // One strict deep comparison (also catches undefined vs missing fields) and
  // one JSON comparison (key and region order); a single throw on mismatch
  // instead of a million expect() calls.
  if (!isDeepStrictEqual(actual, expected) || JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error(`regions differ: ${label} movingPlayer=${movingPlayer}`);
  }
  if (kind === 'state') {
    stats.stateCalls++;
    if (expected.length >= 1) stats.stateWith1++;
    if (expected.length >= 2) stats.stateWith2++;
  } else {
    stats.boardCalls++;
    if (expected.length >= 1) stats.boardWith1++;
    if (expected.length >= 2) stats.boardWith2++;
  }
  // matchesLegacyIslandLabel shares the border helper: compare on every region
  // for every label 0-5.
  for (const region of checkLabels ? expected : []) {
    for (let lbl = 0; lbl <= 5; lbl++) {
      const a = matchesLegacyIslandLabel(board, region.spaces, lbl);
      const e = referenceMatchesLegacyIslandLabel(board, region.spaces, lbl);
      if (a !== e) throw new Error(`label mismatch ${label} label=${lbl}`);
      stats.labelChecks++;
    }
  }
  return expected;
}

function checkState(state: GameState, label: string): void {
  stats.states++;
  const movers = new Set<number>([0, ...state.players.map((p) => p.playerNumber)]);
  // The frozen reference reads movingPlayer in exactly one place: it tags a
  // collapsed-only region that does not have exactly one represented colour.
  // In the mover-0 result such a region is the only kind with
  // controllingPlayer 0. When there is none, the reference's answer for every
  // other mover is identical, so the reference runs once and the new code is
  // still called and compared for every mover. Otherwise the reference runs for
  // every mover as before.
  let first = true;
  let baseline: Territory[] | undefined;
  for (const mover of movers) {
    const regions = compare(state.board, mover, label, 'state', first, baseline);
    if (first) {
      baseline = regions.some((r) => r.controllingPlayer === 0) ? undefined : regions;
    }
    first = false;
    if (regions.length > 0 && stats.states % 10 === 0) {
      assertFresh(state.board, mover, label);
    }
  }
}

describe('findDisconnectedRegions equals the pre-change implementation', () => {
  const boardTypes = Object.keys(BOARD_CONFIGS) as BoardType[];

  it('covered enough states and boards, with regions present', async () => {
    // Every counter is produced and asserted in this one test, so the
    // thresholds cannot pass or fail because of test order or selection.
    for (const k of Object.keys(stats) as Array<keyof typeof stats>) stats[k] = 0;

    for (const game of games.filter(inDefaultSet)) {
      const name = `${game.board} ${game.players}p seed ${game.seed}`;
      const engine = new CanonicalReplayEngine({
        strictReplay: true,
        gameId: `territory-equiv-${game.seed}`,
        boardType: game.board as BoardType,
        numPlayers: game.players,
      });
      checkState(engine.getState(), `${name} initial`);
      for (let i = 0; i < game.moves.length; i++) {
        const move: any = {
          ...game.moves[i],
          id: String(i + 1),
          timestamp: new Date(0),
          thinkTime: 0,
        };
        if (!move.to) move.to = { x: 0, y: 0 };
        const result: any = await engine.applyMove(move);
        expect({ game: name, i, ok: result.success }).toEqual({ game: name, i, ok: true });
        checkState(engine.getState(), `${game.board}-${game.seed} move ${i + 1}`);
      }
    }

    for (const bt of boardTypes) {
      const config = BOARD_CONFIGS[bt];
      const keys = referenceValidPositions({ type: bt, size: config.size } as BoardState);
      const rand = mulberry32(0x5eed + bt.length * 7919 + config.size);
      const count = randomBoardCount(bt);
      for (let n = 0; n < count; n++) {
        const board = randomBoard(bt, config.size, keys, rand);
        const label = `${bt} random board ${n}`;
        stats.boards++;
        compare(board, 0, label, 'board', true);
        compare(board, 1 + Math.floor(rand() * 4), label, 'board', false);
        if (n % 10 === 0) assertFresh(board, 0, label);
      }
    }

    expect(stats.states).toBeGreaterThan(FULL ? 5_000 : 1_000);
    expect(stats.stateWith1).toBeGreaterThan(0);
    expect(stats.boards).toBe(boardTypes.reduce((n, bt) => n + randomBoardCount(bt), 0));
    expect(stats.freshChecks).toBeGreaterThan(100);
    expect(stats.boardWith1).toBeGreaterThan(1000);
    expect(stats.boardWith2).toBeGreaterThan(100);
  }, 1_800_000);

  it.each(boardTypes)('valid-position order is stable for %s', (bt) => {
    // The new code iterates the cached adjacency graph; it is built from
    // generateValidPositions, so the first (and every) region cell order below
    // depends on this order. Pin the reference order's shape here.
    const config = BOARD_CONFIGS[bt];
    const keys = referenceValidPositions({ type: bt, size: config.size } as BoardState);
    expect(new Set(keys).size).toBe(keys.length);
    expect(keys.length).toBe(config.totalSpaces);
  });

  it('boards whose size differs from the configured size also match', () => {
    const rand = mulberry32(99);
    for (const [bt, size] of [
      ['square8', 5],
      ['square8', 10],
      ['hex8', 7],
      ['hexagonal', 9],
    ] as Array<[BoardType, number]>) {
      for (let n = 0; n < 50; n++) {
        const keys = referenceValidPositions({ type: bt, size } as BoardState);
        const board = randomBoard(bt, size, keys, rand);
        compare(board, 1, `${bt} size ${size} board ${n}`, 'board');
      }
    }
  });

  describe('hand-built boards for branches the recorded games and random boards cannot reach', () => {
    const emptyBoard = (type: BoardType, size: number): BoardState => ({
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size,
      type,
    });

    it('represented players come from controllingPlayer, not from rings[0]', () => {
      // A collapsed column splits square8 in two. Both stacks list a player 1
      // ring on top but declare player 2 as controller; the reference counts
      // controllingPlayer, so each side is attributed to player 2.
      const board = emptyBoard('square8', 8);
      for (let y = 0; y < 8; y++) board.collapsedSpaces.set(positionToString({ x: 3, y }), 1);
      const add = (x: number, rings: number[], controllingPlayer: number) =>
        board.stacks.set(positionToString({ x, y: 0 }), {
          position: { x, y: 0 },
          rings,
          stackHeight: rings.length,
          capHeight: 1,
          controllingPlayer,
        });
      add(0, [1], 2);
      add(6, [2, 1], 2);
      const expected = compare(board, 1, 'controllingPlayer vs rings[0]', 'board');
      expect(expected.map((r) => r.controllingPlayer)).toEqual([2, 2]);
    });

    it('label check on cells outside the board takes the string-based path', () => {
      // matchesLegacyIslandLabel is exported and takes any cell list. Off-board
      // cells are not in the cached topology, so the legacy helper must answer.
      const cases: Array<[BoardType, Position[]]> = [
        ['square8', [{ x: -1, y: 0 }]],
        ['square8', [{ x: 8, y: 8 }]],
        ['square8', [{ x: 0, y: 0 }]],
        ['hex8', [{ x: 4, y: 0, z: -4 }]],
      ];
      let sawTrue = false;
      let sawFalse = false;
      for (const [type, cells] of cases) {
        const board = emptyBoard(type, BOARD_CONFIGS[type].size);
        const markerAt = type === 'hex8' ? { x: 0, y: 0, z: 0 } : { x: 4, y: 4 };
        board.markers.set(positionToString(markerAt), {
          player: 1,
          position: markerAt,
          type: 'regular',
        });
        // Variant 1 leaves the neighbours open (answer false); variant 2 collapses
        // every valid neighbour of the listed cells (answer true).
        for (const variant of [false, true]) {
          const b = variant ? withNeighboursCollapsed(board, cells) : board;
          const a = matchesLegacyIslandLabel(b, cells, 1);
          const e = referenceMatchesLegacyIslandLabel(b, cells, 1);
          expect(a).toBe(e);
          if (e) sawTrue = true;
          else sawFalse = true;
        }
      }
      expect(sawTrue && sawFalse).toBe(true);
    });
  });

  afterAll(() => {
    // eslint-disable-next-line no-console
    console.log(
      `territoryDetection equivalence: ${stats.states} states (${stats.stateCalls} calls; ` +
        `${stats.stateWith1} with >=1 region, ${stats.stateWith2} with >=2), ` +
        `${stats.boards} random boards (${stats.boardCalls} calls; ${stats.boardWith1} with >=1 region, ` +
        `${stats.boardWith2} with >=2), ${stats.labelChecks} label checks, ${stats.freshChecks} freshness checks; ` +
        `reference ${stats.refMs.toFixed(0)} ms, new ${stats.newMs.toFixed(0)} ms`
    );
  });
});

function withNeighboursCollapsed(board: BoardState, cells: Position[]): BoardState {
  const out: BoardState = { ...board, collapsedSpaces: new Map(board.collapsedSpaces) };
  const own = new Set(cells.map(positionToString));
  const adjacency = BOARD_CONFIGS[board.type].territoryAdjacency;
  for (const c of cells) {
    for (const nb of referenceNeighbors(c, adjacency, board)) {
      const key = positionToString(nb);
      if (!own.has(key)) out.collapsedSpaces.set(key, 1);
    }
  }
  return out;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomBoard(
  type: BoardType,
  size: number,
  keys: string[],
  rand: () => number
): BoardState {
  const collapsedP = [0, 0.05, 0.15, 0.3, 0.5, 0.7][Math.floor(rand() * 6)];
  const markerP = [0, 0.05, 0.15, 0.3][Math.floor(rand() * 4)];
  const stackP = [0.01, 0.03, 0.08, 0.2][Math.floor(rand() * 4)];
  const players = 2 + Math.floor(rand() * 3);
  const board: BoardState = {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size,
    type,
  };
  for (const key of keys) {
    const parts = key.split(',').map(Number);
    const position =
      parts.length === 3 ? { x: parts[0], y: parts[1], z: parts[2] } : { x: parts[0], y: parts[1] };
    const roll = rand();
    if (roll < collapsedP) {
      board.collapsedSpaces.set(key, 1 + Math.floor(rand() * players));
      continue;
    }
    if (rand() < stackP) {
      const height = 1 + Math.floor(rand() * 4);
      const rings: number[] = [];
      for (let i = 0; i < height; i++) rings.push(1 + Math.floor(rand() * players));
      let cap = 1;
      while (cap < rings.length && rings[cap] === rings[0]) cap++;
      const stack: RingStack = {
        position,
        rings,
        stackHeight: height,
        capHeight: cap,
        controllingPlayer: rings[0],
      };
      board.stacks.set(key, stack);
    } else if (rand() < markerP) {
      board.markers.set(key, {
        player: 1 + Math.floor(rand() * players),
        position,
        type: 'regular',
      });
    }
  }
  return board;
}

// ---------------------------------------------------------------------------
// REFERENCE: frozen copy of the pre-change territoryDetection.ts.
// ---------------------------------------------------------------------------
/** Minimal board shape needed for adjacency/position generation. */
type MinimalBoardConfig = Pick<BoardState, 'type' | 'size'>;

const referenceAdjacencyCache = new Map<string, Map<string, string[]>>();

function getAdjacencyGraph(boardType: string): Map<string, string[]> {
  const cached = referenceAdjacencyCache.get(boardType);
  if (cached) return cached;

  const graph = new Map<string, string[]>();
  const config = BOARD_CONFIGS[boardType as keyof typeof BOARD_CONFIGS];
  const adjType = config.territoryAdjacency;

  // Generate valid positions based on config
  const minimalBoard: MinimalBoardConfig = {
    type: boardType as BoardState['type'],
    size: config.size,
  };
  const positions = generateValidPositions(minimalBoard as BoardState);

  for (const posStr of positions) {
    const pos = stringToPosition(posStr);
    const neighbors = getNeighbors(pos, adjType, minimalBoard as BoardState);
    graph.set(posStr, neighbors.map(positionToString));
  }

  referenceAdjacencyCache.set(boardType, graph);
  return graph;
}

/**
 * Find all disconnected regions on the board. Pass the moving player
 * when constructing decisions. A board-only scan can return an unattributed
 * (0) island until the actor is known. Never record that placeholder.
 * Rule Reference: Section 12.2 - Territory Disconnection
 */
export function referenceFindDisconnectedRegions(board: BoardState, movingPlayer = 0): Territory[] {
  const disconnectedRegions: Territory[] = [];

  // RR-CANON-R142: ActiveColors = ALL players with ANY ring on board (including buried)
  // This is different from controllingPlayer which only tracks the top ring
  const activePlayers = new Set<number>();
  for (const [, stack] of board.stacks) {
    if (stack?.rings) {
      // Add ALL ring owners in the stack, not just the controlling player
      for (const ringOwner of stack.rings) {
        activePlayers.add(ringOwner);
      }
    }
  }

  // RR-CANON-R142: Only exit if no rings exist on board at all
  // NOTE: We do NOT exit when only 1 active player - empty regions can still be
  // color-disconnected (RegionColors = {} is a strict subset of any non-empty ActiveColors)
  if (activePlayers.size === 0) {
    return [];
  }

  // Get all marker colors present on board
  const markerColors = new Set<number>();
  for (const [, marker] of board.markers) {
    markerColors.add(marker.player);
  }

  // Check for disconnection with respect to each marker color
  for (const borderColor of markerColors) {
    const regions = findRegionsWithBorderColor(board, borderColor, activePlayers);
    disconnectedRegions.push(...regions);
  }

  // Also check for regions surrounded by only collapsed spaces and edges (no marker borders)
  const regionsWithoutMarkerBorder = findRegionsWithoutMarkerBorder(
    board,
    activePlayers,
    movingPlayer
  );
  disconnectedRegions.push(...regionsWithoutMarkerBorder);

  // An island behind collapsed cells is discovered once for every unrelated
  // marker color, then again without a marker border. R144 offers one choice
  // per set of cells. Keep discovery order and distinct overlapping regions.
  if (disconnectedRegions.length < 2) return disconnectedRegions;
  // Keep the first cell order, but prefer the final collapsed-only
  // attribution. Unrelated markers elsewhere cannot own this island.
  const distinct = new Map<string, Territory>();
  for (const region of disconnectedRegions) {
    const key = region.spaces.map(positionToString).sort().join('|');
    const prior = distinct.get(key);
    if (prior) prior.controllingPlayer = region.controllingPlayer;
    else distinct.set(key, region);
  }
  return [...distinct.values()];
}

function findRegionsWithBorderColor(
  board: BoardState,
  borderColor: number,
  activePlayers: Set<number>
): Territory[] {
  const disconnectedRegions: Territory[] = [];
  const visited = new Set<string>();
  const validPositions = generateValidPositions(board);

  for (const posStr of validPositions) {
    if (visited.has(posStr)) continue;

    const position = stringToPosition(posStr);

    // Skip if this is a border (collapsed or borderColor marker)
    if (isCollapsedSpace(position, board)) {
      visited.add(posStr);
      continue;
    }

    const marker = getMarker(position, board);
    if (marker === borderColor) {
      visited.add(posStr);
      continue;
    }

    // Find connected region using flood fill
    const region = exploreRegionWithBorderColor(position, board, borderColor, visited);

    if (region.length === 0) continue;

    // Check representation
    const representedPlayers = getRepresentedPlayers(region, board);

    if (representedPlayers.size < activePlayers.size) {
      // Region is bounded by borderColor markers; attribute control to that player.
      disconnectedRegions.push({
        spaces: region,
        controllingPlayer: borderColor,
        isDisconnected: true,
      });
    }
  }

  return disconnectedRegions;
}

function findRegionsWithoutMarkerBorder(
  board: BoardState,
  activePlayers: Set<number>,
  movingPlayer: number
): Territory[] {
  const disconnectedRegions: Territory[] = [];
  const visited = new Set<string>();
  const validPositions = generateValidPositions(board);

  for (const posStr of validPositions) {
    if (visited.has(posStr)) continue;

    const position = stringToPosition(posStr);

    if (isCollapsedSpace(position, board)) {
      visited.add(posStr);
      continue;
    }

    const region = exploreRegionWithoutMarkerBorder(position, board, visited);

    if (region.length === 0) continue;

    if (!isRegionBorderedByCollapsedOnly(region, board)) {
      continue;
    }

    const representedPlayers = getRepresentedPlayers(region, board);

    if (representedPlayers.size < activePlayers.size) {
      // R142 uses a strict subset, including zero or multiple represented
      // players. With no marker border, tag the claim with the moving
      // player unless there is a single represented color. R143 separately
      // checks that the actor can pay from outside this region.
      const [solePlayer] = representedPlayers;
      disconnectedRegions.push({
        spaces: region,
        controllingPlayer: representedPlayers.size === 1 ? solePlayer : movingPlayer,
        isDisconnected: true,
      });
    }
  }

  return disconnectedRegions;
}

function exploreRegionWithBorderColor(
  startPosition: Position,
  board: BoardState,
  borderColor: number,
  visited: Set<string>
): Position[] {
  const region: Position[] = [];
  const startKey = positionToString(startPosition);
  const queue: string[] = [startKey];
  const localVisited = new Set<string>();
  const adjacencyGraph = getAdjacencyGraph(board.type);

  while (queue.length > 0) {
    const currentKey = queue.shift();
    if (!currentKey) continue;

    if (localVisited.has(currentKey)) continue;
    localVisited.add(currentKey);
    visited.add(currentKey);

    // Check if this is a border
    // Optimization: check directly against board maps using string key
    if (board.collapsedSpaces.has(currentKey)) continue;

    const marker = board.markers.get(currentKey);
    if (marker?.player === borderColor) continue;

    // This space is part of the region
    region.push(stringToPosition(currentKey));

    // Explore neighbors using cached graph
    const neighbors = adjacencyGraph.get(currentKey);
    if (neighbors) {
      for (const neighborKey of neighbors) {
        if (!localVisited.has(neighborKey)) {
          queue.push(neighborKey);
        }
      }
    }
  }

  return region;
}

function exploreRegionWithoutMarkerBorder(
  startPosition: Position,
  board: BoardState,
  visited: Set<string>
): Position[] {
  const region: Position[] = [];
  const startKey = positionToString(startPosition);
  const queue: string[] = [startKey];
  const localVisited = new Set<string>();
  const adjacencyGraph = getAdjacencyGraph(board.type);

  while (queue.length > 0) {
    const currentKey = queue.shift();
    if (!currentKey) continue;

    if (localVisited.has(currentKey)) continue;
    localVisited.add(currentKey);
    visited.add(currentKey);

    // Check if this is a border (only collapsed spaces)
    if (board.collapsedSpaces.has(currentKey)) continue;

    // This space is part of the region
    region.push(stringToPosition(currentKey));

    // Explore neighbors using cached graph
    const neighbors = adjacencyGraph.get(currentKey);
    if (neighbors) {
      for (const neighborKey of neighbors) {
        if (!localVisited.has(neighborKey)) {
          queue.push(neighborKey);
        }
      }
    }
  }

  return region;
}

/**
 * Before deduplication a collapsed-only component was also returned by a
 * flood fill for each marker colour elsewhere on the board. That fill
 * could only have returned these exact cells if none contained its colour.
 * Caller first checks that the region is a legal, payable R143 option.
 */
export function referenceMatchesLegacyIslandLabel(
  board: BoardState,
  cells: Position[],
  label: number
): boolean {
  return (
    label > 0 &&
    [...board.markers.values()].some((m) => m.player === label) &&
    !cells.some((p) => getMarker(p, board) === label) &&
    isRegionBorderedByCollapsedOnly(cells, board)
  );
}

function isRegionBorderedByCollapsedOnly(regionSpaces: Position[], board: BoardState): boolean {
  const regionSet = new Set(regionSpaces.map(positionToString));
  const adjacencyType = BOARD_CONFIGS[board.type].territoryAdjacency;

  for (const space of regionSpaces) {
    const neighbors = getNeighbors(space, adjacencyType, board);
    for (const neighbor of neighbors) {
      const neighborKey = positionToString(neighbor);

      if (regionSet.has(neighborKey)) continue;

      if (!isValidPosition(neighbor, board)) continue; // Edge is OK

      if (isCollapsedSpace(neighbor, board)) continue; // Collapsed is OK

      if (getMarker(neighbor, board) !== undefined) {
        return false;
      }

      return false;
    }
  }

  return true;
}

function getRepresentedPlayers(regionSpaces: Position[], board: BoardState): Set<number> {
  const represented = new Set<number>();

  for (const space of regionSpaces) {
    const stack = getStack(space, board);
    if (stack) {
      represented.add(stack.controllingPlayer);
    }
  }

  return represented;
}

// Helpers

function generateValidPositions(board: BoardState): Set<string> {
  const positions = new Set<string>();
  const size = board.size;

  if (board.type === 'hexagonal' || board.type === 'hex8') {
    // boardSize is the bounding box (2*radius + 1)
    const radius = (size - 1) / 2;
    for (let q = -radius; q <= radius; q++) {
      const r1 = Math.max(-radius, -q - radius);
      const r2 = Math.min(radius, -q + radius);
      for (let r = r1; r <= r2; r++) {
        const s = -q - r;
        positions.add(positionToString({ x: q, y: r, z: s }));
      }
    }
  } else {
    for (let x = 0; x < size; x++) {
      for (let y = 0; y < size; y++) {
        positions.add(positionToString({ x, y }));
      }
    }
  }
  return positions;
}

function isValidPosition(position: Position, board: BoardState): boolean {
  const size = board.size;
  if (board.type === 'hexagonal' || board.type === 'hex8') {
    // boardSize is the bounding box (2*radius + 1)
    const radius = (size - 1) / 2;
    const q = position.x;
    const r = position.y;
    const s = position.z || -q - r;
    return (
      Math.abs(q) <= radius && Math.abs(r) <= radius && Math.abs(s) <= radius && q + r + s === 0
    );
  } else {
    return position.x >= 0 && position.x < size && position.y >= 0 && position.y < size;
  }
}

function getNeighbors(position: Position, adjacencyType: string, board: BoardState): Position[] {
  const neighbors: Position[] = [];
  const { x, y, z } = position;

  if (adjacencyType === 'hexagonal') {
    const directions = [
      { x: 1, y: 0, z: -1 },
      { x: 1, y: -1, z: 0 },
      { x: 0, y: -1, z: 1 },
      { x: -1, y: 0, z: 1 },
      { x: -1, y: 1, z: 0 },
      { x: 0, y: 1, z: -1 },
    ];
    for (const dir of directions) {
      const neighbor = { x: x + dir.x, y: y + dir.y, z: (z || 0) + dir.z };
      if (isValidPosition(neighbor, board)) neighbors.push(neighbor);
    }
  } else if (adjacencyType === 'von_neumann') {
    const directions = [
      { x: 0, y: 1 },
      { x: 1, y: 0 },
      { x: 0, y: -1 },
      { x: -1, y: 0 },
    ];
    for (const dir of directions) {
      const neighbor = { x: x + dir.x, y: y + dir.y };
      if (isValidPosition(neighbor, board)) neighbors.push(neighbor);
    }
  } else if (adjacencyType === 'moore') {
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        if (dx === 0 && dy === 0) continue;
        const neighbor = { x: x + dx, y: y + dy };
        if (isValidPosition(neighbor, board)) neighbors.push(neighbor);
      }
    }
  }
  return neighbors;
}

function getMarker(position: Position, board: BoardState): number | undefined {
  const posKey = positionToString(position);
  const marker = board.markers.get(posKey);
  return marker?.player;
}

function isCollapsedSpace(position: Position, board: BoardState): boolean {
  const posKey = positionToString(position);
  return board.collapsedSpaces.has(posKey);
}

function getStack(position: Position, board: BoardState): RingStack | undefined {
  const posKey = positionToString(position);
  return board.stacks.get(posKey);
}

export function referenceNeighbors(
  position: Position,
  adjacencyType: string,
  board: BoardState
): Position[] {
  return getNeighbors(position, adjacencyType, board);
}

export function referenceValidPositions(board: BoardState): string[] {
  return [...generateValidPositions(board)];
}
