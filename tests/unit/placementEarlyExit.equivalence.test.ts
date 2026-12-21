/**
 * hasAnyPlacementOption (early exit) must agree with the full enumerator on
 * every state of every recorded differential game, for every player, and
 * isValidPosition must agree with the pre-change reference with the debug
 * flag on and off.
 */
import { games } from '../utils/differentialRecords';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import {
  enumeratePlacementOptions,
  enumeratePlacementPositions,
  hasAnyPlacementOption,
} from '../../src/shared/engine/aggregates/PlacementAggregate';
import { hasGlobalPlacementAction } from '../../src/shared/engine/globalActions';
import { isValidPosition } from '../../src/shared/engine/validators/utils';
import { BOARD_CONFIGS } from '../../src/shared/types/game';
import {
  addCollapsedSpace,
  addMarker,
  addStack,
  createTestBoard,
  createTestGameState,
  createTestPlayer,
  pos,
} from '../utils/fixtures';
import type { BoardType, GameState, Position } from '../../src/shared/types/game';

const FULL = process.env.PLACEMENT_EQUIV_FULL === '1';
// Every state of every game is visited and, for every player, the early exit
// hasAnyPlacementOption is compared with hasGlobalPlacementAction (cheap when
// the answer is true). The full enumerators (the expensive part) are compared
// with it in these (state, player) pairs:
//   - everything in the square8 and hex8 games, and everything when
//     PLACEMENT_EQUIV_FULL=1;
//   - on square19 and hexagonal games: the first and last state, every pair
//     where the early exit answers false (including a player holding rings
//     that cannot be placed, the paths the early exit short-cuts), every pair
//     of the player to move in the ring_placement phase, and every
//     SAMPLE_EVERY-th state.
// A wrong early exit that answers false is therefore caught in every state;
// one that answers true is caught wherever the full enumerator also runs.
const SAMPLE_EVERY = 25;
const isSmallBoard = (board: string) => board === 'square8' || board === 'hex8';

interface Tally {
  states: number;
  pairs: number;
  fullPairs: number;
  placementTrue: number;
  placementFalse: number;
}

function checkState(
  state: GameState,
  label: string,
  tally: Tally,
  everyPair: boolean,
  moveIndex: number,
  lastIndex: number
): void {
  tally.states++;
  const sampled = moveIndex === 0 || moveIndex === lastIndex || moveIndex % SAMPLE_EVERY === 0;
  for (const p of state.players) {
    const fast = hasAnyPlacementOption(state, p.playerNumber);
    if (hasGlobalPlacementAction(state, p.playerNumber) !== fast) {
      throw new Error(`global placement mismatch ${label} player ${p.playerNumber}: fast=${fast}`);
    }
    tally.pairs++;
    if (fast) tally.placementTrue++;
    else tally.placementFalse++;
    const placing =
      state.currentPhase === 'ring_placement' && p.playerNumber === state.currentPlayer;
    if (!(everyPair || sampled || !fast || placing)) continue;
    const full = enumeratePlacementOptions(state, p.playerNumber).length > 0;
    if (fast !== full) {
      throw new Error(`placement mismatch ${label} player ${p.playerNumber}: full=${full}`);
    }
    if (enumeratePlacementPositions(state, p.playerNumber).length > 0 !== full) {
      throw new Error(`enumerator inconsistent ${label}`);
    }
    tally.fullPairs++;
  }
}

describe('hasAnyPlacementOption equals enumerate...().length > 0', () => {
  it.each(games.map((g) => [`${g.board} ${g.players}p seed ${g.seed}`, g] as const))(
    '%s: early exit agrees with the full enumerator, both outcomes covered',
    async (name, game) => {
      // The tally is local to this game, so the thresholds below cannot pass
      // or fail because of test order or test selection.
      const tally: Tally = {
        states: 0,
        pairs: 0,
        fullPairs: 0,
        placementTrue: 0,
        placementFalse: 0,
      };
      const everyPair = FULL || isSmallBoard(game.board);
      const last = game.moves.length;
      const engine = new CanonicalReplayEngine({
        strictReplay: true,
        gameId: `early-exit-${game.seed}`,
        boardType: game.board as BoardType,
        numPlayers: game.players,
      });
      checkState(engine.getState(), `${name} initial`, tally, everyPair, 0, last);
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
        checkState(engine.getState(), `${name} move ${i + 1}`, tally, everyPair, i + 1, last);
      }
      // Every state was visited, and the full enumerators ran on at least
      // the first, the last and every SAMPLE_EVERY-th state (all of them in
      // full mode and on the small boards), times the number of players.
      expect(tally.states).toBe(game.moves.length + 1);
      expect(tally.pairs).toBe(tally.states * game.players);
      const minFull = everyPair
        ? tally.pairs
        : (2 + Math.floor(game.moves.length / SAMPLE_EVERY)) * game.players;
      expect(tally.fullPairs).toBeGreaterThanOrEqual(minFull);
      expect(tally.placementTrue).toBeGreaterThan(0);
      // Placement is never blocked in the square8 4-player game, so it has no
      // "without" pairs; every other game must show both outcomes.
      if (!(game.board === 'square8' && game.players === 4)) {
        expect(tally.placementFalse).toBeGreaterThan(0);
      }
      // eslint-disable-next-line no-console
      console.log(
        `placementEarlyExit ${name}: ${tally.states} states, ${tally.pairs} pairs, ` +
          `${tally.fullPairs} with the full enumerators; ${tally.placementTrue} with a ` +
          `placement, ${tally.placementFalse} without`
      );
    },
    1_800_000
  );
});

/** Pre-change implementation, verbatim apart from the logging. */
function referenceIsValidPosition(pos: Position, boardType: BoardType, boardSize: number): boolean {
  if (boardType === 'hexagonal' || boardType === 'hex8') {
    const radius = (boardSize - 1) / 2;
    const q = pos.x;
    const r = pos.y;
    const s = pos.z ?? -q - r;
    const sum = q + r + s;
    return Math.abs(q) <= radius && Math.abs(r) <= radius && Math.abs(s) <= radius && sum === 0;
  }
  return pos.x >= 0 && pos.x < boardSize && pos.y >= 0 && pos.y < boardSize;
}

describe('isValidPosition with RINGRIFT_DEBUG_VALIDATION on and off', () => {
  const saved = process.env.RINGRIFT_DEBUG_VALIDATION;
  afterEach(() => {
    if (saved === undefined) delete process.env.RINGRIFT_DEBUG_VALIDATION;
    else process.env.RINGRIFT_DEBUG_VALIDATION = saved;
  });

  const boardTypes = Object.keys(BOARD_CONFIGS) as BoardType[];

  it.each(boardTypes)('%s agrees with the reference on all positions incl. outside', (bt) => {
    const size = BOARD_CONFIGS[bt].size;
    const odd = [0.3, -0.3, 0.5, 1e-9];
    let compared = 0;
    // Collect disagreements and assert once: one jest expect per candidate
    // (about 1.1M for hexagonal) dominated the run time.
    const mismatches: string[] = [];
    for (const flag of [undefined, '1', 'true', '0']) {
      if (flag === undefined) delete process.env.RINGRIFT_DEBUG_VALIDATION;
      else process.env.RINGRIFT_DEBUG_VALIDATION = flag;
      const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
      const log = jest.spyOn(console, 'log').mockImplementation(() => {});
      const dbg = jest.spyOn(console, 'debug').mockImplementation(() => {});
      try {
        for (let x = -size - 1; x <= size + 1; x++) {
          for (let y = -size - 1; y <= size + 1; y++) {
            const cands: Position[] = [{ x, y }];
            for (let z = -2 * size; z <= 2 * size; z += 1) cands.push({ x, y, z });
            if (x === 0 && y === 0)
              for (const o of odd) cands.push({ x, y, z: o }, { x, y, z: -o });
            if (x === 1) for (const o of odd) cands.push({ x, y, z: -x - y + o });
            for (const pos of cands) {
              const actual = isValidPosition(pos, bt, size);
              const expected = referenceIsValidPosition(pos, bt, size);
              if (actual !== expected && mismatches.length < 10) {
                mismatches.push(
                  `flag=${flag} pos=${JSON.stringify(pos)} actual=${actual} expected=${expected}`
                );
              }
              compared++;
            }
          }
        }
      } finally {
        warn.mockRestore();
        log.mockRestore();
        dbg.mockRestore();
      }
    }
    expect(mismatches).toEqual([]);
    expect(compared).toBeGreaterThan(1000);
  });

  it('reads the flag at call time (no import-time caching)', () => {
    // Fractional third coordinate whose sum rounds to zero: lenient != strict.
    const pos: Position = { x: 0, y: 0, z: 0.3 };
    const out: string[] = [];
    const spies = (['warn', 'log', 'debug', 'info'] as const).map((m) =>
      jest.spyOn(console, m).mockImplementation((...a: unknown[]) => void out.push(String(a[0])))
    );
    try {
      delete process.env.RINGRIFT_DEBUG_VALIDATION;
      expect(isValidPosition(pos, 'hex8', 9)).toBe(false);
      const quiet = out.length;
      process.env.RINGRIFT_DEBUG_VALIDATION = '1';
      expect(isValidPosition(pos, 'hex8', 9)).toBe(false);
      expect(out.length).toBeGreaterThan(quiet);
    } finally {
      spies.forEach((s) => s.mockRestore());
    }
  });
});

// Branches the 12 recorded games never reach (found by mutation: each case below fails if the
// stack-cell cap, the final "no legal cell" answer or the own-colour cap is changed).
describe('hasAnyPlacementOption hand-built edge states', () => {
  function collapseAllExcept(board: ReturnType<typeof createTestBoard>, keep: string[]): void {
    for (let x = 0; x < 8; x++)
      for (let y = 0; y < 8; y++)
        if (!keep.includes(`${x},${y}`)) addCollapsedSpace(board, pos(x, y), 2);
  }
  function answers(state: GameState, player: number): [boolean, boolean, boolean] {
    return [
      hasAnyPlacementOption(state, player),
      enumeratePlacementOptions(state, player).length > 0,
      hasGlobalPlacementAction(state, player),
    ];
  }

  it('only an own stack cell is placeable: true', () => {
    const board = createTestBoard('square8');
    collapseAllExcept(board, ['0,0', '1,0', '2,0']);
    addStack(board, pos(0, 0), 1, 1);
    addMarker(board, pos(1, 0), 2);
    addMarker(board, pos(2, 0), 2);
    const state = createTestGameState({
      board,
      players: [createTestPlayer(1, { ringsInHand: 5 }), createTestPlayer(2, { ringsInHand: 5 })],
      currentPlayer: 1,
      currentPhase: 'ring_placement',
    });
    expect(answers(state, 1)).toEqual([true, true, true]);
  });

  it('rings in hand and under the cap but no legal cell: false', () => {
    const board = createTestBoard('square8');
    collapseAllExcept(board, ['0,0']);
    const state = createTestGameState({
      board,
      players: [createTestPlayer(1, { ringsInHand: 18 }), createTestPlayer(2, { ringsInHand: 18 })],
      currentPlayer: 1,
      currentPhase: 'ring_placement',
    });
    expect(answers(state, 1)).toEqual([false, false, false]);
  });

  it('own-colour cap reached while a ring remains in hand: false', () => {
    const board = createTestBoard('square8');
    addStack(board, pos(3, 3), 1, 1);
    const state = createTestGameState({
      board,
      players: [createTestPlayer(1, { ringsInHand: 1 }), createTestPlayer(2, { ringsInHand: 1 })],
      currentPlayer: 1,
      currentPhase: 'ring_placement',
      rulesOptions: { ringsPerPlayer: 1 },
    });
    expect(answers(state, 1)).toEqual([false, false, false]);
  });
});
