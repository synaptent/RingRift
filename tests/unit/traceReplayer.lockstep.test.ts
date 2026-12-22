import type { GameState, Move } from '../../src/shared/types/game';
import {
  findFirstMismatchIndex,
  type EngineAdapter,
  type EngineHandle,
} from '../utils/traceReplayer';

/**
 * Lockstep trace comparison, tested with tiny fake adapters. The "state" is
 * only a counter carried in totalRingsInPlay; everything else comes from a
 * minimal GameState so snapshotFromGameState works.
 */

function makeState(counter: number): GameState {
  return {
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'ring_placement',
    gameStatus: 'active',
    totalRingsInPlay: counter,
    totalRingsEliminated: 0,
    players: [],
    board: { stacks: new Map(), markers: new Map(), collapsedSpaces: new Map() },
  } as unknown as GameState;
}

function makeMoves(n: number): Move[] {
  return Array.from({ length: n }, (_, i) => ({ type: 'place_ring', moveNumber: i + 1 }) as Move);
}

/** Counter engine: +1 per move; `override(i)` may replace the value after move i (0-based). */
function fakeAdapter(
  name: string,
  opts: {
    override?: (i: number) => number | undefined;
    reject?: (i: number) => 'throw' | 'false' | undefined;
  } = {}
): EngineAdapter {
  return {
    name,
    create(): EngineHandle {
      let counter = 0;
      let i = 0;
      return {
        getState: () => makeState(counter),
        applyCanonicalMove: () => {
          const idx = i++;
          const r = opts.reject?.(idx);
          if (r === 'throw') throw new Error('fake rejection');
          if (r === 'false') return false;
          counter = opts.override?.(idx) ?? counter + 1;
          return true;
        },
      };
    },
  };
}

describe('findFirstMismatchIndex (lockstep)', () => {
  const moves = makeMoves(66);
  const initial = makeState(0);

  it('compares the initial state and every post-move snapshot when all equal', async () => {
    const r = await findFirstMismatchIndex(fakeAdapter('a'), fakeAdapter('b'), initial, moves);
    expect(r.allEqual).toBe(true);
    expect(r.firstMismatchIndex).toBe(66);
    expect(r.snapshotsCompared).toBe(67);
  });

  it('finds a transient divergence at step 11 that is corrected by step 12', async () => {
    // After move index 10 (11 moves applied) the sandbox is off by 100; the
    // next move restores the expected counter (12).
    const sandbox = fakeAdapter('b', {
      override: (i) => (i === 10 ? 111 : i === 11 ? 12 : undefined),
    });
    const r = await findFirstMismatchIndex(fakeAdapter('a'), sandbox, initial, moves);
    expect(r.allEqual).toBe(false);
    expect(r.firstMismatchIndex).toBe(11);
  });

  it('throws naming the move and side when both sides reject the same move', async () => {
    const reject = (i: number) => (i === 20 ? ('throw' as const) : undefined);
    await expect(
      findFirstMismatchIndex(
        fakeAdapter('a', { reject }),
        fakeAdapter('b', { reject }),
        initial,
        moves
      )
    ).rejects.toThrow(/a rejected move 20/);
  });

  it('throws when only the second side rejects, or rejects by returning false', async () => {
    await expect(
      findFirstMismatchIndex(
        fakeAdapter('a'),
        fakeAdapter('b', { reject: (i) => (i === 3 ? 'false' : undefined) }),
        initial,
        moves
      )
    ).rejects.toThrow(/b rejected move 3/);
  });

  it('reports a divergence at the initial state as index 0', async () => {
    const r = await findFirstMismatchIndex(
      fakeAdapter('a'),
      {
        name: 'b',
        create: () => ({ getState: () => makeState(5), applyCanonicalMove: () => true }),
      },
      initial,
      moves
    );
    expect(r.allEqual).toBe(false);
    expect(r.firstMismatchIndex).toBe(0);
  });
});
