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
import type { BoardType, GameState, Position } from '../../src/shared/types/game';

let statesChecked = 0;
let placementTrue = 0;
let placementFalse = 0;

function checkState(state: GameState, label: string): void {
  for (const p of state.players) {
    const full = enumeratePlacementOptions(state, p.playerNumber).length > 0;
    const fast = hasAnyPlacementOption(state, p.playerNumber);
    if (fast !== full || hasGlobalPlacementAction(state, p.playerNumber) !== full) {
      throw new Error(`placement mismatch ${label} player ${p.playerNumber}: full=${full}`);
    }
    if (enumeratePlacementPositions(state, p.playerNumber).length > 0 !== full) {
      throw new Error(`enumerator inconsistent ${label}`);
    }
    statesChecked++;
    if (full) placementTrue++;
    else placementFalse++;
  }
}

describe('hasAnyPlacementOption equals enumerate...().length > 0', () => {
  it('checked more than 10,000 (state, player) pairs, covering both outcomes', async () => {
    // Counters are local to this test, so the thresholds below cannot pass
    // or fail because of test order or test selection.
    statesChecked = 0;
    placementTrue = 0;
    placementFalse = 0;
    for (const game of games) {
      const engine = new CanonicalReplayEngine({
        strictReplay: true,
        gameId: `early-exit-${game.seed}`,
        boardType: game.board as BoardType,
        numPlayers: game.players,
      });
      const name = `${game.board} ${game.players}p seed ${game.seed}`;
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
    expect(statesChecked).toBeGreaterThan(10_000);
    expect(placementTrue).toBeGreaterThan(0);
    expect(placementFalse).toBeGreaterThan(0);
  }, 1_800_000);

  afterAll(() => {
    // eslint-disable-next-line no-console
    console.log(
      `placementEarlyExit: ${statesChecked} (state, player) pairs checked; ` +
        `${placementTrue} with a placement, ${placementFalse} without`
    );
  });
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
              expect(isValidPosition(pos, bt, size)).toBe(referenceIsValidPosition(pos, bt, size));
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
