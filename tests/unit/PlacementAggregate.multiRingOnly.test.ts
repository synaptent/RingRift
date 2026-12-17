import type { GameState, Player, Position, TimeControl } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { hasAnyPlacementForPlayer } from '../../src/shared/engine/turnDelegateHelpers';
import {
  enumeratePlacementOptions,
  enumeratePlacementPositions,
  validatePlacementOnBoard,
} from '../../src/shared/engine/aggregates/PlacementAggregate';
import {
  getValidMoves,
  validateMove,
} from '../../src/shared/engine/orchestration/turnOrchestrator';

/**
 * A cell where only a 2- or 3-ring placement is legal (one ring would be a
 * dead stack; two can capture the neighbouring cap-2 stack) must be listed.
 * The enumeration used to try 1 ring only, so hosts offered no placement
 * there and last-player-standing could count the player as unable to place.
 *
 * Square8, P1 to place. Corner (0,0): east is P2's [2,2] at (1,0) with (2,0)
 * empty beyond it; south (0,1) and south-east (1,1) are collapsed.
 */
const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
const CORNER: Position = { x: 0, y: 0 };

function makeState(): GameState {
  const players = [1, 2].map((n) => ({
    id: `p${n}`,
    username: `P${n}`,
    type: 'human',
    playerNumber: n,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 10,
    eliminatedRings: 0,
    territorySpaces: 0,
  })) as Player[];
  const state = createInitialGameState('multi-ring-only', 'square8', players, timeControl, false);
  state.board.stacks.set(positionToString({ x: 1, y: 0 }), {
    position: { x: 1, y: 0 },
    rings: [2, 2],
    stackHeight: 2,
    capHeight: 2,
    controllingPlayer: 2,
  } as never);
  for (const p of [
    { x: 0, y: 1 },
    { x: 1, y: 1 },
  ]) {
    state.board.collapsedSpaces.set(positionToString(p), 2 as never);
  }
  state.currentPlayer = 1;
  state.currentPhase = 'ring_placement';
  state.gameStatus = 'active';
  return state;
}

describe('placement where only 2-3 rings are legal', () => {
  it('the position really needs two rings', () => {
    const state = makeState();
    const ctx = {
      boardType: 'square8' as const,
      player: 1,
      ringsInHand: 10,
      ringsPerPlayerCap: 18,
    };
    expect(validatePlacementOnBoard(state.board, CORNER, 1, ctx).valid).toBe(false);
    expect(validatePlacementOnBoard(state.board, CORNER, 2, ctx).valid).toBe(true);
  });

  it('is listed, with its smallest legal count', () => {
    const state = makeState();
    const key = positionToString(CORNER);
    expect(enumeratePlacementPositions(state, 1).map(positionToString)).toContain(key);
    const option = enumeratePlacementOptions(state, 1).find(
      (o) => positionToString(o.position) === key
    );
    expect(option?.minCount).toBe(2);
  });

  it('getValidMoves offers it as a legal move', () => {
    const state = makeState();
    const move = getValidMoves(state).find(
      (m) => m.type === 'place_ring' && m.to && positionToString(m.to) === positionToString(CORNER)
    );
    expect(move).toBeDefined();
    expect(move?.placementCount).toBe(2);
    expect(validateMove(state, move!).valid).toBe(true);
  });
});

describe('hasAnyPlacementForPlayer with only a 2-ring placement', () => {
  it('counts the player as able to place', () => {
    const state = makeState();
    // Collapse every other cell except the capture's landing cell.
    for (let x = 0; x < 8; x++) {
      for (let y = 0; y < 8; y++) {
        const key = positionToString({ x, y });
        if (key === positionToString(CORNER) || state.board.stacks.has(key)) continue;
        if (x === 2 && y === 0) continue; // the capture's landing cell
        state.board.collapsedSpaces.set(key, 2 as never);
      }
    }
    // Every placement left needs two or more rings.
    const options = enumeratePlacementOptions(state, 1);
    expect(options.length).toBeGreaterThan(0);
    expect(options.every((o) => o.minCount >= 2)).toBe(true);
    expect(hasAnyPlacementForPlayer(state, 1)).toBe(true);
  });
});

it.each(['square8', 'hex8'] as const)(
  'offers exactly the independently validated counts at every %s cell',
  (boardType) => {
    const state = makeState();
    const s =
      boardType === 'square8'
        ? state
        : createInitialGameState('hex-corner', boardType, state.players, timeControl, false);
    s.gameStatus = 'active';
    const options = getValidMoves(s).filter((m) => m.type === 'place_ring');
    const expected: string[] = [];
    for (let x = boardType === 'square8' ? 0 : -4; x <= (boardType === 'square8' ? 7 : 4); x++) {
      for (let y = boardType === 'square8' ? 0 : -4; y <= (boardType === 'square8' ? 7 : 4); y++) {
        if (boardType === 'hex8' && Math.abs(x + y) > 4) continue;
        const position = boardType === 'hex8' ? { x, y, z: -x - y } : { x, y };
        for (const count of [1, 2, 3]) {
          if (
            validatePlacementOnBoard(s.board, position, count, {
              boardType,
              player: 1,
              ringsInHand: 10,
              ringsPerPlayerCap: 18,
            }).valid
          ) {
            expected.push(positionToString(position) + '/' + count);
          }
        }
      }
    }
    expect(
      options.map((m) => positionToString(m.to) + '/' + (m.placementCount ?? 1)).sort()
    ).toEqual(expected.sort());
    expect(new Set(options.map((m) => m.id)).size).toBe(options.length);
    for (const m of options) expect(validateMove(s, m).valid).toBe(true);
  }
);

it('never invents a legal count when supply is short, and rejects fractional counts', () => {
  const state = makeState();
  state.players[0].ringsInHand = 1;
  expect(
    getValidMoves(state).some((m) => m.type === 'place_ring' && positionToString(m.to) === '0,0')
  ).toBe(false);
  for (const n of [0.5, 1.5, NaN])
    expect(
      validatePlacementOnBoard(state.board, { x: 3, y: 3 }, n, {
        boardType: 'square8',
        player: 1,
        ringsInHand: 10,
        ringsPerPlayerCap: 18,
      }).valid
    ).toBe(false);
});
