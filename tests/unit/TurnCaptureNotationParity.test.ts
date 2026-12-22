import { advanceTurnAndPhase, TurnLogicDelegates } from '../../src/shared/engine/turnLogic';
import {
  hasAnyMovementForPlayer,
  hasAnyCaptureForPlayer,
  hasAnyPlacementForPlayer,
  createDefaultTurnLogicDelegates,
} from '../../src/shared/engine/turnDelegateHelpers';
import { enumerateCaptureMoves } from '../../src/shared/engine/captureLogic';
import { formatPosition } from '../../src/shared/engine/notation';
import { buildGameEndExplanation } from '../../src/shared/engine/gameEndExplanation';
import type { BoardState, BoardType, GameState, Position } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';

function makeState(boardType: BoardType = 'hex8', numPlayers = 2): GameState {
  const size =
    boardType === 'square19' ? 19 : boardType === 'hexagonal' ? 25 : boardType === 'hex8' ? 9 : 8;
  const board: BoardState = {
    type: boardType,
    size,
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    formedLines: [],
    territories: new Map(),
    eliminatedRings: Object.fromEntries(Array.from({ length: numPlayers }, (_, i) => [i + 1, 0])),
  };
  const players = Array.from({ length: numPlayers }, (_, idx) => ({
    id: `p${idx + 1}`,
    username: `P${idx + 1}`,
    type: 'human' as const,
    playerNumber: idx + 1,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 5,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
  return {
    id: 'test-w20',
    boardType,
    board,
    players,
    currentPhase: 'territory_processing',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(0),
    lastMoveAt: new Date(0),
    isRated: false,
    maxPlayers: numPlayers,
    totalRingsInPlay: numPlayers * 5,
    totalRingsEliminated: 0,
    victoryThreshold: 18,
    territoryVictoryThreshold: 31,
  } as unknown as GameState;
}

describe('Wave 20 turnLogic, turnDelegateHelpers, captureLogic, notation & gameEndExplanation parity', () => {
  it('turnLogic: triggers forced elimination for the first non-eliminated player after skipping a permanently eliminated player in 3p', () => {
    const state = makeState('square8', 3);
    state.currentPhase = 'territory_processing';
    state.currentPlayer = 1;
    state.players[1].ringsInHand = 0; // P2 permanently eliminated
    state.players[2].ringsInHand = 0; // P3 has a trapped stack and no legal actions

    const applyForcedElimination = jest.fn((s: GameState) => ({
      ...s,
      currentPhase: 'movement' as const,
    }));

    const delegates: TurnLogicDelegates = {
      getPlayerStacks: (_s, p) => (p === 3 ? [{ position: { x: 0, y: 0 }, stackHeight: 1 }] : []),
      hasAnyPlacement: () => false,
      hasAnyMovement: () => false,
      hasAnyCapture: () => false,
      applyForcedElimination,
      getNextPlayerNumber: (_s, cur) => (cur % 3) + 1,
      playerHasAnyRings: (_s, p) => p !== 2,
    };

    const res = advanceTurnAndPhase(
      state,
      { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined },
      delegates
    );

    // Must skip eliminated P2 AND trigger forced elimination for trapped P3!
    expect(applyForcedElimination).toHaveBeenCalledTimes(1);
    expect(applyForcedElimination).toHaveBeenCalledWith(expect.any(Object), 3);
    expect(res.nextState.currentPlayer).toBe(3);
    expect(res.nextState.currentPhase).toBe('movement');
  });

  it('turnDelegateHelpers: matches 2D/3D hex mustMoveFromStackKey in hasAnyMovementForPlayer and hasAnyCaptureForPlayer', () => {
    const state = makeState('hex8', 2);
    // Stack stored canonically at 3D (1,0,-1) with P2 target at (2,0,-2) and empty landing at (3,0,-3)
    state.board.stacks.set('1,0,-1', {
      position: { x: 1, y: 0, z: -1 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    state.board.stacks.set('2,0,-2', {
      position: { x: 2, y: 0, z: -2 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });

    // PerTurnState carries 2D hex key "1,0" (same cell as "1,0,-1")
    const turn2D = { hasPlacedThisTurn: true, mustMoveFromStackKey: '1,0' };
    expect(hasAnyMovementForPlayer(state, 1, turn2D)).toBe(true);
    expect(hasAnyCaptureForPlayer(state, 1, turn2D)).toBe(true);
  });

  it('turnDelegateHelpers: createDefaultTurnLogicDelegates.getPlayerStacks ignores empty 0-height stacks', () => {
    const state = makeState('square8', 2);
    state.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [],
      stackHeight: 0,
      capHeight: 0,
      controllingPlayer: 1,
    });
    const delegates = createDefaultTurnLogicDelegates({
      getNextPlayerNumber: (_s, c) => (c % 2) + 1,
      applyForcedElimination: (s) => s,
    });

    expect(delegates.getPlayerStacks(state, 1)).toEqual([]);

    // Also verify hasAnyPlacementForPlayer works on hex8 without checking off-board corners
    const hexState = makeState('hex8', 2);
    expect(hasAnyPlacementForPlayer(hexState, 1)).toBe(true);
  });

  it('captureLogic: enumerateCaptureMoves resolves 2D hex `from` position against 3D-keyed board adapters', () => {
    const stacks = new Map<
      string,
      { controllingPlayer: number; capHeight: number; stackHeight: number }
    >([
      ['1,0,-1', { controllingPlayer: 1, capHeight: 2, stackHeight: 2 }],
      ['2,0,-2', { controllingPlayer: 2, capHeight: 1, stackHeight: 1 }],
    ]);

    const radius = 4;
    const adapters = {
      isValidPosition: (p: Position) => {
        const z = p.z ?? -p.x - p.y;
        return (
          Math.abs(p.x) <= radius &&
          Math.abs(p.y) <= radius &&
          Math.abs(z) <= radius &&
          p.x + p.y + z === 0
        );
      },
      isCollapsedSpace: () => false,
      getStackAt: (p: Position) => stacks.get(positionToString(p)),
      getMarkerOwner: () => undefined,
    };

    // Call with 2D hex position { x: 1, y: 0 } (missing z)
    const moves = enumerateCaptureMoves('hex8', { x: 1, y: 0 }, 1, adapters, 1);
    expect(moves.length).toBeGreaterThan(0);
    expect(moves[0].captureTarget).toEqual({ x: 2, y: 0, z: -2 });
  });

  it('notation: formatPosition respects boardSizeOverride on hex boards and falls back safely for unknown boardType', () => {
    // hex8 default size=9 (radius=4) -> center (0,0,0) is e5; with boardSizeOverride=5 (radius=2) -> c3
    expect(formatPosition({ x: 0, y: 0, z: 0 }, { boardType: 'hex8', boardSizeOverride: 5 })).toBe(
      'c3'
    );

    // Unknown boardType must not throw TypeError; should fall back to tuple notation
    expect(
      formatPosition({ x: 1, y: 2 }, { boardType: 'unknown_board' as unknown as BoardType })
    ).toBe('(1,2,-3)');
  });

  it('gameEndExplanation: includes primaryReasonCode in telemetry.weirdStateReasonCodes even when reasonCodes is empty', () => {
    const explanation = buildGameEndExplanation({
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'P1',
      outcomeType: 'last_player_standing',
      victoryReasonCode: 'victory_last_player_standing',
      weirdStateContext: {
        reasonCodes: [],
        primaryReasonCode: 'ANM_MOVEMENT_FE_BLOCKED',
      },
      uxCopy: { shortSummaryKey: 'game_end.lps.short' },
    });

    expect(explanation.telemetry?.weirdStateReasonCodes).toEqual(['ANM_MOVEMENT_FE_BLOCKED']);
  });
});
