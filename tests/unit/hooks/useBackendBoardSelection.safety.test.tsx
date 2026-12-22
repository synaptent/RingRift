/**
 * Safety & correctness regression tests for:
 * - src/client/hooks/useBackendBoardSelection.ts
 *
 * @jest-environment jsdom
 */

import { renderHook } from '@testing-library/react';
import { useBackendBoardSelection } from '../../../src/client/hooks/useBackendBoardSelection';
import type { GameState, Move, MoveType, Position } from '../../../src/shared/types/game';

function makeMove(type: MoveType, player: number, to: Position, from?: Position): Move {
  return {
    id: `m-${type}-${player}-${to.x}-${to.y}`,
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: 1,
    type,
    player,
    to,
    from,
  } as Move;
}

function makeState(overrides: Partial<GameState> = {}): GameState {
  return {
    id: 'test-game',
    boardType: 'hex8',
    currentPlayer: 1,
    currentPhase: 'movement',
    players: [
      { playerNumber: 1, type: 'human' as const },
      { playerNumber: 2, type: 'human' as const },
    ],
    board: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 9,
      type: 'hex8' as const,
    },
    moveHistory: [],
    gameStatus: 'active' as const,
    ...overrides,
  } as GameState;
}

describe('useBackendBoardSelection safety regressions', () => {
  it('preserves hex z-coordinate on mustMoveFromStackKey and auto-highlights hex landings', () => {
    const hexOrigin: Position = { x: 1, y: -2, z: 1 };
    const hexLanding: Position = { x: 2, y: -2, z: 0 };
    const gameState = makeState({
      boardType: 'hex8',
      currentPhase: 'movement',
      mustMoveFromStackKey: '1,-2,1',
    });
    const validMoves = [makeMove('move_stack', 1, hexLanding, hexOrigin)];

    const { result } = renderHook(() => useBackendBoardSelection(gameState, validMoves));

    expect(result.current.mustMoveFrom).toEqual(hexOrigin);
    expect(result.current.selected).toEqual(hexOrigin);
    expect(result.current.validTargets).toEqual([hexLanding]);
  });

  it('rejects malformed mustMoveFromStackKey values and stops chainCapturePath at opening capture', () => {
    const malformedState = makeState({
      boardType: 'square8',
      currentPhase: 'movement',
      mustMoveFromStackKey: '1,',
    });
    const { result: malformedRes } = renderHook(() => useBackendBoardSelection(malformedState, []));
    expect(malformedRes.current.mustMoveFrom).toBeUndefined();

    // Two consecutive overtaking_capture moves from distinct chains by player 1
    const chainState = makeState({
      boardType: 'square8',
      currentPhase: 'chain_capture',
      currentPlayer: 1,
      moveHistory: [
        makeMove('overtaking_capture', 1, { x: 2, y: 0 }, { x: 0, y: 0 }),
        makeMove('overtaking_capture', 1, { x: 5, y: 5 }, { x: 3, y: 5 }),
        makeMove('continue_capture_segment', 1, { x: 7, y: 5 }, { x: 5, y: 5 }),
      ],
    });
    const { result: chainRes } = renderHook(() => useBackendBoardSelection(chainState, []));
    expect(chainRes.current.chainCapturePath).toEqual([
      { x: 3, y: 5 },
      { x: 5, y: 5 },
      { x: 7, y: 5 },
    ]);
  });
});
