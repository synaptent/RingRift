/**
 * @jest-environment jsdom
 */
import { renderHook, act } from '@testing-library/react';
import { useBackendTelemetry } from '../../src/client/hooks/useBackendTelemetry';
import type { GameState } from '../../src/shared/types/game';

jest.mock('../../src/client/utils/gameStateWeirdness', () => ({
  getWeirdStateBanner: jest.fn(() => ({ type: 'active-no-moves-movement' })),
}));

jest.mock('../../src/shared/engine/weirdStateReasons', () => ({
  isSurfaceableWeirdStateType: jest.fn((type) => type !== 'none'),
}));

jest.mock('../../src/client/utils/difficultyCalibrationTelemetry', () => ({
  sendDifficultyCalibrationEvent: jest.fn(),
  getDifficultyCalibrationSession: jest.fn(() => null),
  clearDifficultyCalibrationSession: jest.fn(),
}));

function makeState(id: string): GameState {
  return {
    id,
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'movement',
    players: [
      { playerNumber: 1, type: 'human' },
      { playerNumber: 2, type: 'human' },
    ],
    board: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 8,
      type: 'square8',
    },
    moveHistory: [],
    gameStatus: 'active',
  } as unknown as GameState;
}

describe('useBackendTelemetry game transition edge cases', () => {
  it('resets weirdStateResignReported and weird-state start timestamp when switching to a different game', () => {
    const nowSpy = jest.spyOn(Date, 'now');
    nowSpy.mockReturnValue(10_000);

    const { result, rerender } = renderHook(
      ({ state, gameId }) => useBackendTelemetry(state, null, gameId),
      {
        initialProps: { state: makeState('game-A'), gameId: 'game-A' },
      }
    );

    act(() => {
      result.current.markWeirdStateResignReported('active-no-moves-movement');
    });
    expect(result.current.weirdStateResignReported.has('active-no-moves-movement')).toBe(true);

    // Advance time and switch to game-B (still in the same weird state type)
    nowSpy.mockReturnValue(60_000);
    rerender({ state: makeState('game-B'), gameId: 'game-B' });

    expect(result.current.weirdStateResignReported.has('active-no-moves-movement')).toBe(false);
    expect(result.current.getWeirdStateContext()).toEqual({
      type: 'active-no-moves-movement',
      durationSeconds: 0,
    });

    nowSpy.mockRestore();
  });
});
