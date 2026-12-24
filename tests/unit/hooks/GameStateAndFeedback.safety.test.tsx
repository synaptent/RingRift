/**
 * Safety & correctness regression tests for useGameState and useInvalidMoveFeedback.
 */

import { renderHook, act } from '@testing-library/react';
import { useHUDViewModel, useEventLogViewModel } from '../../../src/client/hooks/useGameState';
import {
  useInvalidMoveFeedback,
  analyzeInvalidMove,
} from '../../../src/client/hooks/useInvalidMoveFeedback';
import * as gameViewModels from '../../../src/client/adapters/gameViewModels';
import type { GameState } from '../../../src/shared/types/game';
import { createTestGameState } from '../../utils/fixtures';

let mockGameContext: Record<string, unknown>;

jest.mock('../../../src/client/contexts/GameContext', () => ({
  useGame: () => mockGameContext,
}));

jest.mock('../../../src/client/contexts/AccessibilityContext', () => ({
  useAccessibility: () => ({ colorVisionMode: 'normal' }),
}));

jest.mock('../../../src/client/adapters/gameViewModels', () => ({
  toHUDViewModel: jest.fn((_gs, opts) => ({ isSpectator: opts?.isSpectator })),
  toBoardViewModel: jest.fn(() => ({})),
  toEventLogViewModel: jest.fn(() => ({ entries: [] })),
  toVictoryViewModel: jest.fn(() => ({})),
}));

jest.mock('react-hot-toast', () => ({
  toast: { error: jest.fn() },
}));

describe('useGameState safety & memoization invariants', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    const gs = createTestGameState({ currentPlayer: 1 });
    mockGameContext = {
      gameId: gs.id,
      gameState: gs,
      validMoves: [],
      victoryState: null,
      connectionStatus: 'connected',
      lastHeartbeatAt: 1000,
    };
  });

  it('derives isSpectator from currentUserId instead of hardcoding false', () => {
    // player-1 is seated -> NOT a spectator
    const { result: playerResult } = renderHook(() =>
      useHUDViewModel({ currentUserId: 'player-1' })
    );
    expect((playerResult.current as unknown as { isSpectator: boolean })?.isSpectator).toBe(false);

    // viewer-99 is NOT in gameState.players -> IS a spectator
    const { result: spectatorResult } = renderHook(() =>
      useHUDViewModel({ currentUserId: 'viewer-99' })
    );
    expect((spectatorResult.current as unknown as { isSpectator: boolean })?.isSpectator).toBe(
      true
    );
  });

  it('keeps useEventLogViewModel memoized when systemEvents option is omitted', () => {
    const spy = gameViewModels.toEventLogViewModel as jest.Mock;
    const { rerender } = renderHook(() => useEventLogViewModel());
    expect(spy).toHaveBeenCalledTimes(1);

    // Re-rendering without changing inputs should NOT recompute the view model
    rerender();
    expect(spy).toHaveBeenCalledTimes(1);
  });
});

describe('useInvalidMoveFeedback safety invariants', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    jest.clearAllMocks();
  });

  afterEach(() => {
    jest.clearAllTimers();
    jest.useRealTimers();
  });

  it('skips no-destination moves (e.g. skip_placement) cleanly without positionToString warnings', () => {
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const gs: GameState = {
        ...createTestGameState({ currentPlayer: 1 }),
        currentPhase: 'ring_placement',
        gameStatus: 'active',
      };

      const reason = analyzeInvalidMove(
        gs,
        { x: 0, y: 0 },
        {
          validMoves: [{ to: undefined }],
        }
      );

      expect(reason).toBe('invalid_placement_position');
      expect(warnSpy).not.toHaveBeenCalled();
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('returns must_move_forced_stack when clicking another cell while mustMoveFrom is set and no stack is selected yet', () => {
    const gs: GameState = {
      ...createTestGameState({ currentPlayer: 1 }),
      currentPhase: 'movement',
      gameStatus: 'active',
    };

    const reason = analyzeInvalidMove(
      gs,
      { x: 5, y: 5 },
      {
        mustMoveFrom: { x: 2, y: 2 },
        selectedPosition: null,
        validMoves: [],
      }
    );

    expect(reason).toBe('must_move_forced_stack');
  });

  it('cancels the shake and message timeouts on unmount so no dangling timers remain', () => {
    const { result, unmount } = renderHook(() =>
      useInvalidMoveFeedback({ shakeDurationMs: 500, showToast: false })
    );

    act(() => {
      result.current.triggerInvalidMove({ x: 1, y: 1 }, 'out_of_range');
    });
    // One for the shake and one for the message.
    expect(jest.getTimerCount()).toBe(2);

    unmount();
    expect(jest.getTimerCount()).toBe(0);
  });
});
