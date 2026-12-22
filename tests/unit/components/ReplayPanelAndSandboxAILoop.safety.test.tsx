/**
 * Safety & correctness regression tests for:
 * - src/client/components/ReplayPanel/ReplayPanel.tsx
 * - src/client/hooks/useSandboxAILoop.ts
 *
 * @jest-environment jsdom
 */

import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel/ReplayPanel';
import { useSandboxAILoop } from '../../../src/client/hooks/useSandboxAILoop';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';

const mockLoadGame = jest.fn();
const mockUnloadGame = jest.fn();
const mockStepForward = jest.fn();
const mockStepBackward = jest.fn();
const mockTogglePlay = jest.fn();
const mockJumpToStart = jest.fn();
const mockJumpToEnd = jest.fn();
const mockJumpToMove = jest.fn();
const mockSetSpeed = jest.fn();

let mockPlaybackState: Record<string, unknown> = {};

jest.mock('../../../src/client/hooks/useReplayService', () => ({
  useReplayServiceAvailable: () => ({ data: true, isLoading: false }),
  useGameList: () => ({
    data: { games: [], total: 0, hasMore: false },
    isLoading: false,
    error: null,
  }),
}));

jest.mock('../../../src/client/hooks/useReplayPlayback', () => ({
  useReplayPlayback: () => mockPlaybackState,
}));

jest.mock('../../../src/client/hooks/useReplayAnimation', () => ({
  useReplayAnimation: () => ({ pendingAnimation: null }),
}));

jest.mock('../../../src/client/contexts/AccessibilityContext', () => ({
  useAccessibility: () => ({ effectiveReducedMotion: true }),
}));

let mockSandboxEngine: ClientSandboxEngine | null = null;
const mockSetLastProgress = jest.fn();
const mockSetStallWarning = jest.fn();
const mockSetStateVersion = jest.fn();

jest.mock('../../../src/client/contexts/SandboxContext', () => ({
  useSandbox: () => ({
    sandboxEngine: mockSandboxEngine,
    setSandboxLastProgressAt: mockSetLastProgress,
    setSandboxStallWarning: mockSetStallWarning,
    setSandboxStateVersion: mockSetStateVersion,
  }),
}));

jest.mock('../../../src/client/utils/freezeDebugger', () => ({
  FreezeDebugger: {
    beforeAITurn: jest.fn(),
    afterAITurn: jest.fn(),
  },
}));

describe('ReplayPanel safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockPlaybackState = {
      gameId: 'g1',
      metadata: { gameId: 'g1-full-id-1234', boardType: 'square8', numPlayers: 2, winner: null },
      currentState: { id: 'g1' },
      currentMoveNumber: 1,
      totalMoves: 5,
      moves: [],
      isPlaying: false,
      playbackSpeed: 1,
      isLoading: false,
      error: null,
      canStepForward: true,
      canStepBackward: true,
      loadGame: mockLoadGame,
      unloadGame: mockUnloadGame,
      stepForward: mockStepForward,
      stepBackward: mockStepBackward,
      togglePlay: mockTogglePlay,
      jumpToStart: mockJumpToStart,
      jumpToEnd: mockJumpToEnd,
      jumpToMove: mockJumpToMove,
      setSpeed: mockSetSpeed,
      getCurrentMove: () => null,
    };
  });

  it('does not trigger Fork on Cmd+F/Ctrl+F or step on Alt+ArrowLeft, and ignores SELECT targets', () => {
    const onFork = jest.fn();
    render(<ReplayPanel defaultCollapsed={false} onForkFromPosition={onFork} />);

    fireEvent.keyDown(window, { key: 'f', metaKey: true });
    fireEvent.keyDown(window, { key: 'f', ctrlKey: true });
    fireEvent.keyDown(window, { key: 'ArrowLeft', altKey: true });

    expect(onFork).not.toHaveBeenCalled();
    expect(mockUnloadGame).not.toHaveBeenCalled();
    expect(mockStepBackward).not.toHaveBeenCalled();

    const select = document.createElement('select');
    document.body.appendChild(select);
    try {
      fireEvent.keyDown(select, { key: 'ArrowRight' });
      expect(mockStepForward).not.toHaveBeenCalled();
    } finally {
      select.remove();
    }
  });

  it('allows re-loading the same requestedGameId after clearing to null and ignores stale rejections', async () => {
    let rejectFirst!: (err: Error) => void;
    mockPlaybackState.gameId = null;
    mockPlaybackState.currentState = null;
    mockLoadGame
      .mockImplementationOnce(
        () =>
          new Promise((_resolve, reject) => {
            rejectFirst = reject;
          })
      )
      .mockResolvedValueOnce(undefined);

    const { rerender } = render(<ReplayPanel requestedGameId="g-retry" defaultCollapsed={true} />);
    expect(mockLoadGame).toHaveBeenCalledTimes(1);

    // Clear requestedGameId back to null, then reject the stale first load
    rerender(<ReplayPanel requestedGameId={null} defaultCollapsed={false} />);
    await act(async () => {
      rejectFirst(new Error('not found'));
    });

    // Stale rejection from the cleared request must NOT surface autoLoadError
    expect(screen.queryByText(/Requested game not found/i)).not.toBeInTheDocument();

    // Re-requesting the same gameId after clearing should trigger loadGame again
    rerender(<ReplayPanel requestedGameId="g-retry" defaultCollapsed={false} />);
    expect(mockLoadGame).toHaveBeenCalledTimes(2);
  });
});

describe('useSandboxAILoop safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('clears pending inter-move delay timer immediately on unmount instead of leaving dangling timers', async () => {
    const clearTimeoutSpy = jest.spyOn(window, 'clearTimeout');
    let turnCount = 0;
    const mockEngine = {
      getGameState: () => ({
        gameStatus: 'active',
        boardType: 'square8',
        currentPlayer: 1,
        players: [{ playerNumber: 1, type: 'ai' }],
        board: { stacks: new Map(), markers: new Map() },
      }),
      maybeRunAITurn: jest.fn(async () => {
        turnCount += 1;
      }),
      cancelPendingAI: jest.fn(),
    } as unknown as ClientSandboxEngine;
    mockSandboxEngine = mockEngine;

    const { result, unmount } = renderHook(() =>
      useSandboxAILoop({ setSelected: jest.fn(), setValidTargets: jest.fn() })
    );

    const loopPromise = result.current.runSandboxAiTurnLoop(mockEngine);

    // Let yieldToBrowser (setTimeout 0) fire and maybeRunAITurn resolve so we enter baseDelay sleep
    await act(async () => {
      jest.advanceTimersByTime(10);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(turnCount).toBe(1);
    const timersBeforeUnmount = jest.getTimerCount();
    expect(timersBeforeUnmount).toBeGreaterThan(0);

    unmount();

    // Unmount should immediately cancel the active inter-move delay timer and settle loopPromise!
    expect(jest.getTimerCount()).toBe(timersBeforeUnmount - 1);
    expect(clearTimeoutSpy).toHaveBeenCalled();
    await act(async () => {
      await loopPromise;
    });
    clearTimeoutSpy.mockRestore();
  });
});
