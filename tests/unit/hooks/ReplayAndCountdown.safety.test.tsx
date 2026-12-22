/**
 * Safety & correctness regression tests for useReplayPlayback and useCountdown.
 */

import React from 'react';
import { renderHook, act } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { useReplayPlayback } from '../../../src/client/hooks/useReplayPlayback';
import * as ReplayServiceModule from '../../../src/client/services/ReplayService';
import {
  useCountdown,
  formatTime,
  formatTimeWithMs,
  formatTimeAdaptive,
} from '../../../src/client/hooks/useCountdown';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: jest.fn(),
  resetReplayService: jest.fn(),
}));

describe('useReplayPlayback safety invariants', () => {
  const mockService = {
    getGame: jest.fn(),
    getStateAtMove: jest.fn(),
    getMoves: jest.fn(),
  };

  const makeWrapper = () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false, staleTime: Infinity } },
    });
    jest.spyOn(queryClient, 'prefetchQuery').mockResolvedValue(undefined);
    return ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );
  };

  beforeEach(() => {
    jest.clearAllMocks();
    (ReplayServiceModule.getReplayService as jest.Mock).mockReturnValue(mockService);
    mockService.getGame.mockResolvedValue({
      gameId: 'g1',
      boardType: 'square8',
      numPlayers: 2,
      winner: null,
      terminationReason: null,
      totalMoves: 5,
      totalTurns: 3,
      createdAt: '2026-01-01T00:00:00Z',
      completedAt: null,
      durationMs: null,
      source: 'test',
      players: [],
    });
    mockService.getStateAtMove.mockImplementation(async (_id: string, moveNumber: number) => ({
      gameState: createTestGameState({ id: 'g1' }),
      moveNumber,
      totalMoves: 5,
    }));
    mockService.getMoves.mockResolvedValue({ moves: [], hasMore: false });
  });

  it('ignores NaN/Infinity jumpToMove targets and truncates fractional move numbers', async () => {
    const { result } = renderHook(() => useReplayPlayback(), { wrapper: makeWrapper() });

    await act(async () => {
      await result.current.loadGame('g1');
    });
    mockService.getStateAtMove.mockClear();

    await act(async () => {
      await result.current.jumpToMove(Number.NaN);
      await result.current.jumpToMove(Number.POSITIVE_INFINITY);
    });

    expect(mockService.getStateAtMove).not.toHaveBeenCalled();
    expect(result.current.currentMoveNumber).toBe(0);

    await act(async () => {
      await result.current.jumpToMove(2.8);
    });

    expect(mockService.getStateAtMove).toHaveBeenCalledWith('g1', 2);
    expect(result.current.currentMoveNumber).toBe(2);
  });

  it('ignores invalid non-positive or NaN playbackSpeed values in setSpeed', () => {
    const { result } = renderHook(() => useReplayPlayback(), { wrapper: makeWrapper() });

    act(() => {
      result.current.setSpeed(2);
    });
    expect(result.current.playbackSpeed).toBe(2);

    act(() => {
      result.current.setSpeed(0 as never);
      result.current.setSpeed(-1 as never);
      result.current.setSpeed(Number.NaN as never);
    });
    expect(result.current.playbackSpeed).toBe(2);
  });
});

describe('useCountdown safety invariants', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.clearAllTimers();
    jest.useRealTimers();
  });

  it('cancels queued onExpire callback when unmounted before the timeout fires', () => {
    const onExpire = jest.fn();
    const { unmount } = renderHook(() =>
      useCountdown({
        initialMs: 1000,
        intervalMs: 1000,
        onExpire,
      })
    );

    // Tick down to 0, which queues setTimeout(onExpire, 0)
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    // Unmount before the queued timeout runs
    unmount();

    act(() => {
      jest.runAllTimers();
    });

    expect(onExpire).not.toHaveBeenCalled();
  });

  it('cancels queued onExpire callback when reset() is called before the timeout fires', () => {
    const onExpire = jest.fn();
    const { result } = renderHook(() =>
      useCountdown({
        initialMs: 1000,
        intervalMs: 1000,
        onExpire,
      })
    );

    act(() => {
      jest.advanceTimersByTime(1000);
    });
    act(() => {
      result.current.reset(5000);
    });
    act(() => {
      jest.advanceTimersByTime(10);
    });

    expect(onExpire).not.toHaveBeenCalled();
  });

  it('re-arms onExpire when setRemainingMs raises remaining time above minMs after expiration', () => {
    const onExpire = jest.fn();
    const { result } = renderHook(() =>
      useCountdown({
        initialMs: 1000,
        intervalMs: 1000,
        onExpire,
      })
    );

    // Expire once
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(onExpire).toHaveBeenCalledTimes(1);

    // Refill timer manually via setRemainingMs and let it expire a second time
    act(() => {
      result.current.setRemainingMs(1000);
    });
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(onExpire).toHaveBeenCalledTimes(2);
  });

  it('formats NaN, Infinity, and fractional milliseconds cleanly without NaN or decimal garbage', () => {
    expect(formatTime(Number.NaN)).toBe('0');
    expect(formatTime(Number.POSITIVE_INFINITY)).toBe('0');

    expect(formatTimeWithMs(Number.NaN)).toBe('0.000');
    expect(formatTimeWithMs(Number.POSITIVE_INFINITY)).toBe('0.000');
    expect(formatTimeWithMs(1500.7)).toBe('1.500');

    expect(formatTimeAdaptive(Number.NaN)).toBe('0.0');
    expect(formatTimeAdaptive(Number.POSITIVE_INFINITY)).toBe('0.0');
  });
});
