/**
 * Safety & correctness regression tests for useGameConnection and useSandboxEvaluation.
 */

import { renderHook, act } from '@testing-library/react';
import {
  useGameConnection,
  useConnectionStatus,
  useIsConnected,
} from '../../../src/client/hooks/useGameConnection';
import {
  useSandboxEvaluation,
  formatEvaluationScore,
  getEvaluationTrend,
  getKeyFeatures,
  type EvaluationData,
} from '../../../src/client/hooks/useSandboxEvaluation';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';

let mockGameContext: Record<string, unknown>;

jest.mock('../../../src/client/contexts/GameContext', () => ({
  useGame: () => mockGameContext,
}));

describe('useGameConnection safety invariants', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    jest.setSystemTime(12_000);
    mockGameContext = {
      gameId: 'g1',
      connectionStatus: 'connected',
      lastHeartbeatAt: 0, // Epoch 0 (12s ago -> stale!)
      error: null,
      isConnecting: false,
      connectToGame: jest.fn(),
      disconnect: jest.fn(),
      disconnectedOpponents: [],
      gameEndedByAbandonment: false,
    };
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('treats epoch-0 lastHeartbeatAt as a real timestamp and clamps negative clock skew to 0', () => {
    const { result: conn } = renderHook(() => useGameConnection());
    const { result: status } = renderHook(() => useConnectionStatus());
    const { result: connected } = renderHook(() => useIsConnected());

    // 12,000ms - 0ms = 12,000ms > 8,000ms -> stale!
    expect(conn.current.timeSinceHeartbeat).toBe(12_000);
    expect(conn.current.isStale).toBe(true);
    expect(status.current.isStale).toBe(true);
    expect(connected.current).toBe(false);

    // Future heartbeat timestamp (backward wall-clock skew) must clamp to 0, not negative
    mockGameContext = { ...mockGameContext, lastHeartbeatAt: 15_000 };
    const { result: skewed } = renderHook(() => useGameConnection());
    expect(skewed.current.timeSinceHeartbeat).toBe(0);
    expect(skewed.current.isStale).toBe(false);
  });
});

describe('useSandboxEvaluation safety invariants', () => {
  it('formats NaN, Infinity, and tiny negative numbers without NaN or -0.00', () => {
    expect(formatEvaluationScore(Number.NaN)).toBe('0.00');
    expect(formatEvaluationScore(Number.POSITIVE_INFINITY)).toBe('0.00');
    expect(formatEvaluationScore(Number.NEGATIVE_INFINITY)).toBe('0.00');
    expect(formatEvaluationScore(-0.001)).toBe('0.00');
    expect(formatEvaluationScore(-0.5)).toBe('-0.50');
    expect(formatEvaluationScore(0.5)).toBe('+0.50');
  });

  it('returns unknown instead of crashing or returning declining on missing perPlayer or NaN totalEval', () => {
    const malformedHistory = [
      { perPlayer: undefined } as unknown as EvaluationData,
      { perPlayer: { 1: { totalEval: Number.NaN } } } as unknown as EvaluationData,
      { perPlayer: { 1: { totalEval: 1.0 } } } as unknown as EvaluationData,
    ];

    expect(() => getEvaluationTrend(malformedHistory, 1)).not.toThrow();
    expect(getEvaluationTrend(malformedHistory, 1)).toBe('unknown');

    const nanOnly = [
      { perPlayer: { 1: { totalEval: 0.5 } } } as unknown as EvaluationData,
      { perPlayer: { 1: { totalEval: Number.NaN } } } as unknown as EvaluationData,
    ];
    expect(getEvaluationTrend(nanOnly, 1)).toBe('unknown');
  });

  it('filters non-finite values and clamps negative/zero limits cleanly in getKeyFeatures', () => {
    const breakdown = {
      material: 2.5,
      corrupt: Number.NaN,
      inf: Number.POSITIVE_INFINITY,
      territory: -4.0,
      mobility: 1.0,
    };

    expect(getKeyFeatures(breakdown, -1)).toEqual([]);
    expect(getKeyFeatures(breakdown, 0)).toEqual([]);
    expect(getKeyFeatures(breakdown, 2)).toEqual([
      { name: 'territory', value: -4.0 },
      { name: 'material', value: 2.5 },
    ]);
  });

  it('rejects null or non-object 200 OK evaluation payloads instead of polluting evaluationHistory', async () => {
    const origFetch = global.fetch;
    global.fetch = jest.fn().mockResolvedValueOnce({
      ok: true,
      json: async () => null,
    }) as unknown as typeof fetch;

    const mockEngine = {
      getGameState: jest.fn(() => ({
        id: 'g1',
        moveHistory: [],
        gameStatus: 'active',
      })),
      getSerializedState: jest.fn(() => ({ id: 'g1' })),
    } as unknown as ClientSandboxEngine;

    try {
      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(result.current.evaluationHistory).toEqual([]);
      expect(result.current.evaluationError).toMatch(/invalid/i);
    } finally {
      global.fetch = origFetch;
    }
  });
});
