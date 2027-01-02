/** @jest-environment node */
/**
 * All that follows from a move request without a move: the error for the caller,
 * the metrics, the service status and the circuit breaker. Answers pass through
 * the real HTTP client, so the causes are the ones that it recognizes.
 */

import type { AxiosInstance } from 'axios';

const mockMetrics = {
  recordAIRequest: jest.fn(),
  recordAIRequestDuration: jest.fn(),
  recordAIRequestLatencyMs: jest.fn(),
  recordAIRequestTimeout: jest.fn(),
};
jest.mock('../../../src/server/services/MetricsService', () => ({
  getMetricsService: () => mockMetrics,
}));

const mockPublish = jest.fn();
jest.mock('../../../src/server/services/serviceStatusReport', () => ({
  beginServiceStatusReport: () => mockPublish,
}));

jest.mock('../../../src/server/services/pythonWire', () => ({
  toPythonWireGameState: () => ({ wire: 'state' }),
}));

import { AIServiceClient } from '../../../src/server/services/AIServiceClient';
import { logger } from '../../../src/server/utils/logger';
import type { GameState } from '../../../src/shared/types/game';

const STATE = { id: 'game', currentPhase: 'movement' } as GameState;
const LEVEL = 4;
const MS = expect.any(Number);

interface Answer {
  code?: string;
  status?: number;
  detail?: string;
}

/** A client whose requests all get the same answer. */
function clientAnswering({ code, status, detail }: Answer): AIServiceClient {
  const client = new AIServiceClient('http://ai.test');
  const { defaults } = (client as unknown as { client: AxiosInstance }).client;
  defaults.adapter = () =>
    Promise.reject(
      Object.assign(new Error('no move'), {
        code,
        ...(status && { response: { status, data: { detail }, headers: {} } }),
      })
    );
  return client;
}

beforeEach(() => {
  jest.clearAllMocks();
  AIServiceClient.resetMoveTrafficSnapshotForTest();
  for (const level of ['info', 'warn', 'error'] as const) {
    jest.spyOn(logger, level).mockImplementation(() => logger);
  }
});

afterEach(() => jest.restoreAllMocks());

describe('a move request that fails', () => {
  it.each<[string, Answer, string, number, string, string | null]>([
    ['is refused', { code: 'ECONNREFUSED' }, 'UNAVAILABLE', 503, 'connection_refused', 'unhealthy'],
    ['takes too long', { code: 'ECONNABORTED' }, 'TIMEOUT', 503, 'timeout', 'degraded'],
    ['cannot connect in time', { code: 'ETIMEDOUT' }, 'TIMEOUT', 503, 'timeout', 'degraded'],
    ['gets a 504', { status: 504 }, 'TIMEOUT', 503, 'timeout', 'degraded'],
    ['gets a 408', { status: 408 }, 'TIMEOUT', 503, 'timeout', 'degraded'],
    ['gets a 503', { status: 503 }, 'UNAVAILABLE', 503, 'service_unavailable', 'unhealthy'],
    ['gets a 429', { status: 429 }, 'OVERLOADED', 503, 'overloaded', 'degraded'],
    ['gets a 500', { status: 500 }, 'ERROR', 502, 'server_error', 'unhealthy'],
    ['gets a 422', { status: 422 }, 'ERROR', 502, 'client_error', null],
    ['breaks otherwise', { code: 'ENOTFOUND' }, 'ERROR', 502, 'unknown', 'unhealthy'],
  ])('because it %s', async (_what, answer, code, statusCode, aiErrorType, health) => {
    const client = clientAnswering(answer);
    const error = await client.getAIMove(STATE, 2, LEVEL).catch((e: unknown) => e);

    const message = 'AI Service failed to generate move: no move';
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toBe(message);
    expect({ ...(error as object) }).toEqual({
      statusCode,
      code: `AI_SERVICE_${code}`,
      isOperational: true,
      aiErrorType,
    });

    const timedOut = aiErrorType === 'timeout';
    expect(mockMetrics.recordAIRequest.mock.calls).toEqual([['error']]);
    expect(mockMetrics.recordAIRequestDuration.mock.calls).toEqual([['python', `${LEVEL}`, MS]]);
    expect(mockMetrics.recordAIRequestLatencyMs.mock.calls).toEqual([
      [MS, timedOut ? 'timeout' : 'error'],
    ]);
    expect(mockMetrics.recordAIRequestTimeout).toHaveBeenCalledTimes(timedOut ? 1 : 0);
    expect(mockPublish.mock.calls).toEqual(health ? [['aiService', health, message, MS]] : []);
    expect(logger.error).toHaveBeenCalledWith(
      'Failed to get AI move',
      expect.objectContaining({ latencyMs: MS, playerNumber: 2, difficulty: LEVEL, aiErrorType })
    );
    expect(AIServiceClient.getMoveTrafficSnapshotForTest()).toMatchObject({
      totalRequests: 1,
      erroredResponses: 1,
      canceledRequests: 0,
      lastErrorType: aiErrorType,
    });
    expect(client.getCircuitBreakerStatus().failureCount).toBe(health ? 1 : 0);
    expect(AIServiceClient.getInFlightRequestsForTest()).toBe(0);
  });

  it('because the service stays busy, which the circuit breaker does not count', async () => {
    // Every look at the clock is ten minutes later, so nothing is asked again.
    let now = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => (now += 600_000));
    const client = clientAnswering({ status: 503, detail: 'ai_capacity_exhausted' });
    await expect(client.getAIMove(STATE, 2, LEVEL)).rejects.toMatchObject({
      statusCode: 503,
      code: 'AI_SERVICE_OVERLOADED',
      aiErrorType: 'overloaded',
      busy: true,
    });
    expect(client.getCircuitBreakerStatus().failureCount).toBe(0);
    expect(mockPublish.mock.calls).toEqual([['aiService', 'degraded', expect.any(String), MS]]);
  });

  it('before it is sent, because too many others are running', async () => {
    const limits = AIServiceClient as unknown as { maxConcurrent: number };
    const before = limits.maxConcurrent;
    limits.maxConcurrent = 0;
    try {
      const client = clientAnswering({ status: 500 });
      const error = await client.getAIMove(STATE, 2, LEVEL).catch((e: unknown) => e);
      expect((error as Error).message).toBe('AI service overloaded: too many concurrent requests');
      expect({ ...(error as object) }).toEqual({
        statusCode: 503,
        code: 'AI_SERVICE_OVERLOADED',
        isOperational: true,
        aiErrorType: 'overloaded',
      });
      expect(mockMetrics.recordAIRequest.mock.calls).toEqual([['error']]);
      expect(mockMetrics.recordAIRequestLatencyMs.mock.calls).toEqual([[MS, 'error']]);
      expect(mockMetrics.recordAIRequestDuration).not.toHaveBeenCalled();
      expect(mockPublish).not.toHaveBeenCalled();
      expect(client.getCircuitBreakerStatus().failureCount).toBe(0);
    } finally {
      limits.maxConcurrent = before;
    }
  });
});
