/**
 * AIServiceClient.safetyAndResilience.test.ts
 *
 * Regression tests for cancellation semantics, HTTP 5xx/429 error categorization,
 * ServiceStatusManager isolation on 4xx client errors, null-safe healthCheck,
 * and finite ladder-health query filtering.
 */

import { AIServiceClient, CircuitBreaker } from '../../../src/server/services/AIServiceClient';
import { GameState } from '../../../src/shared/types/game';
import { createCancellationSource } from '../../../src/shared/utils/cancellation';
import { getServiceStatusManager } from '../../../src/server/services/ServiceStatusManager';
import { getMetricsService } from '../../../src/server/services/MetricsService';
import { getConfiguredTotalRingsInPlay } from '../../utils/fixtures';

var mockPost: jest.Mock;
var mockGet: jest.Mock;
var mockDelete: jest.Mock;
var capturedResponseErrorHandler: ((error: unknown) => unknown) | undefined;

jest.mock('axios', () => {
  mockPost = jest.fn();
  mockGet = jest.fn();
  mockDelete = jest.fn();
  const mockCreate = jest.fn(() => ({
    post: mockPost,
    get: mockGet,
    delete: mockDelete,
    interceptors: {
      request: {
        use: jest.fn(),
      },
      response: {
        use: jest.fn((_onFulfilled, onRejected) => {
          capturedResponseErrorHandler = onRejected;
        }),
      },
    },
  }));

  return {
    __esModule: true,
    default: {
      create: mockCreate,
    },
    create: mockCreate,
  };
});

jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
  getRequestContext: jest.fn(() => undefined),
}));

jest.mock('../../../src/server/services/ServiceStatusManager', () => ({
  getServiceStatusManager: jest.fn(),
}));

jest.mock('../../../src/server/services/MetricsService', () => ({
  getMetricsService: jest.fn(),
}));

jest.mock('../../../src/server/utils/rulesParityMetrics', () => ({
  aiMoveLatencyHistogram: {
    labels: () => ({ observe: jest.fn() }),
  },
  aiCircuitBreakerStateGauge: {
    set: jest.fn(),
  },
  aiCircuitBreakerTransitionsCounter: {
    labels: () => ({ inc: jest.fn() }),
  },
}));

type AIServiceClientStatics = {
  inFlightRequests: number;
  maxConcurrent: number;
};

type TaggedError = Error & { aiErrorType?: string };

describe('AIServiceClient safety and resilience regressions', () => {
  let client: AIServiceClient;
  let mockGameState: GameState;
  let publishStatus: jest.Mock;
  let mockMetrics: {
    recordAIRequest: jest.Mock;
    recordAIRequestDuration: jest.Mock;
    recordAIRequestLatencyMs: jest.Mock;
    recordAIRequestTimeout: jest.Mock;
    recordAIChoiceRequest: jest.Mock;
    recordAIChoiceLatencyMs: jest.Mock;
  };

  beforeEach(() => {
    jest.clearAllMocks();
    const statics = AIServiceClient as unknown as AIServiceClientStatics;
    statics.inFlightRequests = 0;
    statics.maxConcurrent = 16;
    AIServiceClient.resetMoveTrafficSnapshotForTest();
    capturedResponseErrorHandler = undefined;

    publishStatus = jest.fn();
    (getServiceStatusManager as jest.Mock).mockReturnValue({
      beginHealthCheck: () => publishStatus,
    });

    mockMetrics = {
      recordAIRequest: jest.fn(),
      recordAIRequestDuration: jest.fn(),
      recordAIRequestLatencyMs: jest.fn(),
      recordAIRequestTimeout: jest.fn(),
      recordAIChoiceRequest: jest.fn(),
      recordAIChoiceLatencyMs: jest.fn(),
    };
    (getMetricsService as jest.Mock).mockReturnValue(mockMetrics);

    client = new AIServiceClient('http://ai.test');

    mockGameState = {
      id: 'safety-test-game',
      boardType: 'square8',
      board: {
        type: 'square8',
        stacks: new Map(),
        markers: new Map(),
        collapsedSpaces: new Map(),
        territories: new Map(),
        formedLines: [],
        eliminatedRings: {},
        size: 8,
      },
      players: [
        {
          id: 'player1',
          username: 'Player 1',
          playerNumber: 1,
          type: 'ai',
          isReady: true,
          timeRemaining: 600000,
          ringsInHand: 10,
          eliminatedRings: 0,
          territorySpaces: 0,
          aiDifficulty: 5,
        },
      ],
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      moveHistory: [],
      history: [],
      timeControl: { type: 'rapid', initialTime: 600000, increment: 0 },
      spectators: [],
      gameStatus: 'active',
      createdAt: new Date(),
      lastMoveAt: new Date(),
      isRated: false,
      maxPlayers: 2,
      totalRingsInPlay: getConfiguredTotalRingsInPlay('square8', 2),
      totalRingsEliminated: 0,
      victoryThreshold: 0,
      territoryVictoryThreshold: 0,
      rngSeed: 42,
    } as unknown as GameState;
  });

  describe('1. Mid-request CancellationToken handling', () => {
    it('does not trip CircuitBreaker or mark service unhealthy when token cancels mid-request', async () => {
      const source = createCancellationSource();
      mockPost.mockImplementation(async () => {
        source.cancel('turn superseded');
        throw new Error('socket closed');
      });

      await expect(
        client.getAIMove(mockGameState, 1, 5, undefined, undefined, { token: source.token })
      ).rejects.toThrow(/Operation canceled/);

      expect(client.getCircuitBreakerStatus().failureCount).toBe(0);
      expect(publishStatus).not.toHaveBeenCalled();
      expect(mockMetrics.recordAIRequest).not.toHaveBeenCalledWith('error');
      expect(AIServiceClient.getMoveTrafficSnapshotForTest().canceledRequests).toBe(1);
    });

    it('rejects stale response when token cancels before post resolves', async () => {
      const source = createCancellationSource();
      mockPost.mockImplementation(async () => {
        source.cancel('session closed');
        return {
          data: {
            move: { type: 'place_ring', player: 1, to: { x: 0, y: 0 }, placementCount: 1 },
            evaluation: 0.1,
            thinking_time_ms: 10,
            ai_type: 'heuristic',
            difficulty: 5,
          },
        };
      });

      await expect(
        client.getAIMove(mockGameState, 1, 5, undefined, undefined, { token: source.token })
      ).rejects.toThrow(/Operation canceled/);

      expect(client.getCircuitBreakerStatus().failureCount).toBe(0);
      expect(publishStatus).not.toHaveBeenCalled();
      expect(AIServiceClient.getMoveTrafficSnapshotForTest().canceledRequests).toBe(1);
    });

    it('CircuitBreaker.execute ignores failures when passed a canceled CancellationToken', async () => {
      const breaker = new CircuitBreaker();
      const source = createCancellationSource();

      await expect(
        breaker.execute(
          async () => {
            source.cancel('aborted');
            throw new Error('interrupted');
          },
          undefined,
          source.token
        )
      ).rejects.toThrow('interrupted');

      expect(breaker.getStatus().failureCount).toBe(0);
      expect(breaker.getStatus().state).toBe('closed');
    });
  });

  describe('2. HTTP 502/504/5xx categorization and 429 overloaded mapping', () => {
    it('categorizes HTTP 504 as timeout and HTTP 502 / 520 as server_error via response interceptor', () => {
      const handler = capturedResponseErrorHandler;
      expect(handler).toBeDefined();
      if (!handler) {
        return;
      }

      const err504: TaggedError = Object.assign(new Error('Gateway Timeout'), {
        response: { status: 504 },
      });
      expect(() => handler(err504)).toThrow(err504);
      expect(err504.aiErrorType).toBe('timeout');

      const err502: TaggedError = Object.assign(new Error('Bad Gateway'), {
        response: { status: 502 },
      });
      expect(() => handler(err502)).toThrow(err502);
      expect(err502.aiErrorType).toBe('server_error');

      const err520: TaggedError = Object.assign(new Error('Origin Error'), {
        response: { status: 520 },
      });
      expect(() => handler(err520)).toThrow(err520);
      expect(err520.aiErrorType).toBe('server_error');
    });

    it('maps HTTP 429 (overloaded) to 503 AI_SERVICE_OVERLOADED and degraded status', async () => {
      const err429 = Object.assign(new Error('Too Many Requests'), {
        response: { status: 429 },
        aiErrorType: 'overloaded',
      });
      mockPost.mockRejectedValueOnce(err429);

      await expect(client.getAIMove(mockGameState, 1, 5)).rejects.toMatchObject({
        statusCode: 503,
        code: 'AI_SERVICE_OVERLOADED',
        aiErrorType: 'overloaded',
      });

      expect(publishStatus).toHaveBeenCalledWith(
        'aiService',
        'degraded',
        expect.any(String),
        expect.any(Number)
      );
    });
  });

  describe('3. ServiceStatusManager isolation on 4xx client_error', () => {
    it('does not mark global aiService unhealthy on 4xx client_error replies', async () => {
      const err422 = Object.assign(new Error('Unprocessable Entity'), {
        response: { status: 422 },
        aiErrorType: 'client_error',
      });
      mockPost.mockRejectedValueOnce(err422);

      await expect(client.getAIMove(mockGameState, 1, 5)).rejects.toMatchObject({
        aiErrorType: 'client_error',
      });

      expect(publishStatus).not.toHaveBeenCalled();
      expect(client.getCircuitBreakerStatus().failureCount).toBe(0);
    });
  });

  describe('4. AbortSignal forwarding and pre-flight check in evaluation and choice methods', () => {
    it('aborts pre-flight without HTTP calls for evaluatePosition, evaluatePositionMulti, and all choice methods', async () => {
      const controller = new AbortController();
      controller.abort('turn expired');
      const opts = { signal: controller.signal };

      await expect(client.evaluatePosition(mockGameState, 1, opts)).rejects.toThrow(
        /Operation canceled/
      );
      await expect(client.evaluatePositionMulti(mockGameState, opts)).rejects.toThrow(
        /Operation canceled/
      );
      await expect(
        client.getLineRewardChoice(
          mockGameState,
          1,
          5,
          undefined,
          ['option_1_collapse_all_and_eliminate'],
          opts
        )
      ).rejects.toThrow(/Operation canceled/);
      await expect(
        client.getRingEliminationChoice(mockGameState, 1, 5, undefined, [], opts)
      ).rejects.toThrow(/Operation canceled/);
      await expect(
        client.getRegionOrderChoice(mockGameState, 1, 5, undefined, [], opts)
      ).rejects.toThrow(/Operation canceled/);
      await expect(
        client.getLineOrderChoice(mockGameState, 1, 5, undefined, [], opts)
      ).rejects.toThrow(/Operation canceled/);
      await expect(
        client.getCaptureDirectionChoice(mockGameState, 1, 5, undefined, [], opts)
      ).rejects.toThrow(/Operation canceled/);

      expect(mockPost).not.toHaveBeenCalled();
    });

    it('forwards signal to axios.post in evaluatePosition and getLineRewardChoice when provided', async () => {
      const controller = new AbortController();
      mockPost.mockResolvedValueOnce({ data: { score: 0.4, breakdown: {} } });
      await client.evaluatePosition(mockGameState, 1, { signal: controller.signal });
      expect(mockPost).toHaveBeenLastCalledWith(
        '/ai/evaluate',
        expect.any(Object),
        expect.objectContaining({ signal: controller.signal })
      );

      mockPost.mockResolvedValueOnce({
        data: {
          selectedOption: 'option_1_collapse_all_and_eliminate',
          aiType: 'heuristic',
          difficulty: 5,
        },
      });
      await client.getLineRewardChoice(
        mockGameState,
        1,
        5,
        undefined,
        ['option_1_collapse_all_and_eliminate'],
        { signal: controller.signal }
      );
      expect(mockPost).toHaveBeenLastCalledWith(
        '/ai/choice/line_reward_option',
        expect.any(Object),
        expect.objectContaining({ signal: controller.signal })
      );
    });
  });

  describe('ordering of AI service reports', () => {
    const { ServiceStatusManager } = jest.requireActual<
      typeof import('../../../src/server/services/ServiceStatusManager')
    >('../../../src/server/services/ServiceStatusManager');
    const createManager = () => {
      const manager = new ServiceStatusManager();
      (getServiceStatusManager as jest.Mock).mockReturnValue(manager);
      return manager;
    };

    const pauseResponse = () => {
      let release!: () => void;
      const wait = new Promise<void>((resolve) => {
        release = resolve;
      });
      return { wait, release };
    };

    it.each([true, false])(
      'keeps newer evidence when an old health check returns healthy=%s',
      async (ok) => {
        const manager = createManager();
        if (ok) mockGet.mockResolvedValueOnce({ data: { status: 'healthy' } });
        else mockGet.mockRejectedValueOnce(new Error('old timeout'));

        const check = client.healthCheck();
        manager.updateServiceStatus('aiService', ok ? 'unhealthy' : 'healthy', 'newer', 42);
        const latest = manager.getServiceStatus('aiService');
        const changes = jest.fn();
        manager.on('statusChange', changes);

        await expect(check).resolves.toBe(ok);
        expect(manager.getServiceStatus('aiService')).toBe(latest);
        expect(changes).not.toHaveBeenCalled();
      }
    );

    it.each([true, false])(
      'preserves a newer health check when a delayed ladder request succeeds=%s',
      async (ok) => {
        const manager = createManager();
        const { wait, release } = pauseResponse();
        mockGet.mockImplementationOnce(async () => {
          await wait;
          if (!ok) throw new Error('old ladder failure');
          return { data: { available: true } };
        });
        const ladder = client.getLadderHealth();
        mockGet.mockResolvedValueOnce({ data: { status: ok ? 'degraded' : 'healthy' } });
        await expect(client.healthCheck()).resolves.toBe(!ok);
        const latest = manager.getServiceStatus('aiService');
        expect(latest?.status).toBe(ok ? 'degraded' : 'healthy');

        release();
        if (ok) await expect(ladder).resolves.toEqual({ available: true });
        else await expect(ladder).rejects.toThrow('old ladder failure');
        expect(manager.getServiceStatus('aiService')).toBe(latest);
      }
    );

    it.each(['reset', 'replace'])(
      'keeps an outstanding move out of the new status after %s',
      async (action) => {
        const original = createManager();
        const move = { move: { type: 'place_ring', player: 1, to: { x: 0, y: 0 } } };
        mockPost.mockResolvedValueOnce({ data: move });
        const pending = client.getAIMove(mockGameState, 1, 5);
        if (action === 'reset') original.reset();
        else original.destroy();
        const current = action === 'reset' ? original : createManager();

        await expect(pending).resolves.toBe(move);
        expect(current.getServiceStatus('aiService')?.status).toBe('unknown');
        expect(original.getServiceStatus('aiService')?.status).toBe('unknown');
      }
    );

    it('returns an older move failure to its caller without undoing recovery', async () => {
      const manager = createManager();
      const { wait, release } = pauseResponse();
      mockPost.mockImplementationOnce(async () => {
        await wait;
        throw new Error('old connection failure');
      });
      const pending = client.getAIMove(mockGameState, 1, 5);
      mockGet.mockResolvedValueOnce({ data: { status: 'healthy' } });
      await expect(client.healthCheck()).resolves.toBe(true);
      const recovered = manager.getServiceStatus('aiService');
      expect(recovered?.status).toBe('healthy');
      release();
      await expect(pending).rejects.toThrow('old connection failure');
      expect(manager.getServiceStatus('aiService')).toBe(recovered);
    });

    it('keeps one observation across a second attempt at the same move', async () => {
      const manager = createManager();
      const move = { move: { type: 'place_ring', player: 1, to: { x: 1, y: 0 } } };
      mockPost
        .mockResolvedValueOnce({ data: { fallback_reason: 'search_incomplete' } })
        .mockResolvedValueOnce({ data: move });
      const pending = client.getAIMove(mockGameState, 1, 5);
      manager.updateServiceStatus('aiService', 'unhealthy', 'newer evidence', 12);
      const latest = manager.getServiceStatus('aiService');
      await expect(pending).resolves.toBe(move);
      expect(mockPost).toHaveBeenCalledTimes(2);
      expect(manager.getServiceStatus('aiService')).toBe(latest);
    });

    it.each(['invalid', 'canceled'])(
      'allows an earlier result after a newer %s move',
      async (kind) => {
        const manager = createManager();
        const { wait, release } = pauseResponse();
        mockGet.mockImplementationOnce(async () => {
          await wait;
          return { data: { status: 'healthy' } };
        });
        const check = client.healthCheck();
        if (kind === 'invalid') {
          mockPost.mockRejectedValueOnce(
            Object.assign(new Error('bad request'), {
              aiErrorType: 'client_error',
              response: { status: 400 },
            })
          );
          await expect(client.getAIMove(mockGameState, 1, 5)).rejects.toThrow('bad request');
        } else {
          const source = createCancellationSource();
          mockPost.mockImplementationOnce(async () => {
            source.cancel('turn superseded');
            throw new Error('socket closed');
          });
          await expect(
            client.getAIMove(mockGameState, 1, 5, undefined, undefined, { token: source.token })
          ).rejects.toThrow(/Operation canceled/);
        }
        expect(manager.getServiceStatus('aiService')?.status).toBe('unknown');
        release();
        await expect(check).resolves.toBe(true);
        expect(manager.getServiceStatus('aiService')?.status).toBe('healthy');
      }
    );

    it('does not turn local circuit rejection into a fresh service outage', async () => {
      const manager = createManager();
      for (let i = 0; i < 5; i++) {
        mockGet.mockRejectedValueOnce(new Error('service down'));
        await expect(client.getLadderHealth()).rejects.toThrow('service down');
      }
      expect(client.getCircuitBreakerStatus().isOpen).toBe(true);
      expect(manager.getServiceStatus('aiService')?.status).toBe('unhealthy');

      mockGet.mockResolvedValueOnce({ data: { status: 'healthy' } });
      await expect(client.healthCheck()).resolves.toBe(true);
      const recovered = manager.getServiceStatus('aiService');
      expect(recovered?.status).toBe('healthy');

      await expect(client.getLadderHealth()).rejects.toThrow('Circuit breaker is open');
      expect(mockGet).toHaveBeenCalledTimes(6);
      expect(manager.getServiceStatus('aiService')).toBe(recovered);
    });

    it('keeps successful responses when the status manager is unavailable or throws', async () => {
      (getServiceStatusManager as jest.Mock).mockImplementationOnce(() => {
        throw new Error('manager unavailable');
      });
      mockGet.mockResolvedValueOnce({ data: { status: 'healthy' } });
      await expect(client.healthCheck()).resolves.toBe(true);

      const manager = createManager();
      manager.once('statusChange', () => {
        throw new Error('listener failed');
      });
      mockGet.mockResolvedValueOnce({ data: { available: true } });
      await expect(client.getLadderHealth()).resolves.toEqual({ available: true });
      expect(manager.getServiceStatus('aiService')?.status).toBe('healthy');
    });
  });

  describe('5. Null-safe healthCheck and finite ladder health params', () => {
    it('handles null/empty healthCheck response body as degraded without throwing TypeError', async () => {
      mockGet.mockResolvedValueOnce({ data: null });

      const healthy = await client.healthCheck();

      expect(healthy).toBe(false);
      expect(publishStatus).toHaveBeenCalledWith(
        'aiService',
        'degraded',
        'Health check returned non-healthy status',
        expect.any(Number)
      );
    });

    it('omits non-finite Infinity/-Infinity numPlayers and difficulty from getLadderHealth params', async () => {
      mockGet.mockResolvedValueOnce({ data: { ok: true } });

      await client.getLadderHealth({
        boardType: 'hex8',
        numPlayers: Number.POSITIVE_INFINITY,
        difficulty: Number.NEGATIVE_INFINITY,
      });

      expect(mockGet).toHaveBeenCalledWith('/internal/ladder/health', {
        params: { board_type: 'hex8' },
      });
    });
  });
});
