/**
 * AIServiceClient.safetyAndResilience.test.ts
 *
 * Regression tests for cancellation semantics, HTTP 5xx/429 error categorization,
 * ServiceStatusManager isolation on 4xx client errors, null-safe healthCheck,
 * finite ladder-health query filtering, and 3D hex coordinate preservation in
 * online learning payloads.
 */

import { AIServiceClient, CircuitBreaker } from '../../../src/server/services/AIServiceClient';
import { GameState, Move } from '../../../src/shared/types/game';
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
  let mockStatusManager: { updateServiceStatus: jest.Mock };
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

    mockStatusManager = {
      updateServiceStatus: jest.fn(),
    };
    (getServiceStatusManager as jest.Mock).mockReturnValue(mockStatusManager);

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
      expect(mockStatusManager.updateServiceStatus).not.toHaveBeenCalled();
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
      expect(mockStatusManager.updateServiceStatus).not.toHaveBeenCalled();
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

      expect(mockStatusManager.updateServiceStatus).toHaveBeenCalledWith(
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

      expect(mockStatusManager.updateServiceStatus).not.toHaveBeenCalled();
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

  describe('5. Null-safe healthCheck, finite ladder health params, and 3D hex learnFromGame', () => {
    it('handles null/empty healthCheck response body as degraded without throwing TypeError', async () => {
      mockGet.mockResolvedValueOnce({ data: null });

      const healthy = await client.healthCheck();

      expect(healthy).toBe(false);
      expect(mockStatusManager.updateServiceStatus).toHaveBeenCalledWith(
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

    it('preserves 3D hex z coordinates in learnFromGame while keeping 2D coordinates unchanged', async () => {
      mockPost.mockResolvedValueOnce({
        data: { success: true, metrics: null, message: 'ok' },
      });

      const moves = [
        {
          id: 'm1',
          type: 'move_stack',
          player: 1,
          from: { x: 1, y: -1, z: 0 },
          to: { x: 2, y: -1, z: -1 },
          timestamp: new Date(),
          thinkTime: 0,
          moveNumber: 1,
        },
        {
          id: 'm2',
          type: 'place_ring',
          player: 1,
          to: { x: 3, y: 4 },
          timestamp: new Date(),
          thinkTime: 0,
          moveNumber: 2,
        },
      ] as Move[];

      await client.learnFromGame('hex8', 2, moves, 1, 1);

      expect(mockPost).toHaveBeenCalledWith(
        '/api/online-learning/learn_from_game',
        expect.objectContaining({
          moves: [
            {
              from_pos: { x: 1, y: -1, z: 0 },
              to_pos: { x: 2, y: -1, z: -1 },
              move_type: 'move_stack',
            },
            {
              from_pos: null,
              to_pos: { x: 3, y: 4 },
              move_type: 'place_ring',
            },
          ],
        })
      );
    });
  });
});
