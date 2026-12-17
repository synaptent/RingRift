import { CanonicalReplayEngine } from '../../../src/shared/replay/CanonicalReplayEngine';
import { AIServiceClient, CircuitBreaker } from '../../../src/server/services/AIServiceClient';
import { GameState } from '../../../src/shared/types/game';
import { createCancellationSource } from '../../../src/shared/utils/cancellation';
import { getConfiguredTotalRingsInPlay } from '../../utils/fixtures';

// Mock axios so that AIServiceClient does not perform real HTTP calls.
// We use `var` for the mock handles because Jest hoists `jest.mock` calls,
// and `var` avoids temporal-dead-zone issues when the factory initializes them.

var mockPost: jest.Mock;

var mockCreate: jest.Mock;

jest.mock('axios', () => {
  mockPost = jest.fn(
    () =>
      new Promise(() => {
        /* never resolve */
      })
  );
  mockCreate = jest.fn(() => ({
    post: mockPost,
    get: jest.fn(),
    delete: jest.fn(),
    interceptors: {
      request: {
        use: jest.fn(),
      },
      response: {
        // AIServiceClient registers an interceptor; we only need a stub.
        use: jest.fn(),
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

describe('AIServiceClient concurrency backpressure', () => {
  beforeEach(() => {
    mockPost.mockClear();
    mockCreate.mockClear();
    // Reset internal counters between tests.
    (AIServiceClient as any).inFlightRequests = 0;
    (AIServiceClient as any).maxConcurrent = 16;
  });

  it('fails fast with AI_SERVICE_OVERLOADED when max concurrent requests is exceeded', async () => {
    // Shrink the concurrency cap so the test can exercise the overloaded path
    // with just two in-flight requests.
    (AIServiceClient as any).maxConcurrent = 1;

    const client = new AIServiceClient('http://ai.test');

    const gameState: GameState = {
      id: 'test-game',
      boardType: 'square8',
      board: {
        type: 'square8',
        stacks: new Map(),
        markers: new Map(),
        collapsedSpaces: new Map(),
        territories: new Map(),
        formedLines: [],
        pendingCaptureEvaluations: [],
        eliminatedRings: {} as any,
        size: 8,
      } as any,
      players: [] as any,
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      moveHistory: [],
      history: [],
      timeControl: { type: 'rapid', initialTime: 600000, increment: 0 } as any,
      spectators: [] as any,
      gameStatus: 'active',
      createdAt: new Date(),
      lastMoveAt: new Date(),
      isRated: false,
      maxPlayers: 2,
      totalRingsInPlay: getConfiguredTotalRingsInPlay('square8', 2),
      totalRingsEliminated: 0,
      victoryThreshold: 0,
      territoryVictoryThreshold: 0,
      rngSeed: 123,
    };

    // First request acquires the single concurrency slot and never resolves.
    // We intentionally do not await this promise so the in-flight counter
    // remains > 0 while we issue the second request.

    client.getAIMove(gameState, 1, 5);

    await expect(client.getAIMove(gameState, 1, 5)).rejects.toMatchObject({
      code: 'AI_SERVICE_OVERLOADED',
      statusCode: 503,
    });

    // Only the first request should have attempted an HTTP call.
    expect(mockPost).toHaveBeenCalledTimes(1);
  });

  it('does not issue HTTP calls for getAIMove when the token is already canceled', async () => {
    const client = new AIServiceClient('http://ai.test');

    const gameState: GameState = {
      id: 'test-game-cancel',
      boardType: 'square8',
      board: {
        type: 'square8',
        stacks: new Map(),
        markers: new Map(),
        collapsedSpaces: new Map(),
        territories: new Map(),
        formedLines: [],
        pendingCaptureEvaluations: [],
        eliminatedRings: {} as any,
        size: 8,
      } as any,
      players: [] as any,
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      moveHistory: [],
      history: [],
      timeControl: { type: 'rapid', initialTime: 600000, increment: 0 } as any,
      spectators: [] as any,
      gameStatus: 'active',
      createdAt: new Date(),
      lastMoveAt: new Date(),
      isRated: false,
      maxPlayers: 2,
      totalRingsInPlay: getConfiguredTotalRingsInPlay('square8', 2),
      totalRingsEliminated: 0,
      victoryThreshold: 0,
      territoryVictoryThreshold: 0,
      rngSeed: 456,
    };

    const source = createCancellationSource();
    source.cancel('session_cleanup');

    await expect(
      client.getAIMove(gameState, 1, 5, undefined, undefined, { token: source.token })
    ).rejects.toThrow(/Operation canceled/);

    // Because the token was canceled before dispatch, the underlying axios
    // client must not be called at all and concurrency counters stay at 0.
    expect(mockPost).not.toHaveBeenCalled();
    expect(AIServiceClient.getInFlightRequestsForTest()).toBe(0);
  });
});

describe('AIServiceClient per-move cancellation', () => {
  const state = new CanonicalReplayEngine({
    gameId: 'abort',
    boardType: 'square8',
    numPlayers: 2,
    strictReplay: true,
  }).getState();

  beforeEach(() => {
    mockPost.mockClear();
    AIServiceClient.resetMoveTrafficSnapshotForTest();
    (AIServiceClient as any).inFlightRequests = 0;
    (AIServiceClient as any).maxConcurrent = 1;
  });

  it('skips dispatch when already aborted', async () => {
    const client = new AIServiceClient();
    const controller = new AbortController();
    const reason = new Error('aborted before starting');
    controller.abort(reason);
    mockPost.mockResolvedValueOnce({ data: {} });
    try {
      await expect(
        client.getAIMove(state, 1, 7, undefined, undefined, { signal: controller.signal })
      ).rejects.toBe(reason);
      expect(mockPost).not.toHaveBeenCalled();
      expect(AIServiceClient.getMoveTrafficSnapshotForTest().totalRequests).toBe(0);
    } finally {
      mockPost.mockReset();
    }
  });

  it.each([3, 10])(
    'propagates the signal for level %d without counting an outage',
    async (level) => {
      const client = new AIServiceClient();
      for (let i = 0; i < 6; i++) {
        const controller = new AbortController();
        const reason = new Error('superseded');
        mockPost.mockImplementationOnce(async () => {
          controller.abort(reason);
          throw new Error('transport canceled');
        });
        await expect(
          client.getAIMove(state, 1, level, undefined, undefined, { signal: controller.signal })
        ).rejects.toBe(reason);
        expect(mockPost.mock.calls[i][2].signal).toBe(controller.signal);
        if (level === 10) expect(mockPost.mock.calls[i][2].timeout).toBeGreaterThanOrEqual(90000);
        expect(AIServiceClient.getInFlightRequestsForTest()).toBe(0);
      }
      expect(client.getCircuitBreakerStatus()).toMatchObject({ isOpen: false, failureCount: 0 });
      expect(AIServiceClient.getMoveTrafficSnapshotForTest().erroredResponses).toBe(0);
    }
  );

  it('ignores late success from a transport that lost a race with abort', async () => {
    const client = new AIServiceClient();
    const controller = new AbortController();
    const reason = new Error('no longer needed');
    mockPost.mockImplementationOnce(async () => {
      controller.abort(reason);
      return { data: { move: null } };
    });
    await expect(
      client.getAIMove(state, 1, 7, undefined, undefined, { signal: controller.signal })
    ).rejects.toBe(reason);
    expect(AIServiceClient.getMoveTrafficSnapshotForTest().successfulResponses).toBe(0);
  });
});

it('an aborted half-open request neither heals nor delays the next health trial', async () => {
  const now = jest.spyOn(Date, 'now').mockReturnValue(100);
  try {
    const breaker = new CircuitBreaker();
    for (let i = 0; i < 5; i++) {
      await expect(breaker.execute(() => Promise.reject(new Error('offline')))).rejects.toThrow(
        'offline'
      );
    }
    now.mockReturnValue(60101);
    const ctrl = new AbortController();
    await expect(
      breaker.execute(async () => {
        ctrl.abort();
        throw new Error('aborted probe');
      }, ctrl.signal)
    ).rejects.toThrow('aborted probe');
    expect(breaker.getStatus()).toMatchObject({ state: 'open', failureCount: 5 });
    await expect(breaker.execute(async () => 'healthy')).resolves.toBe('healthy');
    expect(breaker.getStatus()).toMatchObject({ state: 'closed', failureCount: 0 });
  } finally {
    now.mockRestore();
  }
});
