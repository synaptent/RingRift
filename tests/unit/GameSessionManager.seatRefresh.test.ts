/**
 * A human-vs-human game starts when the second player takes a seat over HTTP
 * while the creator's game page already holds a live session.
 *
 * The creator's page created a session with only player 1; the cached session
 * never re-read seats, so the game stayed 'waiting' and every move failed.
 */
import { Server as SocketIOServer } from 'socket.io';
import { GameSessionManager } from '../../src/server/game/GameSessionManager';

jest.mock('../../src/server/cache/redis', () => ({ getCacheService: jest.fn(() => null) }));

// Mock database
const mockGameFindUnique = jest.fn();
const mockGameUpdate = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    game: {
      findUnique: mockGameFindUnique,
      update: mockGameUpdate,
    },
    move: {
      create: jest.fn(),
      findMany: jest.fn().mockResolvedValue([]),
    },
  })),
}));

jest.mock('../../src/server/services/GamePersistenceService', () => ({
  GamePersistenceService: {
    saveMove: jest.fn(),
    finishGame: jest.fn().mockResolvedValue({}),
  },
}));

jest.mock('../../src/server/services/PythonRulesClient', () => ({
  PythonRulesClient: jest.fn().mockImplementation(() => ({
    evaluateMove: jest.fn(),
    healthCheck: jest.fn(),
  })),
}));

jest.mock('../../src/server/game/ai/AIEngine', () => ({
  globalAIEngine: {
    clearGame: jest.fn(),
    createAI: jest.fn(),
    createAIFromProfile: jest.fn(),
    getAIConfig: jest.fn(),
    getAIMove: jest.fn(),
    chooseLocalMoveFromCandidates: jest.fn(),
    getLocalFallbackMove: jest.fn(),
    getDiagnostics: jest.fn(() => ({
      serviceFailureCount: 0,
      localFallbackCount: 0,
    })),
  },
}));

jest.mock('../../src/server/services/AIUserService', () => ({
  getOrCreateAIUser: jest.fn(() => Promise.resolve({ id: 'ai-user-id' })),
}));

jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({
    recordAITurnRequestTerminal: jest.fn(),
    recordGameSessionStatusTransition: jest.fn(),
    recordAbnormalTermination: jest.fn(),
    updateGameSessionStatusCurrent: jest.fn(),
    recordMoveRejected: jest.fn(),
    recordMoveApplied: jest.fn(),
    recordOrchestratorSession: jest.fn(),
    recordAIFallback: jest.fn(),
    setOrchestratorCircuitBreakerState: jest.fn(),
    setOrchestratorErrorRate: jest.fn(),
    setOrchestratorRolloutPercentage: jest.fn(),
    recordShadowComparison: jest.fn(),
    recordOrchestratorThroughput: jest.fn(),
    observeOrchestratorLatency: jest.fn(),
    recordOrchestratorMove: jest.fn(),
    recordShadowMismatch: jest.fn(),
    recordGameCreated: jest.fn(),
    recordGameCompleted: jest.fn(),
    recordWebSocketConnection: jest.fn(),
    recordWebSocketDisconnection: jest.fn(),
    recordHttpRequest: jest.fn(),
    observeRequestDuration: jest.fn(),
    observeAIServiceLatency: jest.fn(),
    recordAIServiceError: jest.fn(),
    recordRulesParityMismatch: jest.fn(),
  }),
}));

jest.mock('../../src/server/services/OrchestratorRolloutService', () => ({
  orchestratorRollout: {
    selectEngine: jest.fn(() => ({
      engine: 'LEGACY',
      reason: 'test_mock',
    })),
    recordError: jest.fn(),
    recordSuccess: jest.fn(),
    recordLatency: jest.fn(),
    shouldShadow: jest.fn(() => false),
    getStatus: jest.fn(() => ({
      circuitBreakerState: 'closed',
      errorRate: 0,
      rolloutPercentage: 0,
    })),
  },
  EngineSelection: {
    LEGACY: 'LEGACY',
    ORCHESTRATOR: 'ORCHESTRATOR',
    SHADOW: 'SHADOW',
  },
}));

const createMockIo = (): jest.Mocked<SocketIOServer> =>
  ({
    to: jest.fn().mockReturnThis(),
    emit: jest.fn(),
    sockets: {
      adapter: {
        rooms: new Map(),
      },
      sockets: new Map(),
    },
  }) as unknown as jest.Mocked<SocketIOServer>;

function gameRow(withPlayer2: boolean, status: 'waiting' | 'active' | 'abandoned') {
  return {
    id: 'hvh-game',
    boardType: 'square8',
    status,
    maxPlayers: 2,
    isRated: false,
    player1: { id: 'alice', username: 'alice' },
    player2: withPlayer2 ? { id: 'bob', username: 'bob' } : null,
    timeControl: JSON.stringify({ type: 'rapid', initialTime: 600, increment: 0 }),
    gameState: null,
    rngSeed: null,
    moves: [],
  };
}

describe('human-vs-human seat refresh', () => {
  beforeEach(() => jest.clearAllMocks());

  it('rebuilds a waiting session with the new seat and starts the game', async () => {
    const manager = new GameSessionManager(createMockIo() as any, new Map());
    mockGameFindUnique.mockResolvedValue(gameRow(false, 'waiting'));
    const first = await manager.getOrCreateSession('hvh-game');
    expect(first.getGameState().players.map((p) => p.id)).toEqual(['alice']);
    expect(first.getGameState().gameStatus).toBe('waiting');

    // bob takes seat 2 through the join route (DB updated)
    mockGameFindUnique.mockResolvedValue(gameRow(true, 'waiting'));
    const refreshed = await manager.refreshSeatsAfterJoin('hvh-game');

    expect(refreshed).toBeDefined();
    expect(refreshed!.getGameState().players.map((p) => p.id)).toEqual(['alice', 'bob']);
    expect(refreshed!.getGameState().gameStatus).toBe('active');
    expect(manager.getSession('hvh-game')).toBe(refreshed);
    expect(mockGameUpdate).toHaveBeenCalledWith(
      expect.objectContaining({ data: expect.objectContaining({ status: 'active' }) })
    );
    refreshed!.terminate();
  });

  it('does not cache a waiting game that lost a seat during startup', async () => {
    const manager = new GameSessionManager(createMockIo() as never, new Map());
    mockGameFindUnique.mockResolvedValue(gameRow(true, 'waiting'));
    mockGameUpdate.mockRejectedValueOnce(Object.assign(new Error('changed'), { code: 'P2025' }));
    try {
      await expect(manager.getOrCreateSession('hvh-game')).rejects.toThrow();
      expect(manager.getSession('hvh-game')).toBeUndefined();
      expect(mockGameUpdate).toHaveBeenCalledWith(
        expect.objectContaining({
          where: expect.objectContaining({
            status: 'waiting',
            player1Id: 'alice',
            player2Id: 'bob',
          }),
        })
      );
    } finally {
      manager.getSession('hvh-game')?.terminate();
      manager.stopCleanupInterval();
    }
  });

  it('never exposes speculative state after a failed turn or reuses it on rejoin', async () => {
    const manager = new GameSessionManager(createMockIo() as any, new Map());
    mockGameFindUnique.mockResolvedValue(gameRow(true, 'active'));
    const first = await manager.getOrCreateSession('hvh-game');
    try {
      (first as any).persistenceFailed = true;
      expect(manager.getSession('hvh-game')).toBeUndefined();
      const second = await manager.getOrCreateSession('hvh-game');
      expect(second).not.toBe(first);
      expect(second.getGameState().moveHistory).toEqual([]);
      (second as any).persistenceFailed = true;
      const third = await manager.getOrCreateSession('hvh-game');
      expect(third).not.toBe(second);
      expect(mockGameFindUnique).toHaveBeenCalledTimes(3);
      third.terminate();
    } finally {
      first.terminate();
      manager.stopCleanupInterval();
    }
  });

  it('leaves a started game alone', async () => {
    const manager = new GameSessionManager(createMockIo() as any, new Map());
    mockGameFindUnique.mockResolvedValue(gameRow(true, 'waiting'));
    const session = await manager.getOrCreateSession('hvh-game');
    expect(session.getGameState().gameStatus).toBe('active');
    const again = await manager.refreshSeatsAfterJoin('hvh-game');
    expect(again).toBe(session);
    session.terminate();
  });

  it('drops a started game that was closed, and shows it as ended from then on', async () => {
    const manager = new GameSessionManager(createMockIo() as any, new Map());
    const row = { ...gameRow(false, 'active'), gameState: { aiOpponents: { count: 1 } } };
    mockGameFindUnique.mockResolvedValue(row);
    const session = await manager.getOrCreateSession('hvh-game');
    expect(session.getGameState().gameStatus).toBe('active');

    expect(await manager.refreshSeatsAfterJoin('hvh-game', true)).toBeUndefined();
    expect(manager.getSession('hvh-game')).toBeUndefined();

    mockGameFindUnique.mockResolvedValue({ ...row, status: 'abandoned', winnerId: null });
    const reopened = await manager.getOrCreateSession('hvh-game');
    expect(reopened.getGameState().gameStatus).toBe('abandoned');
    expect(reopened.getFinalResult()).toMatchObject({ reason: 'abandonment' });
    expect(reopened.getFinalResult()).not.toHaveProperty('winner');
    manager.stopCleanupInterval();
  });

  it('does nothing when no session is open', async () => {
    const manager = new GameSessionManager(createMockIo() as any, new Map());
    expect(await manager.refreshSeatsAfterJoin('hvh-game')).toBeUndefined();
  });
});
