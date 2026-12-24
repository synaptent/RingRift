/**
 * Overlapping AI turns: a superseded or outdated AI result is never applied.
 *
 * A newer maybePerformAITurn call (join, watchdog, downgrade answer) replaced
 * the shared abort controller, so the older call checked the new controller
 * and applied its stale move; the engine then rejected it and a spurious
 * "continue with a weaker AI?" prompt followed.
 */

import { Server as SocketIOServer } from 'socket.io';
import { GameSession } from '../../src/server/game/GameSession';
import { globalAIEngine } from '../../src/server/game/ai/AIEngine';
import { AIServiceClient } from '../../src/server/services/AIServiceClient';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';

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
    recordAIRequest: jest.fn(),
    recordAIRequestDuration: jest.fn(),
    recordAIRequestLatencyMs: jest.fn(),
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

function gameRow(gameState: unknown = null) {
  return {
    id: 'test-game-id',
    boardType: 'square8',
    status: 'active',
    maxPlayers: 2,
    isRated: false,
    player1: { id: 'player-1', username: 'P1' },
    player2: { id: 'player-2', username: 'P2' },
    timeControl: JSON.stringify({ type: 'rapid', initialTime: 600000, increment: 0 }),
    gameState: gameState === null ? null : JSON.stringify(gameState),
    rngSeed: null,
    moves: [],
  };
}

async function makeSession(gameState: unknown = null) {
  const io = createMockIo();
  const session = new GameSession('test-game-id', io, {} as never, new Map());
  mockGameFindUnique.mockResolvedValue(gameRow(gameState));
  await session.initialize();
  return { io, session };
}

const engine = globalAIEngine as unknown as { getAIConfig: jest.Mock };

function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((r) => (resolve = r));
  return { promise, resolve };
}

async function aiSeatSession() {
  const { io, session } = await makeSession();
  const s = session as any;
  const fake = JSON.parse(JSON.stringify(s.gameEngine.getGameState()));
  fake.players[0].type = 'ai';
  fake.currentPlayer = 1;
  fake.gameStatus = 'active';
  fake.moveHistory = [];
  s.gameEngine.getGameState = () => fake;
  const applyMove = jest.fn(async (m: unknown) => {
    fake.moveHistory.push(m);
    fake.currentPlayer = 2;
    return { success: true };
  });
  s.rulesFacade = { applyMove };
  s.persistAIMove = jest.fn().mockResolvedValue(undefined);
  s.broadcastUpdate = jest.fn().mockResolvedValue(undefined);
  s.updateDiagnostics = jest.fn();
  s.rememberAIMoveTelemetry = jest.fn();
  return { io, session, s, fake, applyMove };
}

const reply = (to: number) => ({
  move: { type: 'place_ring', player: 1, to: { x: to, y: 0 }, placementCount: 1 },
  telemetry: { fallbackUsed: false },
});

describe('GameSession overlapping AI turns', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    engine.getAIConfig.mockReturnValue({ difficulty: 8, mode: 'service' });
  });

  it.each(['pendingAI', 'savingOpponentDecision'])(
    'does not retry a paused opponent during %s',
    async (flag) => {
      const { s, session } = await aiSeatSession();
      const play = jest.spyOn(session, 'maybePerformAITurn').mockResolvedValue();
      try {
        s.lastAITurnCheck = Date.now() - 20000;
        s[flag] = flag === 'pendingAI' ? { offer: {} } : true;
        await s.checkAIWatchdog();
        expect(play).not.toHaveBeenCalled();
        s[flag] = null;
        await s.checkAIWatchdog();
        expect(play).not.toHaveBeenCalled();
        s.lastAITurnCheck = Date.now() - 20000;
        await s.checkAIWatchdog();
        expect(play).toHaveBeenCalledTimes(1);
      } finally {
        session.terminate();
      }
    }
  );

  it('applies only the newest of two overlapping AI turns', async () => {
    const { s, applyMove } = await aiSeatSession();
    const first = deferred<unknown>();
    const second = deferred<unknown>();
    s.getAIMoveResultWithTimeout = jest
      .fn()
      .mockReturnValueOnce(first.promise)
      .mockReturnValueOnce(second.promise);

    const a = s.maybePerformAITurn();
    const b = s.maybePerformAITurn();
    second.resolve(reply(2));
    await b;
    first.resolve(reply(1));
    await a;

    expect(applyMove).toHaveBeenCalledTimes(1);
    expect(applyMove.mock.calls[0][0]).toMatchObject({ to: { x: 2, y: 0 } });
    expect(s.pendingAI).toBeNull();
  });

  it('cancels only the superseded HTTP request and leaves the active one running', async () => {
    const { s, applyMove } = await aiSeatSession();
    const first = deferred<unknown>();
    const second = deferred<unknown>();
    const request = jest
      .fn()
      .mockReturnValueOnce(first.promise)
      .mockReturnValueOnce(second.promise);
    s.getAIMoveResultWithTimeout = request;
    const a = s.maybePerformAITurn();
    const b = s.maybePerformAITurn();
    const signals = request.mock.calls.map((args) => args[3].signal);
    first.resolve(reply(1));
    second.resolve(reply(2));
    await Promise.all([a, b]);
    expect(signals[0]?.aborted).toBe(true);
    expect(signals[1]?.aborted).toBe(false);
    expect(applyMove).toHaveBeenCalledTimes(1);
  });

  it('aborts transport before offering a retry on timeout', async () => {
    const { s, applyMove } = await aiSeatSession();
    const request = jest
      .fn()
      .mockRejectedValue(Object.assign(new Error('timeout'), { isTimeout: true }));
    s.getAIMoveResultWithTimeout = request;
    const offered = jest.fn(async () => request.mock.calls[0][3].signal?.aborted);
    s.offerLocalOpponent = offered;
    await s.maybePerformAITurn();
    expect(offered).toHaveBeenCalledWith(expect.anything(), 'timeout');
    await expect(offered.mock.results[0].value).resolves.toBe(true);
    expect(applyMove).not.toHaveBeenCalled();
  });

  describe('with a busy AI service', () => {
    const position = new CanonicalReplayEngine({
      gameId: 'busy-service',
      boardType: 'square8',
      numPlayers: 2,
      strictReplay: true,
    }).getState();
    /** The session asks the real client, whose service is busy at first. */
    async function busyTurn() {
      const table = await aiSeatSession();
      const client = new AIServiceClient('http://ai.test');
      const busy = Object.assign(new Error('busy'), {
        response: { status: 503, data: { detail: 'ai_turn_in_progress' }, headers: {} },
      });
      const post = jest
        .spyOn((client as any).client, 'post')
        .mockRejectedValueOnce(busy)
        .mockRejectedValueOnce(busy)
        .mockResolvedValue({ data: { move: reply(4).move } });
      table.s.getAIMoveResultWithTimeout = async (
        player: number,
        _state: unknown,
        _timeout: number,
        options: object
      ) => {
        const { move } = await client.getAIMove(position, player, 5, undefined, 1, options);
        return { move, telemetry: { fallbackUsed: false } };
      };
      table.s.offerLocalOpponent = jest.fn();
      return { ...table, post };
    }
    beforeEach(() => jest.useFakeTimers());
    afterEach(() => {
      jest.clearAllTimers();
      jest.useRealTimers();
    });

    it('plays the move once, without calling the opponent unreachable', async () => {
      const { s, post, applyMove } = await busyTurn();
      const turn = s.maybePerformAITurn();
      await jest.advanceTimersByTimeAsync(10_000);
      await turn;
      expect(post).toHaveBeenCalledTimes(3);
      expect(applyMove).toHaveBeenCalledTimes(1);
      expect(s.offerLocalOpponent).not.toHaveBeenCalled();
    });

    it('plays one move when a second turn starts during the wait', async () => {
      const { s, post, applyMove } = await busyTurn();
      const first = s.maybePerformAITurn();
      await jest.advanceTimersByTimeAsync(500);
      const second = s.maybePerformAITurn();
      await jest.advanceTimersByTimeAsync(10_000);
      await Promise.all([first, second]);
      // One request by the first turn, two by the second.
      expect(post).toHaveBeenCalledTimes(3);
      expect(applyMove).toHaveBeenCalledTimes(1);
      expect(s.offerLocalOpponent).not.toHaveBeenCalled();
    });

    it('drops the move if the position has changed during the wait', async () => {
      const { s, fake, applyMove } = await busyTurn();
      const turn = s.maybePerformAITurn();
      await jest.advanceTimersByTimeAsync(500);
      fake.moveHistory.push({});
      await jest.advanceTimersByTimeAsync(10_000);
      await turn;
      expect(applyMove).not.toHaveBeenCalled();
      expect(s.offerLocalOpponent).not.toHaveBeenCalled();
    });
  });

  it('drops the AI move when the game ends while the AI is thinking', async () => {
    const { s, fake, applyMove } = await aiSeatSession();
    const pending = deferred<unknown>();
    s.getAIMoveResultWithTimeout = jest.fn().mockReturnValue(pending.promise);

    const turn = s.maybePerformAITurn();
    fake.gameStatus = 'completed';
    pending.resolve(reply(3));
    await turn;

    expect(applyMove).not.toHaveBeenCalled();
  });
});
