import type { Server as SocketIOServer } from 'socket.io';
import { GameSession } from '../../src/server/game/GameSession';
import type { PythonRulesClient } from '../../src/server/services/PythonRulesClient';
import { getDatabaseClient } from '../../src/server/database/connection';
import { getAIServiceClient } from '../../src/server/services/AIServiceClient';
import { globalAIEngine } from '../../src/server/game/ai/AIEngine';
import { markCompleted, markInFlight, markQueued } from '../../src/shared/stateMachines/aiRequest';

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
}));

jest.mock('../../src/server/services/AIServiceClient', () => ({
  getAIServiceClient: jest.fn(),
}));

jest.mock('../../src/server/services/hostedHistory', () => ({
  verifyHostedHistory: jest.fn().mockResolvedValue(undefined),
}));

function makeFakeIO() {
  const emit = jest.fn();
  const to = jest.fn(() => ({ emit }));
  return {
    to,
    emit,
    sockets: {
      adapter: { rooms: new Map<string, Set<string>>() },
      sockets: new Map<string, unknown>(),
    },
  } as unknown as SocketIOServer & { emit: jest.Mock; to: jest.Mock };
}

function makeSession(withLock?: <T>(op: () => Promise<T>) => Promise<T>) {
  const io = makeFakeIO();
  const pythonClient = {} as PythonRulesClient;
  const userSockets = new Map<string, string>();
  const session = new GameSession('game-safety-1', io, pythonClient, userSockets, withLock);
  return { session, io };
}

describe('GameSession safety, watchdog, and lifecycle regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('checkAIWatchdog recovers stalled AI turns after a completed prior AI request and acquires withLock', async () => {
    const lockCalls: string[] = [];
    const withLock = async <T>(op: () => Promise<T>): Promise<T> => {
      lockCalls.push('enter');
      try {
        return await op();
      } finally {
        lockCalls.push('exit');
      }
    };
    const { session } = makeSession(withLock);
    const internal = session as unknown as {
      gameEngine: { getGameState: () => unknown };
      aiRequestState: unknown;
      lastAITurnCheck: number;
      checkAIWatchdog: () => Promise<void>;
      maybePerformAITurn: jest.Mock;
    };

    internal.gameEngine = {
      getGameState: () => ({
        gameStatus: 'active',
        currentPlayer: 2,
        currentPhase: 'ring_placement',
        players: [
          { id: 'u1', playerNumber: 1, type: 'human' },
          { id: 'ai-2', playerNumber: 2, type: 'ai' },
        ],
      }),
    };
    // Prior AI turn finished -> state is 'completed' (NOT 'idle')
    const completed = markCompleted(
      markInFlight(markQueued(Date.now() - 30_000, 10_000), Date.now() - 30_000, 10_000)
    );
    internal.aiRequestState = completed;
    internal.lastAITurnCheck = Date.now() - 20_000;
    const maybeSpy = jest.spyOn(session, 'maybePerformAITurn').mockResolvedValue(undefined);

    await internal.checkAIWatchdog();

    expect(maybeSpy).toHaveBeenCalledTimes(1);
    expect(lockCalls).toEqual(['enter', 'exit']);
  });

  it('initialize handles JSON-null gameState and converts Prisma object timeControl initialTime to ms', async () => {
    const mockedDb = getDatabaseClient as jest.Mock;

    // Prisma JSON object timeControl (180s blitz -> 180_000 ms, not 600_000 ms) + string "null" gameState
    mockedDb.mockReturnValue({
      game: {
        findUnique: jest.fn().mockResolvedValue({
          id: 'game-safety-1',
          boardType: 'square8',
          status: 'active',
          isRated: false,
          maxPlayers: 2,
          timeControl: { type: 'blitz', initialTime: 180, increment: 2 },
          gameState: 'null',
          player1: { id: 'u1', username: 'Alice' },
          player2: { id: 'u2', username: 'Bob' },
          player3: null,
          player4: null,
          moves: [],
        }),
      },
    });
    const { session: s1 } = makeSession();
    await s1.initialize();
    expect(s1.getGameState().players[0].timeRemaining).toBeLessThanOrEqual(180_000);
    expect(s1.getGameState().players[0].timeRemaining).toBeGreaterThan(170_000);
    s1.terminate('session_cleanup');
  });

  it('initialize rejects unsupported boardType with a clear error', async () => {
    (getDatabaseClient as jest.Mock).mockReturnValue({
      game: {
        findUnique: jest.fn().mockResolvedValue({
          id: 'game-safety-1',
          boardType: 'nonexistent_board',
          status: 'waiting',
          isRated: false,
          maxPlayers: 2,
          timeControl: null,
          gameState: '{}',
          player1: { id: 'u1', username: 'Alice' },
          player2: null,
          player3: null,
          player4: null,
          moves: [],
        }),
      },
    });
    const { session } = makeSession();
    await expect(session.initialize()).rejects.toThrow(/Unsupported board type/i);
  });

  it('handlePlayerMoveFromHttp rejects primitive/array JSON position payloads without calling rulesFacade', async () => {
    (getDatabaseClient as jest.Mock).mockReturnValue({
      game: {
        findUnique: jest.fn().mockResolvedValue({ status: 'active' }),
      },
    });
    const { session } = makeSession();
    const applyMove = jest.fn();
    const internal = session as unknown as {
      gameEngine: { getGameState: () => unknown };
      rulesFacade: { applyMove: jest.Mock };
    };
    internal.gameEngine = {
      getGameState: () => ({
        players: [{ id: 'u1', playerNumber: 1, type: 'human' }],
        spectators: [],
      }),
    };
    internal.rulesFacade = { applyMove };

    await expect(
      session.handlePlayerMoveFromHttp('u1', { moveType: 'place_ring', position: '123' })
    ).rejects.toThrow(/Invalid move position payload/i);

    await expect(
      session.handlePlayerMoveFromHttp('u1', { moveType: 'place_ring', position: '[]' })
    ).rejects.toThrow(/Invalid move position payload/i);

    expect(applyMove).not.toHaveBeenCalled();
  });

  it('terminate cancels pending wsHandler choices and broadcastUpdate stops AI watchdog on game_over', async () => {
    const { session } = makeSession();
    const cancelAllChoices = jest.fn();
    const internal = session as unknown as {
      wsHandler: { cancelAllChoices: jest.Mock };
      aiWatchdogHandle: NodeJS.Timeout | null;
      gameEngine: { getGameState: () => unknown; stopClocks: jest.Mock };
      broadcastUpdate: (res: unknown) => Promise<void>;
      startAIWatchdog: () => void;
    };
    internal.wsHandler = { cancelAllChoices };
    internal.gameEngine = {
      stopClocks: jest.fn(),
      getGameState: () => ({
        id: 'game-safety-1',
        boardType: 'square8',
        gameStatus: 'completed',
        currentPhase: 'game_over',
        currentPlayer: 1,
        players: [{ id: 'u1', playerNumber: 1, type: 'human' }],
        spectators: [],
        moveHistory: [],
        history: [],
        board: {
          stacks: new Map(),
          markers: new Map(),
          collapsedSpaces: new Map(),
          territories: new Map(),
          formedLines: [],
          eliminatedRings: {},
          size: 8,
          type: 'square8',
        },
      }),
    };

    internal.startAIWatchdog();
    expect(internal.aiWatchdogHandle).not.toBeNull();
    await internal.broadcastUpdate({
      success: true,
      gameResult: { winner: 1, reason: 'ring_elimination', finalScore: {} },
    });
    expect(internal.aiWatchdogHandle).toBeNull();

    cancelAllChoices.mockClear();
    session.terminate('session_cleanup');
    expect(cancelAllChoices).toHaveBeenCalledTimes(1);
  });

  it('maybePerformAITurn resets aiRequestState when local decision candidates are empty', async () => {
    const { session } = makeSession();
    const internal = session as unknown as {
      localOpponents: Set<string>;
      gameEngine: { getGameState: () => unknown; getValidMoves: () => unknown[] };
    };
    internal.localOpponents.add('ai-2');
    internal.gameEngine = {
      getGameState: () => ({
        id: 'game-safety-1',
        gameStatus: 'active',
        currentPlayer: 2,
        currentPhase: 'line_processing',
        moveHistory: [],
        players: [
          { id: 'u1', playerNumber: 1, type: 'human' },
          { id: 'ai-2', playerNumber: 2, type: 'ai', aiDifficulty: 5 },
        ],
      }),
      getValidMoves: () => [],
    };
    jest.spyOn(globalAIEngine, 'getAIConfig').mockReturnValue({
      difficulty: 5,
      aiType: 'heuristic',
    } as ReturnType<typeof globalAIEngine.getAIConfig>);

    await session.maybePerformAITurn();
    expect(session.getLastAIRequestStateForTesting().kind).toBe('idle');
  });

  it('evaluateAndBroadcastPosition does not emit after session termination', async () => {
    const { session, io } = makeSession();
    let resolveEval!: (v: unknown) => void;
    const evalPromise = new Promise((r) => {
      resolveEval = r;
    });
    (getAIServiceClient as jest.Mock).mockReturnValue({
      evaluatePositionMulti: jest.fn(() => evalPromise),
    });

    const internal = session as unknown as {
      evaluateAndBroadcastPosition: (s: unknown) => Promise<void>;
    };
    const p = internal.evaluateAndBroadcastPosition({
      boardType: 'square8',
    });
    session.terminate('session_cleanup');
    resolveEval({
      move_number: 1,
      board_type: 'square8',
      per_player: {},
      engine_profile: 'test',
      evaluation_scale: 'cp',
      generated_at: new Date().toISOString(),
    });
    await p;

    expect(io.to).not.toHaveBeenCalled();
  });
});
