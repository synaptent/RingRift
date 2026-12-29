/** Someone leaves an online game of three or four and the others play on (RR-CANON-R185). */
import type { Move as Row } from '@prisma/client';
import { Server as SocketIOServer } from 'socket.io';
import { getDatabaseClient } from '../../src/server/database/connection';
import { GameSession } from '../../src/server/game/GameSession';
import { GameRecordRepository } from '../../src/server/services/GameRecordRepository';
import { departedSeats, departureRulesForNewGame } from '../../src/shared/engine/departures';
import { hashGameStateSHA256 } from '../../src/shared/engine/core';
import { PlayerMovePayloadSchema } from '../../src/shared/validation/websocketSchemas';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: jest.fn() }));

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

type Session = GameSession & { maybePerformAITurn: () => Promise<void> };

/** One saved game of three, in memory, with the real save code. */
function setUp(options: { ai?: number; rated?: boolean } = {}) {
  const people = 3 - (options.ai ?? 0);
  const users = [1, 2, 3].map((n) => ({ id: `player-${n}`, username: `P${n}` }));
  const rows: Row[] = [];
  const seat = (n: number) => (n <= people ? users[n - 1] : null);
  const saved = {
    id: 'play-on',
    boardType: 'square8',
    status: 'active',
    maxPlayers: 3,
    isRated: options.rated ?? false,
    player1Id: seat(1)?.id ?? null,
    player2Id: seat(2)?.id ?? null,
    player3Id: seat(3)?.id ?? null,
    player4Id: null,
    player1: seat(1),
    player2: seat(2),
    player3: seat(3),
    player4: null,
    timeControl: { type: 'rapid', initialTime: 600, increment: 5 },
    gameState: JSON.stringify({
      rulesOptions: departureRulesForNewGame(3),
      ...(options.ai && {
        aiOpponents: { count: options.ai, difficulty: [4, 4], mode: 'service' },
      }),
    }),
    winnerId: null as string | null,
    createdAt: new Date(0),
    rngSeed: 1234,
    ratingJob: null as { gameId: string } | null,
    moves: rows,
  };
  const ratings = new Map(users.map((user) => [user.id, 1500]));
  const tx = {
    user: {
      findMany: async () => users.map(({ id }) => ({ id, rating: 1500, gamesPlayed: 30 })),
      update: async ({ where, data }: { where: { id: string }; data: { rating: number } }) =>
        ratings.set(where.id, data.rating),
    },
    ratingHistory: { count: async () => 0, create: async () => ({}) },
    gameRatingJob: {
      deleteMany: async () => {
        saved.ratingJob = null;
        return { count: 1 };
      },
    },
    game: {
      findUniqueOrThrow: async () => saved,
      findUnique: async () => saved,
      update: async ({ data }: { data: { ratingJob?: unknown } }) => {
        const { ratingJob, ...rest } = data;
        return Object.assign(saved, rest, ratingJob && { ratingJob: { gameId: saved.id } });
      },
    },
    move: {
      findFirst: async () => rows[rows.length - 1] ?? null,
      findMany: async () => rows,
      createMany: async ({ data }: { data: Row[] }) => {
        for (const row of data) rows.push({ ...row, id: `row-${row.moveNumber}` });
        return { count: data.length };
      },
    },
    $queryRaw: async () => [],
  };
  (getDatabaseClient as jest.Mock).mockReturnValue({
    ...tx,
    $transaction: (run: (arg: typeof tx) => unknown) => run(tx),
  });
  const io = {
    to: jest.fn().mockReturnThis(),
    emit: jest.fn(),
    sockets: { adapter: { rooms: new Map() }, sockets: new Map() },
  };
  const sessions: Session[] = [];
  const open = async () => {
    const session = new GameSession(
      saved.id,
      io as unknown as SocketIOServer,
      {} as never,
      new Map()
    ) as unknown as Session;
    sessions.push(session);
    jest.spyOn(session, 'maybePerformAITurn').mockResolvedValue(undefined);
    await session.initialize();
    return session;
  };
  const gameOvers = () => io.emit.mock.calls.filter(([event]) => event === 'game_over');
  return {
    saved,
    rows,
    ratings,
    open,
    gameOvers,
    close: () => sessions.forEach((s) => s.terminate()),
  };
}

/** Plays the first legal moves of the player to move until the turn passes. */
async function act(session: Session, steps = 99) {
  const { currentPlayer: seat, players } = session.getGameState();
  const user = players.find((p) => p.playerNumber === seat)!.id;
  for (let i = 0; i < steps && session.getGameState().currentPlayer === seat; i++) {
    const [move] = session.getValidMoves(seat);
    await session.handlePlayerMoveById({ userId: user } as never, move.id);
  }
}
/** Lets work that runs in the background finish. Nothing here waits for a timer. */
const settle = async () => {
  for (let i = 0; i < 500; i++) await Promise.resolve();
};
const summary = (session: Session) => {
  const state = session.getGameState();
  return [state.currentPlayer, state.currentPhase, state.gameStatus, departedSeats(state)];
};

describe('someone leaves an online game of three', () => {
  let game: ReturnType<typeof setUp>;
  afterEach(() => game.close());

  it('saves a resignation as a move and goes on, also after a restart', async () => {
    game = setUp();
    const session = await game.open();
    await act(session, 1);
    expect(await session.handlePlayerResignationByUserId('player-1')).toBe('plays_on');
    expect(summary(session)).toEqual([2, 'ring_placement', 'active', [1]]);
    expect(game.rows[game.rows.length - 1]).toMatchObject({
      moveType: 'resign',
      playerId: 'player-1',
      moveNumber: 2,
    });
    expect(game.saved.status).toBe('active');
    expect(game.gameOvers()).toEqual([]);
    // Leaving again does nothing.
    expect(await session.handlePlayerResignationByUserId('player-1')).toBeNull();

    const restarted = await game.open();
    expect(hashGameStateSHA256(restarted.getGameState())).toBe(
      hashGameStateSHA256(session.getGameState())
    );
    await act(restarted);
    expect(summary(restarted)).toEqual([3, 'ring_placement', 'active', [1]]);
  });

  it('keeps a departure during another turn through a restart', async () => {
    game = setUp();
    const session = await game.open();
    await act(session, 1);
    expect(await session.handlePlayerResignationByUserId('player-3')).toBe('plays_on');
    expect(summary(session)).toEqual([1, 'movement', 'active', []]);
    expect(game.rows).toHaveLength(1);
    expect(JSON.parse(game.saved.gameState)._internalState.pendingLeavers).toEqual([3]);

    const restarted = await game.open();
    await act(restarted);
    expect(summary(restarted)).toEqual([2, 'ring_placement', 'active', [3]]);
    expect(game.rows[game.rows.length - 1]).toMatchObject({
      moveType: 'resign',
      playerId: 'player-3',
    });
    // Two are left, and then one.
    expect(await restarted.handlePlayerResignationByUserId('player-2')).toMatchObject({
      winner: 1,
      reason: 'resignation',
      finalRanking: { ranks: { 1: 1, 2: 2, 3: 3 } },
    });
    expect(game.saved).toMatchObject({ status: 'completed', winnerId: 'player-1' });
    const record = await new GameRecordRepository().getGameRecord('play-on');
    expect(record).toMatchObject({ winner: 1, outcome: 'resignation' });
  });

  it('rates the players once, at the end, by who left first', async () => {
    game = setUp({ rated: true });
    const session = await game.open();
    await session.handlePlayerResignationByUserId('player-1');
    expect([...game.ratings.values()]).toEqual([1500, 1500, 1500]);
    await session.handlePlayerResignationByUserId('player-2');
    const [first, second, winner] = [...game.ratings.values()];
    expect(first).toBeLessThan(second);
    expect(second).toBe(1500);
    expect(winner).toBeGreaterThan(1500);
    expect(game.saved.ratingJob).toBeNull();
  });

  it('removes a disconnected player only while somebody else is there', async () => {
    game = setUp();
    const session = await game.open();
    expect(await session.handleAbandonmentForDisconnectedPlayer(2, true)).toBe('plays_on');
    expect(summary(session)).toEqual([1, 'ring_placement', 'active', [2]]);
    // Nobody is left to play on.
    expect(await session.handleAbandonmentForDisconnectedPlayer(1, false)).toMatchObject({
      reason: 'abandonment',
    });
    expect(session.getGameState().gameStatus).not.toBe('active');
  });

  it('goes on after a clock runs out, and that clock stays at zero', async () => {
    jest.useFakeTimers();
    try {
      game = setUp();
      const session = await game.open();
      const clocks = (session as any).gameEngine.clockManager;
      clocks.isDisabled = false;
      clocks.startTimer({ playerNumber: 1, timeRemaining: 5, isAI: false });
      jest.advanceTimersByTime(5);
      await settle();
      expect(summary(session)).toEqual([2, 'ring_placement', 'active', [1]]);
      expect(session.getGameState().players[0].timeRemaining).toBe(0);
      expect(game.rows).toEqual([expect.objectContaining({ moveType: 'timeout' })]);
      expect(game.gameOvers()).toEqual([]);
    } finally {
      jest.useRealTimers();
    }
  });

  it('starts the turn of a computer that is next, and asks a remaining person about it', async () => {
    game = setUp({ ai: 1 });
    const session = await game.open();
    await act(session);
    expect((session as any).aiHostId).toBe('player-1');
    (session.maybePerformAITurn as jest.Mock).mockClear();
    expect(await session.handlePlayerResignationByUserId('player-2')).toBe('plays_on');
    await settle();
    expect(summary(session)).toEqual([3, 'ring_placement', 'active', [2]]);
    expect(session.maybePerformAITurn).toHaveBeenCalled();
    expect(await session.handlePlayerResignationByUserId('player-1')).toMatchObject({ winner: 3 });
    expect((session as any).aiHostId).toBeUndefined();
  });

  it('lets two computers finish after the only person resigns', async () => {
    game = setUp({ ai: 2 });
    const session = await game.open();
    expect(await session.handlePlayerResignationByUserId('player-1')).toBe('plays_on');
    await settle();
    expect(summary(session)).toEqual([2, 'ring_placement', 'active', [1]]);
    expect(session.maybePerformAITurn).toHaveBeenCalled();
  });
});

describe('passing a step the way the page does, by type', () => {
  let game: ReturnType<typeof setUp>;
  afterEach(() => game.close());

  const pass = async (session: Session, moveType: string) => {
    const { currentPlayer, moveHistory, players } = session.getGameState();
    const position = JSON.stringify({ to: { x: 0, y: 0 } });
    const moveNumber = moveHistory.length + 1;
    const payload = { gameId: 'play-on', move: { moveNumber, position, moveType } };
    const { move } = PlayerMovePayloadSchema.parse(payload);
    const user = players.find((p) => p.playerNumber === currentPlayer)!.id;
    return session.handlePlayerMoveFromHttp(user, move);
  };

  it('lets a player with no rings left to place go on to move', async () => {
    game = setUp();
    const session = await game.open();
    for (const seat of [1, 2, 3]) {
      expect(session.getGameState().currentPlayer).toBe(seat);
      await act(session);
    }
    for (const player of (session as any).gameEngine.gameState.players) player.ringsInHand = 0;
    expect(summary(session)).toEqual([1, 'ring_placement', 'active', []]);
    expect(session.getValidMoves(1).map((m) => m.type)).toEqual(['no_placement_action']);

    await pass(session, 'no_placement_action');
    expect(summary(session)).toEqual([1, 'movement', 'active', []]);
    expect(game.rows[game.rows.length - 1].moveType).toBe('no_placement_action');
    expect(session.getValidMoves(1).some((m) => m.type === 'move_stack')).toBe(true);
  });

  it('lets a player decline a jump', async () => {
    game = setUp();
    const session = await game.open();
    const seat = () => session.getGameState().currentPlayer;
    const inCapture = () => session.getGameState().currentPhase === 'capture';
    for (let i = 0; i < 60 && !inCapture(); i++) await act(session, 1);
    expect(inCapture()).toBe(true);
    const player = seat();
    const before = game.rows.length;
    await pass(session, 'skip_capture');
    expect(game.rows[before].moveType).toBe('skip_capture');
    expect(seat()).not.toBe(player);
  });

  it('does not let a player pass a step they must play', async () => {
    game = setUp();
    const session = await game.open();
    await expect(pass(session, 'no_placement_action')).rejects.toThrow('cannot be passed');
    await act(session, 1);
    await expect(pass(session, 'no_movement_action')).rejects.toThrow('cannot be passed');
    await expect(pass(session, 'no_line_action')).rejects.toThrow('cannot be passed');
    expect(summary(session)).toEqual([1, 'movement', 'active', []]);
    expect(game.rows).toHaveLength(1);
  });
});
