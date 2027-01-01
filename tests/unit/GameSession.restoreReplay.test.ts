/**
 * Restoring a session after a server restart rebuilds the same game.
 *
 * Replayed moves were not awaited (each was checked against the starting
 * position and most failed silently), were rebuilt from type/from/to only
 * (dropping captureTarget, placementCount and decision fields), and an
 * active human-vs-human game stayed "waiting" in the engine.
 */

import { Server as SocketIOServer } from 'socket.io';
import { GamePersistenceService } from '../../src/server/services/GamePersistenceService';
import { GameSession } from '../../src/server/game/GameSession';
import { hashGameStateSHA256 } from '../../src/shared/engine/core';
import { scorePosition } from '../../src/shared/engine/finalScore';
import { isLastPlayerWithRings } from '../../src/shared/engine/turnStartLps';
import type { GameState } from '../../src/shared/types/game';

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

function record(gameId: string) {
  return {
    id: gameId,
    boardType: 'square8',
    status: 'active',
    maxPlayers: 2,
    isRated: false,
    player1Id: 'player-1',
    player2Id: 'player-2',
    player3Id: null,
    player4Id: null,
    player1: { id: 'player-1', username: 'P1' },
    player2: { id: 'player-2', username: 'P2' },
    timeControl: { type: 'rapid', initialTime: 600000, increment: 0 },
    gameState: null,
    rngSeed: 1234,
    moves: [] as unknown[],
  };
}

function boardKey(state: GameState) {
  const b = state.board as unknown as {
    stacks: Map<string, unknown>;
    markers: Map<string, unknown>;
    collapsedSpaces: Map<string, unknown>;
  };
  const ser = (m: Map<string, unknown>) =>
    JSON.stringify([...m.entries()].sort(([a], [b2]) => (a < b2 ? -1 : 1)));
  return [ser(b.stacks), ser(b.markers), ser(b.collapsedSpaces)].join('|');
}

describe('GameSession restore after restart', () => {
  describe('stored move type fallback', () => {
    const row = {
      id: 'row-1',
      gameId: 'fallback',
      playerId: 'player-1',
      moveNumber: 1,
      moveType: 'place_ring' as const,
      timestamp: new Date(0),
      position: {},
    };
    const data = { id: '', player: 1, type: '', placementCount: 1 };

    it.each([
      ['object', data],
      ['JSON', JSON.stringify(data)],
      ['omitted type', { player: 1 }],
    ] as const)('rejects a placement with no destination (%s)', async (_, moveData) => {
      const game = record(row.gameId);
      game.moves.push({ ...row, moveData });
      mockGameFindUnique.mockResolvedValue(game);
      const session = new GameSession(game.id, createMockIo(), {} as never, new Map());
      try {
        await expect(session.initialize()).rejects.toThrow('Missing or invalid replay destination');
      } finally {
        session.terminate();
      }
    });

    it.each([
      { x: 0, y: 0 },
      { x: 4, y: 3 },
    ])('keeps the stored position %j', (to) => {
      expect(
        GamePersistenceService.deserializeMove({ ...row, moveData: data, position: { to } })
      ).toMatchObject({ id: '', type: 'place_ring', to });
    });

    it.each([false, true])(
      'restores a legacy running clock after a placement (checkpoint %s)',
      async (checkpoint) => {
        const to = { x: 3, y: 4 };
        const game = record(row.gameId);
        game.moves.push({
          ...row,
          position: { to },
          moveData: {
            ...data,
            id: row.id,
            moveNumber: 1,
            type: row.moveType,
            timestamp: row.timestamp.toISOString(),
            to,
          },
        });
        mockGameFindUnique.mockResolvedValue(game);
        const open = () => new GameSession(game.id, createMockIo(), {} as never, new Map());
        const earlier = open();
        const resumed = open();
        try {
          await earlier.initialize();
          const state = earlier.getGameState();
          expect(state.currentPlayer).toBe(1);
          const players = state.players.map((p) => ({ ...p, timeRemaining: 599_999_000 }));
          mockGameFindUnique.mockResolvedValue({
            ...game,
            timeControl: null,
            gameState: {
              ...(checkpoint && {
                _checkpoint: 1,
                _stateHash: hashGameStateSHA256(state),
                players,
              }),
              _restartClock: {
                checkpoint: 1,
                playerId: 'player-1',
                playerNumber: 1,
                timeRemaining: 599_990_000,
              },
            },
          });
          await resumed.initialize();
          expect(resumed.getGameState().players.map((p) => p.timeRemaining)).toEqual([
            599_990_000,
            checkpoint ? 599_999_000 : 600_000_000,
          ]);
        } finally {
          earlier.terminate();
          resumed.terminate();
        }
      }
    );

    it('keeps a coordinate-free no-action', () => {
      expect(
        GamePersistenceService.deserializeMove({
          ...row,
          moveType: 'no_placement_action',
          moveData: data,
        }).type
      ).toBe('no_placement_action');
    });
  });

  it.each(['expire', 'terminate', 'restart same seat'])(
    'serializes expiry with the live turn and save (%s)',
    async (mode) => {
      jest.useFakeTimers();
      let run!: () => Promise<void>;
      let lockCalls = 0;
      const lock = async <T>(operation: () => Promise<T>) => {
        lockCalls++;
        run = async () => {
          await operation();
        };
        return undefined as T;
      };
      const io = createMockIo();
      const session = new GameSession('short-clock', io, {} as never, new Map(), lock);
      mockGameFindUnique.mockResolvedValue(record('short-clock'));
      const finish = jest.spyOn(GamePersistenceService, 'finishGame').mockResolvedValue({});
      try {
        await session.initialize();
        const engine = (session as any).gameEngine;
        engine.clockManager.isDisabled = false;
        const start = () =>
          engine.clockManager.startTimer({ playerNumber: 1, timeRemaining: 5, isAI: false });
        start();
        jest.advanceTimersByTime(5);
        expect(session.getGameState().gameStatus).toBe('active');
        expect(finish).not.toHaveBeenCalled();
        expect(lockCalls).toBe(1);
        if (mode === 'terminate') session.terminate();
        if (mode === 'restart same seat') start();
        await run();
        if (mode !== 'expire') {
          expect(finish).not.toHaveBeenCalled();
          expect(session.getGameState().gameStatus).toBe('active');
          return;
        }
        expect(finish).toHaveBeenCalledTimes(1);
        expect(finish).toHaveBeenCalledWith(
          'short-clock',
          'player-2',
          expect.anything(),
          expect.objectContaining({ winner: 2, reason: 'timeout' })
        );
        expect(session.getGameState().players[0].timeRemaining).toBe(0);
        expect(session.getFinalResult()?.reason).toBe('timeout');
        expect(io.emit.mock.calls.filter(([event]) => event === 'game_over')).toHaveLength(1);
        await run();
        expect(finish).toHaveBeenCalledTimes(1);
      } finally {
        session.terminate();
        finish.mockRestore();
        jest.useRealTimers();
      }
    }
  );

  const restartClock = {
    checkpoint: 0,
    playerId: 'player-1',
    playerNumber: 1,
    timeRemaining: 284322,
  };
  const beforeFirstAction = () => ({
    ...record('on-hold'),
    timeControl: { type: 'rapid', initialTime: 300, increment: 5 },
    gameState: { _restartClock: restartClock },
  });
  it.each([
    [null, 580_000, 600_000],
    [null, 599_980_000, 600_000_000],
    [{ initialTime: 300000, increment: 5000 }, 295_000, 300_000],
    [{ initialTime: 300000, increment: 5000 }, 299_995_000, 300_000_000],
  ] as const)(
    'preserves the saved first clock for %j with %i ms left',
    async (timeControl, timeRemaining, other) => {
      mockGameFindUnique.mockResolvedValue({
        ...beforeFirstAction(),
        timeControl,
        gameState: { _restartClock: { ...restartClock, timeRemaining } },
      });
      const session = new GameSession('on-hold', createMockIo(), {} as never, new Map());
      try {
        await session.initialize();
        expect(session.getGameState().players.map((p) => p.timeRemaining)).toEqual([
          timeRemaining,
          other,
        ]);
      } finally {
        session.terminate();
      }
    }
  );

  it.each([
    [null, 600_000_001],
    [{ initialTime: 300000, increment: 5000 }, 300_000_001],
    [{ initialTime: 300, increment: 5 }, 300_001],
  ] as const)(
    'refuses to exceed the original clock allowance for %j',
    async (timeControl, timeRemaining) => {
      mockGameFindUnique.mockResolvedValue({
        ...beforeFirstAction(),
        timeControl,
        gameState: { _restartClock: { ...restartClock, timeRemaining } },
      });
      const session = new GameSession('on-hold', createMockIo(), {} as never, new Map());
      try {
        await expect(session.initialize()).rejects.toThrow(/saved running clock/i);
      } finally {
        session.terminate();
      }
    }
  );

  it('restores only the active human clock before the first action', async () => {
    mockGameFindUnique.mockResolvedValue(beforeFirstAction());
    const session = new GameSession('on-hold', createMockIo(), {} as never, new Map());
    try {
      await session.initialize();
      const state = session.getGameState();
      expect(state.players.map((p) => p.timeRemaining)).toEqual([284322, 300000]);
      expect(state.moveHistory).toEqual([]);
      expect(state.gameStatus).toBe('active');
    } finally {
      session.terminate();
    }
  });

  it.each([
    { checkpoint: 1 },
    { playerId: 'other' },
    { playerNumber: 2 },
    { timeRemaining: -1 },
    { timeRemaining: 300001 },
    { timeRemaining: '12000' },
    { timeRemaining: NaN },
  ])('refuses an invalid saved running clock %o', async (changed) => {
    mockGameFindUnique.mockResolvedValue({
      ...beforeFirstAction(),
      gameState: { _restartClock: { ...restartClock, ...changed } },
    });
    const session = new GameSession('on-hold', createMockIo(), {} as never, new Map());
    try {
      await expect(session.initialize()).rejects.toThrow(/saved running clock/i);
    } finally {
      session.terminate();
    }
  });

  function timeoutRow() {
    const result = {
      reason: 'timeout',
      winner: 2,
      finalScore: {
        ringsEliminated: { 1: 0, 2: 0 },
        territorySpaces: { 1: 0, 2: 0 },
        ringsRemaining: { 1: 18, 2: 18 },
      },
    };
    return {
      ...record('timeout'),
      status: 'completed',
      winnerId: 'player-2',
      outcome: result.reason,
      gameState: { result },
      finalScore: structuredClone(result.finalScore),
      finalState: {
        winner: 2,
        gameStatus: 'completed',
        currentPhase: 'game_over',
        players: [
          { playerNumber: 1, type: 'human', id: 'player-1', timeRemaining: 0 },
          { playerNumber: 2, type: 'human', id: 'player-2', timeRemaining: 591000 },
        ],
      },
    };
  }

  it('reopens a timeout before any move with the actual terminal clocks', async () => {
    mockGameFindUnique.mockResolvedValue(timeoutRow());
    const session = new GameSession('timeout', createMockIo(), {} as never, new Map());
    try {
      await session.initialize();
      expect(session.getGameState().players.map((p) => p.timeRemaining)).toEqual([0, 591000]);
      expect(session.getFinalResult()?.reason).toBe('timeout');
    } finally {
      session.terminate();
    }
  });

  describe('with a player whose account was removed for good', () => {
    const names = (session: GameSession) =>
      session.getGameState().players.map((p) => `${p.playerNumber} ${p.username}`);

    it.each([1, 2])('reopens a timeout before any move without player %i', async (seat) => {
      const row = timeoutRow();
      Object.assign(row, { [`player${seat}`]: null, [`player${seat}Id`]: null });
      // The database clears the winner together with the seat.
      if (seat === 2) Object.assign(row, { winnerId: null });
      mockGameFindUnique.mockResolvedValue(row);
      const session = new GameSession('timeout', createMockIo(), {} as never, new Map());
      try {
        await session.initialize();
        expect(names(session)).toEqual(
          seat === 1 ? ['1 Deleted Player', '2 P2'] : ['1 P1', '2 Deleted Player']
        );
        expect(session.getGameState().players.map((p) => p.timeRemaining)).toEqual([0, 591000]);
        expect(session.getFinalResult()).toMatchObject({ reason: 'timeout', winner: 2 });
      } finally {
        session.terminate();
      }
    });

    it('still refuses an empty seat in a game that has not ended', async () => {
      const row = { ...timeoutRow(), status: 'active', player1: null, player1Id: null };
      mockGameFindUnique.mockResolvedValue(row);
      const session = new GameSession('timeout', createMockIo(), {} as never, new Map());
      try {
        await expect(session.initialize()).rejects.toThrow();
      } finally {
        session.terminate();
      }
    });
  });

  it.each([
    'winner',
    'outcome',
    'score columns',
    'score on board',
    'clock owner',
    'clock sign',
    'clock seat',
    'missing winner',
    'clock loser credited',
    'live terminal',
    'terminal seat',
  ])('rejects a conflicting terminal %s', async (field) => {
    const game = timeoutRow();
    if (field === 'winner') game.winnerId = 'player-1';
    if (field === 'outcome') game.outcome = 'resignation';
    if (field === 'score columns') game.finalScore.ringsRemaining[2] = 17;
    if (field === 'score on board') {
      game.finalScore.territorySpaces[1] = 9;
      game.gameState.result.finalScore.territorySpaces[1] = 9;
    }
    if (field === 'clock owner') game.finalState.players[1].id = 'player-1';
    if (field === 'clock sign') game.finalState.players[1].timeRemaining = -1;
    if (field === 'clock seat') game.finalState.players[1].playerNumber = 1;
    if (field === 'clock loser credited') {
      game.gameState.result.winner = 1;
      game.winnerId = 'player-1';
      game.finalState.winner = 1;
    }
    if (field === 'missing winner') {
      Object.assign(game.gameState.result, { winner: undefined });
      Object.assign(game, { winnerId: null });
      Object.assign(game.finalState, { winner: undefined });
    }
    if (field === 'live terminal') game.status = 'active';
    if (field === 'terminal seat') game.finalState.winner = 1;
    mockGameFindUnique.mockResolvedValue(game);
    const session = new GameSession('timeout', createMockIo(), {} as never, new Map());
    try {
      await expect(session.initialize()).rejects.toThrow(/result|clock|winner|score|outcome/i);
    } finally {
      session.terminate();
    }
  });

  it('assigns stable action IDs and preserves historic blank IDs across restart', async () => {
    const game = record('stable-id');
    mockGameFindUnique.mockResolvedValue(game);
    const live = new GameSession(game.id, createMockIo(), {} as never, new Map());
    try {
      await live.initialize();
      const engine = (live as any).gameEngine;
      for (let n = 1; n <= 2; n++) {
        const { id, timestamp, moveNumber, ...move } = live.getValidMoves(1)[0];
        expect((await engine.makeMove(move)).success).toBe(true);
        const saved = live.getGameState().moveHistory[n - 1];
        expect(saved.id).toBe('move|stable-id|' + n);
        const raw = JSON.parse(JSON.stringify({ ...saved, id: '' }));
        expect(
          GamePersistenceService.deserializeMove({
            id: 'foreign-row',
            moveNumber: n,
            moveType: saved.type,
            timestamp: saved.timestamp,
            position: { to: saved.to },
            moveData: raw,
          } as never).id
        ).toBe('');
      }
    } finally {
      live.terminate();
    }
  });

  it('continues a mandatory multisegment capture after a JSON round trip and rejects a changed landing', async () => {
    const game = {
      ...record('chain-restart'),
      rngSeed: 712,
      gameState: { rulesOptions: { swapRuleEnabled: true } },
    };
    mockGameFindUnique.mockResolvedValue(game);
    const open = () => new GameSession(game.id, createMockIo(), {} as never, new Map());
    const live = open();
    const resumed = open();
    const conflict = open();
    try {
      await live.initialize();
      const engine = (live as any).gameEngine;
      engine.interactionManager = undefined;
      let seed = 712;
      for (let step = 0; step < 85; step++) {
        const state = live.getGameState();
        if (state.currentPhase === 'chain_capture') break;
        const options = live.getValidMoves(state.currentPlayer);
        seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
        const move = options.find((m) => m.type === 'swap_sides') ?? options[seed % options.length];
        const { id, timestamp, moveNumber, ...data } = move;
        expect((await engine.makeMove(data)).success).toBe(true);
      }
      const state = live.getGameState();
      expect(state.currentPhase).toBe('chain_capture');
      let swapped = false;
      game.moves = state.moveHistory.map((m) => {
        const actor = swapped ? 3 - m.player : m.player;
        if (m.type === 'swap_sides') swapped = true;
        return {
          moveNumber: m.moveNumber,
          moveType: m.type,
          timestamp: m.timestamp,
          id: m.id,
          playerId: 'player-' + actor,
          position: { from: m.from, to: m.to },
          moveData: JSON.parse(JSON.stringify(m)),
        };
      });
      const internal = engine.getInternalStateForPersistence();
      expect(internal.chainCaptureState).not.toHaveProperty('visitedPositions');
      expect(internal.chainCaptureState).not.toHaveProperty('availableMoves');
      const snapshot = {
        ...game.gameState,
        players: state.players,
        _stateHash: hashGameStateSHA256(state),
        _checkpoint: game.moves.length,
        _internalState: {
          ...internal,
          chainCaptureState: {
            ...internal.chainCaptureState,
            visitedPositions: {},
            availableMoves: [],
          },
        },
      };
      mockGameFindUnique.mockResolvedValue({ ...game, gameState: JSON.stringify(snapshot) });
      await resumed.initialize();
      const restoredChain = (resumed as any).gameEngine.chainCaptureState;
      expect(restoredChain.visitedPositions).toBeInstanceOf(Set);
      expect(restoredChain.visitedPositions).toEqual(engine.chainCaptureState.visitedPositions);
      const options = resumed.getValidMoves(state.currentPlayer);
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      const { id, timestamp, moveNumber, ...data } = options[seed % options.length];
      const expected = await engine.makeMove(data);
      expect(expected.success).toBe(true);
      const actual = await (resumed as any).gameEngine.makeMove(data);
      expect(actual.error).toBeUndefined();
      expect(actual.success).toBe(true);
      expect(boardKey(resumed.getGameState())).toBe(boardKey(live.getGameState()));
      snapshot._internalState.chainCaptureState.currentPosition = { x: 100, y: 100 };
      mockGameFindUnique.mockResolvedValue({ ...game, gameState: JSON.stringify(snapshot) });
      await expect(conflict.initialize()).rejects.toThrow(/chain|checkpoint/i);
    } finally {
      live.terminate();
      resumed.terminate();
      conflict.terminate();
    }
  });
  describe.each(['completed', 'finished'])('finished games (%s)', (status) => {
    /** Plays random legal moves, captures first, until `stop` or the game ends. */
    async function play(seed: number, stop: (state: GameState) => boolean = () => false) {
      const game = { ...record('finished'), rngSeed: seed };
      mockGameFindUnique.mockResolvedValue(game);
      const session = new GameSession(game.id, createMockIo(), {} as never, new Map());
      await session.initialize();
      const engine = (session as any).gameEngine;
      engine.interactionManager = undefined;
      let state = session.getGameState();
      let result;
      let lastType;
      let next = seed;
      for (let step = 0; step < 300; step++) {
        if (state.gameStatus !== 'active' || stop(state)) break;
        const moves = session.getValidMoves(state.currentPlayer);
        const captures = moves.filter((m) => /capture/.test(m.type));
        const options = captures.length ? captures : moves;
        next = (Math.imul(1664525, next) + 1013904223) >>> 0;
        const { id, timestamp, moveNumber, ...data } = options[next % options.length];
        const applied = await engine.makeMove(data);
        expect(applied.error).toBeUndefined();
        lastType = data.type;
        result = applied.gameResult;
        state = session.getGameState();
      }
      const internal = engine.getInternalStateForPersistence();
      session.terminate();
      return { game, state, result, internal, lastType };
    }

    /** The database row a host writes when `final` is the finished position. */
    function saved(game: ReturnType<typeof record>, final: GameState, result: any, internal: any) {
      return {
        ...game,
        status,
        winnerId: 'player-' + result.winner,
        outcome: result.reason,
        moves: final.moveHistory.map((m) => ({
          moveNumber: m.moveNumber,
          moveType: m.type,
          timestamp: m.timestamp,
          id: m.id,
          playerId: 'player-' + m.player,
          position: { from: m.from, to: m.to },
          moveData: JSON.parse(JSON.stringify(m)),
        })),
        gameState: JSON.stringify({
          players: final.players,
          result,
          _stateHashVersion: 2,
          _stateHash: hashGameStateSHA256(final),
          _checkpoint: final.moveHistory.length,
          _internalState: internal,
        }),
      };
    }

    async function reopen(row: ReturnType<typeof saved>) {
      mockGameFindUnique.mockResolvedValue(row);
      const session = new GameSession(row.id, createMockIo(), {} as never, new Map());
      try {
        await session.initialize();
        return session.getGameState();
      } finally {
        session.terminate();
      }
    }

    it('reopens a game won in the turn of a capture chain', async () => {
      const { game, state, result, internal, lastType } = await play(25);
      expect(lastType).toBe('continue_capture_segment');
      expect(state.moveHistory.at(-1)?.type).not.toBe('continue_capture_segment');
      expect(state.gameStatus).toBe('completed');
      expect(internal.chainCaptureState).toBeUndefined();
      const row = saved(game, state, result, internal);
      const reopened = await reopen(row);
      expect(reopened).toMatchObject({ gameStatus: 'completed', winner: state.winner });
      expect(boardKey(reopened)).toBe(boardKey(state));

      // Earlier hosts saved the chain as still open.
      const chain = {
        playerNumber: state.winner,
        startPosition: { x: 0, y: 0 },
        currentPosition: { x: 2, y: 0 },
        segments: [],
      };
      const older = saved(game, state, result, { ...internal, chainCaptureState: chain });
      expect((await reopen(older)).winner).toBe(state.winner);
      await expect(reopen({ ...older, status: 'active' })).rejects.toThrow(/chainCaptureState/);
      // The rest of the saved position must still agree.
      await expect(
        reopen(saved(game, state, result, { ...internal, hasPlacedThisTurn: true }))
      ).rejects.toThrow(/hasPlacedThisTurn/);
    });

    it('reopens a game left before the first move by a player removed since', async () => {
      const { game, state, internal } = await play(7, (s) => s.moveHistory.length > 0);
      expect(state.moveHistory.every((m) => m.player === 1)).toBe(true);
      const result = { winner: 1, reason: 'resignation', finalScore: scorePosition(state) };
      const row = { ...saved(game, state, result, internal), player2: null, player2Id: null };
      const reopened = await reopen(row as never);
      expect(boardKey(reopened)).toBe(boardKey(state));
      expect(reopened).toMatchObject({
        gameStatus: 'completed',
        winner: 1,
        players: [{ username: 'P1' }, { id: 'player-2', username: 'Deleted Player' }],
      });
    });

    it('reopens a last-player win that an earlier host ended before three solo rounds', async () => {
      const { game, state, internal } = await play(
        41,
        (s) => isLastPlayerWithRings(s, 1) || isLastPlayerWithRings(s, 2)
      );
      expect(state.gameStatus).toBe('active');
      const winner = isLastPlayerWithRings(state, 1) ? 1 : 2;
      const finish = (seat: number) => {
        const final: GameState = {
          ...state,
          gameStatus: 'completed',
          currentPhase: 'game_over',
          winner: seat,
        };
        const result = {
          winner: seat,
          reason: 'last_player_standing',
          finalScore: scorePosition(state),
        };
        return saved(game, final, result, internal);
      };
      const reopened = await reopen(finish(winner));
      expect(reopened).toMatchObject({
        gameStatus: 'completed',
        currentPhase: 'game_over',
        winner,
      });
      expect(boardKey(reopened)).toBe(boardKey(state));

      await expect(reopen(finish(3 - winner))).rejects.toThrow(/Checkpoint/);
      await expect(reopen({ ...finish(winner), status: 'active' })).rejects.toThrow(/Checkpoint/);
      await expect(reopen({ ...finish(winner), status: 'abandoned' })).rejects.toThrow(
        /Checkpoint/
      );
      const row = finish(winner);
      row.gameState = row.gameState.replace(/"_stateHash":"[0-9a-f]+"/, '"_stateHash":"0"');
      await expect(reopen(row)).rejects.toThrow(/Checkpoint/);
    });
  });

  it('recovers an external completion without a fake move or another clock', async () => {
    const result = {
      reason: 'resignation',
      winner: 2,
      finalScore: {
        ringsEliminated: { 1: 0, 2: 0 },
        territorySpaces: { 1: 0, 2: 0 },
        ringsRemaining: { 1: 18, 2: 18 },
      },
    };
    mockGameFindUnique.mockResolvedValue({
      ...record('external'),
      status: 'completed',
      gameState: JSON.stringify({ result }),
    });
    const session = new GameSession('external', createMockIo(), {} as never, new Map());
    try {
      await session.initialize();
      expect(session.getGameState()).toMatchObject({
        gameStatus: 'completed',
        currentPhase: 'game_over',
        moveHistory: [],
        winner: 2,
      });
      expect(session.getFinalResult()).toEqual(result);
    } finally {
      session.terminate();
    }
  });

  it('delivers the final board over JSON and scores resignation by the players’ actual counters', async () => {
    const io = createMockIo();
    mockGameFindUnique.mockResolvedValue(record('resign'));
    const session = new GameSession('resign', io, {} as never, new Map()) as any;
    await session.initialize();
    try {
      const state = session.gameEngine.gameState;
      state.board.markers.set('1,2', { player: 1, position: { x: 1, y: 2 }, type: 'regular' });
      state.players[0].eliminatedRings = 3;
      state.players[1].territorySpaces = 4;
      const result = session.gameEngine.resignPlayer(1);
      await session.broadcastUpdate(result);
      const payload = JSON.parse(
        JSON.stringify(io.emit.mock.calls.find(([event]) => event === 'game_over')?.[1])
      );
      expect(payload.data.gameState.board.markers['1,2']).toMatchObject({ player: 1 });
      expect(payload.data.gameState.currentPhase).toBe('game_over');
      expect(payload.data.gameResult.finalScore).toMatchObject({
        ringsEliminated: { 1: 3 },
        territorySpaces: { 2: 4 },
        ringsRemaining: { 1: state.players[0].ringsInHand },
      });
    } finally {
      session.terminate();
    }
  });
  it.each([[40], [160], [600]])(
    'rebuilds the same game from %i saved steps',
    async (steps: number) => {
      const io = createMockIo();
      mockGameFindUnique.mockResolvedValue(record('g-live'));
      const live = new GameSession('g-live', io, {} as never, new Map()) as any;
      await live.initialize();
      expect(live.getGameState().gameStatus).toBe('active');
      // No sockets in this test: let the engine resolve player choices itself.
      live.gameEngine.interactionManager = undefined;

      // Play a real game for a while with a fixed pseudo-random choice.
      let seed = 7;
      const rand = () => {
        seed = (seed * 1103515245 + 12345) % 2147483648;
        return seed / 2147483648;
      };
      let naturalResult;
      for (let i = 0; i < steps; i++) {
        const s = live.getGameState() as GameState;
        if (s.gameStatus !== 'active') break;
        const moves = live.gameEngine.getValidMoves(s.currentPlayer);
        if (!moves.length) break;
        const m = moves[Math.floor(rand() * moves.length)];
        const { id: _id, timestamp: _ts, moveNumber: _mn, ...rest } = m;
        void _id;
        void _ts;
        void _mn;
        const res = await live.gameEngine.makeMove(rest);
        naturalResult = res.gameResult;
        if (!res.success) throw new Error(`step ${i} ${m.type} p${m.player}: ${res.error}`);
      }
      const original = live.getGameState() as GameState;
      // The moves table stores moveHistory, which includes decision moves.
      const applied = original.moveHistory as unknown as Array<Record<string, unknown>>;
      expect(applied.length).toBeGreaterThan(20);
      const types = new Set(applied.map((m) => String(m.type)));
      if (steps > 100) {
        // The long game must reach captures, chains and decision moves.
        expect([...types].some((x) => x.includes('capture'))).toBe(true);
        expect([...types].some((x) => /eliminate|territory|region/.test(x))).toBe(true);
      }

      // Save them the way the moves table does: position + full moveData.
      const saved = applied.map((m, i) => ({
        id: `m-${i + 1}`,
        moveNumber: i + 1,
        timestamp: m.timestamp,
        moveType: m.type,
        playerId: m.player === 1 ? 'player-1' : 'player-2',
        position: JSON.stringify({ from: m.from, to: m.to }),
        moveData: JSON.parse(JSON.stringify(m)),
      }));
      const rec = record('g-restored');
      rec.moves = saved;
      if (steps === 600) {
        expect(original.gameStatus).toBe('completed');
        expect(naturalResult).toBeDefined();
      }
      rec.status = original.gameStatus;
      Object.assign(rec, {
        gameState: JSON.stringify({
          _checkpoint: saved.length,
          _stateHash: hashGameStateSHA256(original),
          players: original.players,
          result: naturalResult,
        }),
      });
      mockGameFindUnique.mockResolvedValue(rec);
      const restored = new GameSession('g-restored', io, {} as never, new Map()) as any;
      await restored.initialize();
      const after = restored.getGameState() as GameState;

      expect(after.gameStatus).toBe(original.gameStatus);
      if (original.gameStatus === 'active') {
        // Clocks and resign need the engine active, not 'waiting'.
        expect(after.gameStatus).toBe('active');
      }
      expect(after.currentPlayer).toBe(original.currentPlayer);
      expect(after.currentPhase).toBe(original.currentPhase);
      expect(boardKey(after)).toBe(boardKey(original));
      expect(after.moveHistory.length).toBe(applied.length);

      if (steps === 600) {
        expect(restored.getFinalResult()).toEqual(naturalResult);
        const forged = new GameSession('g-restored', io, {} as never, new Map());
        const snapshot = JSON.parse(String(rec.gameState));
        snapshot.result.reason = 'resignation';
        mockGameFindUnique.mockResolvedValue({ ...rec, gameState: snapshot });
        try {
          await expect(forged.initialize()).rejects.toThrow(/reason|result/i);
        } finally {
          forged.terminate();
        }
      }

      const corrupt = new GameSession('g-corrupt', io, {} as never, new Map());
      mockGameFindUnique.mockResolvedValue({
        ...rec,
        gameState: JSON.stringify({ _checkpoint: saved.length, _stateHash: 'corrupt' }),
      });
      await expect(corrupt.initialize()).rejects.toThrow('Checkpoint does not match replay');
      corrupt.terminate('session_cleanup');
      live.terminate?.();
      restored.terminate?.();
    }
  );
});

describe('A paused online opponent across process restarts', () => {
  async function pausedGame() {
    const game = {
      ...record('g-consent'),
      player2: null,
      player2Id: null,
      gameState: JSON.stringify({ aiOpponents: { count: 1, difficulty: [8] } }),
    };
    mockGameFindUnique.mockResolvedValue(game);
    const original = new GameSession(game.id, createMockIo(), {} as never, new Map()) as any;
    await original.initialize();
    try {
      const engine = original.gameEngine;
      for (let i = 0; i < 8 && engine.getGameState().currentPlayer === 1; i++) {
        const { id, timestamp, moveNumber, ...move } = engine.getValidMoves(1)[0];
        expect((await engine.makeMove(move)).success).toBe(true);
      }
      const state: GameState = original.getGameState();
      expect(state.currentPlayer).toBe(2);
      game.moves = state.moveHistory.map((m, i) => ({
        id: 'm-' + i,
        moveNumber: i + 1,
        timestamp: m.timestamp,
        moveType: m.type,
        playerId: 'player-1',
        position: JSON.stringify({ from: m.from, to: m.to }),
        moveData: JSON.parse(JSON.stringify(m)),
      }));
      const pending = {
        checkpoint: game.moves.length,
        playerId: state.players[1].id,
        offer: {
          offerId: 'persistent-offer',
          hostId: 'player-1',
          playerNumber: 2,
          aiTier: 8,
          reason: 'timeout',
        },
      };
      const metadata = {
        ...JSON.parse(game.gameState),
        _checkpoint: game.moves.length,
        _stateHash: hashGameStateSHA256(state),
        players: state.players,
        _pendingAI: pending,
      };
      game.gameState = JSON.stringify(metadata);
      return { game, pending, metadata };
    } finally {
      original.terminate();
    }
  }

  it.each([
    'actor',
    'type',
    'number',
    'mirror',
    'position',
    'timestamp',
    'no-number',
    'deleted-checkpoint',
  ])('refuses a conflicting %s in saved hosted rows before resuming a decision', async (change) => {
    const { game, metadata } = await pausedGame();
    const snapshot = {
      ...metadata,
      moveHistory: (game.moves as any[]).map((m) => structuredClone(m.moveData)),
    };
    const row = game.moves[0] as any;
    if (change === 'actor') row.playerId = 'unrelated';
    if (change === 'type') row.moveType = 'overtaking_capture';
    if (change === 'number') row.moveData.moveNumber = 4;
    if (change === 'no-number') delete row.moveData.moveNumber;
    if (change === 'mirror') snapshot.moveHistory[0].placementCount = 9;
    if (change === 'position') row.position = JSON.stringify({ to: { x: 100, y: 100 } });
    if (change === 'timestamp') row.timestamp = new Date(0);
    if (change === 'deleted-checkpoint') delete (snapshot as any)._checkpoint;
    mockGameFindUnique.mockResolvedValue({ ...game, gameState: JSON.stringify(snapshot) });
    const session = new GameSession(game.id, createMockIo(), {} as never, new Map());
    try {
      await expect(session.initialize()).rejects.toThrow(/hosted|checkpoint|move 1/i);
      expect(session.getAIFallbackMeta()).toBeNull();
    } finally {
      session.terminate();
    }
  });

  it('restores the same offer and saves consent before asking a local opponent to play', async () => {
    const { game, pending } = await pausedGame();
    const session = new GameSession(game.id, createMockIo(), {} as never, new Map()) as any;
    try {
      await session.initialize();
      expect(session.getAIFallbackMeta()).toEqual(pending.offer);
      const getMove = jest.spyOn(session, 'getAIMoveResultWithTimeout');
      await session.maybePerformAITurn();
      expect(getMove).not.toHaveBeenCalled();
      expect(session.getGameState().moveHistory).toHaveLength(game.moves.length);
      const persist = jest
        .spyOn(GamePersistenceService, 'saveOpponentDecision')
        .mockResolvedValue();
      session.broadcastUpdate = jest.fn();
      session.maybePerformAITurn = jest.fn();
      expect(await session.respondToAIFallback('player-1', 'persistent-offer', 'local')).toBe(true);
      expect(persist).toHaveBeenCalledWith(game.id, pending, 'local');
      expect(persist.mock.invocationCallOrder[0]).toBeLessThan(
        session.broadcastUpdate.mock.invocationCallOrder[0]
      );
      expect(session.getGameState().players[1].aiProfile.mode).toBe('local_heuristic');
      expect(await session.respondToAIFallback('player-1', 'persistent-offer', 'retry')).toBe(
        false
      );
    } finally {
      jest.restoreAllMocks();
      session.terminate();
    }
  });
  it('a game saved with an AI type that is now refused opens and goes on with a local opponent', async () => {
    const { game, metadata } = await pausedGame();
    const saved: Record<string, any> = { ...metadata, _pendingAI: undefined };
    saved.aiOpponents = { count: 1, difficulty: [8], aiType: 'policy_only' };
    game.gameState = JSON.stringify(saved);
    jest.spyOn(GamePersistenceService, 'saveOpponentDecision').mockResolvedValue();
    const session = new GameSession(game.id, createMockIo(), {} as never, new Map()) as any;
    try {
      await session.initialize();
      expect(session.getGameState().players[1].aiProfile.aiType).toBe('policy_only');
      // The AI service refuses the type.
      session.getAIMoveResultWithTimeout = jest.fn().mockResolvedValue({
        move: null,
        telemetry: { fallbackUsed: true, fallbackReason: 'client_error' },
      });
      await session.maybePerformAITurn();
      const offer = session.getAIFallbackMeta();
      expect(offer).toMatchObject({ playerNumber: 2, reason: 'client_error' });
      expect(offer.retryOnly).toBeUndefined();
      session.maybePerformAITurn = jest.fn();
      expect(await session.respondToAIFallback('player-1', offer.offerId, 'local')).toBe(true);
      const { aiProfile } = session.getGameState().players[1];
      expect(aiProfile.mode).toBe('local_heuristic');
      expect(session.maybePerformAITurn).toHaveBeenCalled();
    } finally {
      jest.restoreAllMocks();
      session.terminate();
    }
  });
  it.each(['checkpoint', 'host', 'player', 'tier', 'calibration'])(
    'rejects an offer with changed %s',
    async (field) => {
      const { game, metadata, pending } = await pausedGame();
      if (field === 'checkpoint') pending.checkpoint++;
      if (field === 'host') pending.offer.hostId = 'player-2';
      if (field === 'player') pending.playerId = 'other';
      if (field === 'tier') pending.offer.aiTier = 5;
      if (field === 'calibration') metadata.calibration = { isCalibrationGame: true };
      game.gameState = JSON.stringify(metadata);
      const restored = new GameSession(game.id, createMockIo(), {} as never, new Map());
      try {
        await expect(restored.initialize()).rejects.toThrow('Saved opponent offer');
      } finally {
        restored.terminate();
      }
    }
  );
});
