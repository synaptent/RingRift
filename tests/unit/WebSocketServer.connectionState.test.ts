import { config } from '../../src/server/config';
import { markConnected } from '../../src/shared/stateMachines/connection';
import { WebSocketServer } from '../../src/server/websocket/server';
import { getMetricsService } from '../../src/server/services/MetricsService';
import { withTimeControl } from '../helpers/TimeController';

type AuthenticatedTestSocket = any;

const mockGameFindUnique = jest.fn();

const mockGetPendingRequest = jest.fn();
jest.mock('../../src/server/services/RematchService', () => ({
  getRematchService: () => ({ getPendingRequest: mockGetPendingRequest }),
}));

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({
    game: {
      findUnique: mockGameFindUnique,
    },
    chatMessage: { findMany: async () => [] },
  }),
}));

// Provide a lightweight mock for GameSessionManager so we can control
// getOrCreateSession/getSession and the returned GameSession shape.
const mockGetOrCreateSession = jest.fn();
const mockGetSession = jest.fn();

jest.mock('../../src/server/game/GameSessionManager', () => {
  return {
    GameSessionManager: jest.fn().mockImplementation(() => ({
      getOrCreateSession: mockGetOrCreateSession,
      getSession: mockGetSession,
      // For tests, run the operation immediately without a distributed lock.
      withGameLock: async (_gameId: string, operation: () => Promise<unknown>) => operation(),
    })),
  };
});

// Mock MetricsService to observe reconnection metrics without touching the
// real Prometheus registry. This keeps the tests focused on behaviour rather
// than prom-client internals.
jest.mock('../../src/server/services/MetricsService', () => {
  const metrics = {
    incWebSocketConnections: jest.fn(),
    decWebSocketConnections: jest.fn(),
    recordWebsocketReconnection: jest.fn(),
    recordMoveRejected: jest.fn(),
  };

  return {
    __esModule: true,
    getMetricsService: () => metrics,
  };
});

// Reuse the minimal Socket.IO server mock pattern from existing tests so that
// constructing WebSocketServer does not spin up a real server.
jest.mock('socket.io', () => {
  class FakeSocketIOServer {
    public use = jest.fn();
    public on = jest.fn();
    public to = jest.fn(() => ({ emit: jest.fn() }));

    public sockets = {
      adapter: {
        rooms: new Map<string, Set<string>>(),
      },
      sockets: new Map<string, any>(),
    };

    constructor(..._args: any[]) {}
  }

  return {
    Server: FakeSocketIOServer,
  };
});

describe('WebSocketServer PlayerConnectionState diagnostics', () => {
  const gameId = 'connection-test-game';
  const userId = 'user-1';
  const playerNumber = 1;

  let wsServer: WebSocketServer;
  let socket: AuthenticatedTestSocket;
  let mockSession: any;

  beforeEach(() => {
    jest.resetModules();

    // Minimal GameState stub – we only care about players[] and spectators[]
    // Include minimal board structure for serializeBoardState() compatibility
    const gameState: any = {
      id: gameId,
      players: [
        {
          id: userId,
          username: 'Tester',
          type: 'human',
          playerNumber,
        },
      ],
      spectators: [],
      currentPhase: 'ring_placement',
      currentPlayer: playerNumber,
      board: {
        stacks: new Map(),
        markers: new Map(),
        collapsedSpaces: new Map(),
        territories: new Map(),
      },
    };

    const interactionHandler = {
      cancelAllChoicesForPlayer: jest.fn(),
    };

    mockSession = {
      getGameState: jest.fn(() => gameState),
      getValidMoves: jest.fn(() => []),
      getInteractionHandler: jest.fn(() => interactionHandler),
      handleAbandonmentForDisconnectedPlayer: jest.fn(),
      maybePerformAITurn: jest.fn(),
    };

    mockGetOrCreateSession.mockResolvedValue(mockSession);
    mockGetSession.mockReturnValue(mockSession);

    mockGameFindUnique.mockResolvedValue({
      id: gameId,
      allowSpectators: true,
      player1Id: userId,
      player2Id: null,
      player3Id: null,
      player4Id: null,
    });

    const httpServerStub: any = {};
    wsServer = new WebSocketServer(httpServerStub as any);

    socket = {
      id: 'socket-1',
      userId,
      username: 'Tester',
      gameId: undefined,
      join: jest.fn(),
      leave: jest.fn(),
      emit: jest.fn(),
      to: jest.fn(() => ({ emit: jest.fn() })),
      rooms: new Set<string>(),
    } as any;
  });

  describe('three human seats sharing a reconnect window', () => {
    const grace = config.server.wsReconnectionTimeoutMs;
    const room = new Set<string>();
    const host = () =>
      wsServer as unknown as {
        io: {
          sockets: {
            sockets: Map<string, AuthenticatedTestSocket>;
            adapter: { rooms: Map<string, Set<string>> };
          };
        };
        handleJoinGame: (socket: AuthenticatedTestSocket, game: string) => Promise<void>;
        handleDisconnect: (socket: AuthenticatedTestSocket) => void;
        handlePlayerMove: (
          socket: AuthenticatedTestSocket,
          data: { gameId: string; move: object }
        ) => Promise<void>;
      };

    async function join(seat: number, tab = 'first') {
      const id = 'socket-' + seat + '-' + tab;
      const sockets = host().io.sockets.sockets;
      const peer = {
        id,
        userId: 'user-' + seat,
        username: 'Seat ' + seat,
        emit: jest.fn(),
        join: () => room.add(id),
        leave: () => room.delete(id),
        to: () => ({
          emit: (type: string, payload: unknown) => {
            for (const other of room) if (id !== other) sockets.get(other).emit(type, payload);
          },
        }),
      };
      sockets.set(id, peer);
      await host().handleJoinGame(peer, gameId);
      return peer;
    }
    function drop(peer: Awaited<ReturnType<typeof join>>) {
      room.delete(peer.id);
      host().io.sockets.sockets.delete(peer.id);
      host().handleDisconnect(peer);
    }
    type Peer = Awaited<ReturnType<typeof join>>;
    function notices(peer: Peer, type = 'player_disconnected') {
      return peer.emit.mock.calls
        .filter(([event]) => event === type)
        .map(([, payload]) => payload.data.player.id);
    }

    beforeEach(() => {
      jest.useFakeTimers();
      room.clear();
      host().io.sockets.adapter.rooms.set(gameId, room);
      Object.assign(mockSession.getGameState(), {
        players: [1, 2, 3].map((playerNumber) => ({
          playerNumber,
          id: 'user-' + playerNumber,
          username: 'Seat ' + playerNumber,
          type: 'human',
        })),
        spectators: ['user-4'],
        gameStatus: 'active',
        isRated: true,
        currentPlayer: 2,
      });
      mockGameFindUnique.mockResolvedValue({
        id: gameId,
        allowSpectators: true,
        player1Id: 'user-1',
        player2Id: 'user-2',
        player3Id: 'user-3',
      });
      mockSession.handlePlayerMove = jest.fn();
    });
    afterEach(() => {
      jest.clearAllTimers();
      jest.useRealTimers();
    });

    it('restores the remaining absence only to the returning socket and leaves play available', async () => {
      const a = await join(1),
        b = await join(2),
        c = await join(3);
      drop(a);
      drop(c);
      jest.advanceTimersByTime(1000);
      const back = await join(1, 'back');
      expect(back.emit.mock.calls.slice(0, 2).map(([type]) => type)).toEqual([
        'game_state',
        'player_disconnected',
      ]);
      expect(back.emit.mock.calls[1][1].data).toMatchObject({
        gameId,
        player: { id: 'user-3', username: 'Seat 3' },
        reconnectionWindowMs: grace - 1000,
      });
      expect(notices(b)).toEqual(['user-1', 'user-3']);
      expect(notices(b, 'player_reconnected')).toEqual(['user-1']);
      expect(mockSession.handlePlayerMove).not.toHaveBeenCalled();
      const move = { type: 'place_ring', player: 2, to: { x: 2, y: 2 }, placementCount: 1 };
      await host().handlePlayerMove(b, { gameId, move });
      expect(mockSession.handlePlayerMove).toHaveBeenCalledWith(b, move);
      await join(3, 'back');
      expect(notices(back, 'player_reconnected')).toEqual(['user-3']);
      expect(notices(b, 'player_reconnected')).toEqual(['user-1', 'user-3']);
    });

    it('ignores spectator departures and all but the last tab of a seat', async () => {
      const a = await join(1),
        b = await join(2),
        c = await join(3),
        tab = await join(3, 'second');
      const spectator = await join(4);
      drop(spectator);
      drop(c);
      expect(notices(a)).toEqual([]);
      expect(notices(b)).toEqual([]);
      drop(tab);
      expect(notices(a)).toEqual(['user-3']);
      expect(notices(b)).toEqual(['user-3']);
      const watching = await join(4, 'again');
      expect(notices(watching)).toEqual(['user-3']);
      expect(notices(b)).toEqual(['user-3']);
    });

    it('keeps the original deadline after a spectator joins', async () => {
      await join(1);
      await join(2);
      drop(await join(3));
      jest.advanceTimersByTime(grace - 1);
      expect(notices(await join(4))).toEqual(['user-3']);
      expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
      await jest.advanceTimersByTimeAsync(1);
      expect(mockSession.handleAbandonmentForDisconnectedPlayer).toHaveBeenCalledTimes(1);
      expect(mockSession.getInteractionHandler().cancelAllChoicesForPlayer).toHaveBeenCalledWith(3);
    });

    it('reports both absent seats to a viewer in seat order with separate remaining times', async () => {
      const a = await join(1);
      const b = await join(2);
      const c = await join(3);
      drop(c);
      jest.advanceTimersByTime(500);
      drop(a);
      jest.advanceTimersByTime(800);
      const viewer = await join(4);
      expect(notices(viewer)).toEqual(['user-1', 'user-3']);
      const windows = viewer.emit.mock.calls
        .filter(([event]) => event === 'player_disconnected')
        .map(([, payload]) => payload.data.reconnectionWindowMs);
      expect(windows).toEqual([grace - 800, grace - 1300]);
      expect(notices(b)).toEqual(['user-3', 'user-1']);
    });

    it.each(['completed', 'finished', 'abandoned'])(
      'does not start a reconnect countdown after the game is %s',
      async (gameStatus) => {
        const a = await join(1);
        const b = await join(2);
        const c = await join(3);
        mockSession.getGameState().gameStatus = gameStatus;
        drop(c);
        expect(notices(a)).toEqual([]);
        expect(notices(b)).toEqual([]);
        expect(wsServer['pendingReconnections'].size).toBe(0);
        await jest.advanceTimersByTimeAsync(grace);
        expect(
          mockSession.getInteractionHandler().cancelAllChoicesForPlayer
        ).not.toHaveBeenCalled();
        expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
      }
    );

    it('also restores absences when a live choice bypasses the normal move lock', async () => {
      const a = await join(1);
      await join(2);
      drop(await join(3));
      drop(a);
      const handler = mockSession.getInteractionHandler();
      const choice = {
        id: 'same-choice',
        gameId,
        playerNumber: 1,
        type: 'line_order',
        timeoutMs: 8123,
      };
      handler.pendingForPlayer = jest.fn().mockReturnValue({ choice });
      handler.resumeChoice = jest.fn().mockReturnValue(true);
      const back = await join(1, 'choice');
      expect(notices(back)).toEqual(['user-3']);
      expect(handler.resumeChoice).toHaveBeenCalledWith(1, 'same-choice', back.id);
      expect(back.emit.mock.invocationCallOrder[1]).toBeLessThan(
        handler.resumeChoice.mock.invocationCallOrder[0]
      );
      expect(choice.timeoutMs).toBe(8123);
    });

    it('does not replay an absence resolved while another seat was offline', async () => {
      const a = await join(1);
      await join(2);
      const c = await join(3);
      drop(a);
      drop(c);
      await join(3, 'back');
      expect(notices(await join(1, 'back'))).toEqual([]);
    });

    it.each(['completed', 'finished', 'abandoned'])(
      'does not show reconnect windows on a %s board',
      async (gameStatus) => {
        const a = await join(1);
        await join(2);
        drop(await join(3));
        drop(a);
        mockSession.getGameState().gameStatus = gameStatus;
        expect(notices(await join(1, 'back'))).toEqual([]);
      }
    );
  });

  it('restores a pending decision on its intermediate board without waiting on its own move lock', async () => {
    const game = mockSession.getGameState();
    game.gameStatus = 'active';
    const pending = {
      choice: { id: 'the-same-uid', gameId, playerNumber: 1, type: 'line_order', timeoutMs: 8123 },
      intermediateState: { ...game, currentPhase: 'line_processing' },
    };
    const handler = mockSession.getInteractionHandler();
    handler.pendingForPlayer = jest.fn().mockReturnValue(pending);
    handler.resumeChoice = jest.fn().mockReturnValue(true);
    const lock = jest
      .spyOn((wsServer as any).sessionManager, 'withGameLock')
      .mockRejectedValue(new Error('owning move is still waiting for a response'));
    await (wsServer as any).handleJoinGame(socket, gameId);
    expect(lock).not.toHaveBeenCalled();
    expect(socket.gameId).toBe(gameId);
    expect(socket.join).toHaveBeenCalledWith(gameId);
    expect(socket.emit).toHaveBeenCalledWith(
      'game_state',
      expect.objectContaining({
        data: expect.objectContaining({
          gameState: expect.objectContaining({ currentPhase: 'line_processing' }),
          validMoves: [],
        }),
      })
    );
    expect(handler.resumeChoice).toHaveBeenCalledWith(1, 'the-same-uid', socket.id);
    expect(mockSession.maybePerformAITurn).not.toHaveBeenCalled();
    await expect(
      (wsServer as any).handleJoinGame({ ...socket, userId: 'spectator' }, gameId)
    ).rejects.toThrow('owning move');
    expect(handler.resumeChoice).toHaveBeenCalledTimes(1);
  });

  it('sends the verified terminal result to a rejoining socket without another AI turn', async () => {
    const game = mockSession.getGameState();
    game.currentPhase = 'game_over';
    game.gameStatus = 'completed';
    game.winner = 1;
    game.board.markers.set('1,2', { player: 1, position: { x: 1, y: 2 }, type: 'regular' });
    const result = {
      reason: 'ring_elimination',
      winner: 1,
      finalScore: {
        ringsEliminated: { 1: 18 },
        territorySpaces: { 1: 0 },
        ringsRemaining: { 1: 0 },
      },
    };
    mockSession.getFinalResult = () => result;
    await (wsServer as any).handleJoinGame(socket, gameId);
    expect(socket.emit).toHaveBeenCalledWith(
      'game_over',
      expect.objectContaining({
        data: expect.objectContaining({
          gameId,
          gameResult: result,
          gameState: expect.objectContaining({ currentPhase: 'game_over' }),
        }),
      })
    );
    expect(mockSession.maybePerformAITurn).not.toHaveBeenCalled();
  });

  describe('rematch recovery', () => {
    const join = (status = 'completed') => {
      mockGameFindUnique.mockResolvedValueOnce({
        id: gameId,
        status,
        allowSpectators: true,
        player1Id: userId,
        player2Id: 'other',
      });
      mockSession.getGameState().gameStatus = status;
      return wsServer['handleJoinGame'](socket, gameId);
    };
    const offer = () => ({
      id: 'offer',
      gameId,
      status: 'pending',
      requesterId: 'other',
      requesterUsername: 'Opponent',
      expiresAt: new Date(Date.now() + 15000),
    });

    beforeEach(() => {
      mockGetPendingRequest.mockReset();
    });

    it.each([
      ['completed', 'other'],
      ['finished', userId],
    ])(
      'restores the original %s offer from %s only to the returning seat',
      async (status, requesterId) => {
        const { status: requestStatus, ...payload } = { ...offer(), requesterId };
        mockGetPendingRequest.mockResolvedValueOnce({ ...payload, status: requestStatus });
        const broadcast = jest.fn();
        socket.to.mockReturnValue({ emit: broadcast });
        await join(status);
        expect(mockGetPendingRequest).toHaveBeenCalledWith(gameId);
        expect(socket.emit).toHaveBeenCalledWith('rematch_requested', {
          ...payload,
          expiresAt: payload.expiresAt.toISOString(),
        });
        expect(broadcast).not.toHaveBeenCalledWith('rematch_requested', expect.anything());
        expect(wsServer['io'].to).not.toHaveBeenCalled();
      }
    );

    it.each(['spectator', 'active', 'abandoned'])('skips the lookup for %s', async (mode) => {
      if (mode === 'spectator') socket.userId = 'guest';
      await join(mode === 'spectator' ? 'completed' : mode);
      expect(mockGetPendingRequest).not.toHaveBeenCalled();
    });

    it.each([
      'expired',
      'answered',
      'other game',
      'gone',
      'switched rooms',
      'disconnected',
      'lookup failed',
    ])('preserves the join without reviving an unusable offer (%s)', async (mode) => {
      mockGetPendingRequest.mockImplementationOnce(async () => {
        const current = offer();
        if (mode === 'lookup failed') throw new Error('unavailable');
        if (mode === 'gone') return null;
        if (mode === 'expired') current.expiresAt = new Date(0);
        if (mode === 'answered') current.status = 'accepted';
        if (mode === 'other game') current.gameId = 'different';
        if (mode === 'switched rooms') socket.gameId = 'different';
        if (mode === 'disconnected') socket.disconnected = true;
        return current;
      });
      await join();
      expect(mockGetPendingRequest).toHaveBeenCalledTimes(1);
      expect(socket.emit).toHaveBeenCalledWith('game_state', expect.anything());
      expect(socket.emit).not.toHaveBeenCalledWith('rematch_requested', expect.anything());
    });
  });

  it('announces a join before a long AI turn so a subsequent disconnect stays last', async () => {
    const server = wsServer as any;
    mockSession.getGameState().gameStatus = 'active';
    const events: string[] = [];
    (socket.to as jest.Mock).mockReturnValue({ emit: (name: string) => events.push(name) });
    mockSession.maybePerformAITurn.mockImplementationOnce(async () =>
      server.handleDisconnect(socket)
    );
    try {
      await server.handleJoinGame(socket, gameId);
      expect(events).toEqual(['player_joined', 'player_disconnected']);
    } finally {
      for (const item of server.pendingReconnections.values()) clearTimeout(item.timeout);
    }
  });

  it('undoes a temporary room subscription when the pending choice finishes mid-join', async () => {
    const server = wsServer as any;
    const state = mockSession.getGameState();
    state.gameStatus = 'active';
    const handler = mockSession.getInteractionHandler();
    handler.pendingForPlayer = jest
      .fn()
      .mockReturnValueOnce({ choice: { id: 'done', playerNumber: 1, gameId } })
      .mockReturnValueOnce(undefined);
    expect(await server.resumePendingChoice(socket, gameId)).toBe(false);
    expect(socket.leave).toHaveBeenCalledWith(gameId);
    expect(socket.gameId).toBeUndefined();
  });

  it('marks player as connected on successful join', async () => {
    await (wsServer as any).handleJoinGame(socket, gameId);

    const state = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(state).toBeDefined();
    if (!state || state.kind !== 'connected') {
      throw new Error('Expected connected PlayerConnectionState after join');
    }
    expect(state.gameId).toBe(gameId);
    expect(state.userId).toBe(userId);
    expect(state.playerNumber).toBe(playerNumber);
    expect(typeof state.connectedAt).toBe('number');
    expect(typeof state.lastSeenAt).toBe('number');
  });

  it('marks player as disconnected_pending_reconnect on disconnect with window', async () => {
    await (wsServer as any).handleJoinGame(socket, gameId);

    (wsServer as any).handleDisconnect(socket);

    const state = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(state).toBeDefined();
    if (!state || state.kind !== 'disconnected_pending_reconnect') {
      throw new Error(
        'Expected disconnected_pending_reconnect PlayerConnectionState after disconnect'
      );
    }
    expect(state.gameId).toBe(gameId);
    expect(state.userId).toBe(userId);
    expect(state.playerNumber).toBe(playerNumber);
    expect(typeof state.disconnectedAt).toBe('number');
    expect(typeof state.deadlineAt).toBe('number');
  });

  it('does not start a reconnection window when the user still has another tab in the game', async () => {
    await (wsServer as any).handleJoinGame(socket, gameId);

    const messages = jest.fn();
    (socket.to as jest.Mock).mockReturnValue({ emit: messages });
    // A second tab of the same user is connected and in the game room.
    const io = (wsServer as any).io;
    const otherTab = { ...socket, id: 'socket-tab-2', connected: true };
    io.sockets.sockets.set(socket.id, socket);
    io.sockets.sockets.set(otherTab.id, otherTab);
    io.sockets.adapter.rooms.set(gameId, new Set([socket.id, otherTab.id]));
    (wsServer as any).userSockets.set(userId, socket.id);

    // Socket.IO has removed the closing socket from the room by now.
    io.sockets.adapter.rooms.get(gameId).delete(socket.id);
    io.sockets.sockets.delete(socket.id);
    (wsServer as any).handleDisconnect(socket);

    const pendingReconnections = (wsServer as any).pendingReconnections as Map<string, unknown>;
    expect(pendingReconnections.size).toBe(0);
    expect((wsServer as any).userSockets.get(userId)).toBe('socket-tab-2');
    expect(messages).not.toHaveBeenCalledWith('player_disconnected', expect.anything());
    io.sockets.adapter.rooms.delete(gameId);
    io.sockets.sockets.clear();
  });

  it.each(['reconnected', 'new disconnect'])(
    'ignores a queued expiry after connection change (%s)',
    async (mode) => {
      const server = wsServer as any;
      const state = mockSession.getGameState();
      state.gameStatus = 'active';
      state.isRated = true;
      state.players.push({ id: 'u2', playerNumber: 2, type: 'human' });
      server.playerConnectionStates.set(gameId + ':u2', { kind: 'connected' });
      await server.handleJoinGame(socket, gameId);
      server.handleDisconnect(socket);
      let queued!: () => Promise<void>;
      jest.spyOn(server.sessionManager, 'withGameLock').mockImplementationOnce(((
        id: string,
        operation: () => Promise<void>
      ) => {
        expect(id).toBe(gameId);
        queued = operation;
        return Promise.resolve();
      }) as never);
      server.handleReconnectionTimeout(gameId, userId, 1);
      const rejoined = { ...socket, id: 'again' };
      await server.handleJoinGame(rejoined, gameId);
      if (mode === 'new disconnect') server.handleDisconnect(rejoined);
      try {
        await queued();
        expect(
          mockSession.getInteractionHandler().cancelAllChoicesForPlayer
        ).not.toHaveBeenCalled();
        expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
        expect(server.playerConnectionStates.get(gameId + ':' + userId).kind).toBe(
          mode === 'reconnected' ? 'connected' : 'disconnected_pending_reconnect'
        );
        expect(server.pendingReconnections.size).toBe(mode === 'reconnected' ? 0 : 1);
      } finally {
        for (const item of server.pendingReconnections.values()) clearTimeout(item.timeout);
      }
    }
  );

  it.each(['session', 'room'])(
    'retains a reconnect window if %s restoration fails',
    async (stage) => {
      const server = wsServer as any;
      await server.handleJoinGame(socket, gameId);
      server.handleDisconnect(socket);
      const key = gameId + ':' + userId;
      const pending = server.pendingReconnections.get(key);
      const next = { ...socket, id: 'new', gameId: undefined, join: jest.fn() };
      if (stage === 'session') mockGetOrCreateSession.mockRejectedValueOnce(new Error('restore'));
      else
        next.join.mockImplementationOnce(() => {
          throw new Error('restore');
        });
      try {
        await expect(server.handleJoinGame(next, gameId)).rejects.toThrow('restore');
        expect(server.pendingReconnections.get(key)).toBe(pending);
        expect(server.playerConnectionStates.get(key).kind).toBe('disconnected_pending_reconnect');
        expect(next.gameId).toBeUndefined();
      } finally {
        clearTimeout(pending.timeout);
      }
    }
  );

  it('does not cancel a replacement occupant’s decision after a seat change', () => {
    const server = wsServer as any;
    const state = mockSession.getGameState();
    state.gameStatus = 'active';
    state.players[0].id = 'new occupant';
    server.handleReconnectionTimeout(gameId, userId, 1);
    expect(mockSession.getInteractionHandler().cancelAllChoicesForPlayer).not.toHaveBeenCalled();
    expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
  });

  it('restores connected state on successful reconnection before timeout', async () => {
    // Initial join marks the player as connected
    await (wsServer as any).handleJoinGame(socket, gameId);

    const initial = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(initial).toBeDefined();
    expect(initial!.kind).toBe('connected');

    // Simulate a disconnect which starts the reconnection window
    (wsServer as any).handleDisconnect(socket);

    const pending = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(pending).toBeDefined();
    expect(pending!.kind).toBe('disconnected_pending_reconnect');

    // Simulate the user reconnecting on a new socket before the window expires
    const roomEmitter = { emit: jest.fn() };
    const toMock = jest.fn(() => roomEmitter);

    const reconnectSocket: AuthenticatedTestSocket = {
      ...socket,
      id: 'socket-2',
      join: jest.fn(),
      to: toMock,
      emit: jest.fn(),
    };

    await (wsServer as any).handleJoinGame(reconnectSocket, gameId);

    const after = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(after).toBeDefined();
    expect(after!.kind).toBe('connected');
    expect(after!.gameId).toBe(gameId);
    expect(after!.userId).toBe(userId);

    // Reconnection path should emit a player_reconnected event to the room
    expect(toMock).toHaveBeenCalledWith(gameId);
    expect(roomEmitter.emit).toHaveBeenCalledWith(
      'player_reconnected',
      expect.objectContaining({
        type: 'player_reconnected',
        data: expect.objectContaining({
          gameId,
          player: expect.objectContaining({
            id: userId,
          }),
        }),
      })
    );

    // Critically, reconnecting within the window must NOT trigger any
    // abandonment semantics or persistence side-effects.
    expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();

    // Successful reconnection within the window must be reflected in the
    // reconnection metrics as a `result="success"` increment. This is part
    // of the connection lifecycle observability described in P18.3-1
    // (§2.4 / §4.3).
    const metrics = getMetricsService() as any;
    expect(metrics.recordWebsocketReconnection).toHaveBeenCalledWith('success');
  });

  it('marks player as disconnected_expired when reconnection window expires', async () => {
    await (wsServer as any).handleJoinGame(socket, gameId);

    (wsServer as any).handleDisconnect(socket);

    const before = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(before).toBeDefined();
    expect(before!.kind).toBe('disconnected_pending_reconnect');

    (wsServer as any).handleReconnectionTimeout(gameId, userId, playerNumber);

    const after = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(after).toBeDefined();
    if (!after || after.kind !== 'disconnected_expired') {
      throw new Error('Expected disconnected_expired PlayerConnectionState after timeout expiry');
    }
    expect(after.gameId).toBe(gameId);
    expect(after.userId).toBe(userId);
    expect(after.playerNumber).toBe(playerNumber);
    expect(typeof after.disconnectedAt).toBe('number');
    expect(typeof (after as any).expiredAt).toBe('number');

    // Ensure stale choices would be cleared via interaction handler
    const interactionHandler = mockSession.getInteractionHandler();
    expect(interactionHandler.cancelAllChoicesForPlayer).toHaveBeenCalledWith(playerNumber);
  });

  it.each([
    { transport: 'live', isRated: true },
    { transport: 'live', isRated: false },
    { transport: 'lobby', isRated: true },
    { transport: 'absent', isRated: true },
    { transport: 'stale', isRated: true },
  ])(
    'keeps the original multiplayer deadline on forced disconnect ($transport, rated=$isRated)',
    async ({ transport, isRated }) => {
      await withTimeControl(async (tc) => {
        const state = mockSession.getGameState();
        state.gameStatus = 'active';
        state.isRated = isRated;
        state.players.push({ id: 'u2', playerNumber: 2, type: 'human' });
        mockSession.terminate = jest.fn();
        wsServer['playerConnectionStates'].set(
          gameId + ':u2',
          markConnected(gameId, 'u2', 2, undefined)
        );
        await wsServer['handleJoinGame'](socket, gameId);
        const timeout = config.server.wsReconnectionTimeoutMs;
        const elapsed = transport === 'live' ? 0 : Math.floor(timeout / 2);
        if (transport !== 'live') {
          wsServer['handleDisconnect'](socket);
          await tc.advanceTime(elapsed);
        }
        if (transport !== 'absent') wsServer['userSockets'].set(userId, socket.id);
        if (transport === 'live' || transport === 'lobby') {
          if (transport === 'lobby') socket.gameId = undefined;
          socket.disconnect = jest.fn(() => wsServer['handleDisconnect'](socket));
          wsServer['io'].sockets.sockets.set(socket.id, socket);
        }
        wsServer.terminateUserSessions(userId, 'Account deleted');
        expect(mockSession.terminate).toHaveBeenCalledTimes(1);
        await tc.advanceTime(timeout - elapsed - 1);
        const abandon = mockSession.handleAbandonmentForDisconnectedPlayer;
        expect(abandon).not.toHaveBeenCalled();
        await tc.advanceTime(1);
        expect(abandon).toHaveBeenCalledWith(playerNumber, isRated);
        await tc.advanceTime(timeout);
        expect(abandon).toHaveBeenCalledTimes(1);
        expect(wsServer['pendingReconnections'].size).toBe(0);
      });
    }
  );

  it.each(['waiting', 'ai'])('still clears forced disconnect timers for %s games', async (mode) => {
    await withTimeControl(async (tc) => {
      const state = mockSession.getGameState();
      state.gameStatus = mode === 'waiting' ? 'waiting' : 'active';
      state.players.push({ id: 'u2', playerNumber: 2, type: mode === 'ai' ? 'ai' : 'human' });
      mockSession.terminate = jest.fn();
      await wsServer['handleJoinGame'](socket, gameId);
      wsServer['userSockets'].set(userId, socket.id);
      socket.disconnect = jest.fn(() => wsServer['handleDisconnect'](socket));
      wsServer['io'].sockets.sockets.set(socket.id, socket);

      wsServer.terminateUserSessions(userId, 'Account deleted');
      expect(socket.disconnect).toHaveBeenCalledWith(true);
      expect(wsServer['pendingReconnections'].size).toBe(0);
      await tc.advanceTime(config.server.wsReconnectionTimeoutMs);
      expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
    });
  });

  it('drives reconnection timeout via timers and applies abandonment semantics', async () => {
    await withTimeControl(async (tc) => {
      const httpServerStub: any = {};
      wsServer = new WebSocketServer(httpServerStub as any);

      // Minimal rated 1v1 state so abandonment can award a win.
      const ratedState: any = {
        id: gameId,
        players: [
          {
            id: userId,
            username: 'P1',
            type: 'human',
            playerNumber,
          },
          {
            id: 'user-2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
          },
        ],
        spectators: [],
        currentPhase: 'ring_placement',
        currentPlayer: playerNumber,
        gameStatus: 'active',
        isRated: true,
        board: {
          stacks: new Map(),
          markers: new Map(),
          collapsedSpaces: new Map(),
          territories: new Map(),
        },
      };

      mockSession.getGameState.mockReturnValue(ratedState);

      // Join marks the player as connected and seeds connection state.
      await (wsServer as any).handleJoinGame(socket, gameId);

      const beforeDisconnect = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
      expect(beforeDisconnect).toBeDefined();
      expect(beforeDisconnect!.kind).toBe('connected');

      // Seed connection state for the opponent so that when the window
      // expires, anyOpponentStillAlive resolves to true and a rated win
      // can be awarded.
      const opponentId = 'user-2';
      const now = Date.now();
      (wsServer as any).playerConnectionStates.set(`${gameId}:${opponentId}`, {
        kind: 'connected',
        gameId,
        userId: opponentId,
        playerNumber: 2,
        connectedAt: now,
        lastSeenAt: now,
      });

      // Simulate disconnect; this schedules a reconnection timeout.
      (wsServer as any).handleDisconnect(socket);

      const pending = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
      expect(pending).toBeDefined();
      expect(pending!.kind).toBe('disconnected_pending_reconnect');

      // Advance virtual time past the 30s reconnection window so the
      // internal timeout fires and handleReconnectionTimeout is invoked.
      await tc.advanceTime(30_000);

      const expired = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
      expect(expired).toBeDefined();
      expect(expired!.kind).toBe('disconnected_expired');

      const interactionHandler = mockSession.getInteractionHandler();
      expect(interactionHandler.cancelAllChoicesForPlayer).toHaveBeenCalledWith(playerNumber);

      // Because the game is rated and another human remains "alive" in
      // playerConnectionStates, abandonment should be applied with
      // awardWinToOpponent=true.
      expect(mockSession.handleAbandonmentForDisconnectedPlayer).toHaveBeenCalledWith(
        playerNumber,
        true
      );

      // When the reconnection window expires via the scheduled timer, the
      // WebSocket server must record a `result="timeout"` reconnection
      // metric so operators can distinguish clean reconnects from
      // abandonment timeouts.
      const metrics = getMetricsService() as any;
      expect(metrics.recordWebsocketReconnection).toHaveBeenCalledWith('timeout');
    });
  });

  it('does not start reconnection window for spectators and clears diagnostics entry on disconnect', async () => {
    // Treat the socket user as a pure spectator: not present in players[],
    // but included in the spectators list.
    const spectatorGameState: any = {
      id: gameId,
      players: [],
      spectators: [userId],
      currentPhase: 'ring_placement',
      currentPlayer: playerNumber,
      gameStatus: 'active',
      isRated: false,
      board: {
        stacks: new Map(),
        markers: new Map(),
        collapsedSpaces: new Map(),
        territories: new Map(),
      },
    };

    mockSession.getGameState.mockReturnValue(spectatorGameState);

    // At the DB layer the user is not a player but spectators are allowed.
    mockGameFindUnique.mockResolvedValueOnce({
      id: gameId,
      allowSpectators: true,
      player1Id: null,
      player2Id: null,
      player3Id: null,
      player4Id: null,
    });

    await (wsServer as any).handleJoinGame(socket, gameId);

    // Joining as a spectator should still record a connected state, but with
    // no playerNumber.
    const before = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(before).toBeDefined();
    expect(before!.kind).toBe('connected');
    expect(before!.playerNumber).toBeUndefined();

    (wsServer as any).handleDisconnect(socket);

    // Spectator disconnect should not schedule a reconnection timeout entry.
    const pendingReconnections = (wsServer as any).pendingReconnections as Map<string, unknown>;
    expect(pendingReconnections.size).toBe(0);

    // And the diagnostics entry for this spectator should be removed.
    const after = wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, userId);
    expect(after).toBeUndefined();
  });

  it('keeps a game without other human players open when the reconnection window expires', () => {
    const httpServerStub: any = {};
    wsServer = new WebSocketServer(httpServerStub as any);

    const ratedState: any = {
      id: gameId,
      players: [
        {
          id: userId,
          username: 'P1',
          type: 'human',
          playerNumber,
        },
      ],
      spectators: [],
      currentPhase: 'ring_placement',
      currentPlayer: playerNumber,
      gameStatus: 'active',
      isRated: false,
      board: {
        stacks: new Map(),
        markers: new Map(),
        collapsedSpaces: new Map(),
        territories: new Map(),
      },
    };

    mockSession.getGameState.mockReturnValue(ratedState);

    // The only human left: nobody waits on them, so the game stays open
    // for a rejoin instead of being abandoned.
    (wsServer as any).handleReconnectionTimeout(gameId, userId, playerNumber);

    expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
  });

  it('invokes abandonment handler with awardWinToOpponent=true when rated and an opponent remains connected', () => {
    const ratedGameId = 'rated-abandonment-game';
    const userId1 = 'user-1';
    const userId2 = 'user-2';

    const ratedState: any = {
      id: ratedGameId,
      players: [
        {
          id: userId1,
          username: 'P1',
          type: 'human',
          playerNumber: 1,
        },
        {
          id: userId2,
          username: 'P2',
          type: 'human',
          playerNumber: 2,
        },
      ],
      spectators: [],
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      gameStatus: 'active',
      isRated: true,
      board: {
        stacks: new Map(),
        markers: new Map(),
        collapsedSpaces: new Map(),
        territories: new Map(),
      },
    };

    mockSession.getGameState.mockReturnValue(ratedState);

    const httpServerStub: any = {};
    wsServer = new WebSocketServer(httpServerStub as any);

    // Manually seed connection state to indicate that user-2 is still
    // connected at the time user-1's reconnect window expires.
    (wsServer as any).playerConnectionStates.set(`${ratedGameId}:${userId2}`, {
      kind: 'connected',
      gameId: ratedGameId,
      userId: userId2,
      playerNumber: 2,
      connectedAt: Date.now(),
      lastSeenAt: Date.now(),
    });

    (wsServer as any).handleReconnectionTimeout(ratedGameId, userId1, 1);

    expect(mockSession.handleAbandonmentForDisconnectedPlayer).toHaveBeenCalledWith(1, true);
  });

  it('invokes abandonment handler with awardWinToOpponent=false when all human players have expired reconnect windows in a rated game', () => {
    const ratedGameId = 'rated-all-expired-game';
    const userId1 = 'user-1';
    const userId2 = 'user-2';

    const ratedState: any = {
      id: ratedGameId,
      players: [
        {
          id: userId1,
          username: 'P1',
          type: 'human',
          playerNumber: 1,
        },
        {
          id: userId2,
          username: 'P2',
          type: 'human',
          playerNumber: 2,
        },
      ],
      spectators: [],
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      gameStatus: 'active',
      isRated: true,
      board: {
        stacks: new Map(),
        markers: new Map(),
        collapsedSpaces: new Map(),
        territories: new Map(),
      },
    };

    mockSession.getGameState.mockReturnValue(ratedState);

    const httpServerStub: any = {};
    wsServer = new WebSocketServer(httpServerStub as any);

    const now = Date.now();

    // Seed connection state to indicate that *both* humans have already had
    // their reconnect windows expire when user-1's timeout handler runs. In
    // this case the server must treat the game as an abandonment draw (no
    // winner), so awardWinToOpponent=false is propagated to the session.
    (wsServer as any).playerConnectionStates.set(`${ratedGameId}:${userId1}`, {
      kind: 'disconnected_expired',
      gameId: ratedGameId,
      userId: userId1,
      playerNumber: 1,
      disconnectedAt: now - 10_000,
      expiredAt: now - 5_000,
    });
    (wsServer as any).playerConnectionStates.set(`${ratedGameId}:${userId2}`, {
      kind: 'disconnected_expired',
      gameId: ratedGameId,
      userId: userId2,
      playerNumber: 2,
      disconnectedAt: now - 10_000,
      expiredAt: now - 5_000,
    });

    (wsServer as any).handleReconnectionTimeout(ratedGameId, userId1, 1);

    expect(mockSession.handleAbandonmentForDisconnectedPlayer).toHaveBeenCalledWith(1, false);
  });
});
