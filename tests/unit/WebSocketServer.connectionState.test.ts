import { config } from '../../src/server/config';
import { serializeBoardState } from '../../src/shared/engine/contracts/serialization';
import { WebSocketInteractionHandler } from '../../src/server/game/WebSocketInteractionHandler';
import { WebSocketServer } from '../../src/server/websocket/server';
import { getMetricsService } from '../../src/server/services/MetricsService';
import { withTimeControl } from '../helpers/TimeController';

type AuthenticatedTestSocket = any;

const mockGameFindUnique = jest.fn();

const mockGetPendingRequest = jest.fn();
const mockAcceptedGame = jest.fn();
jest.mock('../../src/server/services/RematchService', () => ({
  getRematchService: () => ({
    getPendingRequest: mockGetPendingRequest,
    getAcceptedGameId: mockAcceptedGame,
  }),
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
      wasInterrupted: () => false,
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
    recordLockAcquisition: jest.fn(),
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

/** Put a player's browser in the game's room: only a real connection counts as present. */
function putInRoom(server: WebSocketServer, gameId: string, userId: string) {
  const { sockets } = (server as any).io;
  const id = 'browser-' + userId;
  sockets.sockets.set(id, { id, userId, connected: true, emit: jest.fn() });
  const { rooms } = sockets.adapter;
  rooms.set(gameId, new Set([...(rooms.get(gameId) ?? []), id]));
}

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
          ringsInHand: 5,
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
      isLeaving: jest.fn(() => false),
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
        join: jest.fn(() => room.add(id)),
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
    function targets(peer: Peer) {
      return peer.emit.mock.calls.find(([event]) => event === 'game_state')?.[1].data.validMoves;
    }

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
          ringsInHand: 5,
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

    it('shows move targets only to the player on turn at join and on return', async () => {
      const moves = [{ type: 'place_ring', player: 2, to: { x: 1, y: 2 } }];
      mockSession.getValidMoves.mockReturnValue(moves);
      const waiting = await join(1);
      expect(targets(waiting)).toEqual([]);
      expect(targets(await join(4))).toEqual([]);
      expect(mockSession.getValidMoves).not.toHaveBeenCalled();
      expect(targets(await join(2))).toEqual(moves);
      drop(waiting);
      const back = await join(1, 'waiting');
      expect(targets(back)).toEqual([]);
      drop(back);

      const next = [{ type: 'place_ring', player: 1, to: { x: 4, y: 3 } }];
      mockSession.getGameState().currentPlayer = 1;
      mockSession.getValidMoves.mockReturnValue(next);
      expect(targets(await join(1, 'my-turn'))).toEqual(next);
      expect(mockSession.getValidMoves.mock.calls).toEqual([[2], [1]]);
    });

    it('uses the live colour for move targets after a swap', async () => {
      const state = mockSession.getGameState();
      state.players = state.players.slice(0, 2);
      state.players[0].id = 'user-2';
      state.players[1].id = 'user-1';
      state.moveHistory = [{ type: 'swap_sides' }];
      mockGameFindUnique.mockResolvedValue({
        id: gameId,
        player1Id: 'user-1',
        player2Id: 'user-2',
      });
      const moves = [{ type: 'place_ring', player: 2, to: { x: 4, y: 1 } }];
      mockSession.getValidMoves.mockReturnValue(moves);
      expect(targets(await join(1))).toEqual(moves);
      expect(targets(await join(2))).toEqual([]);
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

    it.each(['released', 'still busy'])(
      'retires an expired grace timer after the lock wait fails and the holder is %s',
      async (outcome) => {
        const peer = await join(1);
        await join(2);
        const third = await join(3);
        const key = gameId + ':user-3';
        // Exercise the actual queue and timeout with no Redis, AI or network.
        jest.doMock('../../src/server/cache/redis', () => ({ getCacheService: () => null }));
        jest.doMock('../../src/server/game/GameSession', () => ({}));
        jest.doMock('../../src/server/game/ai/AIEngine', () => ({}));
        jest.doMock('../../src/server/services/PythonRulesClient', () => ({
          PythonRulesClient: jest.fn(),
        }));
        const { GameSessionManager } = jest.requireActual<
          typeof import('../../src/server/game/GameSessionManager')
        >('../../src/server/game/GameSessionManager');
        const queue = new GameSessionManager(wsServer['io'], new Map());
        queue.stopCleanupInterval();
        queue.lockMaxWaitMs = 50;
        let release!: () => void;
        const held = new Promise<void>((resolve) => {
          release = resolve;
        });
        const holder = queue.withGameLock(gameId, () => held);
        const acquire = jest.spyOn(queue, 'withGameLock');
        wsServer['sessionManager'].withGameLock = queue.withGameLock.bind(queue);
        const cancel = mockSession.getInteractionHandler().cancelAllChoicesForPlayer;
        const abandon = mockSession.handleAbandonmentForDisconnectedPlayer;
        try {
          drop(third);
          await jest.advanceTimersByTimeAsync(grace + queue.lockMaxWaitMs);
          expect(wsServer['reconnections']['playerConnectionStates'].get(key)?.kind).toBe(
            'disconnected_expired'
          );
          expect(cancel).not.toHaveBeenCalled();
          expect(abandon).not.toHaveBeenCalled();
          if (outcome === 'still busy') await jest.advanceTimersByTimeAsync(200);
        } finally {
          release();
          await holder;
        }
        await jest.advanceTimersByTimeAsync(0);
        const attempts = acquire.mock.calls.length;
        const hadPending = wsServer['reconnections']['pendingReconnections'].has(key);
        await join(3, 'after');
        expect({
          attempts,
          hadPending,
          cancelled: cancel.mock.calls,
          abandoned: abandon.mock.calls,
          timely: notices(peer, 'player_reconnected'),
        }).toEqual({
          attempts: 2,
          hadPending: false,
          cancelled: outcome === 'released' ? [[3]] : [],
          abandoned: outcome === 'released' ? [[3, true]] : [],
          timely: [],
        });
        expect(getMetricsService().recordWebsocketReconnection).not.toHaveBeenCalledWith('success');
      }
    );

    it.each(['shutdown', 'new occupant', 'live tab', 'new window'])(
      'rechecks ownership after an expiry misses the lock (%s)',
      async (change) => {
        await join(1);
        drop(await join(3));
        const key = gameId + ':user-3';
        let retry!: () => Promise<unknown>;
        const acquire = jest
          .spyOn(wsServer['sessionManager'], 'withGameLock')
          .mockRejectedValueOnce(new Error('Game is busy, please try again'))
          .mockImplementationOnce(async (_id, run) => {
            retry = run;
          });
        await jest.advanceTimersByTimeAsync(grace);
        expect(acquire).toHaveBeenCalledTimes(2);
        if (change === 'shutdown') wsServer['draining'] = true;
        if (change === 'new occupant') mockSession.getGameState().players[2].id = 'replacement';
        if (change === 'live tab') {
          room.add('third-tab');
          host().io.sockets.sockets.set('third-tab', { userId: 'user-3', connected: true });
        }
        if (change === 'new window') drop(await join(3, 'return'));
        const replacement = wsServer['reconnections']['pendingReconnections'].get(key);
        await retry();
        if (change === 'new window') {
          expect(replacement).toBeDefined();
          expect(wsServer['reconnections']['pendingReconnections'].get(key)).toBe(replacement);
        }
        if (change === 'live tab')
          expect(wsServer['reconnections']['playerConnectionStates'].get(key)?.kind).toBe(
            'connected'
          );
        expect(
          mockSession.getInteractionHandler().cancelAllChoicesForPlayer
        ).not.toHaveBeenCalled();
        expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
      }
    );

    it('never repeats an expiry if processing already started under the lock', async () => {
      await join(1);
      drop(await join(3));
      const acquire = jest.spyOn(wsServer['sessionManager'], 'withGameLock');
      mockSession.handleAbandonmentForDisconnectedPlayer.mockRejectedValueOnce(
        new Error('Game is busy, please try again')
      );
      await jest.advanceTimersByTimeAsync(grace + 500);
      expect(acquire).toHaveBeenCalledTimes(1);
      expect(mockSession.handleAbandonmentForDisconnectedPlayer).toHaveBeenCalledTimes(1);
      expect(wsServer['reconnections']['pendingReconnections'].size).toBe(0);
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
        expect(wsServer['reconnections']['pendingReconnections'].size).toBe(0);
        await jest.advanceTimersByTimeAsync(grace);
        expect(
          mockSession.getInteractionHandler().cancelAllChoicesForPlayer
        ).not.toHaveBeenCalled();
        expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
      }
    );

    it.each(['unchanged', 'returned and dropped again', 'new'])(
      'reports each absence once across a held move lock (%s)',
      async (absence) => {
        mockGameFindUnique.mockResolvedValue({
          id: gameId,
          status: 'active',
          player1Id: 'user-1',
          player2Id: 'user-2',
          player3Id: 'user-3',
        });
        await join(1);
        const second = await join(2);
        drop(await join(3));
        if (absence !== 'new') drop(second);
        jest.advanceTimersByTime(500);

        const handler = mockSession.getInteractionHandler();
        handler.pendingForPlayer = (seat: number) =>
          seat === 1
            ? { choice: { id: 'held', gameId, playerNumber: 1, timeoutMs: 7500 } }
            : undefined;
        handler.resumeChoice = jest.fn();

        let unlock!: () => void;
        const held = new Promise<void>((resolve) => {
          unlock = resolve;
        });
        const joins: Promise<Peer>[] = [];
        async function preview(seat: number): Promise<Peer> {
          let queued!: () => void;
          const waiting = new Promise<void>((resolve) => {
            queued = resolve;
          });
          jest
            .spyOn(wsServer['sessionManager'], 'withGameLock')
            .mockImplementationOnce(async (_, run) => {
              queued();
              await held;
              return run();
            });
          joins.push(join(seat, 'return'));
          await waiting;
          return host().io.sockets.sockets.get('socket-' + seat + '-return');
        }

        const key = gameId + ':user-2';
        const pending = () => wsServer['reconnections']['pendingReconnections'].get(key);
        const presence = () =>
          wsServer.getPlayerConnectionStateSnapshotForTesting(gameId, 'user-2');
        const original = pending();
        const back = await preview(3);
        const windows = () =>
          back.emit.mock.calls
            .filter(([type]) => type === 'player_disconnected')
            .map(([, event]) => event.data.reconnectionWindowMs);
        const boards = () => back.emit.mock.calls.filter(([type]) => type === 'game_state');
        const expected = absence === 'new' ? [] : [grace - 500];
        try {
          expect(boards()).toHaveLength(1);
          expect(boards()[0][1].data.validMoves).toEqual([]);
          expect(windows()).toEqual(expected);
          expect(pending()).toBe(original);
          if (absence === 'returned and dropped again') {
            const again = await preview(2);
            expect(notices(back, 'player_reconnected')).toEqual(['user-2']);
            drop(again);
          } else if (absence === 'new') {
            drop(second);
          }
          if (absence !== 'unchanged') expected.push(grace);
          expect(windows()).toEqual(expected);
          const window = pending();
          const timer = window?.timeout;
          const deadline = Date.now() + expected[expected.length - 1];
          expect(presence()).toMatchObject({ deadlineAt: deadline });
          jest.advanceTimersByTime(100);
          unlock();
          await Promise.all(joins);
          expect(boards()).toHaveLength(2);
          expect(handler.resumeChoice).not.toHaveBeenCalled();
          expect(pending()).toBe(window);
          expect(pending()?.timeout).toBe(timer);
          expect(presence()).toMatchObject({ deadlineAt: deadline });
          expect(windows()).toEqual(expected);
          expect(notices(back)).toEqual(expected.map(() => 'user-2'));
        } finally {
          unlock();
          await Promise.all(joins);
        }
      }
    );

    it.each(['stays', 'leaves', 'switches rooms', 'disconnects'])(
      'refreshes without joining twice when the choice expires during resume and the seat %s',
      async (action) => {
        const first = await join(1);
        const peer = await join(2);
        drop(await join(3));
        const third = gameId + ':user-3';
        const original = wsServer['reconnections']['pendingReconnections'].get(third);
        const handler = new WebSocketInteractionHandler(wsServer['io'], gameId, () => first.id);
        mockSession.getInteractionHandler.mockReturnValue(handler);
        const deadline = Date.now() + 1;
        const timeout = expect(
          handler.requestChoice({
            id: 'final-ms',
            type: 'line_order',
            gameId,
            playerNumber: 1,
            prompt: 'Choose a line',
            options: [{ lineId: 'line', markerPositions: [{ x: 0, y: 0 }], moveId: 'move' }],
            timeoutMs: 1,
          })
        ).rejects.toThrow('timed out');
        drop(first);
        peer.emit.mockClear();
        mockSession.maybePerformAITurn.mockClear();

        // The preview was sent just in time, but the final deadline check
        // happens before the timer callback gets its turn.
        const resume = handler.resumeChoice.bind(handler);
        const attempt = jest.spyOn(handler, 'resumeChoice').mockImplementationOnce((...args) => {
          const clock = jest.spyOn(Date, 'now').mockReturnValueOnce(deadline);
          try {
            return resume(...args);
          } finally {
            clock.mockRestore();
          }
        });
        const stays = action === 'stays';
        jest
          .spyOn(wsServer['sessionManager'], 'withGameLock')
          .mockImplementationOnce(async (_, run) => {
            jest.advanceTimersByTime(1);
            mockSession.getGameState().currentPhase = 'movement';
            if (!stays) {
              const id = 'socket-1-last';
              const socket = host().io.sockets.sockets.get(id);
              if (action === 'disconnects') socket.disconnected = true;
              else socket.gameId = action === 'switches rooms' ? 'another' : undefined;
              room.delete(id);
              wsServer['gameRooms'].get(gameId)?.delete(id);
            }
            return run();
          });

        const back = await join(1, 'last');
        await timeout;
        expect(attempt).toHaveReturnedWith(false);
        expect(handler.getPendingCount()).toBe(0);
        expect(notices(peer, 'player_reconnected')).toEqual(['user-1']);
        expect(notices(peer, 'player_joined')).toEqual([]);
        expect(notices(back)).toEqual(['user-3']);
        expect(back.join).toHaveBeenCalledTimes(1);
        expect(room.has(back.id)).toBe(stays);
        expect(wsServer['gameRooms'].get(gameId)?.has(back.id)).toBe(stays);
        expect(wsServer['reconnections']['pendingReconnections'].get(third)).toBe(original);
        expect(wsServer['reconnections']['pendingReconnections'].has(gameId + ':user-1')).toBe(
          false
        );
        const phases = back.emit.mock.calls
          .filter(([event]) => event === 'game_state')
          .map(([, payload]) => payload.data.gameState.currentPhase);
        expect(phases).toEqual(stays ? ['ring_placement', 'movement'] : ['ring_placement']);
        expect(mockSession.maybePerformAITurn).toHaveBeenCalledTimes(stays ? 1 : 0);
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
    const join = (status = 'completed', rematchRequestId?: string) => {
      mockGameFindUnique.mockResolvedValueOnce({
        id: gameId,
        status,
        allowSpectators: true,
        player1Id: userId,
        player2Id: 'other',
      });
      mockSession.getGameState().gameStatus = status;
      return wsServer['handleJoinGame'](socket, gameId, rematchRequestId);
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
      mockAcceptedGame.mockReset();
    });

    it('only restores a missed acceptance to a player returning with the offer ID', async () => {
      mockAcceptedGame.mockResolvedValue('next');
      await join();
      expect(mockAcceptedGame).not.toHaveBeenCalled();
      await join('completed', 'offer');
      expect(mockAcceptedGame).toHaveBeenCalledWith(gameId, 'offer', userId);
      expect(socket.emit).toHaveBeenCalledWith('rematch_response', {
        gameId,
        requestId: 'offer',
        status: 'accepted',
        newGameId: 'next',
      });
      expect(socket.emit).not.toHaveBeenCalledWith('rematch_requested', expect.anything());
    });

    it('drops an acceptance if the returning player left during lookup', async () => {
      mockAcceptedGame.mockImplementation(async () => {
        socket.disconnected = true;
        return 'next';
      });
      await join('completed', 'offer');
      expect(mockAcceptedGame).toHaveBeenCalledTimes(1);
      expect(socket.emit).not.toHaveBeenCalledWith('rematch_response', expect.anything());
    });

    it('keeps a newer invitation instead of following the old one', async () => {
      mockGetPendingRequest.mockResolvedValueOnce(offer());
      await join('completed', 'earlier');
      expect(mockAcceptedGame).not.toHaveBeenCalled();
      expect(socket.emit).toHaveBeenCalledWith(
        'rematch_requested',
        expect.objectContaining({ id: 'offer' })
      );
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
        expect(mockGetPendingRequest).toHaveBeenCalledWith(gameId, userId);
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
      for (const item of server.reconnections.pendingReconnections.values())
        clearTimeout(item.timeout);
    }
  });

  describe('return while another seat is deciding', () => {
    const key = gameId + ':third';
    let server: {
      handleJoinGame: WebSocketServer['handleJoinGame'];
      reconnections: WebSocketServer['reconnections'];
      gameRooms: WebSocketServer['gameRooms'];
      sessionManager: { withGameLock: (id: string, run: () => Promise<void>) => Promise<void> };
    };
    let state: {
      gameStatus: string;
      currentPhase: string;
      spectators: string[];
      players: Array<{ id: string; playerNumber: number; type: string; ringsInHand?: number }>;
    };
    let handler: { pendingForPlayer: jest.Mock; resumeChoice: jest.Mock };
    let notice: jest.Mock;
    let pending: {
      choice: { gameId: string; playerNumber: number; id: string; type: string; timeoutMs: number };
      intermediateState: typeof state;
    };
    let grace: { userId: string; playerNumber: number; gameId: string; timeout: NodeJS.Timeout };

    beforeEach(() => {
      server = wsServer as unknown as typeof server;
      state = mockSession.getGameState();
      state.gameStatus = 'active';
      state.players.push(
        { id: 'second', playerNumber: 2, type: 'human', ringsInHand: 5 },
        { id: 'third', playerNumber: 3, type: 'human', ringsInHand: 5 }
      );
      handler = mockSession.getInteractionHandler();
      pending = {
        choice: { gameId, playerNumber: 1, id: 'first-line', type: 'line_order', timeoutMs: 8700 },
        intermediateState: { ...state, currentPhase: 'line_processing' },
      };
      handler.pendingForPlayer = jest.fn((seat: number) => (seat === 1 ? pending : undefined));
      handler.resumeChoice = jest.fn().mockReturnValue(true);
      socket.userId = 'third';
      notice = jest.fn();
      socket.to.mockReturnValue({ emit: notice });
      mockGameFindUnique.mockResolvedValue({
        id: gameId,
        status: 'active',
        player1Id: userId,
        player2Id: 'second',
        player3Id: 'third',
      });
      wsServer['matchmakingService'].removeFromQueue = jest.fn().mockResolvedValue(false);
      wsServer['handleDisconnect']({ ...socket, id: 'previous', gameId });
      notice.mockClear();
      const window = server.reconnections.pendingReconnections.get(key);
      if (!window) throw new Error('Disconnect did not create a reconnection window');
      grace = window;
    });

    afterEach(() => {
      clearTimeout(grace.timeout);
      for (const { timeout } of server.reconnections.pendingReconnections.values())
        clearTimeout(timeout);
    });

    it('returns the public board before the lock, then refreshes without duplicating presence', async () => {
      let release!: () => void;
      const held = new Promise<void>((resolve) => {
        release = resolve;
      });
      let waiting!: () => void;
      const queued = new Promise<void>((resolve) => {
        waiting = resolve;
      });
      server.sessionManager.withGameLock = async (_id: string, run: () => Promise<void>) => {
        waiting();
        await held;
        return run();
      };
      const cancel = jest.spyOn(global, 'clearTimeout');
      const joined = server.handleJoinGame(socket, gameId);
      await queued;
      try {
        expect(socket.emit).toHaveBeenCalledWith(
          'game_state',
          expect.objectContaining({
            data: expect.objectContaining({
              gameState: expect.objectContaining({ currentPhase: 'line_processing' }),
              validMoves: [],
            }),
          })
        );
        expect(server.gameRooms.get(gameId)?.has(socket.id)).toBe(true);
        expect(server.reconnections.pendingReconnections.has(key)).toBe(false);
        expect(cancel).toHaveBeenCalledWith(grace.timeout);
        expect(server.reconnections.playerConnectionStates.get(key)?.kind).toBe('connected');
        expect(notice).toHaveBeenCalledWith(
          'player_reconnected',
          expect.objectContaining({
            data: expect.objectContaining({ playerNumber: 3 }),
          })
        );
        expect(mockSession.getValidMoves).not.toHaveBeenCalled();
        expect(handler.resumeChoice).not.toHaveBeenCalled();
        expect(pending.choice.timeoutMs).toBe(8700);
      } finally {
        cancel.mockRestore();
        state.currentPhase = 'movement';
        handler.pendingForPlayer.mockReturnValue(undefined);
        release();
        await joined;
      }
      expect(socket.emit).toHaveBeenLastCalledWith(
        'game_state',
        expect.objectContaining({
          data: expect.objectContaining({
            gameState: expect.objectContaining({ currentPhase: 'movement' }),
          }),
        })
      );
      expect(socket.emit).not.toHaveBeenCalledWith('player_choice_required', expect.anything());
      expect(notice).toHaveBeenCalledTimes(1);
      expect(socket.join).toHaveBeenCalledTimes(1);
      expect(mockSession.maybePerformAITurn).toHaveBeenCalledTimes(1);
    });

    const join = () => server.handleJoinGame(socket, gameId);
    const boards = () =>
      socket.emit.mock.calls.filter(([event]: [string]) => event === 'game_state');

    it('coalesces concurrent returning joins through the locked callback', async () => {
      const absent = jest.spyOn(server.reconnections, 'sendPendingAbsences');
      const lock = jest.spyOn(server.sessionManager, 'withGameLock');
      await Promise.all([join(), join()]);
      expect(socket.join).toHaveBeenCalledTimes(1);
      expect(lock).toHaveBeenCalledTimes(1);
      expect(notice.mock.calls.map(([type]) => type)).toEqual(['player_reconnected']);
      expect(boards()).toHaveLength(2);
      expect(absent).toHaveBeenCalledTimes(1);
      expect(mockSession.maybePerformAITurn).toHaveBeenCalledTimes(1);
      expect(handler.resumeChoice).not.toHaveBeenCalled();
    });

    it('delivers one preview and one prompt to a concurrently joining decider', async () => {
      socket.userId = userId;
      await Promise.all([join(), join()]);
      expect(handler.resumeChoice).toHaveBeenCalledTimes(1);
      expect(socket.join).toHaveBeenCalledTimes(1);
      expect(boards()).toHaveLength(1);
      expect(mockSession.maybePerformAITurn).not.toHaveBeenCalled();
    });

    it('restores the payment when line selection times out while the decider joins', async () => {
      socket.userId = userId;
      const paymentBoard = { ...pending.intermediateState, pendingLineRewardElimination: true };
      socket.join.mockImplementationOnce(async () => {
        pending = {
          choice: { ...pending.choice, type: 'ring_elimination', id: 'pay', timeoutMs: 29250 },
          intermediateState: paymentBoard,
        };
      });
      const lock = jest.spyOn(server.sessionManager, 'withGameLock');

      await join();

      expect(lock).not.toHaveBeenCalled();
      expect(socket.leave).not.toHaveBeenCalled();
      expect(boards()).toHaveLength(1);
      expect(boards()[0][1].data).toMatchObject({
        gameState: { pendingLineRewardElimination: true },
        validMoves: [],
      });
      expect(handler.resumeChoice).toHaveBeenCalledTimes(1);
      expect(handler.resumeChoice).toHaveBeenCalledWith(1, 'pay', socket.id);
    });

    it('announces a new deciding seat exactly once if resume misses the deadline', async () => {
      socket.userId = userId;
      handler.resumeChoice.mockReturnValue(false);
      await join();
      // Nobody was connected, so the missing third player also gets a new window.
      expect(notice.mock.calls.map(([type]) => type)).toEqual([
        'player_disconnected',
        'player_joined',
      ]);
      expect(socket.join).toHaveBeenCalledTimes(1);
      expect(boards()).toHaveLength(2);
      expect(handler.resumeChoice).toHaveBeenCalledTimes(1);
      expect(mockSession.maybePerformAITurn).toHaveBeenCalledTimes(1);
    });

    it.each(['Access denied', 'Game not found', 'lookup', 'restore', 'lock', 'AI', 'prompt'])(
      'releases just the newly joined membership on %s failure',
      async (reason) => {
        server.gameRooms.set(gameId, new Set(['other-tab']));
        socket.join.mockImplementation(() => socket.rooms.add(gameId));
        socket.leave.mockImplementation(() => socket.rooms.delete(gameId));
        if (reason === 'prompt') {
          socket.userId = userId;
          handler.resumeChoice.mockImplementation(() => {
            throw new Error(reason);
          });
        } else if (reason === 'lock') {
          server.sessionManager.withGameLock = jest.fn().mockRejectedValue(new Error(reason));
        } else if (reason === 'AI') {
          mockSession.maybePerformAITurn.mockRejectedValueOnce(new Error(reason));
        } else if (reason === 'restore') {
          mockGetOrCreateSession.mockRejectedValueOnce(new Error(reason));
        } else {
          mockGameFindUnique.mockResolvedValueOnce({ status: 'active', player3Id: 'third' });
          if (reason === 'lookup') mockGameFindUnique.mockRejectedValueOnce(new Error(reason));
          else
            mockGameFindUnique.mockResolvedValueOnce(
              reason === 'Access denied' ? { allowSpectators: false, player1Id: userId } : null
            );
        }
        await expect(join()).rejects.toThrow(reason);
        expect(socket.leave).toHaveBeenCalledTimes(1);
        expect(socket.leave).toHaveBeenCalledWith(gameId);
        expect(socket.rooms.has(gameId)).toBe(false);
        expect(server.gameRooms.get(gameId)).toEqual(new Set(['other-tab']));
        expect(socket.gameId).toBeUndefined();
        expect(
          server.reconnections.playerConnectionStates.get(gameId + ':' + socket.userId)?.kind
        ).not.toBe('connected');
        // The failed attempt cannot block a later authorized join.
        handler.pendingForPlayer.mockReturnValue(undefined);
        server.sessionManager.withGameLock = async (_, run) => run();
        await join();
        expect(socket.rooms.has(gameId)).toBe(true);
      }
    );

    it('does not evict a pre-existing subscription on a failed refresh', async () => {
      socket.gameId = gameId;
      socket.rooms.add(gameId);
      server.gameRooms.set(gameId, new Set([socket.id]));
      server.sessionManager.withGameLock = jest.fn().mockRejectedValue(new Error('refresh'));
      await expect(join()).rejects.toThrow('refresh');
      expect(socket.leave).not.toHaveBeenCalled();
      expect(server.gameRooms.get(gameId)?.has(socket.id)).toBe(true);
      expect(socket.gameId).toBe(gameId);
    });

    it('does not evict a newer join of the same socket after an explicit leave', async () => {
      jest.spyOn(server.sessionManager, 'withGameLock').mockImplementationOnce(async () => {
        await wsServer['handleLeaveGame'](socket, gameId);
        handler.pendingForPlayer.mockReturnValue(undefined);
        await join();
        throw new Error('old callback');
      });
      await expect(join()).rejects.toThrow('old callback');
      expect(socket.leave).toHaveBeenCalledTimes(1);
      expect(server.gameRooms.get(gameId)?.has(socket.id)).toBe(true);
      expect(socket.gameId).toBe(gameId);
    });

    it('preserves a later disconnect window if the original locked callback fails', async () => {
      server.sessionManager.withGameLock = async () => {
        wsServer['handleDisconnect'](socket);
        throw new Error('after disconnect');
      };
      try {
        await expect(join()).rejects.toThrow('after disconnect');
        expect(server.reconnections.pendingReconnections.get(key)).not.toBe(grace);
        expect(server.reconnections.playerConnectionStates.get(key)?.kind).toBe(
          'disconnected_pending_reconnect'
        );
        expect(socket.leave).not.toHaveBeenCalled();
      } finally {
        clearTimeout(server.reconnections.pendingReconnections.get(key)?.timeout);
      }
    });

    it.each(['lookup', 'subscribe'])('cancels an untracked preview during %s', async (stage) => {
      if (stage === 'lookup') {
        mockGameFindUnique.mockImplementationOnce(async () => {
          await wsServer['handleLeaveGame'](socket, gameId);
          return { status: 'active', player3Id: 'third' };
        });
      } else {
        socket.join.mockImplementationOnce(() => wsServer['handleLeaveGame'](socket, gameId));
      }
      await join();
      expect(socket.join).toHaveBeenCalledTimes(stage === 'lookup' ? 0 : 1);
      expect(socket.leave).toHaveBeenCalledTimes(stage === 'lookup' ? 0 : 1);
      expect(socket.emit).not.toHaveBeenCalled();
      expect(notice).not.toHaveBeenCalled();
      expect(server.reconnections.pendingReconnections.get(key)).toBe(grace);
      expect(socket.gameId).toBeUndefined();
      expect(server.gameRooms.has(gameId)).toBe(false);
      expect(mockGetOrCreateSession).not.toHaveBeenCalled();
    });

    it.each(['deciding', 'waiting'])(
      'credits a %s player who returns before the adapter finishes leaving',
      async (mode) => {
        socket.userId = userId;
        socket.gameId = gameId;
        socket.rooms.add(gameId);
        server.gameRooms.set(gameId, new Set([socket.id]));
        socket.leave.mockImplementation(async () => {
          await new Promise<void>((resolve) => setImmediate(resolve));
          socket.rooms.delete(gameId);
        });
        server.sessionManager.withGameLock = jest.fn();
        if (mode === 'waiting') handler.pendingForPlayer.mockReturnValue(undefined);
        const leaving = wsServer['leaveGame'](socket, gameId);
        await Promise.all([leaving, join()]);
        const absence = server.reconnections.pendingReconnections.get(gameId + ':' + userId);
        if (mode === 'waiting') {
          expect(absence?.returning?.has(socket)).toBe(true);
          return;
        }
        expect(handler.resumeChoice).toHaveBeenCalledTimes(1);
        expect(server.sessionManager.withGameLock).not.toHaveBeenCalled();
        expect(absence).toBeUndefined();
        expect(socket.gameId).toBe(gameId);
      }
    );

    it.each([
      'before',
      'during',
      'departing',
      'unseated',
      'different seat',
      'swapped',
      'wrong after swap',
      'changed',
      'canceled',
      'leave failed',
    ])('checks a deciding player switching from an earlier room (%s)', async (mode) => {
      const other = 'prior-room';
      socket.userId = userId;
      mockGetSession.mockImplementation((id: string) => (id === gameId ? mockSession : undefined));
      const lock = jest
        .spyOn(server.sessionManager, 'withGameLock')
        .mockImplementation(async (id, run) => {
          if (id === other) await run();
          // The current move holds the target lock waiting for this very answer.
        });
      const registerOther = () => {
        socket.gameId = other;
        socket.rooms.add(other);
        server.gameRooms.set(other, new Set([socket.id]));
      };
      if (mode !== 'during') registerOther();
      socket.join.mockImplementation(async (id: string) => {
        socket.rooms.add(id);
        if (mode === 'during') registerOther();
      });
      socket.leave.mockImplementation(async (id: string) => {
        if (id === other && mode === 'leave failed') throw new Error('adapter refused');
        if (id === other && mode === 'changed') handler.pendingForPlayer.mockReturnValue(undefined);
        socket.rooms.delete(id);
      });
      if (mode === 'unseated') {
        mockGameFindUnique.mockResolvedValue({ status: 'active', player1Id: 'replacement' });
      }
      if (mode === 'swapped' || mode === 'wrong after swap') {
        // The live first colour belongs to the second account after RR-CANON-R180.
        state.players.pop();
        Object.assign(state, { moveHistory: [{ type: 'swap_sides', player: 2 }] });
        const correct = mode === 'swapped';
        mockGameFindUnique.mockResolvedValue({
          status: 'active',
          player1Id: correct ? 'second' : userId,
          player2Id: correct ? userId : 'second',
        });
      }
      if (mode === 'different seat') {
        mockGameFindUnique.mockResolvedValue({ status: 'active', player2Id: userId });
      }
      if (mode === 'canceled') {
        mockGameFindUnique.mockImplementationOnce(async () => {
          await wsServer['handleLeaveGame'](socket, gameId);
          return { status: 'active', player1Id: userId };
        });
      }
      const departure = mode === 'departing' ? wsServer['leaveGame'](socket, other) : undefined;
      if (mode === 'leave failed') await expect(join()).rejects.toThrow('adapter refused');
      else await join();

      await departure;
      if (mode === 'before' || mode === 'during' || mode === 'departing' || mode === 'swapped') {
        expect(handler.resumeChoice).toHaveBeenCalledWith(1, pending.choice.id, socket.id);
        expect(lock).not.toHaveBeenCalled();
        expect(socket.gameId).toBe(gameId);
        expect(socket.rooms).toEqual(new Set([gameId]));
        expect(server.gameRooms.get(gameId)).toEqual(new Set([socket.id]));
        expect(server.gameRooms.has(other)).toBe(false);
        return;
      }
      expect(handler.resumeChoice).not.toHaveBeenCalled();
      expect(boards()).toHaveLength(0);
      if (mode === 'unseated' || mode === 'different seat' || mode === 'canceled') {
        expect(socket.join).not.toHaveBeenCalled();
      }
      expect(socket.rooms).toEqual(new Set(mode === 'changed' ? [] : [other]));
      expect(server.gameRooms.has(gameId)).toBe(false);
    });

    it.each(['departure', 'subscription', 'cleanup'])(
      'keeps the deciding retry subscribed after cancellation during %s',
      async (phase) => {
        socket.userId = userId;
        const other = 'earlier-room';
        mockGetSession.mockImplementation((id: string) =>
          id === gameId ? mockSession : undefined
        );
        const lock = jest.spyOn(server.sessionManager, 'withGameLock');
        let unblock!: () => void;
        const held = new Promise<void>((resolve) => {
          unblock = resolve;
        });
        socket.join.mockImplementation(async (id: string) => {
          socket.rooms.add(id);
          if (phase === 'subscription') await held;
        });
        socket.leave.mockImplementation(async (id: string) => {
          if (id === other || phase === 'cleanup') await held;
          socket.rooms.delete(id);
        });
        let leaving;
        if (phase === 'departure') {
          socket.gameId = other;
          socket.rooms.add(other);
          server.gameRooms.set(other, new Set([socket.id]));
          leaving = wsServer['leaveGame'](socket, other);
        }
        const first = join();
        if (phase === 'departure') await new Promise<void>((resolve) => setImmediate(resolve));
        expect(socket.rooms.has(gameId)).toBe(true);
        await wsServer['handleLeaveGame'](socket, gameId);
        const retry = join();
        await new Promise<void>((resolve) => setImmediate(resolve));
        unblock();
        await Promise.all([leaving, first, retry]);
        expect(handler.resumeChoice).toHaveBeenCalledTimes(1);
        expect(lock).not.toHaveBeenCalled();
        expect(socket.gameId).toBe(gameId);
        expect(server.gameRooms.get(gameId)).toEqual(new Set([socket.id]));
        expect(socket.rooms).toEqual(new Set([gameId]));
      }
    );

    it.each(['active', 'unseated', 'departing'])(
      'rechecks a returning %s observer when an earlier room registers during preview',
      async (mode) => {
        const other = 'earlier-room';
        let departure: Promise<void> | undefined;
        mockGetSession.mockImplementation((id: string) =>
          id === gameId ? mockSession : undefined
        );
        let release!: () => void;
        const held = new Promise<void>((resolve) => {
          release = resolve;
        });
        let entered!: () => void;
        const started = new Promise<void>((resolve) => {
          entered = resolve;
        });
        mockGameFindUnique.mockImplementationOnce(async () => {
          entered();
          await held;
          return { id: other, status: 'active', player3Id: 'third' };
        });
        const first = server.handleJoinGame(socket, other);
        await started;
        mockGameFindUnique.mockImplementationOnce(async () => {
          release();
          await first;
          expect(socket.gameId).toBe(other);
          if (mode === 'departing') {
            socket.leave.mockImplementationOnce(
              () => new Promise<void>((resolve) => setImmediate(resolve))
            );
            departure = wsServer['leaveGame'](socket, other);
          }
          return { id: gameId, status: 'active', player3Id: 'third' };
        });
        if (mode === 'unseated') {
          mockGameFindUnique.mockResolvedValueOnce({ status: 'active', allowSpectators: false });
          await expect(join()).rejects.toThrow('Access denied');
          expect(socket.gameId).toBe(other);
          expect(socket.join).not.toHaveBeenCalledWith(gameId);
          expect(server.reconnections.pendingReconnections.get(key)).toBe(grace);
          return;
        }
        await join();
        await departure;
        expect(socket.gameId).toBe(gameId);
        expect(socket.leave).toHaveBeenCalledWith(other);
        expect(server.gameRooms.has(other)).toBe(false);
        expect(server.gameRooms.get(gameId)?.has(socket.id)).toBe(true);
        expect(server.reconnections.pendingReconnections.has(key)).toBe(false);
        expect(handler.resumeChoice).not.toHaveBeenCalled();
        expect(mockGameFindUnique).toHaveBeenCalledTimes(3);
      }
    );

    function observeOutgoing() {
      type Listener = (event: string, message: unknown) => void;
      const listeners = new Set<Listener>();
      socket.onAnyOutgoing = (fn: Listener) => listeners.add(fn);
      socket.offAnyOutgoing = (fn: Listener) => listeners.delete(fn);
      socket.emit.mockImplementation((event: string, message: unknown) => {
        for (const send of listeners) send(event, message);
      });
      return listeners;
    }

    it.each(['same', 'newer', 'another room'])(
      'refreshes only if the latest room update did not cover the settled board (%s)',
      async (mode) => {
        const listeners = observeOutgoing();
        server.sessionManager.withGameLock = async (_, run) => {
          const gameState = {
            ...state,
            board: serializeBoardState(mockSession.getGameState().board),
          };
          const data = { gameId: mode === 'another room' ? 'elsewhere' : gameId, gameState };
          socket.emit('game_state', { data });
          if (mode === 'newer') state.currentPhase = 'movement';
          return run();
        };
        await join();
        expect(boards()).toHaveLength(mode === 'same' ? 2 : 3);
        expect(listeners.size).toBe(0);
        expect(mockSession.maybePerformAITurn).toHaveBeenCalledTimes(1);
      }
    );

    it.each(['completed', 'abandoned'])(
      'does not repeat room results or rematch offers after the preview becomes %s',
      async (status) => {
        observeOutgoing();
        const result = { winner: 1, reason: 'ring_elimination' };
        mockGetPendingRequest.mockReset();
        const offer = {
          id: 'offer',
          gameId,
          status: 'pending',
          expiresAt: new Date(Date.now() + 5000),
        };
        mockGetPendingRequest.mockResolvedValue(offer);
        server.sessionManager.withGameLock = async (_, run) => {
          state.gameStatus = status;
          mockSession.getFinalResult = () => result;
          mockGameFindUnique.mockResolvedValueOnce({ status, player3Id: 'third' });
          socket.emit('game_over', { data: { gameId, gameResult: result } });
          if (status === 'completed') socket.emit('rematch_requested', offer);
          return run();
        };
        await join();
        expect(socket.emit.mock.calls.map(([event]: [string]) => event)).toEqual(
          status === 'completed'
            ? ['game_state', 'game_over', 'rematch_requested']
            : ['game_state', 'game_over']
        );
        expect(mockGetPendingRequest).not.toHaveBeenCalled();
      }
    );

    it.each(['missed', 'during lookup'])(
      'recovers a replaced session result and one offer (%s)',
      async (when) => {
        const listeners = observeOutgoing();
        const offer = {
          id: 'offer',
          gameId,
          status: 'pending',
          expiresAt: new Date(Date.now() + 5000),
        };
        mockGetPendingRequest.mockReset().mockImplementationOnce(async () => {
          if (when === 'during lookup') socket.emit('rematch_requested', offer);
          return offer;
        });
        server.sessionManager.withGameLock = async (_, run) => {
          mockGameFindUnique.mockResolvedValueOnce({ status: 'completed', player3Id: 'third' });
          mockGetOrCreateSession.mockResolvedValueOnce({
            ...mockSession,
            getGameState: () => ({ ...state, gameStatus: 'completed' }),
            getFinalResult: () => ({ winner: 1 }),
          });
          return run();
        };
        await join();
        expect(socket.emit.mock.calls.map(([event]: [string]) => event)).toEqual([
          'game_state',
          'game_state',
          'game_over',
          'rematch_requested',
        ]);
        expect(listeners.size).toBe(0);
      }
    );

    it.each(['queued expiry', 'elapsed window', 'during subscribe'])(
      'keeps a deciding seat behind the lock after %s',
      async (when) => {
        pending.choice.playerNumber = 3;
        handler.pendingForPlayer.mockImplementation((n: number) => (n === 3 ? pending : undefined));
        const locks: Array<() => Promise<void>> = [];
        server.sessionManager.withGameLock = async (_, run) => {
          locks.push(run);
        };
        const expire = () => {
          const status = server.reconnections.playerConnectionStates.get(key);
          if (status?.kind === 'disconnected_pending_reconnect') status.deadlineAt = Date.now();
        };
        if (when === 'queued expiry')
          wsServer['reconnections']['handleReconnectionTimeout'](gameId, 'third', 3);
        else if (when === 'during subscribe') socket.join.mockImplementationOnce(expire);
        else expire();
        await join();
        expect(handler.resumeChoice).not.toHaveBeenCalled();
        expect(server.reconnections.pendingReconnections.get(key)).toBe(grace);
        expect(socket.emit).not.toHaveBeenCalled();
        expect(locks).toHaveLength(when === 'queued expiry' ? 2 : 1);
        if (when === 'queued expiry') {
          await locks[0]();
          expect(
            mockSession.getInteractionHandler().cancelAllChoicesForPlayer
          ).toHaveBeenCalledWith(3);
        }
      }
    );

    it('does not reclaim the room if the peer left before the lock opened', async () => {
      server.sessionManager.withGameLock = async (_id: string, run: () => Promise<void>) => {
        socket.gameId = 'another';
        server.gameRooms.get(gameId)?.delete(socket.id);
        return run();
      };
      await server.handleJoinGame(socket, gameId);
      expect(socket.gameId).toBe('another');
      expect(socket.join).toHaveBeenCalledTimes(1);
      expect(
        socket.emit.mock.calls.filter(([event]: [string]) => event === 'game_state')
      ).toHaveLength(1);
      expect(mockGetOrCreateSession).not.toHaveBeenCalled();
      expect(mockSession.maybePerformAITurn).not.toHaveBeenCalled();
    });

    it.each(['spectator', 'expired', 'unseated', 'closed', 'new', 'unrelated'])(
      'keeps a %s join on the normal locked path',
      async (reason) => {
        if (reason === 'spectator') state.spectators.push('third');
        if (reason === 'expired') {
          const status = server.reconnections.playerConnectionStates.get(key);
          if (status?.kind === 'disconnected_pending_reconnect') status.deadlineAt = Date.now() - 1;
        }
        if (reason === 'unseated')
          mockGameFindUnique.mockResolvedValue({ status: 'active', player1Id: userId });
        if (reason === 'closed')
          mockGameFindUnique.mockResolvedValue({ status: 'completed', player3Id: 'third' });
        if (reason === 'new') server.reconnections.pendingReconnections.delete(key);
        if (reason === 'unrelated') socket.gameId = 'elsewhere';
        server.sessionManager.withGameLock = jest.fn();
        await server.handleJoinGame(socket, gameId);
        expect(server.sessionManager.withGameLock).toHaveBeenCalledTimes(1);
        expect(socket.emit).not.toHaveBeenCalled();
        expect(socket.join).not.toHaveBeenCalled();
        expect(handler.resumeChoice).not.toHaveBeenCalled();
        expect(notice).not.toHaveBeenCalled();
      }
    );

    it.each([
      'session',
      'room',
      'disconnected',
      'seat',
      'ended',
      'prompt',
      'window',
      'decider',
      'handler',
      'spectator',
    ])('rolls back a temporary subscription after a change to %s', async (reason) => {
      socket.join.mockImplementation(async () => {
        if (reason === 'session') mockGetSession.mockReturnValue({ ...mockSession });
        if (reason === 'room') socket.gameId = 'another';
        if (reason === 'disconnected') socket.disconnected = true;
        if (reason === 'seat') state.players[2].id = 'someone-else';
        if (reason === 'decider') state.players[0].id = 'substitute';
        if (reason === 'handler') mockSession.getInteractionHandler.mockReturnValue({ ...handler });
        if (reason === 'spectator') state.spectators.push('third');
        if (reason === 'ended') state.gameStatus = 'completed';
        if (reason === 'prompt')
          pending = { ...pending, choice: { ...pending.choice, id: 'next' } };
        if (reason === 'window') server.reconnections.pendingReconnections.set(key, { ...grace });
      });
      server.sessionManager.withGameLock = jest.fn();
      await server.handleJoinGame(socket, gameId);
      expect(socket.leave).toHaveBeenCalledWith(gameId);
      expect(socket.emit).not.toHaveBeenCalled();
      expect(notice).not.toHaveBeenCalled();
      expect(handler.resumeChoice).not.toHaveBeenCalled();
      expect(server.reconnections.pendingReconnections.has(key)).toBe(true);
      expect(server.gameRooms.get(gameId)?.has(socket.id)).toBeFalsy();
      if (reason === 'room') {
        expect(socket.gameId).toBe('another');
        expect(server.sessionManager.withGameLock).not.toHaveBeenCalled();
      }
    });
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

    const pendingReconnections = (wsServer as any).reconnections.pendingReconnections as Map<
      string,
      unknown
    >;
    expect(pendingReconnections.size).toBe(0);
    expect((wsServer as any).userSockets.get(userId)).toBe('socket-tab-2');
    expect(messages).not.toHaveBeenCalledWith('player_disconnected', expect.anything());
    io.sockets.adapter.rooms.delete(gameId);
    io.sockets.sockets.clear();
  });

  describe('a beaten player in a three-player game', () => {
    const seat = (id: string, n: number, type: string, ringsInHand: number) => ({
      id,
      playerNumber: n,
      type,
      ringsInHand,
    });
    const setUp = (thirdType: string) => {
      const state = mockSession.getGameState();
      state.gameStatus = 'active';
      state.isRated = true;
      state.players = [
        seat(userId, 1, 'human', 0),
        seat('second', 2, 'human', 5),
        seat('third', 3, thirdType, 5),
      ];
      wsServer['matchmakingService'].removeFromQueue = jest.fn().mockResolvedValue(false);
      return state;
    };
    const disconnect = (id: string) =>
      wsServer['handleDisconnect']({ ...socket, id: 'tab-' + id, userId: id, gameId });
    const pending = () => wsServer['reconnections']['pendingReconnections'];
    const expire = async (id: string, n: number) => {
      wsServer['reconnections']['handleReconnectionTimeout'](gameId, id, n);
      await new Promise((resolve) => setImmediate(resolve));
    };
    afterEach(() => {
      for (const item of pending().values()) clearTimeout(item.timeout);
    });

    it('can close the tab without starting a reconnect window', () => {
      setUp('human');
      disconnect(userId);
      expect(pending().size).toBe(0);
    });

    it('does not end the game if beaten while the window was open', async () => {
      const state = setUp('human');
      state.players[0].ringsInHand = 1;
      disconnect(userId);
      expect(pending().size).toBe(1);
      state.players[0].ringsInHand = 0;
      await expire(userId, 1);
      expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
    });

    it('does not count as an opponent who is waiting', async () => {
      setUp('ai');
      disconnect('second');
      await expire('second', 2);
      expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
    });

    it.each([
      ['connected', [[2, true]]],
      ['missing', []],
    ])('lets the others play on in a casual game too (rival %s)', async (rival, removed) => {
      const state = setUp('human');
      state.isRated = false;
      state.rulesOptions = { departureProtocol: 'play-on-v1' };
      disconnect('second');
      if (rival === 'connected') putInRoom(wsServer, gameId, 'third');
      await expire('second', 2);
      expect(mockSession.handleAbandonmentForDisconnectedPlayer.mock.calls).toEqual(removed);
    });

    it.each([
      ['connected', [[2, true]]],
      ['missing', []],
      ['leaving', []],
    ])('removes a player only for a rival still in the game (rival %s)', async (rival, removed) => {
      setUp('human');
      disconnect('second');
      // The beaten player is connected either way and must not affect the result.
      putInRoom(wsServer, gameId, userId);
      if (rival !== 'missing') putInRoom(wsServer, gameId, 'third');
      mockSession.isLeaving.mockImplementation((n: number) => rival === 'leaving' && n === 3);
      await expire('second', 2);
      expect(mockSession.handleAbandonmentForDisconnectedPlayer.mock.calls).toEqual(removed);
    });
  });

  it.each(['reconnected', 'new disconnect'])(
    'ignores a queued expiry after connection change (%s)',
    async (mode) => {
      const server = wsServer as any;
      const state = mockSession.getGameState();
      state.gameStatus = 'active';
      state.isRated = true;
      state.players.push({ id: 'u2', playerNumber: 2, type: 'human' });
      server.reconnections.playerConnectionStates.set(gameId + ':u2', { kind: 'connected' });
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
      server.reconnections.handleReconnectionTimeout(gameId, userId, 1);
      const rejoined = { ...socket, id: 'again' };
      await server.handleJoinGame(rejoined, gameId);
      if (mode === 'new disconnect') server.handleDisconnect(rejoined);
      try {
        await queued();
        expect(
          mockSession.getInteractionHandler().cancelAllChoicesForPlayer
        ).not.toHaveBeenCalled();
        expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
        expect(server.reconnections.playerConnectionStates.get(gameId + ':' + userId).kind).toBe(
          mode === 'reconnected' ? 'connected' : 'disconnected_pending_reconnect'
        );
        expect(server.reconnections.pendingReconnections.size).toBe(mode === 'reconnected' ? 0 : 1);
      } finally {
        for (const item of server.reconnections.pendingReconnections.values())
          clearTimeout(item.timeout);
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
      const pending = server.reconnections.pendingReconnections.get(key);
      const next = { ...socket, id: 'new', gameId: undefined, join: jest.fn() };
      if (stage === 'session') mockGetOrCreateSession.mockRejectedValueOnce(new Error('restore'));
      else
        next.join.mockImplementationOnce(() => {
          throw new Error('restore');
        });
      try {
        await expect(server.handleJoinGame(next, gameId)).rejects.toThrow('restore');
        expect(server.reconnections.pendingReconnections.get(key)).toBe(pending);
        expect(server.reconnections.playerConnectionStates.get(key).kind).toBe(
          'disconnected_pending_reconnect'
        );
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
    server.reconnections.handleReconnectionTimeout(gameId, userId, 1);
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

    (wsServer as any).reconnections.handleReconnectionTimeout(gameId, userId, playerNumber);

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
        putInRoom(wsServer, gameId, 'u2');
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
        expect(abandon).toHaveBeenCalledWith(playerNumber, true);
        await tc.advanceTime(timeout);
        expect(abandon).toHaveBeenCalledTimes(1);
        expect(wsServer['reconnections']['pendingReconnections'].size).toBe(0);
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
      expect(wsServer['reconnections']['pendingReconnections'].size).toBe(0);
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

      // The opponent is connected, so the win can be awarded.
      putInRoom(wsServer, gameId, 'user-2');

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

      // Because an opponent is connected, abandonment should be applied with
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
    const pendingReconnections = (wsServer as any).reconnections.pendingReconnections as Map<
      string,
      unknown
    >;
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
    (wsServer as any).reconnections.handleReconnectionTimeout(gameId, userId, playerNumber);

    expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
  });

  it.each([true, false])(
    'awards the win to an opponent who is connected (rated: %s)',
    (isRated) => {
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

      ratedState.isRated = isRated;
      mockSession.getGameState.mockReturnValue(ratedState);

      const httpServerStub: any = {};
      wsServer = new WebSocketServer(httpServerStub as any);

      // user-2 is still connected when user-1's reconnect window expires.
      putInRoom(wsServer, ratedGameId, userId2);

      (wsServer as any).reconnections.handleReconnectionTimeout(ratedGameId, userId1, 1);

      expect(mockSession.handleAbandonmentForDisconnectedPlayer).toHaveBeenCalledWith(1, true);
    }
  );

  it('keeps a rated game open when all human players have expired reconnect windows', () => {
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
    // this case nobody is removed and the clock decides.
    (wsServer as any).reconnections.playerConnectionStates.set(`${ratedGameId}:${userId1}`, {
      kind: 'disconnected_expired',
      gameId: ratedGameId,
      userId: userId1,
      playerNumber: 1,
      disconnectedAt: now - 10_000,
      expiredAt: now - 5_000,
    });
    (wsServer as any).reconnections.playerConnectionStates.set(`${ratedGameId}:${userId2}`, {
      kind: 'disconnected_expired',
      gameId: ratedGameId,
      userId: userId2,
      playerNumber: 2,
      disconnectedAt: now - 10_000,
      expiredAt: now - 5_000,
    });

    (wsServer as any).reconnections.handleReconnectionTimeout(ratedGameId, userId1, 1);

    expect(mockSession.handleAbandonmentForDisconnectedPlayer).not.toHaveBeenCalled();
  });
});
