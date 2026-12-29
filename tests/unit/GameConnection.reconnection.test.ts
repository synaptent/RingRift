/**
 * Tests for client-side GameConnection reconnection and error handling.
 *
 * This file covers client reconnection scenarios not addressed elsewhere:
 * - Connection status tracking
 * - Reconnection attempts and status transitions
 * - Error handling for various failure modes
 * - Message queuing and state recovery
 *
 * Related spec: docs/archive/assessments/P18.3-1_DECISION_LIFECYCLE_SPEC.md
 * - §2.4 Connection sub-states and reconnect windows
 * - §3.1 Decision / AI request lifecycle
 * - §3.4 Frontend connection + decision UX under reconnect
 *
 * @jest-environment jsdom
 */

import axios from 'axios';
import { createTestGameState } from '../utils/fixtures';
import { serializeBoardState } from '../../src/shared/engine/contracts/serialization';
import { refreshAccessToken } from '../../src/client/services/api';
import { SocketGameConnection } from '../../src/client/services/GameConnection';
import type { GameEventHandlers } from '../../src/client/domain/GameAPI';
import type {
  GameStateUpdateMessage,
  GameOverMessage,
  ChatMessageServerPayload,
} from '../../src/shared/types/websocket';
import type { PlayerChoice, Move } from '../../src/shared/types/game';

// Mock socket.io-client
const mockEmit = jest.fn();
const mockOn = jest.fn();
const mockDisconnect = jest.fn();
const mockManager = { on: jest.fn(), off: jest.fn() };
const mockSocket = {
  io: mockManager,
  connect: jest.fn(),
  auth: {} as { token?: string },
  on: mockOn,
  emit: mockEmit,
  disconnect: mockDisconnect,
  connected: true,
};

jest.mock('socket.io-client', () => ({
  io: jest.fn(() => mockSocket),
}));

// Mock getSocketBaseUrl
jest.mock('../../src/client/utils/socketBaseUrl', () => ({
  getSocketBaseUrl: jest.fn(() => 'http://localhost:3000'),
}));

describe('GameConnection - Reconnection', () => {
  let handlers: jest.Mocked<GameEventHandlers>;
  let connection: SocketGameConnection;
  let eventListeners: Map<string, (data: any) => void>;

  beforeEach(() => {
    jest.clearAllMocks();
    eventListeners = new Map();
    mockSocket.auth = {};

    // Capture event listeners registered via socket.on
    mockOn.mockImplementation((event: string, callback: (data: any) => void) => {
      eventListeners.set(event, callback);
      return mockSocket;
    });

    handlers = {
      onGameState: jest.fn(),
      onGameOver: jest.fn(),
      onChoiceRequired: jest.fn(),
      onChoiceCanceled: jest.fn(),
      onChatMessage: jest.fn(),
      onError: jest.fn(),
      onDisconnect: jest.fn(),
      onConnectionStatusChange: jest.fn(),
    };

    connection = new SocketGameConnection(handlers);
  });

  it('listens for the server’s checks only while it is in a game', async () => {
    const beat = jest.fn();
    const quiet = new SocketGameConnection({ ...handlers, onHeartbeat: beat });
    await quiet.connect('game-1');

    const pings = mockManager.on.mock.calls.filter(([event]) => event === 'ping');
    expect(pings).toHaveLength(1);
    pings[0][1]();
    expect(beat).toHaveBeenCalledTimes(1);

    quiet.disconnect();
    expect(mockManager.off).toHaveBeenCalledWith('ping', pings[0][1]);
  });

  describe('Connection Status Tracking', () => {
    it('should start with disconnected status', () => {
      expect(connection.status).toBe('disconnected');
    });

    it('should transition to connecting when connect is called', async () => {
      const connectPromise = connection.connect('game-1');

      // Status should change to connecting immediately
      expect(handlers.onConnectionStatusChange).toHaveBeenCalledWith('connecting');

      // Simulate connection success
      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      await connectPromise;
    });

    it('should transition to connected on successful connection', async () => {
      await connection.connect('game-1');

      // Simulate connection success
      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      await new Promise((resolve) => setTimeout(resolve, 10));

      expect(handlers.onConnectionStatusChange).toHaveBeenCalledWith('connected');
      expect(connection.status).toBe('connected');
    });

    it('should transition to disconnected on connection error', async () => {
      await connection.connect('game-1');

      // Simulate connection error
      const errorHandler = eventListeners.get('connect_error');
      if (errorHandler) {
        errorHandler(new Error('Connection refused'));
      }

      await new Promise((resolve) => setTimeout(resolve, 10));

      expect(handlers.onConnectionStatusChange).toHaveBeenCalledWith('disconnected');
      expect(handlers.onError).toHaveBeenCalledWith(expect.any(Error));
    });

    it('keeps reconnecting while Socket.IO retries, and explains an unreachable server', async () => {
      const socket = mockSocket as typeof mockSocket & { active?: boolean };
      try {
        socket.active = true;
        await connection.connect('game-1');
        const fail = () => eventListeners.get('connect_error')!(new Error('websocket error'));

        // Nothing is on screen yet, so the page must be able to offer a retry.
        fail();
        expect(connection.status).toBe('disconnected');

        eventListeners.get('connect')!(undefined);
        eventListeners.get('disconnect')!('transport close');
        expect(connection.status).toBe('reconnecting');
        fail();
        expect(connection.status).toBe('reconnecting');
        expect(handlers.onError).toHaveBeenLastCalledWith(
          expect.objectContaining({ message: expect.stringContaining('could not be reached') })
        );

        // The server refused the connection, so nothing retries.
        socket.active = false;
        eventListeners.get('connect_error')!(new Error('Game is private'));
        expect(connection.status).toBe('disconnected');
        expect(handlers.onError).toHaveBeenLastCalledWith(
          expect.objectContaining({ message: 'Game is private' })
        );
      } finally {
        delete socket.active;
      }
    });

    it('should transition to reconnecting during reconnect attempts', async () => {
      await connection.connect('game-1');

      // Simulate connect
      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      // Simulate reconnect attempt
      expect(eventListeners.has('reconnect_attempt')).toBe(false);
      localStorage.setItem('token', 'newer');
      const attempt = mockManager.on.mock.calls.find(([name]) => name === 'reconnect_attempt')?.[1];
      expect(attempt).toBeDefined();
      attempt(1);
      expect(mockSocket.auth.token).toBe('newer');
      localStorage.removeItem('token');
      connection.disconnect();
      expect(mockManager.off).toHaveBeenCalledWith('reconnect_attempt', attempt);

      expect(handlers.onConnectionStatusChange).toHaveBeenCalledWith('reconnecting');
    });

    it('should transition back to connected on successful reconnect', async () => {
      await connection.connect('game-1');

      // Simulate connect
      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      // Reset mock to track reconnect events
      if (handlers.onConnectionStatusChange) {
        (handlers.onConnectionStatusChange as jest.Mock).mockClear();
      }

      // Simulate reconnect
      // Manager reconnect alone does not authenticate the namespace.
      expect(eventListeners.has('reconnect')).toBe(false);
      eventListeners.get('connect')!(undefined);

      expect(handlers.onConnectionStatusChange).toHaveBeenCalledWith('connected');
    });
  });

  describe('Token recovery', () => {
    afterEach(() => {
      localStorage.removeItem('token');
      jest.restoreAllMocks();
    });
    it('refreshes once, explicitly retries the rejected namespace and waits for connect to join', async () => {
      localStorage.setItem('token', 'old');
      mockSocket.auth = { token: 'old' };
      const post = jest
        .spyOn(axios, 'post')
        .mockResolvedValue({ data: { data: { accessToken: 'fresh' } } });
      await connection.connect('game-1');
      const fail = eventListeners.get('connect_error')!;
      await fail(new Error('Authentication failed'));
      expect(post).toHaveBeenCalledTimes(1);
      expect(mockSocket.auth).toEqual({ token: 'fresh' });
      expect(mockSocket.connect).toHaveBeenCalledTimes(1);
      expect(mockEmit).not.toHaveBeenCalled();
      expect(connection.status).toBe('reconnecting');
      await fail(new Error('Authentication failed'));
      expect(post).toHaveBeenCalledTimes(1);
      expect(connection.status).toBe('disconnected');
      expect(handlers.onError).toHaveBeenCalledTimes(1);
    });
    it('shares a rotating cookie refresh with HTTP and releases every waiter on failure', async () => {
      localStorage.setItem('token', 'first');
      const post = jest
        .spyOn(axios, 'post')
        .mockRejectedValueOnce(new Error('expired'))
        .mockResolvedValueOnce({ data: { data: { accessToken: 'second' } } });
      await connection.connect('game-1');
      const fail = eventListeners.get('connect_error')!;
      const http = refreshAccessToken();
      await Promise.all([
        fail(new Error('Authentication failed')),
        expect(http).resolves.toBeNull(),
      ]);
      expect(post).toHaveBeenCalledTimes(1);
      expect(handlers.onError).toHaveBeenCalledTimes(1);
      expect(mockSocket.connect).not.toHaveBeenCalled();
      // The failed renewal may have used up the cookie. Only a new sign-in brings another.
      await expect(refreshAccessToken()).resolves.toBeNull();
      expect(post).toHaveBeenCalledTimes(1);
      localStorage.setItem('token', 'next sign-in');
      await expect(refreshAccessToken()).resolves.toEqual('second');
      expect(post).toHaveBeenCalledTimes(2);
    });
    it('does not reconnect or write credentials after a logout during refresh', async () => {
      localStorage.setItem('token', 'expired');
      let finish!: (value: unknown) => void;
      jest.spyOn(axios, 'post').mockImplementation(
        () =>
          new Promise((resolve) => {
            finish = resolve;
          })
      );
      await connection.connect('game-1');
      const pending = eventListeners.get('connect_error')!(new Error('Authentication failed'));
      localStorage.removeItem('token');
      connection.disconnect();
      finish({ data: { data: { accessToken: 'stale' } } });
      await pending;
      expect(mockSocket.connect).not.toHaveBeenCalled();
      expect(localStorage.getItem('token')).toBeNull();
      expect(handlers.onError).not.toHaveBeenCalled();
    });
  });

  describe('Auto-Rejoin on Reconnect', () => {
    it('should emit join_game on initial connect', async () => {
      await connection.connect('game-1');

      // Simulate connection success
      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      expect(mockEmit).toHaveBeenCalledWith('join_game', { gameId: 'game-1' });
    });

    it('should emit join_game again after reconnect', async () => {
      await connection.connect('game-1');

      // Simulate initial connect
      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      // Clear emit mock
      mockEmit.mockClear();

      // Simulate reconnect
      // Manager reconnect alone does not authenticate the namespace.
      expect(eventListeners.has('reconnect')).toBe(false);
      eventListeners.get('connect')!(undefined);

      expect(mockEmit).toHaveBeenCalledWith('join_game', { gameId: 'game-1' });
    });

    it('should emit join_game on server request_reconnect event', async () => {
      await connection.connect('game-1');

      // Simulate initial connect
      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      // Clear emit mock
      mockEmit.mockClear();

      // Simulate request_reconnect from server
      const requestReconnectHandler = eventListeners.get('request_reconnect');
      if (requestReconnectHandler) {
        requestReconnectHandler(undefined);
      }

      expect(mockEmit).toHaveBeenCalledWith('join_game', { gameId: 'game-1' });
    });
  });

  describe('Error Handling', () => {
    it('should call onError handler for connection errors', async () => {
      await connection.connect('game-1');

      const error = new Error('Connection failed');
      const errorHandler = eventListeners.get('connect_error');
      if (errorHandler) {
        errorHandler(error);
      }

      expect(handlers.onError).toHaveBeenCalledWith(error);
    });

    it('should call onError handler for server-side errors', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const errorPayload = {
        type: 'error',
        code: 'GAME_NOT_FOUND',
        message: 'Game not found',
      };

      const serverErrorHandler = eventListeners.get('error');
      if (serverErrorHandler) {
        serverErrorHandler(errorPayload);
      }

      expect(handlers.onError).toHaveBeenCalledWith(errorPayload);
    });

    it('should call onDisconnect handler on disconnect', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const disconnectHandler = eventListeners.get('disconnect');
      if (disconnectHandler) {
        disconnectHandler('transport error');
      }

      expect(handlers.onDisconnect).toHaveBeenCalledWith('transport error');
      expect(handlers.onConnectionStatusChange).toHaveBeenCalledWith('disconnected');
    });

    it('should keep socket instance for auto-reconnect if not client-initiated disconnect', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      // Simulate server-side disconnect (transport error)
      const disconnectHandler = eventListeners.get('disconnect');
      if (disconnectHandler) {
        disconnectHandler('transport error');
      }

      // Socket should still be available for auto-reconnect
      // Connection.disconnect was NOT called
      expect(mockDisconnect).not.toHaveBeenCalled();
      // gameId is preserved for potential reconnection
      expect(connection.gameId).toBe('game-1');
    });

    it('should set socket to null on client-initiated disconnect', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      // Simulate client-initiated disconnect reason
      const disconnectHandler = eventListeners.get('disconnect');
      if (disconnectHandler) {
        disconnectHandler('io client disconnect');
      }

      // On client-initiated disconnect, the socket is set to null
      // but gameId remains until disconnect() is explicitly called
      // This is expected behavior - the disconnect handler clears socket reference
      expect(handlers.onDisconnect).toHaveBeenCalledWith('io client disconnect');
      expect(handlers.onConnectionStatusChange).toHaveBeenCalledWith('disconnected');
    });
  });

  describe('Disconnect Method', () => {
    it('should disconnect socket and clear state', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      expect(connection.gameId).toBe('game-1');

      connection.disconnect();

      expect(mockDisconnect).toHaveBeenCalled();
      expect(connection.gameId).toBe(null);
      expect(connection.status).toBe('disconnected');
    });

    it('should handle disconnect when already disconnected', () => {
      // Should not throw
      connection.disconnect();
      expect(connection.status).toBe('disconnected');
    });
  });

  describe('State Recovery', () => {
    it.each(['waiting', 'abandoned', 'completed', 'finished'])(
      'does not require an active turn on a %s board',
      async (gameStatus) => {
        await connection.connect('game-1');
        eventListeners.get('connect')?.(undefined);
        const gameState = {
          ...createTestGameState({ id: 'game-1' }),
          gameStatus,
          currentPlayer: undefined,
          currentPhase: gameStatus === 'waiting' ? undefined : 'game_over',
        };
        const snapshot = { data: { gameId: 'game-1', gameState } };
        eventListeners.get('game_state')?.(snapshot);
        expect(handlers.onGameState).toHaveBeenCalledWith(snapshot);
      }
    );

    it.each(['square8', 'hex8', 'square19', 'hexagonal'] as const)(
      'waits for a full %s board before forwarding game state',
      async (boardType) => {
        await connection.connect('game-1');
        eventListeners.get('connect')?.(undefined);
        const gameState = createTestGameState({ id: 'game-1', boardType, currentPlayer: 1 });
        const update: GameStateUpdateMessage = {
          type: 'game_update',
          data: { gameId: 'game-1', gameState, validMoves: [] },
          timestamp: new Date().toISOString(),
        };
        const deliver = eventListeners.get('game_state');
        const partial = {
          id: 'game-1',
          boardType,
          currentPlayer: 1,
          currentPhase: 'ring_placement',
        };
        deliver?.({ ...update, data: { ...update.data, gameState: partial } });
        expect(handlers.onGameState).not.toHaveBeenCalled();

        const wire = {
          ...update,
          data: {
            ...update.data,
            gameState: { ...gameState, board: serializeBoardState(gameState.board) },
          },
        };
        deliver?.(wire);
        expect(handlers.onGameState).toHaveBeenCalledWith(wire);
        expect(handlers.onConnectionStatusChange).toHaveBeenCalledWith('connected');
      }
    );

    it.each(['abandoned', 'completed', 'finished'])(
      'rejects stale play on a board marked %s while allowing a new rematch room',
      async (gameStatus) => {
        await connection.connect('game-1');
        eventListeners.get('connect')?.(undefined);
        const active = createTestGameState({ id: 'game-1', currentPlayer: 1 });
        const deliver = eventListeners.get('game_state');
        deliver?.({ data: { gameId: 'game-1', gameState: { ...active, gameStatus } } });
        deliver?.({ data: { gameId: 'game-1', gameState: active } });
        expect(handlers.onGameState).toHaveBeenCalledTimes(1);
        await connection.connect('game-2');
        eventListeners.get('connect')?.(undefined);
        const next = { data: { gameId: 'game-2', gameState: { ...active, id: 'game-2' } } };
        eventListeners.get('game_state')?.(next);
        expect(handlers.onGameState).toHaveBeenCalledTimes(2);
        expect(handlers.onGameState).toHaveBeenLastCalledWith(next);
      }
    );

    it('should receive game over notification', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const state = createTestGameState({ id: 'game-1' });
      const gameOverPayload = {
        type: 'game_over',
        data: {
          gameId: 'game-1',
          gameState: {
            ...state,
            gameStatus: 'completed',
            board: serializeBoardState(state.board),
          },
          gameResult: {
            winner: 1,
            reason: 'ring_elimination',
            finalScore: { 1: 5, 2: 3 },
          },
        },
        timestamp: new Date().toISOString(),
      } as unknown as GameOverMessage;

      const gameOverHandler = eventListeners.get('game_over');
      gameOverHandler?.({ ...gameOverPayload, data: { ...gameOverPayload.data, gameState: {} } });
      gameOverHandler?.({ ...gameOverPayload, data: { ...gameOverPayload.data, gameId: 'other' } });
      expect(handlers.onGameOver).not.toHaveBeenCalled();
      gameOverHandler?.(gameOverPayload);
      expect(handlers.onGameOver).toHaveBeenCalledWith(gameOverPayload);

      connection.disconnect();
      gameOverHandler?.(gameOverPayload);
      expect(handlers.onGameOver).toHaveBeenCalledTimes(1);
    });
  });
});

describe('GameConnection - Message Submission', () => {
  let handlers: jest.Mocked<GameEventHandlers>;
  let connection: SocketGameConnection;
  let eventListeners: Map<string, (data: any) => void>;

  beforeEach(() => {
    jest.clearAllMocks();
    eventListeners = new Map();

    mockOn.mockImplementation((event: string, callback: (data: any) => void) => {
      eventListeners.set(event, callback);
      return mockSocket;
    });

    handlers = {
      onGameState: jest.fn(),
      onGameOver: jest.fn(),
      onChoiceRequired: jest.fn(),
      onChoiceCanceled: jest.fn(),
      onChatMessage: jest.fn(),
      onError: jest.fn(),
      onDisconnect: jest.fn(),
      onConnectionStatusChange: jest.fn(),
    };

    connection = new SocketGameConnection(handlers);
  });

  describe('submitMove', () => {
    it('sends the server recovery candidate ID instead of a lossy position pair', async () => {
      await connection.connect('game-1');
      eventListeners.get('connect')?.(undefined);
      const move = {
        type: 'recovery_slide',
        id: 'recovery-line-3,2-3,3-23-free-1',
        player: 1,
        from: { x: 3, y: 2 },
        to: { x: 3, y: 3 },
        recoveryOption: 2,
      } as Move;
      connection.submitMove(move);
      expect(mockEmit).toHaveBeenCalledWith('player_move_by_id', {
        gameId: 'game-1',
        moveId: move.id,
      });
      expect(mockEmit).not.toHaveBeenCalledWith('player_move', expect.anything());
    });

    it('should emit player_move when connected', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const move = {
        id: 'move-1',
        type: 'ring_placement',
        player: 1,
        to: { x: 3, y: 4 },
        moveNumber: 1,
        timestamp: new Date(),
        thinkTime: 5000,
      } as unknown as Move;

      connection.submitMove(move);

      expect(mockEmit).toHaveBeenCalledWith(
        'player_move',
        expect.objectContaining({
          gameId: 'game-1',
          move: expect.objectContaining({
            moveType: 'ring_placement',
          }),
        })
      );
    });

    it('should warn and not emit when not connected', () => {
      const consoleSpy = jest.spyOn(console, 'warn').mockImplementation();

      const move = {
        id: 'move-1',
        type: 'ring_placement',
        player: 1,
        to: { x: 3, y: 4 },
        moveNumber: 1,
        timestamp: new Date(),
        thinkTime: 5000,
      } as unknown as Move;

      connection.submitMove(move);

      expect(consoleSpy).toHaveBeenCalledWith('submitMove called without active socket/game');
      expect(mockEmit).not.toHaveBeenCalledWith('player_move', expect.anything());

      consoleSpy.mockRestore();
    });
  });

  describe('submitMoveById', () => {
    it('should emit player_move_by_id when connected', async () => {
      await connection.connect('game-1');

      eventListeners.get('connect')?.(undefined);
      mockEmit.mockClear();

      connection.submitMoveById('territory-move-1');

      expect(mockEmit).toHaveBeenCalledWith('player_move_by_id', {
        gameId: 'game-1',
        moveId: 'territory-move-1',
      });
    });
  });

  describe('respondToChoice', () => {
    it('should emit player_choice_response for line_order choice with moveId', async () => {
      // RR-FIX-2026-01-15: respondToChoice now always uses player_choice_response
      // instead of player_move_by_id to avoid lock contention.
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      mockEmit.mockClear();

      const choice = {
        id: 'choice-1',
        playerNumber: 1,
        type: 'line_order',
        gameId: 'game-1',
        prompt: 'Choose line order',
        options: [],
      } as unknown as PlayerChoice;

      connection.respondToChoice(choice, { moveId: 'move-123' });

      expect(mockEmit).toHaveBeenCalledWith('player_choice_response', {
        choiceId: 'choice-1',
        playerNumber: 1,
        choiceType: 'line_order',
        selectedOption: { moveId: 'move-123' },
      });
    });

    it('should emit player_choice_response for choices without moveId', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      mockEmit.mockClear();

      const choice = {
        id: 'choice-1',
        playerNumber: 1,
        type: 'line_order',
        gameId: 'game-1',
        prompt: 'Choose option',
        options: [],
      } as unknown as PlayerChoice;

      connection.respondToChoice(choice, 'option-a');

      expect(mockEmit).toHaveBeenCalledWith(
        'player_choice_response',
        expect.objectContaining({
          choiceId: 'choice-1',
          playerNumber: 1,
          selectedOption: 'option-a',
        })
      );
    });

    it('should warn when not connected', () => {
      const consoleSpy = jest.spyOn(console, 'warn').mockImplementation();

      const choice = {
        id: 'choice-1',
        playerNumber: 1,
        type: 'line_order',
        gameId: 'game-1',
        prompt: 'Choose',
        options: [],
      } as unknown as PlayerChoice;

      connection.respondToChoice(choice, { moveId: 'move-1' });

      expect(consoleSpy).toHaveBeenCalledWith('respondToChoice called without active socket/game');

      consoleSpy.mockRestore();
    });
  });

  describe('sendChatMessage', () => {
    it('should emit chat_message when connected', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      mockEmit.mockClear();

      connection.sendChatMessage('Hello world');

      expect(mockEmit).toHaveBeenCalledWith('chat_message', {
        gameId: 'game-1',
        text: 'Hello world',
      });
    });

    it('should warn when not connected', () => {
      const consoleSpy = jest.spyOn(console, 'warn').mockImplementation();

      connection.sendChatMessage('Hello');

      expect(consoleSpy).toHaveBeenCalledWith('sendChatMessage called without active socket/game');

      consoleSpy.mockRestore();
    });
  });

  describe('Rematch', () => {
    it('should emit rematch_request when connected', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      mockEmit.mockClear();

      connection.requestRematch();

      expect(mockEmit).toHaveBeenCalledWith('rematch_request', {
        gameId: 'game-1',
      });
    });

    it('should emit rematch_respond with accept', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      mockEmit.mockClear();

      connection.respondToRematch('request-123', true);

      expect(mockEmit).toHaveBeenCalledWith('rematch_respond', {
        requestId: 'request-123',
        accept: true,
      });
    });

    it('should emit rematch_respond with decline', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      mockEmit.mockClear();

      connection.respondToRematch('request-123', false);

      expect(mockEmit).toHaveBeenCalledWith('rematch_respond', {
        requestId: 'request-123',
        accept: false,
      });
    });
  });
});

describe('GameConnection - Event Handlers', () => {
  let handlers: jest.Mocked<GameEventHandlers>;
  let connection: SocketGameConnection;
  let eventListeners: Map<string, (data: any) => void>;

  beforeEach(() => {
    jest.clearAllMocks();
    eventListeners = new Map();

    mockOn.mockImplementation((event: string, callback: (data: any) => void) => {
      eventListeners.set(event, callback);
      return mockSocket;
    });

    handlers = {
      onGameState: jest.fn(),
      onGameOver: jest.fn(),
      onChoiceRequired: jest.fn(),
      onChoiceCanceled: jest.fn(),
      onChatMessage: jest.fn(),
      onError: jest.fn(),
      onDisconnect: jest.fn(),
      onConnectionStatusChange: jest.fn(),
      onChatMessagePersisted: jest.fn(),
      onChatHistory: jest.fn(),
      onDecisionPhaseTimeoutWarning: jest.fn(),
      onDecisionPhaseTimedOut: jest.fn(),
      onRematchRequested: jest.fn(),
      onRematchResponse: jest.fn(),
      onPositionEvaluation: jest.fn(),
    };

    connection = new SocketGameConnection(handlers);
  });

  describe('Player Choice Events', () => {
    it('should call onChoiceRequired for player_choice_required event', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const choice = {
        id: 'choice-1',
        playerNumber: 1,
        type: 'line_reward_option',
        gameId: 'game-1',
        prompt: 'Choose reward',
        options: [],
      } as unknown as PlayerChoice;

      const choiceHandler = eventListeners.get('player_choice_required');
      if (choiceHandler) {
        choiceHandler(choice);
      }

      expect(handlers.onChoiceRequired).toHaveBeenCalledWith(choice);
    });

    it('should call onChoiceCanceled for player_choice_canceled event', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const choiceCanceledHandler = eventListeners.get('player_choice_canceled');
      if (choiceCanceledHandler) {
        choiceCanceledHandler('choice-1');
      }

      expect(handlers.onChoiceCanceled).toHaveBeenCalledWith('choice-1');
    });
  });

  describe('Chat Events', () => {
    it('should call onChatMessage for chat_message event', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const chatPayload: ChatMessageServerPayload = {
        sender: 'Player1',
        text: 'Good game!',
        timestamp: new Date().toISOString(),
      };

      const chatHandler = eventListeners.get('chat_message');
      if (chatHandler) {
        chatHandler(chatPayload);
      }

      expect(handlers.onChatMessage).toHaveBeenCalledWith(chatPayload);
    });

    it('should call onChatMessagePersisted for chat_message_persisted event', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const persistedPayload = {
        id: 'msg-1',
        gameId: 'game-1',
        userId: 'user-1',
        username: 'Player1',
        message: 'Hello',
        createdAt: new Date().toISOString(),
      };

      const persistedHandler = eventListeners.get('chat_message_persisted');
      if (persistedHandler) {
        persistedHandler(persistedPayload);
      }

      expect(handlers.onChatMessagePersisted).toHaveBeenCalledWith(persistedPayload);
    });

    it('should call onChatHistory for chat_history event', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const historyPayload = {
        gameId: 'game-1',
        messages: [
          {
            id: 'msg-1',
            gameId: 'game-1',
            userId: 'user-1',
            username: 'Player1',
            message: 'Hello',
            createdAt: new Date().toISOString(),
          },
        ],
      };

      const historyHandler = eventListeners.get('chat_history');
      if (historyHandler) {
        historyHandler(historyPayload);
      }

      expect(handlers.onChatHistory).toHaveBeenCalledWith(historyPayload);
    });
  });

  describe('Decision Phase Events', () => {
    it('should call onDecisionPhaseTimeoutWarning for timeout warning', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const warningPayload = {
        gameId: 'game-1',
        playerNumber: 1,
        remainingSeconds: 10,
      };

      const warningHandler = eventListeners.get('decision_phase_timeout_warning');
      if (warningHandler) {
        warningHandler(warningPayload);
      }

      expect(handlers.onDecisionPhaseTimeoutWarning).toHaveBeenCalledWith(warningPayload);
    });

    it('should call onDecisionPhaseTimedOut for timeout', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const timeoutPayload = {
        gameId: 'game-1',
        playerNumber: 1,
        choiceId: 'choice-1',
      };

      const timeoutHandler = eventListeners.get('decision_phase_timed_out');
      if (timeoutHandler) {
        timeoutHandler(timeoutPayload);
      }

      expect(handlers.onDecisionPhaseTimedOut).toHaveBeenCalledWith(timeoutPayload);
    });
  });

  describe('Rematch Events', () => {
    it('should call onRematchRequested for rematch_requested event', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const rematchPayload = {
        id: 'rematch-1',
        gameId: 'game-1',
        requesterId: 'user-1',
        requesterUsername: 'Player1',
        expiresAt: new Date().toISOString(),
      };

      const rematchHandler = eventListeners.get('rematch_requested');
      if (rematchHandler) {
        rematchHandler(rematchPayload);
      }

      expect(handlers.onRematchRequested).toHaveBeenCalledWith(rematchPayload);
    });

    it('should call onRematchResponse for rematch_response event', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const responsePayload = {
        requestId: 'rematch-1',
        gameId: 'game-1',
        status: 'accepted' as const,
        newGameId: 'game-2',
      };

      const responseHandler = eventListeners.get('rematch_response');
      if (responseHandler) {
        responseHandler(responsePayload);
      }

      expect(handlers.onRematchResponse).toHaveBeenCalledWith(responsePayload);
    });
  });

  describe('Position Evaluation Events', () => {
    it('should call onPositionEvaluation for position_evaluation event', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const evalPayload = {
        gameId: 'game-1',
        evaluation: {
          player1Advantage: 0.25,
          confidence: 0.8,
        },
      };

      const evalHandler = eventListeners.get('position_evaluation');
      if (evalHandler) {
        evalHandler(evalPayload);
      }

      expect(handlers.onPositionEvaluation).toHaveBeenCalledWith(evalPayload);
    });
  });

  describe('Player Disconnect/Reconnect Events', () => {
    it('forwards an ordinary join only for the current room and socket', async () => {
      handlers.onPlayerJoined = jest.fn();
      handlers.onPlayerReconnected = jest.fn();
      await connection.connect('game-1');
      const notify = eventListeners.get('player_joined');
      const event = {
        type: 'player_joined',
        data: { gameId: 'game-1', player: { id: 'user-2', username: 'Player2' } },
        timestamp: new Date().toISOString(),
      };
      notify?.({ ...event, data: { ...event.data, gameId: 'old-room' } });
      notify?.(event);
      connection.disconnect();
      notify?.(event);
      expect(handlers.onPlayerJoined).toHaveBeenCalledTimes(1);
      expect(handlers.onPlayerJoined).toHaveBeenCalledWith(event);
      expect(handlers.onPlayerReconnected).not.toHaveBeenCalled();
    });

    it('should call onPlayerDisconnected for player_disconnected event', async () => {
      (handlers as any).onPlayerDisconnected = jest.fn();

      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const disconnectPayload = {
        type: 'player_disconnected',
        data: {
          gameId: 'game-1',
          player: {
            id: 'user-2',
            username: 'Player2',
          },
          reconnectionTimeoutMs: 30000,
        },
        timestamp: new Date().toISOString(),
      };

      const playerDisconnectedHandler = eventListeners.get('player_disconnected');
      if (playerDisconnectedHandler) {
        playerDisconnectedHandler(disconnectPayload);
      }

      expect((handlers as any).onPlayerDisconnected).toHaveBeenCalledWith(disconnectPayload);
    });

    it('should call onPlayerReconnected for player_reconnected event', async () => {
      (handlers as any).onPlayerReconnected = jest.fn();

      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const reconnectPayload = {
        type: 'player_reconnected',
        data: {
          gameId: 'game-1',
          player: {
            id: 'user-2',
            username: 'Player2',
          },
        },
        timestamp: new Date().toISOString(),
      };

      const playerReconnectedHandler = eventListeners.get('player_reconnected');
      if (playerReconnectedHandler) {
        playerReconnectedHandler(reconnectPayload);
      }

      expect((handlers as any).onPlayerReconnected).toHaveBeenCalledWith(reconnectPayload);
    });

    it('should not throw if onPlayerDisconnected handler is not defined', async () => {
      // handlers without onPlayerDisconnected
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const disconnectPayload = {
        type: 'player_disconnected',
        data: {
          gameId: 'game-1',
          player: { id: 'user-2', username: 'Player2' },
        },
        timestamp: new Date().toISOString(),
      };

      // Should not throw
      const playerDisconnectedHandler = eventListeners.get('player_disconnected');
      expect(() => {
        if (playerDisconnectedHandler) {
          playerDisconnectedHandler(disconnectPayload);
        }
      }).not.toThrow();
    });
  });
});

describe('GameConnection - Edge Cases', () => {
  let handlers: jest.Mocked<GameEventHandlers>;
  let connection: SocketGameConnection;
  let eventListeners: Map<string, (data: any) => void>;

  beforeEach(() => {
    jest.clearAllMocks();
    eventListeners = new Map();

    mockOn.mockImplementation((event: string, callback: (data: any) => void) => {
      eventListeners.set(event, callback);
      return mockSocket;
    });

    handlers = {
      onGameState: jest.fn(),
      onGameOver: jest.fn(),
      onChoiceRequired: jest.fn(),
      onChoiceCanceled: jest.fn(),
      onChatMessage: jest.fn(),
      onError: jest.fn(),
      onDisconnect: jest.fn(),
      onConnectionStatusChange: jest.fn(),
    };

    connection = new SocketGameConnection(handlers);
  });

  describe('Connection to Same Game', () => {
    it('should not reconnect if already connected to same game', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      const callCount = mockEmit.mock.calls.length;

      // Try to connect to same game
      await connection.connect('game-1');

      // Should not have emitted another join_game
      expect(mockEmit.mock.calls.length).toBe(callCount);
    });

    it('should disconnect and reconnect if connecting to different game', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      // Connect to different game
      await connection.connect('game-2');

      expect(mockDisconnect).toHaveBeenCalled();
    });
  });

  describe('Multiple Rapid Status Changes', () => {
    it('should handle rapid connect/disconnect cycles', async () => {
      await connection.connect('game-1');

      const connectHandler = eventListeners.get('connect');
      if (connectHandler) {
        connectHandler(undefined);
      }

      expect(connection.gameId).toBe('game-1');

      connection.disconnect();

      // Should be disconnected
      expect(connection.status).toBe('disconnected');
      expect(connection.gameId).toBe(null);

      // Create fresh event listeners for new connection
      eventListeners.clear();
      await connection.connect('game-2');

      // Simulate connect - need to get fresh handler
      const newConnectHandler = eventListeners.get('connect');
      if (newConnectHandler) {
        newConnectHandler(undefined);
      }

      // Should be connected to new game
      expect(connection.gameId).toBe('game-2');
    });
  });

  describe('localStorage Token Handling', () => {
    it('should use token from localStorage if available', async () => {
      const mockGetItem = jest.spyOn(Storage.prototype, 'getItem');
      mockGetItem.mockReturnValue('test-token');

      const { io } = require('socket.io-client');

      await connection.connect('game-1');

      expect(io).toHaveBeenCalledWith(
        'http://localhost:3000',
        expect.objectContaining({
          auth: { token: 'test-token' },
        })
      );

      mockGetItem.mockRestore();
    });

    it('should connect without auth if no token in localStorage', async () => {
      const mockGetItem = jest.spyOn(Storage.prototype, 'getItem');
      mockGetItem.mockReturnValue(null);

      const { io } = require('socket.io-client');
      io.mockClear();

      await connection.connect('game-1');

      // When no token exists, auth property should not be set at all
      expect(io).toHaveBeenCalledWith(
        'http://localhost:3000',
        expect.objectContaining({
          transports: ['websocket', 'polling'],
        })
      );
      // Verify auth is NOT in the options (undefined or missing)
      const callArgs = io.mock.calls[0][1];
      expect(callArgs.auth).toBeUndefined();

      mockGetItem.mockRestore();
    });
  });
});
