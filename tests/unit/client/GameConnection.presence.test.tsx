/** @jest-environment jsdom */

import { EventEmitter } from 'events';
import { act, renderHook } from '@testing-library/react';
import { toast, useToasterStore } from 'react-hot-toast';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { useGameConnection } from '../../../src/client/hooks/useGameConnection';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';

// Replace the network boundary, leaving SocketGameConnection and its listeners intact.
const mockOpen = jest.fn();
jest.mock('socket.io-client', () => ({ io: () => mockOpen() }));
jest.mock('../../../src/client/services/api', () => ({ refreshAccessToken: jest.fn() }));
jest.mock('react-hot-toast', () => {
  const actual = jest.requireActual<typeof import('react-hot-toast')>('react-hot-toast');
  return {
    ...actual,
    toast: Object.assign(jest.fn(actual.toast), actual.toast, {
      success: jest.fn(actual.toast.success),
    }),
  };
});

afterEach(() => toast.remove());

const game = createTestGameState({ numPlayers: 3, currentPlayer: 1 });
const gameId = game.id;
const gameState = { ...game, board: serializeBoardState(game.board) };
const timestamp = new Date(0).toISOString();

function presence(seat: number, room = gameId) {
  const { id, username } = game.players[seat - 1];
  return { gameId: room, player: { id, username } };
}

function createSocket() {
  return Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    disconnect: jest.fn(),
    connected: true,
  });
}

function setup() {
  const { result, unmount } = renderHook(useGameConnection, { wrapper: GameProvider });
  async function join(initial = gameState) {
    const socket = createSocket();
    const request = jest.fn();
    socket.on('join_game', request);
    mockOpen.mockReturnValueOnce(socket);
    await act(async () => result.current.connectToGame(gameId));
    act(() => {
      socket.emit('connect');
      socket.emit('game_state', {
        type: 'game_update',
        data: { gameId, gameState: initial },
        timestamp,
      });
    });
    expect(request).toHaveBeenCalledWith({ gameId });
    expect(result.current.gameId).toBe(gameId);
    return socket;
  }
  const absent = () => result.current.disconnectedOpponents.map((player) => player.id);
  return { result, join, absent, unmount };
}

it.each(['another loss', 'a retry', 'a room change', 'unmount'])(
  'withdraws the return confirmation immediately on %s and leaves other notices alone',
  async (exit) => {
    const store = renderHook(() => useToasterStore());
    const notices = () => store.result.current.toasts.map(({ message }) => message).sort();
    const { join, result, unmount } = setup();
    const socket = await join();
    const snapshot = () => {
      socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
    };
    act(() => {
      toast('Saved', { id: 'save' });
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.connected = true;
      socket.emit('connect');
      snapshot();
      snapshot();
    });
    expect(notices()).toEqual(['Reconnected!', 'Saved']);

    if (exit === 'unmount') {
      unmount();
    } else if (exit === 'a room change') {
      mockOpen.mockReturnValueOnce(createSocket());
      await act(async () => result.current.connectToGame('next'));
    } else {
      act(() => {
        socket.connected = false;
        socket.emit('disconnect', 'transport close');
        if (exit === 'a retry') socket.io.emit('reconnect_attempt', 1);
      });
    }
    expect(notices()).toEqual(['Saved']);

    if (exit === 'a retry') {
      act(() => {
        socket.connected = true;
        socket.emit('connect');
      });
      expect(notices()).toEqual(['Saved']);
      act(snapshot);
      expect(notices()).toEqual(['Reconnected!', 'Saved']);
    }
  }
);

it('keeps the two-player reconnect window until the host ends play', async () => {
  const { join, absent } = setup();
  const state = createTestGameState({ numPlayers: 2, currentPlayer: 1 });
  state.players[1].ringsInHand = 0;
  const socket = await join({ ...state, board: serializeBoardState(state.board) });
  jest.useFakeTimers();
  try {
    act(() => {
      socket.emit('player_disconnected', {
        type: 'player_disconnected',
        data: { ...presence(2), reconnectionWindowMs: 30000 },
        timestamp,
      });
    });
    expect(absent()).toEqual(['player-2']);
    // Expiry alone is not an authoritative game result.
    act(() => {
      jest.advanceTimersByTime(30001);
    });
    expect(absent()).toEqual(['player-2']);
  } finally {
    jest.useRealTimers();
  }
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: { reason: 'abandonment', winner: 1 } },
      timestamp,
    });
  });
  expect(absent()).toEqual([]);
});

it.each([3, 4])(
  'stops waiting for an eliminated opponent in a %i-player game',
  async (numPlayers) => {
    const store = renderHook(() => useToasterStore());
    const notices = () => store.result.current.toasts.map((item) => item.id).sort();
    const { join, absent } = setup();
    const state = createTestGameState({ numPlayers, currentPlayer: 1 });
    const socket = await join({ ...state, board: serializeBoardState(state.board) });
    const loseConnection = (seat: number) =>
      socket.emit('player_disconnected', {
        type: 'player_disconnected',
        data: presence(seat),
        timestamp,
      });
    act(() => {
      loseConnection(2);
      loseConnection(3);
    });
    expect(absent()).toEqual(['player-2', 'player-3']);

    // Only seat 2 has lost every ring. Seat 3 can still recover its buried ring.
    state.board.stacks.set('1,1', {
      position: { x: 1, y: 1 },
      rings: [1, 3],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 1,
    });
    const board = {
      ...state,
      players: state.players.map((p) =>
        [2, 3].includes(p.playerNumber) ? { ...p, ringsInHand: 0 } : p
      ),
      board: serializeBoardState(state.board),
    };
    act(() => {
      socket.emit('game_state', {
        type: 'game_update',
        data: { gameId, gameState: board },
        timestamp,
      });
    });
    expect(absent()).toEqual(['player-3']);
    expect(notices()).toEqual(['disconnect-player-3']);

    // A rejoin can deliver pending presence events immediately after the snapshot.
    jest.mocked(toast).mockClear();
    act(() => {
      loseConnection(2);
      socket.emit('player_reconnected', {
        type: 'player_reconnected',
        data: { ...presence(2), playerNumber: 2 },
        timestamp,
      });
    });
    expect(notices()).toEqual(['disconnect-player-3']);
    expect(toast).not.toHaveBeenCalled();
    expect(toast.success).not.toHaveBeenCalled();
    act(() => {
      socket.emit('player_reconnected', {
        type: 'player_reconnected',
        data: { ...presence(3), playerNumber: 3 },
        timestamp,
      });
    });
    expect(absent()).toEqual([]);
    expect(toast.success).toHaveBeenCalledTimes(1);
  }
);

it.each(['late join', 'final board', 'result only', 'switch room', 'unmount'])(
  'removes only the relevant presence notices on %s',
  async (exit) => {
    const store = renderHook(() => useToasterStore());
    const notices = () => store.result.current.toasts.map((item) => item.id).sort();
    const { result, join, unmount } = setup();
    const socket = await join();
    act(() => {
      toast('Saved', { id: 'save' });
      for (const seat of [2, 3]) {
        socket.emit('player_disconnected', {
          type: 'player_disconnected',
          data: presence(seat),
          timestamp,
        });
      }
    });
    expect(notices()).toEqual(['disconnect-player-2', 'disconnect-player-3', 'save']);
    if (exit === 'late join') {
      act(() => {
        socket.emit('player_joined', { type: 'player_joined', data: presence(2), timestamp });
      });
      expect(notices()).toEqual(['disconnect-player-3', 'save']);
      return;
    }
    if (exit === 'unmount') {
      unmount();
    } else if (exit === 'switch room') {
      const next = createSocket();
      mockOpen.mockReturnValueOnce(next);
      await act(async () => result.current.connectToGame('next'));
      act(() => {
        for (const source of [socket, next]) {
          source.emit('player_disconnected', {
            type: 'player_disconnected',
            data: presence(2),
            timestamp,
          });
        }
      });
      expect(result.current.disconnectedOpponents).toEqual([]);
    } else {
      act(() => {
        socket.emit('player_reconnected', {
          type: 'player_reconnected',
          data: { ...presence(3), playerNumber: 3 },
          timestamp,
        });
        if (exit === 'final board') {
          socket.emit('game_state', {
            type: 'game_update',
            data: { gameId, gameState: { ...gameState, gameStatus: 'completed' } },
            timestamp,
          });
        } else {
          socket.emit('game_over', {
            type: 'game_over',
            data: { gameId, gameResult: { reason: 'timeout', winner: 1 } },
            timestamp,
          });
        }
      });
    }
    expect(notices()).toEqual(['save']);
  }
);

it('clears only the late return on player_joined and reserves the reconnect toast for a timely return', async () => {
  const { join, absent } = setup();
  const socket = await join();
  act(() => {
    for (const seat of [2, 3]) {
      socket.emit('player_disconnected', {
        type: 'player_disconnected',
        data: { ...presence(seat), reconnectionWindowMs: 30000 },
        timestamp,
      });
    }
    socket.emit('player_joined', { type: 'player_joined', data: presence(2, 'other'), timestamp });
  });
  expect(absent()).toEqual(['player-2', 'player-3']);

  act(() => {
    socket.emit('player_joined', { type: 'player_joined', data: presence(2), timestamp });
  });
  expect(absent()).toEqual(['player-3']);
  expect(toast.success).not.toHaveBeenCalled();

  act(() => {
    socket.emit('player_reconnected', {
      type: 'player_reconnected',
      data: { ...presence(3), playerNumber: 3 },
      timestamp,
    });
  });
  expect(absent()).toEqual([]);
  expect(toast.success).toHaveBeenCalledTimes(1);
});

it('ignores events delivered to a disposed socket after rejoining the same room', async () => {
  const { result, join, absent } = setup();
  const previous = await join();
  // Keep callbacks callable to simulate delivery already in flight during teardown.
  jest.spyOn(previous, 'removeAllListeners').mockReturnThis();
  act(() => result.current.disconnect());
  const current = await join();
  act(() => {
    current.emit('player_disconnected', {
      type: 'player_disconnected',
      data: presence(2),
      timestamp,
    });
    previous.emit('player_joined', { type: 'player_joined', data: presence(2), timestamp });
    previous.emit('player_disconnected', {
      type: 'player_disconnected',
      data: presence(3),
      timestamp,
    });
  });
  expect(absent()).toEqual(['player-2']);
});

it.each(['result only', 'final board', 'terminal snapshot'])(
  'ignores late absence and return notices after a game ends (%s)',
  async (ending) => {
    const { join, absent } = setup();
    const socket = await join();
    act(() => {
      socket.emit('player_disconnected', {
        type: 'player_disconnected',
        data: presence(2),
        timestamp,
      });
    });
    expect(absent()).toEqual(['player-2']);

    const ended = { ...gameState, gameStatus: 'completed' };
    act(() => {
      if (ending === 'terminal snapshot') {
        socket.emit('game_state', {
          type: 'game_update',
          data: { gameId, gameState: ended },
          timestamp,
        });
      } else {
        socket.emit('game_over', {
          type: 'game_over',
          data: {
            gameId,
            gameResult: { reason: 'timeout', winner: 1 },
            ...(ending === 'final board' && { gameState: ended }),
          },
          timestamp,
        });
      }
    });
    expect(absent()).toEqual([]);
    if (ending === 'terminal snapshot') {
      act(() => {
        socket.emit('disconnect', 'transport close');
        socket.emit('connect');
      });
    }
    jest.mocked(toast).mockClear();
    jest.mocked(toast.success).mockClear();
    act(() => {
      socket.emit('player_reconnected', {
        type: 'player_reconnected',
        data: { ...presence(2), playerNumber: 2 },
        timestamp,
      });
      socket.emit('player_disconnected', {
        type: 'player_disconnected',
        data: { ...presence(3), reconnectionWindowMs: 30000 },
        timestamp,
      });
    });
    expect(absent()).toEqual([]);
    expect(toast).not.toHaveBeenCalled();
    expect(toast.success).not.toHaveBeenCalled();
  }
);
