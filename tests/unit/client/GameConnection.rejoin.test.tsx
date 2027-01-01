/** @jest-environment jsdom */

import { EventEmitter } from 'events';
import { act, renderHook } from '@testing-library/react';
import { toast } from 'react-hot-toast';
import { GameProvider, useGame } from '../../../src/client/contexts/GameContext';
import { useBackendConnectionShell } from '../../../src/client/hooks/useBackendConnectionShell';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';
import { createWakingSocket } from './GameConnection.testUtils';

const mockOpen = jest.fn();
jest.mock('socket.io-client', () => ({ io: () => mockOpen() }));
jest.mock('../../../src/client/services/api', () => ({ refreshAccessToken: jest.fn() }));
jest.mock('react-hot-toast', () => ({
  toast: Object.assign(jest.fn(), { success: jest.fn(), error: jest.fn(), dismiss: jest.fn() }),
}));

const game = createTestGameState({ numPlayers: 3, currentPlayer: 1 });
const gameId = game.id;
const gameState = { ...game, board: serializeBoardState(game.board) };
const hex = createTestGameState({ id: gameId, boardType: 'hex8', numPlayers: 3, currentPlayer: 1 });
const hexState = { ...hex, board: serializeBoardState(hex.board) };
const timestamp = new Date(0).toISOString();
const snapshot = { type: 'game_update', data: { gameId, gameState }, timestamp };
const tick = (ms: number) =>
  act(() => {
    jest.advanceTimersByTime(ms);
  });

function transport() {
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    disconnect: jest.fn(),
    connected: true,
  });
  const join = jest.fn();
  socket.on('join_game', join);
  mockOpen.mockReturnValueOnce(socket);
  return { socket, join };
}

function session(initial = gameState) {
  const { socket, join } = transport();
  const { result, unmount } = renderHook(
    () => ({ shell: useBackendConnectionShell(gameId), room: useGame() }),
    { wrapper: GameProvider }
  );
  act(() => {
    socket.emit('connect');
    socket.emit('game_state', { ...snapshot, data: { gameId, gameState: initial } });
    socket.emit('chat_message', { sender: 'two', text: 'hello', timestamp });
  });
  expect(result.current.shell.gameId).toBe(gameId);
  expect(result.current.shell.connectionStatus).toBe('connected');
  const board = result.current.room.gameState;
  const loseAndReturn = () =>
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
      socket.connected = true;
      socket.emit('connect');
    });
  loseAndReturn();
  expect(join).toHaveBeenCalledTimes(2);
  return { result, unmount, socket, join, board, loseAndReturn };
}

beforeEach(() => {
  jest.useFakeTimers();
  mockOpen.mockReset();
  jest.clearAllMocks();
});
afterEach(() => {
  jest.useRealTimers();
});

it.each(['before', 'after'])(
  'treats a socket retry with the first board %s connect as an initial join',
  (arrival) => {
    const { socket, join } = transport();
    const { result } = renderHook(() => useBackendConnectionShell(gameId), {
      wrapper: GameProvider,
    });
    act(() => {
      socket.emit('connect');
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
    });
    expect(result.current.gameId).toBeNull();
    expect(result.current.isConnecting).toBe(true);
    act(() => {
      socket.connected = true;
      // Socket.IO can flush buffered messages before dispatching connect.
      if (arrival === 'before') socket.emit('game_state', snapshot);
      socket.emit('connect');
    });
    expect(join).toHaveBeenCalledTimes(2);
    expect(toast.success).not.toHaveBeenCalled();
    if (arrival === 'after') {
      expect(result.current.isConnecting).toBe(true);
      act(() => {
        socket.emit('game_state', snapshot);
      });
    }
    expect(result.current.gameId).toBe(gameId);
    expect(result.current.isConnecting).toBe(false);
    expect(toast.success).not.toHaveBeenCalled();
  }
);

it('does not count another room as a previous connection when the first join retries', () => {
  const first = transport();
  const { result, rerender } = renderHook(
    ({ room }: { room: string }) => useBackendConnectionShell(room),
    {
      initialProps: { room: 'previous-room' },
      wrapper: GameProvider,
    }
  );
  act(() => {
    first.socket.emit('connect');
    first.socket.emit('game_state', {
      ...snapshot,
      data: { gameId: 'previous-room', gameState: { ...gameState, id: 'previous-room' } },
    });
  });
  expect(result.current.gameId).toBe('previous-room');
  const { socket, join } = transport();
  rerender({ room: gameId });
  expect(result.current.gameId).toBeNull();
  act(() => {
    socket.connected = false;
    socket.io.emit('reconnect_attempt', 1);
  });
  expect(result.current.connectionStatus).toBe('reconnecting');
  act(() => {
    socket.connected = true;
    socket.emit('connect');
  });
  expect(join).toHaveBeenCalledTimes(1);
  expect(join).toHaveBeenCalledWith({ gameId });
  expect(result.current.gameId).toBeNull();
  expect(result.current.isConnecting).toBe(true);
  expect(toast.success).not.toHaveBeenCalled();
  tick(10000);
  expect(result.current.isConnecting).toBe(false);
  expect(join).toHaveBeenCalledTimes(1);

  // A late board can still arrive. A real return to this room should still notify once.
  act(() => {
    socket.emit('game_state', snapshot);
  });
  expect(result.current.gameId).toBe(gameId);
  expect(toast.success).not.toHaveBeenCalled();
  act(() => {
    socket.connected = false;
    socket.emit('disconnect', 'transport close');
    socket.io.emit('reconnect_attempt', 1);
    socket.connected = true;
    socket.emit('connect');
  });
  expect(join).toHaveBeenCalledTimes(2);
  expect(toast.success).not.toHaveBeenCalled();
  act(() => {
    socket.emit('game_state', snapshot);
  });
  expect(toast.success).toHaveBeenCalledTimes(1);
  expect(toast.success).toHaveBeenCalledWith('Reconnected!', {
    id: 'reconnecting',
    className: 'room-reconnected',
  });
});

it.each([9999, 10000])(
  'gives a batched transport return a fresh first-board wait after %i ms',
  (elapsed) => {
    const { socket, join } = transport();
    const { result } = renderHook(() => useBackendConnectionShell(gameId), {
      wrapper: GameProvider,
    });
    act(() => {
      socket.emit('connect');
    });
    tick(elapsed);
    expect(result.current.isConnecting).toBe(elapsed < 10000);

    // React may observe only the final connected status for the same route.
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
      socket.connected = true;
      socket.emit('connect');
    });
    expect(result.current.connectionStatus).toBe('connected');
    expect(result.current.isConnecting).toBe(true);
    tick(9999);
    expect(result.current.isConnecting).toBe(true);
    tick(1);
    expect(result.current.isConnecting).toBe(false);
    expect(join).toHaveBeenCalledTimes(2);
    act(() => {
      socket.emit('game_state', snapshot);
    });
    expect(result.current.gameId).toBe(gameId);
    expect(result.current.isConnecting).toBe(false);
    expect(toast.success).not.toHaveBeenCalled();
  }
);

it('waits for the room before reporting a successful reconnection', () => {
  const { socket, result } = session();
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  expect(result.current.shell.isConnecting).toBe(true);
  expect(toast.success).not.toHaveBeenCalled();
  tick(9999);
  act(() => {
    socket.emit('game_state', snapshot);
  });
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(toast.success).toHaveBeenCalledTimes(1);
  tick(10001);
  expect(result.current.shell.connectionStatus).toBe('connected');
});

it('waits for a fresh board when the same player returns after a socket was retired', () => {
  const token = (userId: string) => 'test.' + btoa(JSON.stringify({ userId })) + '.sig';
  localStorage.setItem('token', token('alice'));
  try {
    const { result, socket } = session();
    act(() => {
      socket.emit('game_state', snapshot);
    });
    const retained = result.current.room.gameState;
    // Both account writes precede their storage events. Only the socket
    // has noticed the switch, so React still shows the original board.
    localStorage.setItem('token', token('bob'));
    act(() => {
      socket.io.emit('ping');
    });
    expect(result.current.shell.connectionStatus).toBe('disconnected');
    localStorage.setItem('token', token('alice'));
    const retry = transport();
    act(() => {
      result.current.shell.reconnect();
      retry.socket.emit('connect');
    });
    expect(retry.join).toHaveBeenCalledTimes(1);
    expect(result.current.room.gameState).toBe(retained);
    expect(result.current.shell.connectionStatus).toBe('reconnecting');
    tick(10_000);
    expect(result.current.shell.connectionStatus).toBe('disconnected');
    act(() => {
      retry.socket.emit('game_state', snapshot);
    });
    expect(result.current.shell.connectionStatus).toBe('connected');
  } finally {
    localStorage.removeItem('token');
  }
});

it('tracks server pings without confirming a board or extending its rejoin deadline', () => {
  const { socket, board, result, unmount } = session();
  tick(9999);
  act(() => {
    socket.io.emit('ping');
  });
  // The heartbeat is meaningful only after a board arrives on this connection.
  expect(result.current.room.lastHeartbeatAt).toBeNull();
  expect(result.current.room.gameState).toBe(board);
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  expect(toast.success).not.toHaveBeenCalled();
  tick(1);
  expect(result.current.shell.connectionStatus).toBe('disconnected');

  const retry = transport();
  act(() => {
    result.current.shell.reconnect();
  });
  expect(socket.io.listenerCount('ping')).toBe(0);
  act(() => {
    retry.socket.emit('connect');
    retry.socket.emit('game_state', snapshot);
  });
  expect(result.current.shell.connectionStatus).toBe('connected');
  const confirmedAt = result.current.room.lastHeartbeatAt;
  tick(100);
  act(() => {
    socket.io.emit('ping');
  });
  expect(result.current.room.lastHeartbeatAt).toBe(confirmedAt);
  act(() => {
    retry.socket.io.emit('ping');
  });
  expect(result.current.room.lastHeartbeatAt).toBe(Date.now());
  unmount();
  expect(retry.socket.io.listenerCount('ping')).toBe(0);
});

it('opens Retry for a missing board without losing the old board or chat or auto-joining again', () => {
  const { result, join, board } = session();
  tick(10000);
  expect(result.current.shell.connectionStatus).toBe('disconnected');
  expect(result.current.shell.isConnecting).toBe(false);
  expect(join).toHaveBeenCalledTimes(2);
  expect(mockOpen).toHaveBeenCalledTimes(1);
  const retry = transport();
  act(() => {
    result.current.shell.reconnect();
  });
  act(() => {
    retry.socket.emit('connect');
  });
  expect(retry.join).toHaveBeenCalledWith({ gameId });
  expect(result.current.room.gameState).toBe(board);
  expect(result.current.room.chatMessages).toEqual([{ sender: 'two', text: 'hello' }]);
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  tick(10000);
  expect(result.current.shell.connectionStatus).toBe('disconnected');
  act(() => {
    retry.socket.emit('game_state', snapshot);
  });
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(retry.join).toHaveBeenCalledTimes(1);
});

it('cannot be released by an unrelated room, a missing board or a mismatched board', () => {
  const { socket, result } = session();
  act(() => {
    socket.emit('game_state', {
      data: { gameId: 'other', gameState: { ...gameState, id: 'other' } },
    });
    socket.emit('game_state', { data: { gameId } });
    socket.emit('game_state', { data: { gameId, gameState: { ...gameState, id: 'other' } } });
  });
  tick(10000);
  expect(result.current.shell.connectionStatus).toBe('disconnected');
});

it.each([
  ['absent board', { board: undefined }],
  ['empty board object', { board: {} }],
  ['wrong geometry', { board: { ...gameState.board, type: 'hex8' } }],
  ['valid Hex8 snapshot for the same Square8 room', hexState],
  [
    'valid Hex8 terminal snapshot for the same Square8 room',
    { ...hexState, gameStatus: 'completed' },
  ],
  ['invalid size', { board: { ...gameState.board, size: 0 } }],
  ['absent stacks', { board: { ...gameState.board, stacks: null } }],
  ['absent markers', { board: { ...gameState.board, markers: undefined } }],
  ['broken territory map', { board: { ...gameState.board, collapsedSpaces: [] } }],
  ['absent players', { players: undefined }],
  ['missing waiting player', { gameStatus: 'waiting', players: [null] }],
  ['delayed partial lobby', { gameStatus: 'waiting', players: game.players.slice(0, 1) }],
  ['delayed full lobby', { gameStatus: 'waiting' }],
  [
    'too many seats',
    {
      players: Array.from({ length: 5 }, (_, index) => ({
        ...game.players[0],
        playerNumber: index + 1,
      })),
    },
  ],
  ['missing game status', { gameStatus: undefined }],
  ['unknown game status', { gameStatus: 'running' }],
  ['missing turn seat', { currentPlayer: undefined }],
  ['zero turn seat', { currentPlayer: 0 }],
  ['text turn seat', { currentPlayer: '1' }],
  ['fractional turn seat', { currentPlayer: 1.5 }],
  ['paused turn outside roster', { gameStatus: 'paused', currentPlayer: 4 }],
  ['missing turn phase', { currentPhase: undefined }],
  ['unknown turn phase', { currentPhase: 'placing' }],
  ['terminal phase during play', { currentPhase: 'game_over' }],
  ['empty active roster', { players: [] }],
  ['one active player', { players: game.players.slice(0, 1) }],
  ['null player', { players: [game.players[0], null, game.players[2]] }],
  ['duplicate active seat', { players: [game.players[0], game.players[0]] }],
  ['missing paused seat', { gameStatus: 'paused', players: [game.players[0], game.players[2]] }],
  ['missing last seat', { players: game.players.slice(0, 2) }],
  [
    'smaller paused game',
    { gameStatus: 'paused', maxPlayers: 2, players: game.players.slice(0, 2) },
  ],
  [
    'larger active game',
    { maxPlayers: 4, players: createTestGameState({ numPlayers: 4 }).players },
  ],
  ['winner on a live board', { winner: 2 }],
  ['unknown winner seat', { gameStatus: 'completed', winner: 4 }],
  ['text winner seat', { gameStatus: 'finished', winner: '2' }],
  ['zero winner seat', { gameStatus: 'abandoned', winner: 0 }],
  [
    'smaller terminal snapshot',
    { gameStatus: 'completed', maxPlayers: 2, players: game.players.slice(0, 2) },
  ],
] as const)('keeps the old board and the original Retry deadline on %s', (_, change) => {
  const { socket, result, board, join } = session();
  tick(9999);
  act(() => {
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...gameState, ...change } },
    });
  });
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  expect(result.current.room.gameState).toBe(board);
  expect(toast.success).not.toHaveBeenCalled();
  tick(1);
  expect(result.current.shell.connectionStatus).toBe('disconnected');
  expect(join).toHaveBeenCalledTimes(2);
  act(() => {
    socket.emit('game_state', snapshot);
  });
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(result.current.room.gameState?.board.size).toBe(gameState.board.size);
});

it.each([
  'ring_placement',
  'movement',
  'capture',
  'chain_capture',
  'line_processing',
  'territory_processing',
  'forced_elimination',
])('accepts a turn for the last seat during %s on rejoin', (currentPhase) => {
  const { socket, result } = session();
  act(() => {
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...gameState, currentPlayer: 3, currentPhase } },
    });
  });
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(result.current.room.gameState).toMatchObject({ currentPlayer: 3, currentPhase });
});

it.each(['active', 'paused'] as const)(
  'recovers with a valid %s roster without imposing player order',
  (gameStatus) => {
    const { socket, result } = session();
    const players = [...game.players].reverse();
    act(() => {
      socket.emit('game_state', {
        ...snapshot,
        data: { gameId, gameState: { ...gameState, gameStatus, players } },
      });
    });
    tick(10000);
    expect(result.current.shell.connectionStatus).toBe('connected');
    expect(result.current.room.gameState?.gameStatus).toBe(gameStatus);
    expect(result.current.room.gameState?.players).toEqual(players);
  }
);

it('rejoins a lobby that is still filling before play starts', () => {
  const lobby = { ...gameState, gameStatus: 'waiting' as const, players: game.players.slice(0, 1) };
  const { socket, result, board } = session(lobby);
  act(() => {
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...lobby, players: [null] } },
    });
  });
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  expect(result.current.room.gameState).toBe(board);
  const players = game.players.slice(0, 2);
  act(() => {
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...lobby, players } },
    });
  });
  tick(10000);
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(result.current.room.gameState?.gameStatus).toBe('waiting');
  expect(result.current.room.gameState?.players).toEqual(players);
});

it.each(['active', 'paused'] as const)(
  'keeps the %s board when a lobby frame arrives after rejoining',
  (gameStatus) => {
    const { socket, result } = session({ ...gameState, gameStatus });
    act(() => {
      socket.emit('game_state', {
        ...snapshot,
        data: { gameId, gameState: { ...gameState, gameStatus } },
      });
    });
    const resumed = result.current.room.gameState;
    const actions = result.current.room.boardSession;
    expect(resumed?.gameStatus).toBe(gameStatus);
    expect(result.current.shell.connectionStatus).toBe('connected');
    act(() => {
      socket.emit('game_state', {
        ...snapshot,
        data: { gameId, gameState: { ...gameState, gameStatus: 'waiting' } },
      });
    });
    expect(result.current.room.gameState).toBe(resumed);
    expect(result.current.room.boardSession).toBe(actions);
  }
);

it('allows a waiting room to fill, then retains every seat in the four-player game', () => {
  const { socket } = transport();
  const { result } = renderHook(
    () => ({ shell: useBackendConnectionShell(gameId), room: useGame() }),
    { wrapper: GameProvider }
  );
  const players = createTestGameState({ numPlayers: 4 }).players;
  const send = (gameStatus: string, seats: number) =>
    socket.emit('game_state', {
      ...snapshot,
      data: {
        gameId,
        gameState: {
          ...gameState,
          gameStatus,
          maxPlayers: seats,
          players: players.slice(0, seats),
        },
      },
    });
  act(() => {
    socket.emit('connect');
    send('waiting', 2);
  });
  expect(result.current.room.gameState?.players).toHaveLength(2);
  act(() => {
    send('active', 4);
  });
  const full = result.current.room.gameState;
  expect(full?.players).toHaveLength(4);
  act(() => {
    socket.emit('disconnect', 'transport close');
    socket.emit('connect');
    send('active', 3);
  });
  expect(result.current.room.gameState).toBe(full);
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  act(() => {
    send('paused', 4);
  });
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(result.current.room.gameState?.gameStatus).toBe('paused');
});

it('allows the first full board after a lobby and a result without a board', () => {
  const { socket } = transport();
  const { result } = renderHook(() => useGame(), { wrapper: GameProvider });
  act(() => {
    void result.current.connectToGame(gameId);
    socket.emit('connect');
    socket.emit('game_state', {
      ...snapshot,
      data: {
        gameId,
        gameState: { ...gameState, gameStatus: 'waiting', players: game.players.slice(0, 1) },
      },
    });
    socket.emit('game_over', { data: { gameId, gameResult: { reason: 'draw' } } });
  });
  expect(result.current.victoryState?.reason).toBe('draw');
  act(() => {
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...gameState, gameStatus: 'completed' } },
    });
  });
  expect(result.current.gameState?.players).toHaveLength(3);
  expect(result.current.gameState?.gameStatus).toBe('completed');
});

it('gives a second network interruption its own full wait and cleans up on unmount', () => {
  const { result, loseAndReturn, unmount } = session();
  tick(9000);
  loseAndReturn();
  tick(1001);
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  unmount();
  expect(jest.getTimerCount()).toBe(0);
});

const ended = { ...gameState, gameStatus: 'completed' };
const timeout = { reason: 'timeout', winner: 2 };

describe('winner announced before the first board', () => {
  const award = { reason: 'resignation', winner: 3 };
  const pair = { ...ended, players: game.players.slice(0, 2), maxPlayers: 2 };

  function finishFirst() {
    const { socket } = transport();
    const { result } = renderHook(() => useGame(), { wrapper: GameProvider });
    act(() => {
      void result.current.connectToGame(gameId);
      socket.emit('connect');
      socket.emit('game_over', { data: { gameId, gameResult: award } });
    });
    expect(result.current.victoryState).toEqual(award);
    return { result, socket };
  }

  it.each([undefined, 2])(
    'keeps waiting for a roster that contains the winner after a short board (winner %s)',
    (winner) => {
      const { socket, result } = finishFirst();
      act(() => {
        socket.emit('game_state', {
          ...snapshot,
          data: { gameId, gameState: { ...pair, winner } },
        });
      });
      expect(result.current.gameState).toBeNull();
      expect(result.current.victoryState).toEqual(award);
      act(() => {
        socket.emit('game_state', {
          ...snapshot,
          data: { gameId, gameState: { ...ended, winner: 3 } },
        });
      });
      expect(result.current.gameState?.players).toHaveLength(3);
      expect(result.current.gameState?.winner).toBe(3);
    }
  );

  it.each(['together', 'separately'])('accepts a corrected result and roster %s', (order) => {
    const { socket, result } = finishFirst();
    const corrected = { ...pair, winner: 2 };
    act(() => {
      socket.emit('game_over', {
        data: {
          gameId,
          gameResult: timeout,
          gameState: order === 'together' ? corrected : undefined,
        },
      });
      if (order === 'separately') {
        socket.emit('game_state', { ...snapshot, data: { gameId, gameState: corrected } });
      }
    });
    expect(result.current.victoryState).toEqual(timeout);
    expect(result.current.gameState?.players).toHaveLength(2);
  });
});

it('accepts the missing third seat when both announcements omit the board', () => {
  const { socket, result } = session();
  const partial = { 1: 2, 2: 4 };
  const complete = { ...partial, 3: 3 };
  for (const row of [partial, complete, partial]) {
    const finalScore = { ringsEliminated: row, territorySpaces: row, ringsRemaining: row };
    act(() => {
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: { ...timeout, finalScore } },
        timestamp,
      });
    });
  }
  expect(result.current.room.victoryState?.finalScore.territorySpaces).toEqual(complete);
});

it.each([
  undefined,
  { ringsEliminated: { 2: 4 } },
  { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
  { ringsEliminated: { 2: 4 }, territorySpaces: { 2: 10 }, ringsRemaining: { 2: 3 } },
])(
  'keeps complete scores across a partial resend (%j) while accepting the late board',
  (finalScore) => {
    const { socket, result } = session();
    const full = {
      ringsEliminated: { 1: 2, 2: 4, 3: 3 },
      territorySpaces: { 1: 0, 2: 12, 3: 1 },
      ringsRemaining: { 1: 10, 2: 9, 3: 10 },
    };
    act(() => {
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: { ...timeout, finalScore: full } },
        timestamp,
      });
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameState: ended, gameResult: { ...timeout, finalScore } },
        timestamp,
      });
    });
    expect(result.current.room.gameState?.gameStatus).toBe('completed');
    expect(result.current.room.victoryState?.finalScore).toEqual(full);
    expect(result.current.room.boardSession).toBeNull();
    act(() => {
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: { reason: 'draw' } },
        timestamp,
      });
    });
    expect(result.current.room.victoryState).toEqual({ reason: 'draw' });
  }
);

it.each([
  ['missing result', { gameState: ended }],
  ['empty result', { gameResult: {} }],
  ['unknown ending', { gameResult: { reason: 'pending' } }],
  ['invalid winner', { gameResult: { ...timeout, winner: '2' } }],
  ['absent winner seat on a result-only frame', { gameResult: { ...timeout, winner: 4 } }],
  ['contradictory winners', { gameResult: timeout, gameState: { ...ended, winner: 1 } }],
  ['text board winner', { gameResult: timeout, gameState: { ...ended, winner: '2' } }],
  ['draw with a winning seat', { gameResult: { reason: 'draw', winner: 2 } }],
  [
    'draw with an unconfirmed seat',
    { gameState: ended, gameResult: { reason: 'draw', winner: 2 } },
  ],
  [
    'draw with a board winner',
    { gameResult: { reason: 'draw' }, gameState: { ...ended, winner: 2 } },
  ],
  ['unfinished board', { gameResult: timeout, gameState }],
  [
    'valid Hex8 result for the same Square8 room',
    { gameResult: timeout, gameState: { ...hexState, gameStatus: 'completed' } },
  ],
  ['missing seat', { gameResult: { ...timeout, winner: 4 }, gameState: ended }],
  ['empty board', { gameResult: timeout, gameState: {} }],
  ['empty roster', { gameResult: { reason: 'draw' }, gameState: { ...ended, players: [] } }],
  [
    'two-seat ending for a three-player room',
    {
      gameResult: timeout,
      gameState: { ...ended, maxPlayers: 2, players: game.players.slice(0, 2) },
    },
  ],
  [
    'phantom seat',
    { gameResult: timeout, gameState: { ...ended, players: [game.players[0], null] } },
  ],
  [
    'duplicate seat',
    { gameResult: timeout, gameState: { ...ended, players: [game.players[0], game.players[0]] } },
  ],
  [
    'missing markers',
    { gameResult: timeout, gameState: { ...ended, board: { ...ended.board, markers: null } } },
  ],
  ['wrong game', { gameResult: timeout, gameState: { ...ended, id: 'elsewhere' } }],
] as const)('keeps the board and Retry deadline on game_over with %s', (_label, fields) => {
  const { socket, result, board, join } = session();
  tick(9999);
  act(() => {
    socket.emit('game_over', { type: 'game_over', data: { gameId, ...fields }, timestamp });
  });
  expect(result.current.room.gameState).toBe(board);
  expect(result.current.room.victoryState).toBeNull();
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  expect(toast.success).not.toHaveBeenCalled();
  tick(1);
  expect(result.current.shell.connectionStatus).toBe('disconnected');
  expect(join).toHaveBeenCalledTimes(2);
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameState: ended, gameResult: timeout },
      timestamp,
    });
  });
  expect(result.current.room.gameState?.gameStatus).toBe('completed');
  expect(result.current.room.victoryState).toEqual(timeout);
  expect(result.current.shell.connectionStatus).toBe('connected');
});

it('accepts a stalemate tiebreak when the terminal board confirms the winning seat', () => {
  const { socket, result } = session();
  // TurnEngineAdapter maps stalemate_resolution to draw and retains the winning seat.
  const gameResult = { reason: 'draw', winner: 2 };
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameState: { ...ended, currentPhase: 'game_over', winner: 2 }, gameResult },
      timestamp,
    });
  });
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(result.current.room.gameState?.winner).toBe(2);
  expect(result.current.room.victoryState).toEqual(gameResult);
});

it.each([timeout, { reason: 'draw' }, { reason: 'abandonment' }])(
  'ignores a conflicting late winner for $reason without losing matching repeats or corrections',
  (gameResult) => {
    const { socket, result, board } = session();
    const finish = (award: object) =>
      act(() => {
        socket.emit('game_over', {
          type: 'game_over',
          data: { gameId, gameResult: award },
          timestamp,
        });
      });
    const position = (winner?: number) =>
      act(() => {
        socket.emit('game_state', {
          ...snapshot,
          data: { gameId, gameState: { ...ended, winner } },
        });
      });
    finish(gameResult);
    position(1);
    expect(result.current.room.gameState).toBe(board);
    expect(result.current.room.victoryState).toEqual(gameResult);
    // Older boards omit the winner. Accept the board without forgetting the result.
    position();
    const final = result.current.room.gameState;
    expect(final?.gameStatus).toBe('completed');
    position(1);
    expect(result.current.room.gameState).toBe(final);
    finish({ reason: 'resignation', winner: 1 });
    position(1);
    expect(result.current.room.gameState?.winner).toBe(1);
    expect(result.current.room.victoryState?.winner).toBe(1);
  }
);

it('accepts a live resync after a conflicting ending and later result corrections', () => {
  const { socket, result } = session();
  const send = (data: object) =>
    act(() => {
      socket.emit('game_over', { type: 'game_over', data: { gameId, ...data }, timestamp });
    });

  send({ gameState: { ...ended, winner: 1 }, gameResult: timeout });
  act(() => {
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...gameState, currentPlayer: 3 } },
    });
  });
  expect(result.current.room.gameState?.currentPlayer).toBe(3);
  expect(result.current.room.victoryState).toBeNull();

  send({ gameState: { ...ended, winner: 2 }, gameResult: timeout });
  expect(result.current.room.gameState?.winner).toBe(2);
  expect(result.current.room.victoryState).toEqual(timeout);
  // A later result can correct an earlier board without repeating it.
  send({ gameResult: { reason: 'draw' } });
  expect(result.current.room.victoryState).toEqual({ reason: 'draw' });

  const award = { reason: 'abandonment', winner: 3 };
  send({ gameState: { ...ended, gameStatus: 'abandoned', winner: 3 }, gameResult: award });
  expect(result.current.room.gameState?.winner).toBe(3);
  expect(result.current.room.victoryState).toEqual(award);
});

it.each([
  { reason: 'draw' },
  { reason: 'abandonment' },
  { reason: 'game_completed', winner: 3 },
  { reason: 'resignation', winner: 1 },
])('retains the last board for a result-only $reason', (gameResult) => {
  const { socket, result, board } = session();
  act(() => {
    socket.emit('game_over', { type: 'game_over', data: { gameId, gameResult }, timestamp });
  });
  tick(10000);
  expect(result.current.room.gameState).toBe(board);
  expect(result.current.room.victoryState).toEqual(gameResult);
  expect(result.current.shell.connectionStatus).toBe('connected');
});

it.each(['result only', 'final board', 'terminal snapshot'])(
  'keeps a closed game closed on a delayed live board (%s)',
  (ending) => {
    const { socket, result } = session();
    const move = jest.fn();
    socket.on('player_move_by_id', move);
    act(() => {
      if (ending === 'terminal snapshot') {
        socket.emit('game_state', { ...snapshot, data: { gameId, gameState: ended } });
      } else {
        socket.emit('game_over', {
          type: 'game_over',
          data: {
            gameId,
            gameResult: timeout,
            ...(ending === 'final board' && { gameState: ended }),
          },
          timestamp,
        });
      }
    });
    const final = result.current.room.gameState;
    expect(result.current.room.boardSession).toBeNull();
    act(() => {
      socket.emit('game_state', snapshot);
    });
    act(() => result.current.room.submitMoveById('expired'));
    expect(move).not.toHaveBeenCalled();
    expect(result.current.room.boardSession).toBeNull();
    expect(result.current.room.gameState).toBe(final);

    // Rejoining a finished room can supply the board and result in either order.
    act(() => {
      socket.emit('game_state', { ...snapshot, data: { gameId, gameState: ended } });
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: timeout },
        timestamp,
      });
      socket.emit('chat_message', { sender: 'two', text: 'gg', timestamp });
      socket.emit('rematch_requested', {
        id: 'next',
        gameId,
        requesterId: 'two',
        requesterUsername: 'Two',
        expiresAt: new Date(Date.now() + 60000).toISOString(),
      });
    });
    expect(result.current.room.victoryState).toEqual(timeout);
    expect(result.current.room.gameState?.gameStatus).toBe('completed');
    expect(result.current.room.chatMessages).toContainEqual({ sender: 'two', text: 'gg' });
    expect(result.current.room.pendingRematchRequest?.id).toBe('next');
  }
);

it.each(['board first', 'result first', 'together'])(
  'rejoins only for an incomplete ending (%s)',
  (order) => {
    const { socket, result } = session();
    const final = { ...snapshot, data: { gameId, gameState: ended } };
    const finish = (withBoard = false) => ({
      type: 'game_over',
      data: { gameId, gameResult: timeout, ...(withBoard && { gameState: ended }) },
      timestamp,
    });
    act(() => {
      if (order === 'board first') socket.emit('game_state', final);
      socket.emit('game_over', finish(order === 'together'));
    });
    if (order === 'result first') {
      const next = transport();
      act(() => {
        result.current.shell.reconnect();
        result.current.shell.reconnect();
        next.socket.emit('connect');
      });
      expect(next.join.mock.calls).toEqual([[{ gameId }]]);
      act(() => {
        next.socket.emit('game_over', finish());
        next.socket.emit('game_state', final);
        next.socket.emit('game_over', finish());
      });
    }
    expect(result.current.room.gameState?.gameStatus).toBe('completed');
    act(() => {
      result.current.shell.reconnect();
    });
    expect(mockOpen).toHaveBeenCalledTimes(order === 'result first' ? 2 : 1);
  }
);

it('keeps the board type through a result-only ending and accepts the matching final position', () => {
  const { socket, result, board } = session();
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: timeout },
      timestamp,
    });
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...hexState, gameStatus: 'completed' } },
    });
  });
  expect(result.current.room.gameState).toBe(board);
  expect(result.current.room.victoryState).toEqual(timeout);
  act(() => {
    socket.emit('game_state', { ...snapshot, data: { gameId, gameState: ended } });
  });
  expect(result.current.room.gameState?.gameStatus).toBe('completed');
  expect(result.current.room.gameState?.boardType).toBe('square8');
});

it.each([
  ['a different board type', hexState],
  ['a lobby', { ...gameState, gameStatus: 'waiting', players: game.players.slice(0, 1) }],
] as const)('rejects %s on manual Retry but allows it in a new room', (_, incoming) => {
  const { result, board } = session();
  tick(10000);
  const retry = transport();
  act(() => {
    result.current.shell.reconnect();
    retry.socket.emit('connect');
    retry.socket.emit('game_state', { ...snapshot, data: { gameId, gameState: incoming } });
  });
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  expect(result.current.room.gameState).toBe(board);
  const next = transport();
  const nextId = 'next-room';
  act(() => {
    void result.current.room.connectToGame(nextId);
    next.socket.emit('connect');
    next.socket.emit('game_state', {
      ...snapshot,
      data: { gameId: nextId, gameState: { ...incoming, id: nextId } },
    });
  });
  expect(result.current.room.gameId).toBe(nextId);
  expect(result.current.room.gameState?.gameStatus).toBe(incoming.gameStatus);
  expect(result.current.room.gameState?.players).toEqual(incoming.players);
  expect(result.current.room.gameState?.boardType).toBe(incoming.boardType);
  expect(result.current.room.gameState?.board.size).toBe(incoming.board.size);
});

it('cannot close a live room with a terminal snapshot missing its seats', () => {
  const { socket, result, board } = session();
  act(() => {
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...ended, players: [] } },
    });
  });
  expect(result.current.room.gameState).toBe(board);
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  act(() => {
    socket.emit('game_state', snapshot);
  });
  expect(result.current.room.boardSession?.aborted).toBe(false);
});

it.each(['manual', 'automatic', 'interrupted'])(
  'waits for this join before accepting a buffered board on %s retry',
  (mode) => {
    const room = session();
    const { result } = room;
    if (mode === 'automatic') {
      act(() => {
        room.socket.emit('game_state', snapshot);
      });
    }
    const retained = result.current.room.gameState;
    let socket = room.socket;
    if (mode === 'manual') {
      tick(10_000);
      socket = transport().socket;
      act(() => result.current.shell.reconnect());
    } else {
      // The connection can drop again before the previous join has a reply.
      act(() => {
        socket.connected = false;
        socket.emit('disconnect', 'transport close');
        socket.io.emit('reconnect_attempt', 1);
        socket.connected = true;
      });
    }
    const move = jest.fn();
    socket.on('player_move_by_id', move);
    act(() => {
      // Socket.IO flushes its receive buffer before connect emits join_game.
      socket.emit('game_state', {
        ...snapshot,
        data: { gameId, gameState: { ...gameState, currentPlayer: 2 } },
      });
      socket.emit('connect');
    });
    act(() => result.current.room.submitMoveById('old'));
    expect(move).not.toHaveBeenCalled();
    expect(result.current.room.gameState).toBe(retained);
    expect(result.current.room.boardSession).toBeNull();
    expect(result.current.shell.connectionStatus).toBe('reconnecting');
    tick(10_000);
    expect(result.current.shell.connectionStatus).toBe('disconnected');

    act(() => {
      socket.emit('game_state', snapshot);
    });
    expect(result.current.shell.connectionStatus).toBe('connected');
    expect(move).not.toHaveBeenCalled();
    act(() => result.current.room.submitMoveById('fresh'));
    expect(move.mock.calls).toEqual([[{ gameId, moveId: 'fresh' }]]);
  }
);

it('does not let a buffered result close the retained room before Retry sends its join', () => {
  const { result, board } = session();
  tick(10_000);
  const { socket } = transport();
  act(() => {
    result.current.shell.reconnect();
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: timeout },
      timestamp,
    });
    socket.emit('connect');
  });
  expect(result.current.room.victoryState).toBeNull();
  expect(result.current.room.gameState).toBe(board);
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  act(() => {
    socket.emit('game_state', snapshot);
  });
  expect(result.current.room.boardSession?.aborted).toBe(false);
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: timeout },
      timestamp,
    });
  });
  expect(result.current.room.victoryState).toEqual(timeout);
});

it.each(['automatic', 'manual', 'replacement'])(
  'does not accept a buffered choice before the board returns on %s rejoin',
  (mode) => {
    const room = session();
    const { result } = room;
    let socket = room.socket;
    if (mode === 'manual') {
      tick(10_000);
      socket = transport().socket;
      act(() => result.current.shell.reconnect());
      act(() => {
        socket.emit('connect');
      });
    }
    const sent = jest.fn();
    socket.on('player_choice_response', sent);
    const option = { moveId: 'move', lineId: 'line', markerPositions: [] };
    const choice = {
      id: 'order',
      type: 'line_order' as const,
      gameId,
      playerNumber: 1,
      prompt: 'Which line first?',
      options: [option],
      timeoutMs: 10_000,
    };
    act(() => {
      socket.emit('game_state', { ...snapshot, data: { gameId, gameState: hexState } });
      socket.emit('player_choice_required', choice);
    });
    expect(result.current.shell.connectionStatus).toBe('reconnecting');
    act(() => result.current.room.respondToChoice(choice, option));
    expect(sent).not.toHaveBeenCalled();
    expect(result.current.room.pendingChoice).toBeNull();
    expect(result.current.room.choiceDeadline).toBeNull();

    // The same seat can instead receive a new decision with identical options.
    const resumed = {
      ...choice,
      id: mode === 'replacement' ? 'next' : choice.id,
      timeoutMs: 2_000,
    };
    const reply = result.current.room.respondToChoice;
    act(() => {
      socket.emit('decision_phase_timeout_warning', {
        type: 'decision_phase_timeout_warning',
        data: {
          gameId,
          playerNumber: 1,
          choiceId: choice.id,
          phase: 'line_processing',
          remainingMs: 1,
        },
        timestamp,
      });
      socket.emit('game_state', snapshot);
      socket.emit('player_choice_required', resumed);
      reply(choice, option);
    });
    expect(sent).not.toHaveBeenCalled();
    expect(result.current.room.decisionPhaseTimeoutWarning).toBeNull();
    expect(result.current.room.pendingChoice).toEqual(resumed);
    expect(result.current.room.choiceDeadline).toBe(Date.now() + 2_000);
    act(() => {
      result.current.room.respondToChoice(resumed, option);
      result.current.room.respondToChoice(resumed, option);
    });
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent).toHaveBeenCalledWith(
      expect.objectContaining({ choiceId: resumed.id, selectedOption: option })
    );
  }
);

it.each(['paused', 'waiting'] as const)(
  'keeps the rejoined %s room connected without enabling decisions',
  (gameStatus) => {
    const inactive = { ...gameState, gameStatus };
    const { socket, result } = session(inactive);
    const sent = jest.fn();
    socket.on('player_choice_response', sent);
    const choice = {
      id: 'reward',
      type: 'line_reward_option' as const,
      gameId,
      playerNumber: 1,
      prompt: 'Choose a reward',
      options: [
        'option_1_collapse_all_and_eliminate' as const,
        'option_2_min_collapse_no_elimination' as const,
      ],
      timeoutMs: 4000,
    };
    const warning = {
      type: 'decision_phase_timeout_warning',
      data: { gameId, playerNumber: 1, phase: 'line_processing', remainingMs: 1000 },
      timestamp,
    };
    const moves = [{ id: 'old', type: 'place_ring', player: 1, to: { x: 2, y: 3 } }];
    act(() => {
      socket.emit('game_state', {
        ...snapshot,
        data: { gameId, gameState: inactive, validMoves: moves },
      });
      socket.emit('player_choice_required', choice);
      socket.emit('decision_phase_timeout_warning', warning);
      socket.emit('chat_message', { sender: 'two', text: 'back', timestamp });
      result.current.room.respondToChoice(choice, choice.options[0]);
    });
    expect(sent).not.toHaveBeenCalled();
    expect(result.current.shell.connectionStatus).toBe('connected');
    expect(result.current.room.chatMessages).toHaveLength(2);
    expect(result.current.room.gameState?.gameStatus).toBe(gameStatus);
    expect(result.current.room.boardSession).toBeNull();
    expect(result.current.room.validMoves).toBeNull();
    expect(result.current.room.pendingChoice).toBeNull();
    expect(result.current.room.choiceDeadline).toBeNull();
    expect(result.current.room.decisionPhaseTimeoutWarning).toBeNull();

    tick(2000);
    const resumed = { ...choice, timeoutMs: 2000 };
    act(() => {
      socket.emit('game_state', { ...snapshot, data: { gameId, gameState, validMoves: [] } });
    });
    expect(result.current.room.pendingChoice).toBeNull();
    act(() => {
      socket.emit('player_choice_required', resumed);
      socket.emit('decision_phase_timeout_warning', warning);
      socket.emit('error', {
        type: 'error',
        code: 'INVALID_MOVE',
        event: 'player_move',
        message: 'Stale move',
      });
    });
    expect(result.current.room.boardSession?.aborted).toBe(false);
    expect(result.current.room.pendingChoice).toBe(resumed);
    expect(result.current.room.choiceDeadline).toBe(Date.now() + 2000);
    expect(result.current.room.decisionPhaseTimeoutWarning).toEqual(warning);
    act(() => {
      result.current.room.respondToChoice(choice, choice.options[0]);
      result.current.room.respondToChoice(resumed, resumed.options[1]);
      result.current.room.respondToChoice(resumed, resumed.options[1]);
    });
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent).toHaveBeenCalledWith(
      expect.objectContaining({ selectedOption: resumed.options[1] })
    );
  }
);

it('does not revive a canceled choice when the paused room resumes', () => {
  const { socket, result } = session();
  const sent = jest.fn();
  socket.on('player_choice_response', sent);
  const choice = {
    gameId,
    id: 'lines',
    playerNumber: 1,
    type: 'line_order' as const,
    prompt: 'Line?',
    options: [{ moveId: 'one', lineId: 'first', markerPositions: [] }],
    timeoutMs: 1200,
  };
  act(() => {
    socket.emit('game_state', snapshot);
    socket.emit('player_choice_required', choice);
  });
  const answer = result.current.room.respondToChoice;
  act(() => {
    socket.emit('game_state', {
      ...snapshot,
      data: { gameId, gameState: { ...gameState, gameStatus: 'paused' } },
    });
    socket.emit('player_choice_required', choice);
    answer(choice, choice.options[0]);
    socket.emit('player_choice_canceled', choice.id);
  });
  tick(1500);
  act(() => {
    socket.emit('game_state', snapshot);
    answer(choice, choice.options[0]);
  });
  expect(sent).not.toHaveBeenCalled();
  expect(result.current.room.pendingChoice).toBeNull();
  expect(result.current.room.choiceDeadline).toBeNull();
});

it('keeps a late decision warning off the retained board until the rejoin succeeds', () => {
  const { socket, result } = session();
  const warning = {
    type: 'decision_phase_timeout_warning',
    data: { gameId, playerNumber: 1, phase: 'line_processing', remainingMs: 2_000 },
    timestamp,
  };
  tick(10_000);
  act(() => {
    socket.emit('decision_phase_timeout_warning', warning);
  });
  expect(result.current.room.decisionPhaseTimeoutWarning).toBeNull();
  act(() => {
    socket.emit('game_state', snapshot);
    socket.emit('decision_phase_timeout_warning', warning);
  });
  expect(result.current.room.decisionPhaseTimeoutWarning).toEqual(warning);
});

it('ignores play prompts and warnings sent after a result in the same batch', () => {
  const { socket, result } = session();
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: timeout },
      timestamp,
    });
    socket.emit('player_choice_required', {
      id: 'expired',
      gameId,
      playerNumber: 1,
      type: 'line_order',
      options: [],
    });
    socket.emit('decision_phase_timeout_warning', { data: { gameId }, timestamp });
  });
  expect(result.current.room.pendingChoice).toBeNull();
  expect(result.current.room.decisionPhaseTimeoutWarning).toBeNull();
});

describe('moves awaiting a server reply', () => {
  function playing() {
    const { result, socket, loseAndReturn } = session();
    const sent = jest.fn();
    socket.on('player_move', sent);
    socket.on('player_move_by_id', sent);
    const board = (x: number) => {
      const state = createTestGameState({
        id: gameId,
        numPlayers: 3,
        currentPlayer: 1,
        currentPhase: 'chain_capture',
      });
      for (const [col, player] of [
        [x, 1],
        [x + 1, 2],
      ] as const) {
        state.board.stacks.set(col + ',3', {
          position: { x: col, y: 3 },
          rings: [player],
          stackHeight: 1,
          capHeight: 1,
          controllingPlayer: player,
        });
      }
      socket.emit('game_state', {
        ...snapshot,
        data: { gameId, gameState: { ...state, board: serializeBoardState(state.board) } },
      });
    };
    act(() => board(0));
    const jump = (x: number, to: number) =>
      result.current.room.submitMove({
        type: 'continue_capture_segment',
        player: 1,
        from: { x, y: 3 },
        to: { x: to, y: 3 },
        captureTarget: { x: x + 1, y: 3 },
      });
    const byId = () => result.current.room.submitMoveById('jump');
    return { jump, byId, sent, socket, board, loseAndReturn, result };
  }

  it('sends one jump until the next board even if the landing changes', () => {
    const { jump, byId, sent, socket, board } = playing();
    act(() => {
      jump(0, 2);
      jump(0, 2);
    });
    act(() => {
      socket.emit('chat_message', { sender: 'two', text: 'hello', timestamp });
      socket.emit('error', {
        type: 'error',
        code: 'INVALID_PAYLOAD',
        event: 'chat_message',
        message: 'No chat',
      });
    });
    act(() => {
      jump(0, 3);
      byId();
    });
    expect(sent).toHaveBeenCalledTimes(1);
    act(() => board(2));
    expect(sent).toHaveBeenCalledTimes(1);
    act(() => jump(2, 4));
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it.each(['player_move', 'player_move_by_id', 'save failure'] as const)(
    'allows a fresh press after a refusal (%s) without replaying the old one',
    (event) => {
      const { jump, byId, sent, socket } = playing();
      const play = event === 'player_move_by_id' ? byId : () => jump(0, 2);
      act(play);
      act(play);
      expect(sent).toHaveBeenCalledTimes(1);
      act(() => {
        socket.emit('error', {
          type: 'error',
          code: 'MOVE_REJECTED',
          message: 'Try again',
          ...(event !== 'save failure' && { event }),
        });
      });
      expect(sent).toHaveBeenCalledTimes(1);
      act(play);
      expect(sent).toHaveBeenCalledTimes(2);
    }
  );

  it('keeps the board usable when a legacy refusal arrives during the send', () => {
    const { jump, sent, socket, result } = playing();
    socket.once('player_move', () => {
      socket.emit('error', { code: 'INVALID_MOVE', event: 'player_move', message: 'Try again' });
    });
    act(() => jump(0, 2));
    expect(result.current.room.isSendingMove).toBe(false);
    act(() => jump(0, 3));
    expect(result.current.room.isSendingMove).toBe(true);
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('allows an explicit retry if the transport throws while sending', () => {
    const { jump, sent, socket } = playing();
    socket.once('player_move', () => {
      throw new Error('Write failed');
    });
    expect(() => act(() => jump(0, 2))).toThrow('Write failed');
    act(() => jump(0, 2));
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('retires a pending jump on reconnect and waits for a fresh board', () => {
    const { jump, sent, board, loseAndReturn } = playing();
    act(() => jump(0, 2));
    loseAndReturn();
    act(() => jump(0, 3));
    act(() => board(0));
    expect(sent).toHaveBeenCalledTimes(1);
    act(() => jump(0, 2));
    expect(sent).toHaveBeenCalledTimes(2);
  });
});

function wakingTransport(socket: EventEmitter) {
  const { socket: outgoing, packet, expired, pendingJoin } = createWakingSocket(gameId);
  Object.assign(socket, {
    sendBuffer: outgoing.sendBuffer,
    emit: outgoing.emit.bind(outgoing),
  });

  return { outgoing, packet, expired, pendingJoin };
}

it.each(['placement', 'recovery', 'move by ID'] as const)(
  'reports a dropped %s on wake and sends only an explicit retry',
  (action) => {
    const { result, socket } = session();
    act(() => {
      socket.emit('game_state', snapshot);
    });
    const { outgoing, packet, expired, pendingJoin } = wakingTransport(socket);
    const recovery = {
      type: 'recovery_slide' as const,
      id: 'slide',
      player: 1,
      from: { x: 0, y: 1 },
      to: { x: 1, y: 1 },
    };
    const send = () => {
      const room = result.current.room;
      if (action === 'move by ID') room.submitMoveById('line');
      else if (action === 'recovery') room.submitMove(recovery);
      else room.submitMove({ type: 'place_ring', player: 1, to: { x: 1, y: 1 } });
    };

    act(send);
    expect(expired).toHaveBeenCalled();
    expect(outgoing.sendBuffer).toEqual([pendingJoin]);
    expect(toast.error).toHaveBeenCalledWith('Move not sent. Check the board after reconnecting.', {
      id: 'move-offline',
    });

    expect(result.current.room.isSendingMove).toBe(false);
    expired.mockReturnValue(false);
    tick(1_000);
    expect(packet).not.toHaveBeenCalled();
    act(send);
    expect(result.current.room.isSendingMove).toBe(true);
    expect(packet).toHaveBeenCalledTimes(1);
    expect(packet).toHaveBeenCalledWith(
      expect.objectContaining({
        data:
          action === 'placement'
            ? [
                'player_move',
                expect.objectContaining({
                  gameId,
                  move: expect.objectContaining({ moveType: 'place_ring' }),
                }),
              ]
            : ['player_move_by_id', { gameId, moveId: action === 'recovery' ? 'slide' : 'line' }],
      })
    );
    expect(outgoing.sendBuffer).toEqual([pendingJoin]);
    expect(toast.error).toHaveBeenCalledTimes(1);
  }
);

it('does not show a move failure to a different viewer detected during send', () => {
  const { result, socket } = session();
  act(() => {
    socket.emit('game_state', snapshot);
  });
  const sent = jest.fn();
  socket.on('player_move_by_id', sent);
  localStorage.setItem('token', 'test.' + btoa(JSON.stringify({ userId: 'new' })) + '.sig');
  try {
    act(() => result.current.room.submitMoveById('line'));
    expect(socket.disconnect).toHaveBeenCalled();
    expect(sent).not.toHaveBeenCalled();
    expect(toast.error).not.toHaveBeenCalled();
  } finally {
    localStorage.removeItem('token');
  }
});

it.each(['retry', 'local'] as const)(
  'immediately releases the AI fallback controls after an unsent %s on wake',
  (action) => {
    const { result, socket } = session();
    const aiFallback = {
      playerNumber: 1,
      aiTier: 7,
      hostId: 'host',
      offerId: 'one',
      reason: 'timeout',
    };
    act(() => {
      socket.emit('game_state', { ...snapshot, data: { ...snapshot.data, meta: { aiFallback } } });
    });
    expect(result.current.room.aiFallback).toEqual(aiFallback);
    const { outgoing, packet, expired, pendingJoin } = wakingTransport(socket);
    const reply = () => result.current.room.respondToAIFallback('one', action);
    act(reply);
    expect(expired).toHaveBeenCalled();
    expect(result.current.room.aiFallbackStatus).toBe('failed');
    expect(outgoing.sendBuffer).toEqual([pendingJoin]);
    expired.mockReturnValue(false);
    tick(1000);
    expect(packet).not.toHaveBeenCalled();
    act(reply);
    expect(result.current.room.aiFallbackStatus).toBe('sending');
    expect(packet).toHaveBeenCalledTimes(1);
    expect(packet).toHaveBeenCalledWith(
      expect.objectContaining({
        data: ['ai_fallback_response', { gameId, offerId: 'one', action }],
      })
    );
    tick(29000);
    expect(result.current.room.aiFallbackStatus).toBe('sending');
    tick(1000);
    expect(result.current.room.aiFallbackStatus).toBe('failed');
    expect(packet).toHaveBeenCalledTimes(1);
  }
);

it.each([
  ['missing menu', { options: null }],
  ['absent menu', { options: undefined }],
  ['non-array menu', { options: { length: 1 } }],
  ['empty online line order', { options: [] }],
  ['empty online line reward', { type: 'line_reward_option', options: [] }],
  ['empty online region order', { type: 'region_order', options: [] }],
  ['empty online payment', { type: 'ring_elimination', options: [] }],
  ['empty online capture', { type: 'capture_direction', options: [] }],
  ['missing entry', { options: [null] }],
  ['missing marker', { options: [{ markerPositions: [null] }] }],
  ['missing payment', { type: 'ring_elimination', options: [{}] }],
  ['missing landing', { type: 'capture_direction', options: [{ targetPosition: { x: 1, y: 2 } }] }],
  [
    'missing region',
    { type: 'region_order', options: [{ size: 1, representativePosition: null }] },
  ],
  [
    'missing region cell',
    { type: 'region_order', options: [{ representativePosition: { x: 0, y: 1 }, spaces: [null] }] },
  ],
  [
    'missing segment',
    {
      type: 'line_reward_option',
      options: ['option_2_min_collapse_no_elimination'],
      segments: [null],
    },
  ],
] as const)(
  'retires the previous prompt on a partial resend (%s) and accepts a correction',
  (_, partial) => {
    const { socket, result } = session();
    const sent = jest.fn();
    socket.on('player_choice_response', sent);
    const first = { lineId: 'one', moveId: 'm1', markerPositions: [{ x: 2, y: 2 }] };
    const choice = {
      id: 'order',
      gameId,
      playerNumber: 1,
      type: 'line_order' as const,
      prompt: 'Which line first?',
      options: [first],
      timeoutMs: 6000,
    };
    act(() => {
      socket.emit('game_state', snapshot);
      socket.emit('player_choice_required', choice);
      socket.emit('decision_phase_timeout_warning', {
        type: 'decision_phase_timeout_warning',
        data: {
          gameId,
          playerNumber: 1,
          choiceId: choice.id,
          phase: 'line_processing',
          remainingMs: 3000,
        },
        timestamp,
      });
      socket.emit('player_choice_required', { ...choice, ...partial, gameId: 'another' });
      socket.emit('player_choice_required', { ...choice, ...partial, playerNumber: 2 });
    });
    expect(result.current.room.pendingChoice).toBe(choice);
    expect(result.current.room.decisionPhaseTimeoutWarning).not.toBeNull();
    expect(toast.error).not.toHaveBeenCalled();
    const reply = result.current.room.respondToChoice;
    act(() => {
      socket.emit('player_choice_required', { ...choice, ...partial });
      reply(choice, first);
    });
    expect(sent).not.toHaveBeenCalled();
    expect(result.current.room.pendingChoice).toBeNull();
    expect(result.current.room.choiceDeadline).toBeNull();
    expect(result.current.room.decisionPhaseTimeoutWarning).toBeNull();
    expect(result.current.shell.connectionStatus).toBe('connected');
    expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('Reload'), {
      id: 'incomplete-choice',
    });
    const next = { ...choice, timeoutMs: 1200 };
    act(() => {
      socket.emit('player_choice_required', next);
      reply(choice, first);
    });
    expect(result.current.room.pendingChoice).toBe(next);
    expect(toast.dismiss).toHaveBeenCalledWith('incomplete-choice');
    expect(result.current.room.choiceDeadline).toBe(Date.now() + 1200);
    act(() => reply(next, first));
    expect(sent).toHaveBeenCalledTimes(1);
  }
);

it.each(['snapshot', 'cancel', 'leave'] as const)('clears an unusable prompt on %s', (end) => {
  const { socket, result } = session();
  act(() => {
    socket.emit('game_state', snapshot);
    socket.emit('player_choice_required', {
      gameId,
      playerNumber: 1,
      id: 'broken',
      type: 'line_order',
      options: [null],
    });
    socket.emit('player_choice_canceled', 'older');
  });
  expect(result.current.room.choiceUnavailable).toBe(true);
  expect(toast.dismiss).not.toHaveBeenCalled();
  act(() => {
    if (end === 'snapshot') socket.emit('game_state', snapshot);
    if (end === 'cancel') socket.emit('player_choice_canceled', 'broken');
    if (end === 'leave') result.current.room.disconnect();
  });
  expect(result.current.room.choiceUnavailable).toBe(false);
  expect(toast.dismiss).toHaveBeenCalledWith('incomplete-choice');
});

it.each([
  ['blank move', 'line', { moveId: '  ' }],
  ['numeric move', 'line', { moveId: 3 }],
  ['string cost', 'line', { ringsToEliminate: '1' }],
  ['fractional cost', 'line', { ringsToEliminate: 0.5 }],
  ['zero cost', 'line', { ringsToEliminate: 0 }],
  ['oversized cap', 'line', { totalHeight: 1 }],
  ['missing cap', 'territory', { capHeight: null }],
  ['double line cost', 'line', { ringsToEliminate: 2 }],
  ['double recovery cost', 'recovery', { ringsToEliminate: 2 }],
  ['partial cap', 'territory', { ringsToEliminate: 1 }],
  ['partial forced cap', 'forced', { ringsToEliminate: 1 }],
  ['unknown context', 'other', {}],
] as const)('checks payment terms for the whole offer (%s)', (_, eliminationContext, bad) => {
  const { socket, result } = session(hexState);
  const first = {
    stackPosition: { x: -1, y: 1, z: 0 },
    moveId: 'one',
    capHeight: 2,
    totalHeight: 3,
    ringsToEliminate: eliminationContext === 'territory' || eliminationContext === 'forced' ? 2 : 1,
  };
  const second = { ...first, stackPosition: { x: 0, y: 0, z: 0 }, moveId: 'two' };
  const question = {
    id: 'pay',
    gameId,
    playerNumber: 1,
    prompt: 'Pay',
    type: 'ring_elimination',
    eliminationContext,
    options: [first, { ...second, ...bad }],
  };
  act(() => {
    socket.emit('game_state', { ...snapshot, data: { gameId, gameState: hexState } });
    socket.emit('player_choice_required', question);
  });
  expect(result.current.room.pendingChoice).toBeNull();
  expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('Reload'), {
    id: 'incomplete-choice',
  });
  const corrected = {
    ...question,
    eliminationContext: eliminationContext === 'other' ? 'line' : eliminationContext,
    options: [first, second],
  };
  act(() => {
    socket.emit('player_choice_required', corrected);
  });
  expect(result.current.room.pendingChoice).toBe(corrected);
});

it.each([
  ['reused move ID', { moveId: 'a' }],
  ['repeated stack', { stackPosition: { x: 1, y: 2, z: -3 } }],
  ['same stack in axial coordinates', { stackPosition: { x: 1, y: 2 } }],
  ['inconsistent cube', { stackPosition: { x: 1, y: -1, z: 2 } }],
  ['outside the hex', { stackPosition: { x: -4, y: -1, z: 5 } }],
] as const)('checks distinct Hex8 payment targets (%s)', (_, patch) => {
  const { socket, result } = session(hexState);
  const first = {
    stackPosition: { x: 1, y: 2, z: -3 },
    moveId: 'a',
    capHeight: 1,
    totalHeight: 2,
    ringsToEliminate: 1,
  };
  const second = { ...first, moveId: 'b', stackPosition: { x: -4, y: 0, z: 4 } };
  const offer = {
    id: 'pay',
    gameId,
    playerNumber: 1,
    prompt: 'Pay',
    type: 'ring_elimination',
    eliminationContext: 'recovery',
    options: [first, second],
  };
  act(() => {
    socket.emit('game_state', { ...snapshot, data: { gameId, gameState: hexState } });
    socket.emit('player_choice_required', { ...offer, options: [first, { ...second, ...patch }] });
  });
  expect(result.current.room.pendingChoice).toBeNull();
  act(() => {
    socket.emit('player_choice_required', offer);
  });
  expect(result.current.room.pendingChoice).toBe(offer);
});

it('keeps distinct legacy axial payment targets without move IDs', () => {
  const { socket, result } = session(hexState);
  const choice = {
    id: 'pay',
    gameId,
    playerNumber: 1,
    prompt: 'Pay',
    type: 'ring_elimination',
    options: [1, -1].map((x) => ({ stackPosition: { x, y: 0 }, capHeight: 2, totalHeight: 3 })),
  };
  act(() => {
    socket.emit('game_state', { ...snapshot, data: { gameId, gameState: hexState } });
    socket.emit('player_choice_required', choice);
  });
  expect(result.current.room.pendingChoice).toBe(choice);
});

it('keeps complete Hex8 offers intact, including skip, segment and payment options', () => {
  const { socket, result } = session(hexState);
  const cell = { x: -1, y: 1, z: 0 };
  const offers = [
    {
      type: 'ring_elimination',
      options: [
        { stackPosition: cell, moveId: 'pay', capHeight: 1, totalHeight: 2, ringsToEliminate: 1 },
      ],
    },
    {
      type: 'ring_elimination',
      options: [{ stackPosition: cell, capHeight: 2, totalHeight: 3, ringsToEliminate: 2 }],
    },
    {
      type: 'capture_direction',
      options: [
        { targetPosition: cell, landingPosition: { x: -2, y: 2, z: 0 }, capturedCapHeight: 1 },
      ],
    },
    {
      type: 'region_order',
      options: [
        { regionId: 'skip', moveId: 'leave', size: 0, representativePosition: { x: 0, y: 0 } },
      ],
    },
    {
      type: 'line_reward_option',
      options: ['option_2_min_collapse_no_elimination'],
      segments: [{ optionId: 'part', positions: [cell], isCollapseAll: false }],
      linePositions: [cell],
    },
  ];
  act(() => {
    socket.emit('game_state', { ...snapshot, data: { gameId, gameState: hexState } });
  });
  for (const offer of offers) {
    const choice = { ...offer, id: offer.type, gameId, playerNumber: 1, prompt: 'Choose' };
    act(() => {
      socket.emit('player_choice_required', choice);
    });
    expect(result.current.room.pendingChoice).toBe(choice);
  }
});

it('drops only the expired reply and rejects the old button after a same-ID reissue', () => {
  const { socket, result } = session();
  const receive = socket.emit.bind(socket);
  const first = { moveId: 'one', lineId: 'first', markerPositions: [] };
  const second = { ...first, moveId: 'two', lineId: 'second' };
  const choice = {
    id: 'order',
    type: 'line_order' as const,
    gameId,
    playerNumber: 1,
    prompt: 'Which line first?',
    options: [first, second],
    timeoutMs: 10_000,
  };
  act(() => {
    receive('game_state', snapshot);
    receive('player_choice_required', choice);
    receive('decision_phase_timeout_warning', {
      type: 'decision_phase_timeout_warning',
      data: {
        gameId,
        playerNumber: 1,
        choiceId: choice.id,
        phase: 'line_processing',
        remainingMs: 3000,
      },
      timestamp,
    });
  });
  expect(result.current.room.decisionPhaseTimeoutWarning).not.toBeNull();
  const { outgoing, packet, expired, pendingJoin } = wakingTransport(socket);
  const reply = result.current.room.respondToChoice;
  act(() => reply(choice, first));
  expect(outgoing.sendBuffer).toEqual([pendingJoin]);
  expect(result.current.room.pendingChoice).toBeNull();
  expect(result.current.room.choiceDeadline).toBeNull();
  expect(result.current.room.decisionPhaseTimeoutWarning).toBeNull();
  expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('Choice not sent'), {
    id: 'choice-offline',
  });

  expired.mockReturnValue(false);
  tick(1000);
  const resumed = { ...choice, timeoutMs: 2000 };
  act(() => {
    receive('game_state', snapshot);
    receive('player_choice_required', resumed);
    reply(choice, first);
  });
  expect(packet).not.toHaveBeenCalled();
  expect(result.current.room.pendingChoice).toBe(resumed);
  expect(result.current.room.choiceDeadline).toBe(Date.now() + 2000);
  act(() => result.current.room.respondToChoice(resumed, second));
  expect(packet).toHaveBeenCalledTimes(1);
  expect(packet).toHaveBeenCalledWith(
    expect.objectContaining({
      data: [
        'player_choice_response',
        expect.objectContaining({ choiceId: choice.id, selectedOption: second }),
      ],
    })
  );
  expect(outgoing.sendBuffer).toEqual([pendingJoin]);
  expect(toast.error).toHaveBeenCalledTimes(1);
});

describe('rematches on a retained result', () => {
  const final = { ...snapshot, data: { gameId, gameState: ended } };
  const offer = () => ({
    gameId,
    id: 'challenge',
    requesterId: 'two',
    requesterUsername: 'Two',
    expiresAt: new Date(Date.now() + 60000).toISOString(),
  });

  function finishedRoom() {
    const room = session();
    const requested = jest.fn();
    const answered = jest.fn();
    room.socket.on('rematch_request', requested);
    room.socket.on('rematch_respond', answered);
    act(() => {
      room.socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: timeout, gameState: ended },
        timestamp,
      });
    });
    return { ...room, requested, answered };
  }

  it.each(['requestRematch', 'acceptRematch', 'declineRematch'] as const)(
    'reports an unsent %s on wake and leaves the next attempt to the player',
    (action) => {
      const { socket, result } = finishedRoom();
      const request = action === 'requestRematch';
      if (!request) {
        act(() => {
          socket.emit('rematch_requested', offer());
        });
      }
      const send = () => {
        if (action === 'requestRematch') result.current.room.requestRematch();
        else result.current.room[action]('challenge');
      };

      const { outgoing, packet, expired, pendingJoin } = wakingTransport(socket);
      act(send);
      expect(expired).toHaveBeenCalled();
      expect(packet).not.toHaveBeenCalled();
      expect(outgoing.sendBuffer).toEqual([pendingJoin]);
      expect(toast.error).toHaveBeenCalledWith(
        request
          ? 'Rematch request not sent. Reconnect and try again.'
          : 'Rematch reply not sent. Try again if the offer is still open.',
        { id: 'rematch-offline' }
      );
      expect(result.current.room.rematchGameId).toBeNull();
      expect(result.current.room.pendingRematchRequest?.id).toBe(request ? undefined : 'challenge');
      expired.mockReturnValue(false);
      tick(1000);
      expect(packet).not.toHaveBeenCalled();
      act(send);
      expect(packet).toHaveBeenCalledTimes(1);
      expect(packet).toHaveBeenCalledWith(
        expect.objectContaining({
          data: request
            ? ['rematch_request', { gameId }]
            : ['rematch_respond', { requestId: 'challenge', accept: action === 'acceptRematch' }],
        })
      );
      expect(toast.error).toHaveBeenCalledTimes(1);
      expect(outgoing.sendBuffer).toEqual([pendingJoin]);
    }
  );

  it('keeps the accepted room available while a later offer is pending or declined', () => {
    const { socket, result } = finishedRoom();
    const newGameId = 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee';
    act(() => {
      socket.emit('rematch_requested', offer());
      socket.emit('rematch_response', {
        gameId,
        requestId: 'challenge',
        status: 'accepted',
        newGameId,
      });
      socket.emit('rematch_requested', { ...offer(), id: 'later' });
    });
    expect(result.current.room.pendingRematchRequest?.id).toBe('later');
    expect(result.current.room.rematchGameId).toBe(newGameId);
    act(() => {
      socket.emit('rematch_response', { gameId, requestId: 'later', status: 'declined' });
    });
    expect(result.current.room.pendingRematchRequest).toBeNull();
    expect(result.current.room.rematchGameId).toBe(newGameId);
  });

  it.each(['game_state', 'game_over'])(
    'rejects stale clicks on an abandoned board received via %s',
    (event) => {
      const { socket, result, requested } = finishedRoom();
      const ask = result.current.room.requestRematch;
      const gameResult = { winner: 2, reason: 'abandonment' };
      act(() => {
        socket.emit(event, {
          type: event === 'game_over' ? 'game_over' : 'game_update',
          data: {
            gameId,
            gameState: { ...ended, gameStatus: 'abandoned' },
            ...(event === 'game_over' && { gameResult }),
          },
          timestamp,
        });
        ask();
        socket.emit('game_over', { type: 'game_over', data: { gameId, gameResult }, timestamp });
        ask();
      });
      expect(result.current.room.gameState?.gameStatus).toBe('abandoned');
      expect(requested).not.toHaveBeenCalled();
      act(() => {
        socket.emit('game_state', final);
      });
      act(() => result.current.room.requestRematch());
      expect(requested.mock.calls).toEqual([[{ gameId }]]);
    }
  );

  it.each(['game_state', 'game_over'])(
    'retires stale rematch requests after %s corrects the opponents to computers',
    (event) => {
      const { socket, result, requested } = finishedRoom();
      const ask = result.current.room.requestRematch;
      const players = ended.players.map((p, i) => (i === 0 ? p : { ...p, type: 'ai' }));
      act(() => {
        ask();
        socket.emit(event, {
          type: event === 'game_over' ? 'game_over' : 'game_update',
          data: {
            gameId,
            gameState: { ...ended, players },
            ...(event === 'game_over' && { gameResult: timeout }),
          },
          timestamp,
        });
        socket.emit('game_over', {
          type: 'game_over',
          data: { gameId, gameResult: timeout },
          timestamp,
        });
      });
      tick(30000);
      expect(result.current.room.rematchRequestStatus).toBeNull();
      act(ask);
      expect(requested).toHaveBeenCalledTimes(1);
      act(() => {
        socket.emit('game_state', final);
      });
      act(() => result.current.room.requestRematch());
      expect(requested).toHaveBeenCalledTimes(2);
    }
  );

  it('clears a pending request when an abandoned board replaces the result', () => {
    const { socket, result, requested } = finishedRoom();
    act(() => result.current.room.requestRematch());
    act(() => {
      socket.emit('game_state', {
        ...final,
        data: { gameId, gameState: { ...ended, gameStatus: 'abandoned' } },
      });
    });
    tick(30000);
    expect(result.current.room.rematchRequestStatus).toBeNull();
    expect(requested).toHaveBeenCalledTimes(1);
  });

  it('blocks another new rematch request in the same render and during a live offer', () => {
    const { socket, result, requested } = finishedRoom();
    const ask = result.current.room.requestRematch;
    act(() => {
      ask();
      ask();
      socket.emit('rematch_requested', offer());
      ask();
    });
    expect(requested.mock.calls).toEqual([[{ gameId }]]);
    expect(result.current.room.pendingRematchRequest?.id).toBe('challenge');
  });

  it('retains the last valid invitation through a malformed answer and a delayed old offer', () => {
    const { socket, result, join, loseAndReturn } = finishedRoom();
    const original = offer();
    const newer = { ...original, id: 'newer' };
    act(() => {
      socket.emit('rematch_requested', original);
      socket.emit('rematch_requested', newer);
      socket.emit('rematch_response', {
        gameId,
        requestId: newer.id,
        status: 'accepted',
        newGameId: 'invalid',
      });
    });
    expect(result.current.room.pendingRematchRequest).toEqual(newer);
    loseAndReturn();
    expect(join).toHaveBeenLastCalledWith({ gameId, rematchRequestId: newer.id });
    act(() => {
      socket.emit('game_state', final);
      socket.emit('rematch_requested', original);
    });
    loseAndReturn();
    expect(join).toHaveBeenLastCalledWith({ gameId, rematchRequestId: newer.id });
  });

  it('restores a recorded vote without sending another answer or blocking a new invitation', () => {
    const { socket, result, loseAndReturn, answered } = finishedRoom();
    const original = offer();
    act(() => {
      socket.emit('rematch_requested', original);
    });
    act(() => result.current.room.acceptRematch(original.id));
    loseAndReturn();
    act(() => {
      socket.emit('game_state', final);
      socket.emit('rematch_requested', { ...original, alreadyAccepted: true });
      socket.emit('rematch_requested', original);
    });
    act(() => {
      result.current.room.acceptRematch(original.id);
      result.current.room.declineRematch(original.id);
    });
    expect(answered).toHaveBeenCalledTimes(1);
    act(() => {
      socket.emit('rematch_requested', { ...original, id: 'next' });
    });
    act(() => result.current.room.declineRematch('next'));
    expect(answered).toHaveBeenLastCalledWith({ requestId: 'next', accept: false });
  });

  it('asks about the missed answer on rejoin without voting again or following it twice', () => {
    const { socket, result, join, loseAndReturn, answered } = finishedRoom();
    const original = offer();
    act(() => {
      socket.emit('rematch_requested', original);
    });
    act(() => result.current.room.acceptRematch(original.id));
    loseAndReturn();
    expect(join).toHaveBeenLastCalledWith({ gameId, rematchRequestId: original.id });
    const newGameId = 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee';
    act(() => {
      socket.emit('game_state', final);
      socket.emit('rematch_response', {
        gameId,
        requestId: original.id,
        status: 'accepted',
        newGameId,
      });
    });
    expect(result.current.room.rematchGameId).toBe(newGameId);
    loseAndReturn();
    expect(join).toHaveBeenLastCalledWith({ gameId });
    expect(answered).toHaveBeenCalledTimes(1);
  });

  describe('a signed player asking for a rematch', () => {
    const viewerId = 'returning-player';

    beforeEach(() => {
      localStorage.setItem('token', 'test.' + btoa(JSON.stringify({ userId: viewerId })) + '.sig');
    });
    afterEach(() => localStorage.removeItem('token'));

    function askFromResult() {
      const { socket, join } = transport();
      const requested = jest.fn();
      socket.on('rematch_request', requested);
      const { result } = renderHook(
        () => ({ shell: useBackendConnectionShell(gameId), room: useGame() }),
        { wrapper: ({ children }) => <GameProvider viewerId={viewerId}>{children}</GameProvider> }
      );
      const reconnect = () =>
        act(() => {
          socket.connected = false;
          socket.emit('disconnect', 'transport close');
          socket.connected = true;
          socket.emit('connect');
        });
      act(() => {
        socket.emit('connect');
        socket.emit('game_state', final);
      });
      expect(join).toHaveBeenLastCalledWith({ gameId });
      const ask = () => {
        const index = requested.mock.calls.length;
        act(() => result.current.room.requestRematch());
        expect(requested).toHaveBeenCalledTimes(index + 1);
        const { attemptId } = requested.mock.calls[index][0];
        expect(attemptId).toEqual(expect.any(String));
        return `${viewerId}:${attemptId}`;
      };
      const requestId = ask();
      return { socket, join, result, requested, reconnect, ask, requestId };
    }

    it('recovers an acceptance even when the invitation never arrived', () => {
      const { socket, join, result, requested, reconnect, requestId } = askFromResult();
      reconnect();
      expect(join).toHaveBeenLastCalledWith({ gameId, rematchRequestId: requestId });
      const newGameId = 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee';
      act(() => {
        socket.emit('game_state', final);
        socket.emit('rematch_response', { gameId, requestId, status: 'accepted', newGameId });
      });
      expect(result.current.room.rematchGameId).toBe(newGameId);
      reconnect();
      expect(join).toHaveBeenLastCalledWith({ gameId });
      expect(requested).toHaveBeenCalledTimes(1);
    });

    it('keeps a retry pending when the server rejects the first attempt late', () => {
      const { socket, result, requested, ask, requestId } = askFromResult();
      tick(30000);
      const retry = ask();
      const reject = (id: string) =>
        act(() => {
          socket.emit('error', {
            type: 'error',
            event: 'rematch_request',
            code: 'INVALID_PAYLOAD',
            message: 'Could not create a rematch',
            rematchRequestId: id,
          });
        });

      reject(requestId);
      expect(result.current.room.rematchRequestStatus).toBe('requesting');
      expect(toast.error).not.toHaveBeenCalled();
      act(() => result.current.room.requestRematch());
      expect(requested).toHaveBeenCalledTimes(2);

      reject(retry);
      expect(result.current.room.rematchRequestStatus).toBeNull();
      expect(toast.error).toHaveBeenCalledTimes(1);
    });

    it('keeps waiting for a retry if the previous invitation is declined during rejoin', () => {
      const { socket, result, requested, reconnect, ask, requestId } = askFromResult();
      act(() => {
        socket.emit('rematch_requested', { ...offer(), id: requestId, requesterId: viewerId });
      });
      reconnect();
      // The board arrives before the server finishes restoring the old offer.
      act(() => {
        socket.emit('game_state', final);
      });
      const retry = ask();
      expect(retry).not.toBe(requestId);
      const decline = (id: string) =>
        act(() => {
          socket.emit('rematch_response', { gameId, requestId: id, status: 'declined' });
        });
      decline(requestId);
      expect(result.current.room.rematchRequestStatus).toBe('requesting');
      expect(result.current.room.rematchLastStatus).toBeNull();
      tick(30000);
      expect(result.current.room.rematchRequestStatus).toBe('unconfirmed');
      decline(retry);
      expect(result.current.room.rematchRequestStatus).toBeNull();
      expect(result.current.room.rematchLastStatus).toBe('declined');
      expect(requested).toHaveBeenCalledTimes(2);
    });
  });

  it('retires an unconfirmed rematch on disconnect without replaying it after return', () => {
    const { socket, result, requested, loseAndReturn } = finishedRoom();
    act(() => result.current.room.requestRematch());
    expect(result.current.room.rematchRequestStatus).toBe('requesting');
    loseAndReturn();
    act(() => {
      socket.emit('game_state', final);
    });
    tick(30000);
    expect(result.current.room.rematchRequestStatus).toBeNull();
    expect(requested).toHaveBeenCalledTimes(1);
    act(() => result.current.room.requestRematch());
    expect(requested).toHaveBeenCalledTimes(2);
  });

  it('waits for the final board before sending a new rematch request', () => {
    const { socket, result, loseAndReturn, requested } = finishedRoom();
    const ask = result.current.room.requestRematch;
    loseAndReturn();
    act(ask);
    tick(10000);
    act(ask);
    expect(requested).not.toHaveBeenCalled();
    act(() => {
      socket.emit('game_state', final);
    });
    expect(requested).not.toHaveBeenCalled();
    act(() => result.current.room.requestRematch());
    expect(requested.mock.calls).toEqual([[{ gameId }]]);
  });

  it('drops the missed offer if the server restores only a result', () => {
    const { socket, result, loseAndReturn } = finishedRoom();
    act(() => {
      socket.emit('rematch_requested', offer());
    });
    expect(result.current.room.pendingRematchRequest?.id).toBe('challenge');
    loseAndReturn();
    act(() => {
      socket.emit('game_state', final);
    });
    expect(result.current.room.victoryState).toEqual(timeout);
    expect(result.current.room.pendingRematchRequest).toBeNull();
  });

  it('ignores a queued offer and acceptance from a replaced socket for the same room', () => {
    const { socket, result, loseAndReturn } = finishedRoom();
    const lateOffer = socket.listeners('rematch_requested')[0];
    const lateAnswer = socket.listeners('rematch_response')[0];
    loseAndReturn();
    tick(10000);
    const next = transport();
    act(() => {
      result.current.shell.reconnect();
      next.socket.emit('connect');
      next.socket.emit('game_state', final);
      lateOffer(offer());
    });
    expect(result.current.room.pendingRematchRequest).toBeNull();
    const restored = offer();
    act(() => {
      next.socket.emit('rematch_requested', restored);
      lateAnswer({
        gameId,
        requestId: restored.id,
        status: 'accepted',
        newGameId: 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee',
      });
    });
    expect(result.current.room.rematchGameId).toBeNull();
    expect(result.current.room.pendingRematchRequest).toEqual(restored);
  });

  it.each(['acceptRematch', 'declineRematch'] as const)(
    'keeps the displayed %s click when the same live offer arrives again',
    (respond) => {
      const { socket, result, answered } = finishedRoom();
      const original = offer();
      act(() => {
        socket.emit('rematch_requested', original);
      });
      const reply = result.current.room[respond];
      act(() => {
        socket.emit('rematch_requested', { ...original });
        reply(original.id);
      });
      expect(answered.mock.calls).toEqual([
        [{ requestId: original.id, accept: respond === 'acceptRematch' }],
      ]);
    }
  );

  it.each([
    { requesterId: 'three' },
    { requesterUsername: 'Three' },
    { expiresAt: new Date(Date.now() + 120000).toISOString() },
  ])('requires a fresh click on a corrected rematch offer %j', (change) => {
    const { socket, result, answered } = finishedRoom();
    const original = offer();
    act(() => {
      socket.emit('rematch_requested', original);
    });
    const previous = result.current.room;
    act(() => {
      socket.emit('rematch_requested', { ...original, ...change });
      previous.acceptRematch(original.id);
      previous.declineRematch(original.id);
    });
    expect(answered).not.toHaveBeenCalled();
    expect(result.current.room.pendingRematchRequest).toEqual({ ...original, ...change });
    act(() => result.current.room.declineRematch(original.id));
    expect(answered.mock.calls).toEqual([[{ requestId: original.id, accept: false }]]);
  });

  it.each(['acceptRematch', 'declineRematch'] as const)(
    'does not send a second %s reply if the duplicate arrives just after a click',
    (respond) => {
      const { socket, result, answered } = finishedRoom();
      const original = offer();
      act(() => {
        socket.emit('rematch_requested', original);
      });
      const reply = result.current.room[respond];
      act(() => {
        reply(original.id);
        socket.emit('rematch_requested', { ...original });
        reply(original.id);
      });
      expect(answered.mock.calls).toEqual([
        [{ requestId: original.id, accept: respond === 'acceptRematch' }],
      ]);
    }
  );

  it('allows a fresh reply after a rematch send is rejected', () => {
    const { socket, result, answered } = finishedRoom();
    const original = offer();
    act(() => {
      socket.emit('rematch_requested', original);
    });
    act(() => result.current.room.acceptRematch(original.id));
    act(() => {
      socket.emit('error', {
        type: 'error',
        code: 'INTERNAL_ERROR',
        event: 'rematch_respond',
        message: 'Could not accept',
      });
    });
    act(() => result.current.room.declineRematch(original.id));
    expect(answered.mock.calls).toEqual([
      [{ requestId: original.id, accept: true }],
      [{ requestId: original.id, accept: false }],
    ]);
  });

  it('does not carry a click across a duplicate expired rematch offer', () => {
    const { socket, result, answered } = finishedRoom();
    const original = offer();
    act(() => {
      socket.emit('rematch_requested', original);
    });
    const reply = result.current.room.acceptRematch;
    jest.setSystemTime(Date.parse(original.expiresAt));
    act(() => {
      socket.emit('rematch_requested', { ...original });
      reply(original.id);
    });
    expect(answered).not.toHaveBeenCalled();
  });

  it.each(['acceptRematch', 'declineRematch'] as const)(
    'requires a fresh %s click for a restored offer with the same ID',
    (respond) => {
      const { socket, result, loseAndReturn, answered } = finishedRoom();
      const original = offer();
      act(() => {
        socket.emit('rematch_requested', original);
      });
      const old = result.current.room[respond];
      loseAndReturn();
      act(() => {
        socket.emit('game_state', final);
        socket.emit('rematch_requested', { ...original });
        old(original.id);
      });
      expect(result.current.room.pendingRematchRequest).toEqual(original);
      expect(answered).not.toHaveBeenCalled();
      act(() => result.current.room[respond](original.id));
      expect(answered.mock.calls).toEqual([
        [{ requestId: original.id, accept: respond === 'acceptRematch' }],
      ]);
    }
  );

  it('does not answer a newly delivered offer before the room is confirmed', () => {
    const { socket, result, loseAndReturn, answered } = finishedRoom();
    loseAndReturn();
    act(() => {
      socket.emit('rematch_requested', offer());
    });
    act(() => result.current.room.acceptRematch('challenge'));
    expect(answered).not.toHaveBeenCalled();
    act(() => {
      socket.emit('game_state', final);
    });
    expect(answered).not.toHaveBeenCalled();
    act(() => result.current.room.declineRematch('challenge'));
    expect(answered.mock.calls).toEqual([[{ requestId: 'challenge', accept: false }]]);
  });
});

it('requires final state after both automatic and manual reconnect to a finished room', () => {
  const { socket, result, loseAndReturn } = session();
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameState: ended, gameResult: timeout },
      timestamp,
    });
  });
  loseAndReturn();
  act(() => {
    socket.emit('game_state', snapshot);
  });
  tick(10000);
  expect(result.current.shell.connectionStatus).toBe('disconnected');
  const retry = transport();
  act(() => result.current.shell.reconnect());
  act(() => {
    retry.socket.emit('connect');
    retry.socket.emit('game_state', snapshot);
  });
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  expect(result.current.room.boardSession).toBeNull();
  act(() => {
    retry.socket.emit('game_state', { ...snapshot, data: { gameId, gameState: ended } });
  });
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(result.current.room.gameState?.gameStatus).toBe('completed');
});

it('does not retire live actions when a result is missing from game_over', () => {
  const { socket, result } = session();
  act(() => {
    socket.emit('game_state', snapshot);
  });
  const live = result.current.room.boardSession;
  expect(live?.aborted).toBe(false);
  act(() => {
    socket.emit('game_over', { type: 'game_over', data: { gameId, gameState: ended }, timestamp });
  });
  expect(live?.aborted).toBe(false);
  expect(result.current.room.gameState?.gameStatus).toBe('active');
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameState: ended, gameResult: timeout },
      timestamp,
    });
  });
  expect(live?.aborted).toBe(true);
  expect(result.current.room.victoryState).toEqual(timeout);
});

it('accepts a matching game over instead of waiting for another active board', () => {
  const { socket, result } = session();
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: { winner: 2, reason: 'timeout' } },
      timestamp,
    });
  });
  tick(10000);
  expect(result.current.shell.connectionStatus).toBe('connected');
  expect(result.current.room.victoryState?.winner).toBe(2);
});

it.each(['active', 'expired', 'finished'])(
  'keeps the %s board read-only after Game not found until a fresh join',
  (stage) => {
    const { result, socket, loseAndReturn } = session();
    const finished = { ...snapshot, data: { gameId, gameState: ended } };
    if (stage === 'finished') {
      act(() => {
        socket.emit('game_over', {
          type: 'game_over',
          data: { ...finished.data, gameResult: timeout },
          timestamp,
        });
      });
      loseAndReturn();
    }
    if (stage === 'expired') tick(10_000);
    const board = result.current.room.gameState;
    const late = socket.listeners('game_state')[0];
    const sent = jest.fn();
    socket.on('player_move_by_id', sent);
    socket.on('rematch_request', sent);
    act(() => {
      socket.emit('error', {
        type: 'error',
        event: 'join_game',
        code: 'GAME_NOT_FOUND',
        message: 'Game not found',
      });
      late(stage === 'finished' ? finished : snapshot);
    });
    act(() => {
      if (stage === 'finished') result.current.room.requestRematch();
      else result.current.room.submitMoveById('stale');
    });
    expect(sent).not.toHaveBeenCalled();
    expect(result.current.room.gameState).toBe(board);
    expect(result.current.room.boardSession).toBeNull();
    expect(result.current.room.chatMessages).toHaveLength(1);
    expect(result.current.shell.error).toBe('Game not found');
    expect(result.current.shell.connectionStatus).toBe('disconnected');
    expect(socket.disconnect).toHaveBeenCalledTimes(1);

    const retry = transport();
    act(() => {
      result.current.shell.reconnect();
      retry.socket.emit('connect');
      retry.socket.emit('game_state', { ...snapshot, data: { gameId, gameState: hexState } });
    });
    expect(result.current.shell.connectionStatus).toBe('reconnecting');
    expect(result.current.room.gameState).toBe(board);
    act(() => {
      retry.socket.emit('game_state', stage === 'finished' ? finished : snapshot);
    });
    expect(result.current.shell.connectionStatus).toBe('connected');
    expect(result.current.shell.error).toBeNull();
    expect(result.current.room.chatMessages).toHaveLength(1);
    expect(retry.join).toHaveBeenCalledTimes(1);
  }
);

it('still accepts a late board after a transient join failure', () => {
  const { socket, result } = session();
  act(() => {
    socket.emit('error', {
      type: 'error',
      event: 'join_game',
      code: 'INTERNAL_ERROR',
      message: 'Failed to join game',
    });
  });
  expect(result.current.shell.connectionStatus).toBe('disconnected');
  expect(result.current.shell.error).toBe('Failed to join game');
  expect(socket.disconnect).not.toHaveBeenCalled();
  act(() => {
    socket.emit('game_state', snapshot);
  });
  expect(result.current.room.boardSession?.aborted).toBe(false);
  expect(result.current.shell.error).toBeNull();
});

it('ignores a late missing-game refusal only for a confirmed room', () => {
  const { socket, result } = session();
  const missing = {
    type: 'error',
    code: 'GAME_NOT_FOUND',
    event: 'join_game',
    message: 'Game not found',
  };
  act(() => {
    socket.emit('game_state', snapshot);
    socket.emit('error', missing);
  });
  expect(result.current.shell.error).toBeNull();
  expect(toast.error).not.toHaveBeenCalled();
  act(() => {
    socket.emit('error', { ...missing, event: 'player_move' });
  });
  expect(toast.error).toHaveBeenCalledWith(missing.message, {
    id: `game-error:${missing.message}`,
  });
  expect(result.current.room.boardSession?.aborted).toBe(false);
});

it('enables a manual retry immediately for a refused rejoin, without retrying an unrelated error', () => {
  const { socket, result, join } = session();
  const refusal = { type: 'error', code: 'GAME_NOT_FOUND', message: 'Game unavailable' };
  act(() => {
    socket.emit('error', { ...refusal, event: 'chat_message' });
  });
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  act(() => {
    socket.emit('error', { ...refusal, event: 'join_game' });
  });
  expect(result.current.shell.connectionStatus).toBe('disconnected');
  expect(result.current.shell.error).toBe(refusal.message);
  expect(result.current.shell.isConnecting).toBe(false);
  expect(join).toHaveBeenCalledTimes(2);
  expect(jest.getTimerCount()).toBe(0);
});

it('leaves first-board recovery to the shell when there is no retained board', () => {
  const { socket, join } = transport();
  const { result } = renderHook(() => useBackendConnectionShell(gameId), { wrapper: GameProvider });
  act(() => {
    socket.emit('connect');
  });
  expect(result.current.gameId).toBeNull();
  expect(result.current.connectionStatus).toBe('connected');
  expect(result.current.isConnecting).toBe(true);
  tick(10000);
  expect(result.current.isConnecting).toBe(false);
  expect(join).toHaveBeenCalledTimes(1);
});

it('keeps the reconnect banner until a full snapshot after a transient transport failure', () => {
  const { result, socket, board } = session();
  Object.assign(socket, { active: true, connected: false });
  act(() => {
    socket.emit('disconnect', 'transport close');
    socket.emit('connect_error', new Error('websocket error'));
  });
  expect(result.current.shell.connectionStatus).toBe('reconnecting');
  expect(toast.error).not.toHaveBeenCalled();
  expect(result.current.room.boardSession).toBeNull();
  act(() => {
    socket.connected = true;
    socket.emit('connect');
    socket.emit('game_state', { data: { gameId, gameState: { id: gameId } } });
  });
  expect(result.current.room.gameState).toBe(board);
  expect(result.current.room.boardSession).toBeNull();
  expect(toast.success).not.toHaveBeenCalled();
  tick(10000);
  expect(result.current.shell.connectionStatus).toBe('disconnected');
  act(() => {
    socket.emit('game_state', snapshot);
  });
  expect(result.current.room.boardSession?.aborted).toBe(false);
  expect(result.current.shell.connectionStatus).toBe('connected');
});

describe('explicit denial of room access', () => {
  const denied = {
    type: 'error',
    event: 'join_game',
    code: 'ACCESS_DENIED',
    message: 'You are not allowed to join this game',
  };

  it.each(['active', 'finished'])(
    'clears a cached %s game and chat until a new join succeeds',
    (stage) => {
      const { socket, result, loseAndReturn } = session();
      if (stage === 'finished') {
        act(() => {
          socket.emit('game_over', {
            type: 'game_over',
            data: { gameId, gameResult: { reason: 'timeout', winner: 2 } },
            timestamp,
          });
        });
        expect(result.current.room.victoryState?.winner).toBe(2);
        loseAndReturn();
      }
      expect(result.current.room.chatMessages).toHaveLength(1);
      const lateSnapshot = socket.listeners('game_state')[0];
      const lateChat = socket.listeners('chat_message')[0];
      act(() => {
        socket.emit('error', denied);
      });
      expect(result.current.room.gameState).toBeNull();
      expect(result.current.room.gameId).toBeNull();
      expect(result.current.room.chatMessages).toEqual([]);
      expect(result.current.room.victoryState).toBeNull();
      expect(result.current.shell.error).toBe(denied.message);
      expect(socket.disconnect).toHaveBeenCalledTimes(1);
      tick(20_000);
      expect(mockOpen).toHaveBeenCalledTimes(1);
      const retry = transport();
      act(() => {
        result.current.shell.reconnect();
        retry.socket.emit('connect');
        lateSnapshot(snapshot);
        lateChat({ sender: 'two', text: 'late', timestamp });
      });
      expect(result.current.room.gameState).toBeNull();
      expect(result.current.room.chatMessages).toEqual([]);
      expect(result.current.shell.isConnecting).toBe(true);
      act(() => {
        retry.socket.emit('game_state', snapshot);
      });
      expect(result.current.room.gameState?.id).toBe(gameId);
      expect(result.current.room.chatMessages).toEqual([]);
      expect(result.current.shell.error).toBeNull();
      expect(retry.join).toHaveBeenCalledTimes(1);
    }
  );

  it.each(['initial', 'return'])(
    'retires a missing room on %s join before a queued roster can revive it',
    (stage) => {
      const { socket } = transport();
      const { result } = renderHook(
        () => ({ shell: useBackendConnectionShell(gameId), room: useGame() }),
        { wrapper: GameProvider }
      );
      const roster = {
        ...snapshot,
        data: {
          gameId,
          gameState: { ...gameState, gameStatus: 'waiting', players: game.players.slice(0, 1) },
        },
      };
      const late = socket.listeners('game_state')[0];
      act(() => {
        socket.emit('connect');
        if (stage === 'return') {
          socket.emit('game_state', roster);
          socket.emit('disconnect', 'transport close');
          socket.io.emit('reconnect_attempt', 1);
          socket.emit('connect');
        }
        socket.emit('error', { ...denied, code: 'GAME_NOT_FOUND', message: 'Game not found' });
        late(roster);
      });
      expect(result.current.room.gameState).toBeNull();
      expect(result.current.room.gameId).toBeNull();
      expect(result.current.shell.error).toBe('Game not found');
      expect(result.current.shell.connectionStatus).toBe('disconnected');
      expect(socket.disconnect).toHaveBeenCalledTimes(1);

      const retry = transport();
      act(() => {
        result.current.shell.reconnect();
        retry.socket.emit('connect');
        retry.socket.emit('game_state', snapshot);
      });
      expect(retry.join.mock.calls).toEqual([[{ gameId }]]);
      expect(result.current.room.gameState?.gameStatus).toBe('active');
      expect(result.current.shell.error).toBeNull();
    }
  );

  it('retires a denied first join before any buffered room data can appear', () => {
    const { socket } = transport();
    const { result } = renderHook(
      () => ({ shell: useBackendConnectionShell(gameId), room: useGame() }),
      { wrapper: GameProvider }
    );
    const late = socket.listeners('game_state')[0];
    act(() => {
      socket.emit('connect');
      socket.emit('error', denied);
      late(snapshot);
    });
    expect(result.current.room.gameState).toBeNull();
    expect(result.current.shell.error).toBe(denied.message);
    expect(result.current.shell.connectionStatus).toBe('disconnected');
  });

  it.each(['active', 'finished'] as const)(
    'retires a buffered %s board if the subsequent join is denied',
    (stage) => {
      const { socket, join } = transport();
      const { result } = renderHook(
        () => ({ shell: useBackendConnectionShell(gameId), room: useGame() }),
        { wrapper: GameProvider }
      );
      const stale = socket.listeners('game_state')[0];
      act(() => {
        // Socket.IO flushes its receive buffer before dispatching connect.
        socket.emit('game_state', snapshot);
        socket.emit('chat_message', { sender: 'two', text: 'old', timestamp });
        if (stage === 'finished') {
          socket.emit('game_over', {
            type: 'game_over',
            data: { gameId, gameResult: { reason: 'timeout', winner: 2 } },
            timestamp,
          });
        }
        socket.emit('connect');
      });
      expect(join).toHaveBeenCalledWith({ gameId });
      act(() => {
        socket.emit('error', denied);
        stale(snapshot);
      });
      expect(result.current.room.gameId).toBeNull();
      expect(result.current.room.gameState).toBeNull();
      expect(result.current.room.victoryState).toBeNull();
      expect(result.current.room.chatMessages).toEqual([]);
      expect(result.current.shell.error).toBe(denied.message);
      expect(result.current.shell.connectionStatus).toBe('disconnected');
      expect(socket.disconnect).toHaveBeenCalledTimes(1);
    }
  );

  it('honours a new refusal when a reconnect flushes a board before sending join_game', () => {
    const { socket, result, join } = session();
    act(() => {
      socket.emit('game_state', snapshot);
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
      socket.emit('game_state', snapshot);
      socket.emit('connect');
      socket.emit('error', denied);
    });
    expect(join).toHaveBeenCalledTimes(3);
    expect(result.current.room.gameState).toBeNull();
    expect(result.current.room.chatMessages).toEqual([]);
    expect(result.current.shell.error).toBe(denied.message);
    expect(socket.disconnect).toHaveBeenCalledTimes(1);
  });

  it('removes a buffered waiting roster when the requested game no longer exists', () => {
    const { socket } = transport();
    const { result } = renderHook(
      () => ({ shell: useBackendConnectionShell(gameId), room: useGame() }),
      { wrapper: GameProvider }
    );
    act(() => {
      socket.emit('game_state', {
        ...snapshot,
        data: {
          gameId,
          gameState: { ...gameState, gameStatus: 'waiting', players: game.players.slice(0, 1) },
        },
      });
      socket.emit('connect');
    });
    expect(result.current.room.gameState?.gameStatus).toBe('waiting');
    act(() => {
      socket.emit('error', { ...denied, code: 'GAME_NOT_FOUND', message: 'Game not found' });
    });
    expect(result.current.room.gameState).toBeNull();
    expect(result.current.shell.error).toBe('Game not found');
    expect(result.current.shell.connectionStatus).toBe('disconnected');
  });

  it('distinguishes a new resync refusal from a late error on a confirmed board', () => {
    const { socket, result, join } = session();
    act(() => {
      socket.emit('game_state', snapshot);
      socket.emit('request_reconnect');
      socket.emit('error', denied);
    });
    expect(join).toHaveBeenCalledTimes(3);
    expect(result.current.room.gameState).toBeNull();
    expect(result.current.shell.error).toBe(denied.message);
  });

  it('keeps an unrelated chat refusal and late join error from discarding a confirmed board', () => {
    const { socket, result, board } = session();
    act(() => {
      socket.emit('error', { ...denied, event: 'chat_message' });
    });
    expect(result.current.room.gameState).toBe(board);
    expect(toast.error).toHaveBeenCalledWith(denied.message, {
      id: `game-error:${denied.message}`,
    });
    jest.mocked(toast.error).mockClear();
    act(() => {
      socket.emit('game_state', snapshot);
      socket.emit('error', denied);
    });
    expect(result.current.room.gameState?.id).toBe(gameId);
    expect(result.current.room.chatMessages).toHaveLength(1);
    expect(result.current.shell.connectionStatus).toBe('connected');
    expect(socket.disconnect).not.toHaveBeenCalled();
    expect(result.current.shell.error).toBeNull();
    expect(toast.error).not.toHaveBeenCalled();
  });
});
