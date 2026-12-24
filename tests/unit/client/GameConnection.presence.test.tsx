/** @jest-environment jsdom */

import { EventEmitter } from 'events';
import { act, renderHook } from '@testing-library/react';
import { toast } from 'react-hot-toast';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { useGameConnection } from '../../../src/client/hooks/useGameConnection';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';

// Replace the network boundary, leaving SocketGameConnection and its listeners intact.
const mockOpen = jest.fn();
jest.mock('socket.io-client', () => ({ io: () => mockOpen() }));
jest.mock('../../../src/client/services/api', () => ({ refreshAccessToken: jest.fn() }));
jest.mock('react-hot-toast', () => ({
  toast: Object.assign(jest.fn(), { success: jest.fn(), error: jest.fn() }),
}));

const game = createTestGameState({ numPlayers: 3, currentPlayer: 1 });
const gameId = game.id;
const gameState = { ...game, board: serializeBoardState(game.board) };
const timestamp = new Date(0).toISOString();

function presence(seat: number, room = gameId) {
  const { id, username } = game.players[seat - 1];
  return { gameId: room, player: { id, username } };
}

function setup() {
  const { result } = renderHook(useGameConnection, { wrapper: GameProvider });
  async function join() {
    const socket = Object.assign(new EventEmitter(), {
      io: new EventEmitter(),
      disconnect: jest.fn(),
      connected: true,
    });
    const request = jest.fn();
    socket.on('join_game', request);
    mockOpen.mockReturnValueOnce(socket);
    await act(async () => result.current.connectToGame(gameId));
    act(() => {
      socket.emit('connect');
      socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
    });
    expect(request).toHaveBeenCalledWith({ gameId });
    expect(result.current.gameId).toBe(gameId);
    return socket;
  }
  const absent = () => result.current.disconnectedOpponents.map((player) => player.id);
  return { result, join, absent };
}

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
