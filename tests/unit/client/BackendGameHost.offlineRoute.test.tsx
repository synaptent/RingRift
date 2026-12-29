import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { AuthProvider } from '../../../src/client/contexts/AuthContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));

const savedFetch = global.fetch;
afterEach(() => {
  global.fetch = savedFetch;
  localStorage.clear();
});

it('retains a disconnected draft in the game and only resubmits on request', async () => {
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  const handlers = new Map<string, Set<(value: unknown) => void>>();
  const socket = {
    connected: false,
    io: { on: jest.fn(), off: jest.fn() },
    emit: jest.fn(),
    on(event: string, fn: (value: unknown) => void) {
      if (!handlers.has(event)) handlers.set(event, new Set());
      handlers.get(event)?.add(fn);
    },
    off(event: string, fn: (value: unknown) => void) {
      handlers.get(event)?.delete(fn);
    },
    disconnect: jest.fn(),
  };
  (io as jest.Mock).mockReturnValue(socket);
  function incoming(event: string, data?: unknown) {
    act(() => {
      if (event === 'connect' || event === 'disconnect') socket.connected = event === 'connect';
      for (const fn of handlers.get(event) ?? []) fn(data);
    });
  }
  const board = createTestGameState({
    id: 'game-123',
    numPlayers: 2,
    gameStatus: 'active',
    currentPlayer: 1,
  });
  render(
    <MemoryRouter initialEntries={['/game/game-123']}>
      <AuthProvider>
        <GameProvider>
          <BackendGameHost gameId={board.id} />
        </GameProvider>
      </AuthProvider>
    </MemoryRouter>
  );
  expect(io).toHaveBeenCalled();
  const join = () => {
    incoming('connect');
    expect(socket.emit).toHaveBeenCalledWith(
      'join_game',
      expect.objectContaining({ gameId: board.id })
    );
    incoming('game_state', {
      type: 'game_state',
      data: { gameId: board.id, gameState: board, validMoves: [] },
    });
  };
  join();
  const input = () => screen.getByRole('textbox', { name: 'Chat message' });
  const submit = () => fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  const draft = '  Hold this move  ';
  fireEvent.change(input(), { target: { value: draft } });
  incoming('disconnect', 'transport close');
  socket.emit.mockClear();
  submit();
  expect(input()).toHaveValue(draft);
  expect(socket.emit).not.toHaveBeenCalled();
  join();
  const sends = () => socket.emit.mock.calls.filter(([type]) => type === 'chat_message');
  expect(sends()).toEqual([]);
  expect(input()).toHaveValue(draft);
  submit();
  expect(sends()).toEqual([['chat_message', { gameId: board.id, text: draft.trim() }]]);
  expect(input()).toHaveValue('');
});
