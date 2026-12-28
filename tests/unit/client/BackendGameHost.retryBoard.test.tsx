/** @jest-environment jsdom */

import { EventEmitter } from 'events';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { gameApi } from '../../../src/client/services/api';
import * as gameReview from '../../../src/client/services/gameReview';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import type { LineOrderChoice } from '../../../src/shared/types/game';
import { addMarker, createTestGameState } from '../../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));

function nextSocket() {
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    connected: true,
    disconnect: jest.fn(),
  });
  const join = jest.fn();
  socket.on('join_game', join);
  jest.mocked(io).mockReturnValueOnce(socket as unknown as ReturnType<typeof io>);
  return { socket, join };
}

function openReturningGame(beforeDisconnect?: () => void) {
  const game = createTestGameState({ numPlayers: 3, currentPlayer: 2 });
  jest
    .mocked(useAuth)
    .mockReturnValue({ user: game.players[0] } as unknown as ReturnType<typeof useAuth>);
  const { socket, join } = nextSocket();
  const snapshot = (target: EventEmitter) =>
    act(() => {
      target.emit('game_state', {
        type: 'game_update',
        data: {
          gameId: game.id,
          gameState: { ...game, board: serializeBoardState(game.board) },
          validMoves: [],
        },
        timestamp: new Date().toISOString(),
      });
    });
  render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={game.id} />
      </GameProvider>
    </MemoryRouter>
  );
  act(() => {
    socket.emit('connect');
  });
  snapshot(socket);
  expect(screen.getByTestId('board-view')).toBeVisible();
  beforeDisconnect?.();
  act(() => {
    socket.connected = false;
    socket.emit('disconnect', 'transport close');
    socket.io.emit('reconnect_attempt', 1);
    socket.connected = true;
    socket.emit('connect');
  });
  expect(join).toHaveBeenCalledTimes(2);
  return { gameId: game.id, game, socket, join, snapshot };
}

function retryButton() {
  const banner = screen
    .getAllByRole('status')
    .find((status) => within(status).queryByRole('button', { name: 'Lobby' }));
  if (!banner) throw new Error('Missing connection banner on the retained board');
  return within(banner).getByRole('button', { name: 'Retry' });
}

beforeEach(() => {
  jest.useFakeTimers();
  jest.mocked(io).mockReset();
});
afterEach(() => {
  jest.restoreAllMocks();
  jest.useRealTimers();
});

it('keeps the visible board and enables Retry only after the returning room times out', () => {
  const { gameId, join, snapshot } = openReturningGame();
  expect(retryButton()).toBeDisabled();
  act(() => {
    jest.advanceTimersByTime(9999);
  });
  expect(retryButton()).toBeDisabled();
  act(() => {
    jest.advanceTimersByTime(1);
  });
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(retryButton()).toBeEnabled();
  expect(join).toHaveBeenCalledTimes(2);
  expect(io).toHaveBeenCalledTimes(1);

  const retry = nextSocket();
  fireEvent.click(retryButton());
  expect(io).toHaveBeenCalledTimes(2);
  act(() => {
    retry.socket.emit('connect');
  });
  expect(retry.join).toHaveBeenCalledTimes(1);
  expect(retry.join).toHaveBeenCalledWith({ gameId });
  expect(retryButton()).toBeDisabled();
  snapshot(retry.socket);
  expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  expect(screen.getByTestId('board-view')).toBeVisible();
});

it('removes the retry banner on a timely snapshot and never creates a replacement socket', () => {
  const { socket, join, snapshot } = openReturningGame();
  expect(retryButton()).toBeDisabled();
  act(() => {
    jest.advanceTimersByTime(9000);
  });
  snapshot(socket);
  act(() => {
    jest.advanceTimersByTime(1100);
  });
  expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(join).toHaveBeenCalledTimes(2);
  expect(io).toHaveBeenCalledTimes(1);
});

it('requires fresh resignation intent after retrying a stalled three-seat return', () => {
  const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
  const { gameId, game, snapshot } = openReturningGame(() => {
    fireEvent.click(screen.getByTestId('resign-button'));
    expect(screen.getByTestId('resign-confirm-button')).toBeEnabled();
  });

  act(() => {
    jest.advanceTimersByTime(10_000);
  });
  const replacement = nextSocket();
  fireEvent.click(retryButton());
  act(() => {
    replacement.socket.emit('connect');
  });
  expect(replacement.join).toHaveBeenCalledTimes(1);
  expect(replacement.join).toHaveBeenCalledWith({ gameId });
  expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
  fireEvent.keyDown(document.body, { key: 'r' });
  expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();

  snapshot(replacement.socket);
  expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
  expect(leave).not.toHaveBeenCalled();
  fireEvent.click(screen.getByTestId('resign-button'));
  fireEvent.click(screen.getByTestId('resign-confirm-button'));
  expect(leave).toHaveBeenCalledTimes(1);
  expect(leave).toHaveBeenCalledWith(gameId, 'active', game.players[0].id);
});

it('answers a refreshed line prompt only on the replacement socket after Retry', () => {
  const { gameId, socket } = openReturningGame();
  const oldReply = jest.fn();
  socket.on('player_choice_response', oldReply);
  act(() => {
    jest.advanceTimersByTime(10_000);
  });
  const replacement = nextSocket();
  const reply = jest.fn();
  replacement.socket.on('player_choice_response', reply);
  fireEvent.click(retryButton());
  act(() => {
    replacement.socket.emit('connect');
  });
  expect(replacement.join).toHaveBeenCalledWith({ gameId });

  const state = createTestGameState({
    id: gameId,
    numPlayers: 3,
    currentPlayer: 1,
    currentPhase: 'line_processing',
  });
  const options = ['row', 'column'].map((lineId) => {
    const markerPositions = [1, 2, 3].map((i) =>
      lineId === 'row' ? { x: i, y: 2 } : { x: 2, y: i }
    );
    for (const pos of markerPositions) addMarker(state.board, pos, 1);
    return { lineId, moveId: 'line-' + lineId, markerPositions };
  });
  function resume(timeoutMs: number) {
    replacement.socket.emit('game_state', {
      type: 'game_update',
      data: {
        gameId,
        gameState: { ...state, board: serializeBoardState(state.board) },
        validMoves: [],
      },
      timestamp: new Date().toISOString(),
    });
    replacement.socket.emit('player_choice_required', {
      gameId,
      id: 'lines',
      type: 'line_order',
      prompt: 'Choose a line',
      playerNumber: 1,
      options,
      timeoutMs,
    } satisfies LineOrderChoice);
  }

  act(() => resume(5000));
  const [oldButton] = screen.getAllByRole('option');
  act(() => {
    // A fresh snapshot can arrive before the previous button leaves the screen.
    resume(1500);
    oldButton.click();
  });
  expect(reply).not.toHaveBeenCalled();
  const [first, second] = screen.getAllByRole('option');
  expect(first).toBeEnabled();
  expect(first).toHaveFocus();
  expect(second).toBeEnabled();
  fireEvent.click(second);
  expect(reply.mock.calls).toEqual([
    [{ choiceId: 'lines', choiceType: 'line_order', playerNumber: 1, selectedOption: options[1] }],
  ]);
  expect(oldReply).not.toHaveBeenCalled();
  expect(screen.queryByRole('option')).not.toBeInTheDocument();
});

function reviewRoom() {
  const { gameId, socket } = openReturningGame();
  const game = createTestGameState({ id: gameId, numPlayers: 3, currentPlayer: 2 });
  const move = {
    id: 'first',
    type: 'place_ring',
    player: 1,
    to: { x: 3, y: 3 },
    placementCount: 1,
    moveNumber: 1,
    timestamp: new Date(),
    thinkTime: 0,
  } as const;
  const timestamp = new Date().toISOString();
  const position = (
    gameStatus: 'active' | 'paused' | 'completed' | 'abandoned' | 'finished',
    winner?: number
  ) =>
    act(() => {
      const gameState = {
        ...game,
        gameStatus,
        winner,
        moveHistory: [move],
        board: serializeBoardState(game.board),
      };
      socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
    });
  const outcome = (
    winner: number | undefined,
    reason: 'timeout' | 'draw' | 'abandonment' = 'timeout'
  ) =>
    act(() => {
      const finalScore = { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} };
      const gameResult = { ...(winner !== undefined && { winner }), reason, finalScore };
      socket.emit('game_over', { type: 'game_over', data: { gameId, gameResult }, timestamp });
    });
  const read = jest.spyOn(gameReview, 'loadOnlineReview').mockResolvedValue({
    moves: [move],
    boardAt: () => game.board,
  });
  return { position, outcome, read };
}

it.each([
  ['active', 'completed'],
  ['paused', 'abandoned'],
  ['active', 'finished'],
] as const)('waits for the final board before review (%s to %s)', async (live, end) => {
  const { position, outcome, read } = reviewRoom();
  position(live);
  outcome(2);
  // Hosted playback can finish showing the last action before the result opens.
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  expect(within(dialog).queryByRole('button', { name: 'Review game' })).toBeNull();
  position(end);
  expect(within(dialog).getByRole('button', { name: 'Review game' })).toBeEnabled();
  expect(read).not.toHaveBeenCalled();
});

it.each([
  ['completed', 'draw', undefined],
  ['abandoned', 'abandonment', undefined],
  ['abandoned', 'abandonment', 3],
] as const)(
  'reviews the announced %s result (%s, winner %s) even after a stale board',
  async (end, reason, winner) => {
    const { position, outcome, read } = reviewRoom();
    position(end, 2);
    outcome(winner, reason);
    fireEvent.click(await screen.findByRole('button', { name: 'Review game' }, { timeout: 5000 }));
    await screen.findByRole('button', { name: 'Step forward' });
    expect(read).toHaveBeenCalledTimes(1);
    expect(read.mock.calls[0]?.[0].winner).toBe(winner);
    expect(read.mock.calls[0]?.[2]).toBe(reason);
  }
);

it('uses the corrected outcome only on explicit review retry without resetting a running review', async () => {
  const { position, outcome, read } = reviewRoom();
  position('completed');
  outcome(2);
  read.mockRejectedValueOnce(new Error('The recorded winner differs from the game result.'));
  fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
  expect(await screen.findByText(/recorded winner differs/i)).toBeVisible();
  expect(read.mock.calls[0]?.[0].winner).toBe(2);
  outcome(3);
  expect(read).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  expect(read.mock.calls[1]?.[0].winner).toBe(3);
  expect(read.mock.calls[0]?.[1]?.aborted).toBe(true);
  expect(read.mock.calls[1]?.[1]?.aborted).toBe(false);
  await screen.findByRole('button', { name: 'Step forward' });
  fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
  position('completed');
  expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
  expect(read).toHaveBeenCalledTimes(2);
});

function writeDraft() {
  fireEvent.change(screen.getByLabelText('Chat message'), { target: { value: 'not sent yet' } });
}

it('keeps an unsent chat draft when Retry restores a stalled room', () => {
  const { snapshot } = openReturningGame(writeDraft);
  act(() => {
    jest.advanceTimersByTime(10_000);
  });
  const replacement = nextSocket();
  fireEvent.click(retryButton());
  act(() => {
    replacement.socket.emit('connect');
  });
  snapshot(replacement.socket);
  expect(screen.getByLabelText('Chat message')).toHaveValue('not sent yet');
});

it('replaces the last board with recovery actions when the server withdraws room access', () => {
  const { socket, snapshot, gameId } = openReturningGame(writeDraft);
  expect(screen.getByLabelText('Chat message')).toHaveValue('not sent yet');
  act(() => {
    socket.emit('error', {
      type: 'error',
      event: 'join_game',
      code: 'ACCESS_DENIED',
      message: 'You are not allowed to join this game',
    });
  });
  expect(screen.queryByTestId('board-view')).toBeNull();
  expect(screen.getByText('You are not allowed to join this game')).toBeVisible();
  expect(screen.getByRole('button', { name: 'Lobby' })).toBeEnabled();
  expect(screen.queryByLabelText('Chat message')).toBeNull();
  const next = nextSocket();
  const sent = jest.fn();
  next.socket.on('chat_message', sent);
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  act(() => {
    next.socket.emit('connect');
  });
  expect(next.join.mock.calls).toEqual([[{ gameId }]]);
  expect(screen.queryByTestId('board-view')).toBeNull();
  snapshot(next.socket);
  expect(screen.getByTestId('board-view')).toBeVisible();
  const input = screen.getByLabelText('Chat message');
  expect(input).toHaveValue('');
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  expect(sent).not.toHaveBeenCalled();
  fireEvent.change(input, { target: { value: 'new message' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  expect(sent.mock.calls).toEqual([[{ gameId, text: 'new message' }]]);
});

it('keeps chat editable until the server confirms the room after a reconnect', () => {
  const { socket, snapshot, gameId } = openReturningGame(writeDraft);
  const sent = jest.fn();
  socket.on('chat_message', sent);
  const send = () => fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  send();
  expect(sent).not.toHaveBeenCalled();
  expect(screen.getByLabelText('Chat message')).toHaveValue('not sent yet');
  act(() => {
    jest.advanceTimersByTime(10_000);
  });
  send();
  expect(sent).not.toHaveBeenCalled();
  expect(screen.getByLabelText('Chat message')).toHaveValue('not sent yet');
  snapshot(socket);
  expect(sent).not.toHaveBeenCalled();
  send();
  expect(sent.mock.calls).toEqual([[{ gameId, text: 'not sent yet' }]]);
  expect(screen.getByLabelText('Chat message')).toHaveValue('');
});
