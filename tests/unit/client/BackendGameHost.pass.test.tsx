/** @jest-environment jsdom */
import { EventEmitter } from 'events';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import type { Move } from '../../../src/shared/types/game';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));

const advance = (ms: number) =>
  act(() => {
    jest.advanceTimersByTime(ms);
  });
const tick = () => advance(500);
const retry = () => screen.queryByRole('button', { name: 'Retry pass' });
const press = () => fireEvent.click(screen.getByRole('button', { name: 'Retry pass' }));

function open(boardType: 'square8' | 'hex8') {
  const game = createTestGameState({
    boardType,
    currentPlayer: 1,
    currentPhase: 'line_processing',
  });
  jest
    .mocked(useAuth)
    .mockReturnValue({ user: game.players[0] } as unknown as ReturnType<typeof useAuth>);
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    connected: true,
    disconnect: jest.fn(),
  });
  jest.mocked(io).mockReturnValueOnce(socket as unknown as ReturnType<typeof io>);
  const sent = jest.fn();
  socket.on('player_move', sent);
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
  const publish = (player = 1, id = 'pass', moveHistory: Move[] = []) =>
    act(() => {
      const pass = { id, type: 'no_line_action', player, to: { x: 0, y: 0 } } as Move;
      socket.emit('game_state', {
        type: 'game_update',
        data: {
          gameId: game.id,
          gameState: {
            ...game,
            currentPlayer: player,
            moveHistory,
            board: serializeBoardState(game.board),
          },
          validMoves: [pass],
        },
        timestamp: new Date(0).toISOString(),
      });
    });
  const refuse = (event = 'player_move') =>
    act(() => {
      socket.emit('error', { type: 'error', code: 'MOVE_REJECTED', event, message: 'Try again' });
    });
  publish();
  return { socket, sent, publish, refuse, game };
}

beforeEach(() => {
  jest.useFakeTimers();
  jest.mocked(io).mockReset();
});
afterEach(() => {
  jest.useRealTimers();
});

describe.each(['square8', 'hex8'] as const)('%s automatic pass', (boardType) => {
  it('offers an explicit retry when the server refused the only move', () => {
    const { sent, publish, refuse } = open(boardType);
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    refuse('chat_message');
    expect(retry()).toBeNull();
    refuse();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeEnabled();
    expect(screen.queryByText('Play continues automatically.')).toBeNull();
    press();
    expect(sent).toHaveBeenCalledTimes(2);
    expect(sent.mock.calls[1]).toEqual(sent.mock.calls[0]);
    expect(retry()).toBeNull();
    refuse();
    expect(retry()).toBeEnabled();
    publish(2);
    tick();
    expect(retry()).toBeNull();
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('recovers a pass that never left without silently trying it again', () => {
    const { sent, socket } = open(boardType);
    socket.connected = false;
    tick();
    expect(sent).not.toHaveBeenCalled();
    socket.connected = true;
    tick();
    expect(sent).not.toHaveBeenCalled();
    expect(retry()).toBeEnabled();
    press();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeNull();
  });

  it('waits for a fresh board and a press after an interrupted pass', () => {
    const { socket, sent, publish } = open(boardType);
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
    });
    expect(retry()).toBeNull();
    act(() => {
      socket.connected = true;
      socket.emit('connect');
    });
    expect(retry()).toBeNull();
    publish();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeEnabled();
    press();
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it.each([false, true])('requires a press after ten silent seconds (refresh %s)', (refresh) => {
    const { sent, publish } = open(boardType);
    advance(150);
    expect(sent).toHaveBeenCalledTimes(1);
    advance(5_000);
    if (refresh) publish(1, 'replacement');
    advance(4_999);
    expect(retry()).toBeNull();
    advance(1);
    expect(retry()).toBeEnabled();
    advance(30_000);
    expect(sent).toHaveBeenCalledTimes(1);
    press();
    expect(sent).toHaveBeenCalledTimes(2);
    expect(retry()).toBeNull();
    advance(10_000);
    expect(retry()).toBeEnabled();
    publish(2);
    expect(retry()).toBeNull();
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('does not expire a later pass at the previous deadline', () => {
    const { sent, publish } = open(boardType);
    advance(8_000);
    publish(1, 'next', [{ type: 'no_line_action', player: 1 } as Move]);
    advance(3_000);
    expect(sent).toHaveBeenCalledTimes(2);
    expect(retry()).toBeNull();
    advance(10_000);
    expect(retry()).toBeEnabled();
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('waits for a server question to close before counting the timeout', () => {
    const { socket, sent, game } = open(boardType);
    tick();
    act(() => {
      socket.emit('player_choice_required', {
        gameId: game.id,
        id: 'lines',
        type: 'line_order',
        prompt: 'Choose a line',
        playerNumber: 1,
        options: ['row', 'column'].map((lineId) => ({
          lineId,
          moveId: 'line-' + lineId,
          markerPositions: [1, 2, 3, 4].map((i) =>
            lineId === 'row' ? { x: i, y: 2 } : { x: 2, y: i }
          ),
        })),
        timeoutMs: 30_000,
      });
    });
    advance(12_000);
    act(() => {
      socket.emit('player_choice_canceled', 'lines');
    });
    expect(retry()).toBeNull();
    advance(10_000);
    expect(retry()).toBeEnabled();
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it('keeps waiting for an unacknowledged pass', () => {
    const { sent, publish } = open(boardType);
    tick();
    publish();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeNull();
  });
});
