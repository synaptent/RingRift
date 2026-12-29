import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { gameApi } from '../../../src/client/services/api';
import { createTestGameState, createTestMove } from '../../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));
jest.mock('../../../src/client/services/api', () => ({
  __esModule: true,
  default: { post: jest.fn().mockResolvedValue({}) },
  gameApi: { getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

beforeEach(() => {
  jest.useFakeTimers();
  jest.clearAllMocks();
});
afterEach(() => {
  jest.useRealTimers();
});

function openFinishedRoom() {
  const state = createTestGameState({
    gameStatus: 'completed',
    winner: 1,
    moveHistory: [{ ...createTestMove(2), type: 'resign' }],
  });
  jest.mocked(useAuth).mockReturnValue({
    user: state.players[0],
  } as unknown as ReturnType<typeof useAuth>);
  const handlers = new Map<string, (payload: unknown) => void>();
  jest.mocked(io).mockReturnValue({
    io: { on: jest.fn(), off: jest.fn() },
    disconnect: jest.fn(),
    emit: jest.fn(),
    on: (name: string, fn: (payload: unknown) => void) => handlers.set(name, fn),
  } as unknown as ReturnType<typeof io>);
  // The transport may stay pending after cancellation. Observe its real signals.
  const history = jest
    .mocked(gameApi.getGameHistory)
    .mockImplementation(() => new Promise(() => {}));
  const details = jest
    .mocked(gameApi.getGameDetails)
    .mockImplementation(() => new Promise(() => {}));
  const { unmount } = render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={state.id} />
      </GameProvider>
    </MemoryRouter>
  );
  function announce(reason = 'resignation') {
    act(() => {
      handlers.get('game_over')?.({
        type: 'game_over',
        data: {
          gameId: state.id,
          gameState: { ...state },
          gameResult: {
            winner: 1,
            reason,
            finalScore: { ringsEliminated: {}, ringsRemaining: {}, territorySpaces: {} },
          },
        },
      });
    });
  }
  act(() => {
    handlers.get('connect')?.(undefined);
  });
  announce();
  function start() {
    const attempt = history.mock.calls.length;
    fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
    expect(history).toHaveBeenCalledTimes(attempt + 1);
    expect(details).toHaveBeenCalledTimes(attempt + 1);
    const signal = history.mock.calls[attempt][1];
    expect(signal?.aborted).toBe(false);
    expect(details.mock.calls[attempt][1]).toBe(signal);
    return signal;
  }
  return { start, history, details, unmount, announce };
}

it('retires both reads on Back and gives a reopened review a fresh lifetime', () => {
  const { start } = openFinishedRoom();
  const first = start();
  fireEvent.click(screen.getByRole('button', { name: 'Back to result' }));
  expect(first?.aborted).toBe(true);
  expect(start()).not.toBe(first);
});

it('cancels the history and details when leaving the room', () => {
  const { start, unmount } = openFinishedRoom();
  const signal = start();
  unmount();
  expect(signal?.aborted).toBe(true);
});

it('retires the timed-out request pair before retrying', () => {
  const { start, history, details } = openFinishedRoom();
  const signal = start();
  act(() => jest.advanceTimersByTime(30_000));
  expect(screen.getByText(/Opening the game took too long/)).toBeInTheDocument();
  expect(signal?.aborted).toBe(true);
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  const fresh = history.mock.calls[1][1];
  expect(fresh).not.toBe(signal);
  expect(fresh?.aborted).toBe(false);
  expect(details.mock.calls[1][1]).toBe(fresh);
});

it('keeps the board visible on a duplicate result and offers the corrected result', () => {
  const { announce } = openFinishedRoom();
  const dismiss = () => fireEvent.click(screen.getByRole('button', { name: 'See the board' }));
  dismiss();
  expect(screen.getByRole('button', { name: 'See the result' })).toBeInTheDocument();
  announce();
  expect(screen.queryByRole('button', { name: 'See the board' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'See the result' }));
  dismiss();
  announce('timeout');
  expect(screen.getByRole('button', { name: 'See the board' })).toBeInTheDocument();
});

it('cancels both reads on a corrected reason even when the winner stays the same', () => {
  const { start, announce, history, details } = openFinishedRoom();
  const original = start();
  announce();
  expect(original?.aborted).toBe(false);
  announce('timeout');
  expect(original?.aborted).toBe(true);
  expect(history).toHaveBeenCalledTimes(1);
  expect(details).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  const fresh = history.mock.calls[1][1];
  expect(fresh?.aborted).toBe(false);
  expect(details.mock.calls[1][1]).toBe(fresh);
});
