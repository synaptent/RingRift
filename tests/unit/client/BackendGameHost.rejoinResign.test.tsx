import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { useBackendGameStatus } from '../../../src/client/hooks/useBackendGameStatus';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { gameApi } from '../../../src/client/services/api';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));

afterEach(() => {
  jest.restoreAllMocks();
});

function openRoom(numPlayers: number) {
  const state = createTestGameState({ numPlayers, currentPlayer: 2 });
  jest
    .mocked(useAuth)
    .mockReturnValue({ user: state.players[0] } as unknown as ReturnType<typeof useAuth>);
  const listeners = new Map<string, Array<(payload: unknown) => void>>();
  const emit = jest.fn();
  jest.mocked(io).mockReturnValue({
    io: { on: jest.fn(), off: jest.fn() },
    disconnect: jest.fn(),
    emit,
    on: (name: string, handler: (payload: unknown) => void) =>
      listeners.set(name, [...(listeners.get(name) ?? []), handler]),
  } as unknown as ReturnType<typeof io>);
  const deliver = (name: string, payload?: unknown) =>
    listeners.get(name)?.forEach((handle) => handle(payload));
  const snapshot = (board = state) =>
    deliver('game_state', { data: { gameId: board.id, gameState: board, validMoves: [] } });
  const reconnect = () => {
    deliver('disconnect', 'transport close');
    deliver('connect');
  };
  render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={state.id} />
      </GameProvider>
    </MemoryRouter>
  );
  act(() => {
    deliver('connect');
    snapshot();
  });
  expect(screen.getByTestId('resign-button')).toBeEnabled();
  return { state, snapshot, reconnect, emit };
}

it.each([2, 3, 4])('waits for the matching %i-seat board before enabling resignation', (seats) => {
  const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
  const { state, snapshot, reconnect, emit } = openRoom(seats);
  act(reconnect);
  expect(emit).toHaveBeenLastCalledWith('join_game', { gameId: state.id });
  act(() => snapshot({ ...state, id: 'other-room' }));
  expect(screen.queryByRole('button', { name: 'Back to lobby' })).not.toBeInTheDocument();
  expect(screen.getByTestId('board-view')).toBeInTheDocument();
  fireEvent.keyDown(document.body, { key: 'r' });
  const stale = screen.queryByTestId('resign-confirm-button');
  if (stale) fireEvent.click(stale);
  expect(leave).not.toHaveBeenCalled();
  expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
  expect(screen.queryByTestId('resign-button')).not.toBeInTheDocument();
  act(() => snapshot());
  fireEvent.click(screen.getByTestId('resign-button'));
  act(() => snapshot());
  fireEvent.click(screen.getByTestId('resign-confirm-button'));
  expect(leave).toHaveBeenCalledTimes(1);
  expect(leave).toHaveBeenCalledWith(state.id, 'active', state.players[0].id);
});

it('retires an open confirmation even across a batched reconnect and new snapshot', () => {
  const { reconnect, snapshot } = openRoom(3);
  fireEvent.click(screen.getByTestId('resign-button'));
  expect(screen.getByTestId('resign-confirm-button')).toBeEnabled();
  act(() => {
    reconnect();
    snapshot();
  });
  expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
  expect(screen.getByTestId('resign-button')).toBeEnabled();
});

it('can cancel and deliberately reopen resignation from the top bar after a matching snapshot', () => {
  const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
  const { snapshot, reconnect } = openRoom(3);
  act(reconnect);
  act(() => snapshot());
  fireEvent.keyDown(document.body, { key: 'r' });
  expect(screen.getByText('Resign this game?')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Keep playing' }));
  expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
  expect(leave).not.toHaveBeenCalled();
  fireEvent.click(screen.getByTestId('resign-button'));
  fireEvent.click(screen.getByTestId('resign-confirm-button'));
  expect(leave).toHaveBeenCalledTimes(1);
});

it('keeps watching if the refreshed board has eliminated the viewer', () => {
  const { state, reconnect, snapshot } = openRoom(4);
  act(reconnect);
  state.players[0].ringsInHand = 0;
  act(() => snapshot());
  expect(screen.getByTestId('board-view')).toBeInTheDocument();
  expect(screen.queryByTestId('resign-button')).not.toBeInTheDocument();
});

function status() {
  const board = createTestGameState({ currentPlayer: 2 });
  const controller = new AbortController();
  const hook = renderHook(
    (boardSession: AbortSignal | null) =>
      useBackendGameStatus({
        boardSession,
        gameState: board,
        gameId: board.id,
        routeGameId: board.id,
        viewerId: board.players[0].id,
        victoryState: null,
        weirdStateType: 'none',
        weirdStateFirstSeenAt: null,
        weirdStateResignReported: new Set(),
        markWeirdStateResignReported: jest.fn(),
      }),
    { initialProps: controller.signal as AbortSignal | null }
  );
  return { ...hook, controller };
}

it('refuses both retained and current callbacks while the new board is outstanding', async () => {
  const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
  const { result, rerender, controller } = status();
  const before = result.current;
  controller.abort();
  await act(async () => {
    await before.handleResign();
  });
  rerender(null);
  await act(async () => {
    await result.current.handleResign();
  });
  rerender(new AbortController().signal);
  await act(async () => {
    before.setIsResignConfirmOpen(true);
    await before.handleResign();
  });
  expect(leave).not.toHaveBeenCalled();
  expect(result.current.isResignConfirmOpen).toBe(false);
});

it('keeps one pending request locked across reconnect and allows retry after failure', async () => {
  let reject!: (err: Error) => void;
  const pending = new Promise<void>((_, fail) => {
    reject = fail;
  });
  const leave = jest
    .spyOn(gameApi, 'leaveGame')
    .mockReturnValueOnce(pending)
    .mockResolvedValue(undefined);
  const { result, rerender, controller } = status();
  act(() => {
    void result.current.handleResign();
  });
  controller.abort();
  rerender(null);
  rerender(new AbortController().signal);
  await act(async () => {
    await result.current.handleResign();
  });
  expect(leave).toHaveBeenCalledTimes(1);
  await act(async () => {
    reject(new Error('Not submitted'));
  });
  expect(result.current.isResigning).toBe(false);
  await act(async () => {
    await result.current.handleResign();
  });
  expect(leave).toHaveBeenCalledTimes(2);
});

it('keeps the successful leave locked until the result arrives even after a reconnect', async () => {
  let finish!: () => void;
  const pending = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const leave = jest.spyOn(gameApi, 'leaveGame').mockReturnValue(pending);
  const { result, rerender, controller } = status();
  act(() => {
    void result.current.handleResign();
  });
  controller.abort();
  rerender(null);
  rerender(new AbortController().signal);
  await act(async () => {
    finish();
  });
  await act(async () => {
    await result.current.handleResign();
  });
  expect(leave).toHaveBeenCalledTimes(1);
  expect(result.current.isResigning).toBe(true);
});

it.each([3, 4])(
  'keeps an accepted departure locked while %i seats wait for the next turn',
  async (seats) => {
    const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
    const { state, reconnect, snapshot } = openRoom(seats);
    state.rulesOptions = { departureProtocol: 'play-on-v1' };
    act(() => snapshot());
    fireEvent.click(screen.getByTestId('resign-button'));
    await act(async () => {
      fireEvent.click(screen.getByTestId('resign-confirm-button'));
    });
    expect(leave).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId('resign-button')).not.toBeInTheDocument();
    // The server has accepted the request. The snapshot still has our rings.
    act(() => {
      reconnect();
      snapshot();
    });
    fireEvent.keyDown(document.body, { key: 'r' });
    expect(screen.getByTestId('board-view')).toBeInTheDocument();
    expect(screen.queryByTestId('resign-button')).not.toBeInTheDocument();
    expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
    expect(leave).toHaveBeenCalledTimes(1);
  }
);
