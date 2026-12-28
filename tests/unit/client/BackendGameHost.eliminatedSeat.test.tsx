import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { useGame } from '../../../src/client/contexts/GameContext';
import { useBackendGameStatus } from '../../../src/client/hooks/useBackendGameStatus';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { gameApi } from '../../../src/client/services/api';
import { addMarker, addStack, createTestGameState } from '../../utils/fixtures';

jest.mock('../../../src/client/contexts/GameContext', () => ({ useGame: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));

afterEach(() => {
  jest.restoreAllMocks();
});

const boardSession = new AbortController().signal;

function room(numPlayers: number, material: 'gone' | 'buried' | 'hand' | 'stack') {
  const state = createTestGameState({ numPlayers, currentPlayer: 2 });
  const viewer = state.players[0];
  viewer.ringsInHand = material === 'hand' ? 1 : 0;
  addMarker(state.board, { x: 0, y: 1 }, 1);
  if (material === 'stack') addStack(state.board, { x: 1, y: 2 }, 1);
  if (material === 'buried') {
    state.board.stacks.set('2,3', {
      position: { x: 2, y: 3 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });
  }
  return state;
}

function showRoom(gameState: ReturnType<typeof room>) {
  jest.mocked(useAuth).mockReturnValue({
    user: gameState.players[0],
  } as unknown as ReturnType<typeof useAuth>);
  jest.mocked(useGame).mockReturnValue({
    gameId: gameState.id,
    gameState,
    validMoves: [],
    connectionStatus: 'connected',
    boardSession,
    connectToGame: jest.fn().mockResolvedValue(undefined),
    disconnect: jest.fn(),
    submitMove: jest.fn(),
    sendChatMessage: jest.fn(),
    chatMessages: [],
    disconnectedOpponents: [],
  } as unknown as ReturnType<typeof useGame>);
  return (
    <MemoryRouter>
      <Routes>
        <Route path="/" element={<BackendGameHost gameId={gameState.id} />} />
        <Route path="/lobby" element={<p>Test lobby</p>} />
      </Routes>
    </MemoryRouter>
  );
}

describe.each([3, 4])('watching a continuing %i-seat game after elimination', (seats) => {
  it('removes the action and ignores R even with a marker left', () => {
    render(showRoom(room(seats, 'gone')));
    fireEvent.keyDown(document.body, { key: 'r' });
    expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
    expect(screen.queryByTestId('resign-button')).not.toBeInTheDocument();
  });

  it('drops the open confirmation when the last buried ring disappears', () => {
    const { rerender } = render(showRoom(room(seats, 'buried')));
    fireEvent.click(screen.getByTestId('resign-button'));
    expect(screen.getByTestId('resign-confirm-button')).toBeEnabled();
    rerender(showRoom(room(seats, 'gone')));
    expect(screen.getByTestId('board-view')).toBeInTheDocument();
    expect(screen.queryByText('Watching')).not.toBeInTheDocument();
    expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
    expect(screen.queryByTestId('resign-button')).not.toBeInTheDocument();
  });

  it('offers a way back to the lobby without asking to resign after the final ring', () => {
    const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
    const { rerender } = render(showRoom(room(seats, 'buried')));
    expect(screen.queryByRole('button', { name: 'Back to lobby' })).not.toBeInTheDocument();
    rerender(showRoom(room(seats, 'gone')));
    fireEvent.click(screen.getByRole('button', { name: 'Back to lobby' }));
    expect(screen.getByText('Test lobby')).toBeInTheDocument();
    expect(leave).not.toHaveBeenCalled();
  });

  it('rejects a retained callback as well as a new attempt after elimination', async () => {
    const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
    const { result, rerender } = renderHook(
      (state: ReturnType<typeof room>) =>
        useBackendGameStatus({
          boardSession,
          gameId: state.id,
          routeGameId: state.id,
          viewerId: state.players[0].id,
          gameState: state,
          victoryState: null,
          weirdStateType: 'none',
          weirdStateFirstSeenAt: null,
          weirdStateResignReported: new Set(),
          markWeirdStateResignReported: jest.fn(),
        }),
      { initialProps: room(seats, 'buried') }
    );
    const stale = result.current.handleResign;
    rerender(room(seats, 'gone'));
    await act(async () => {
      await stale();
      await result.current.handleResign();
    });
    expect(leave).not.toHaveBeenCalled();
  });
});

it.each([
  [2, 'hand'],
  [3, 'hand'],
  [3, 'stack'],
  [4, 'buried'],
] as const)(
  'allows one off-turn resignation with a remaining ring in a %i-seat game (%s)',
  async (seats, material) => {
    const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
    const state = room(seats, material);
    render(showRoom(state));
    fireEvent.keyDown(document.body, { key: 'R' });
    await act(async () => {
      fireEvent.click(screen.getByTestId('resign-confirm-button'));
    });
    expect(leave).toHaveBeenCalledTimes(1);
    expect(leave).toHaveBeenCalledWith(state.id, 'active', state.players[0].id);
  }
);
