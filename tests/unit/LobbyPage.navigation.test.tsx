import { StrictMode } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom';
import LobbyPage from '../../src/client/pages/LobbyPage';
import { gameApi } from '../../src/client/services/api';
import {
  storeDifficultyCalibrationSession,
  sendDifficultyCalibrationEvent,
} from '../../src/client/utils/difficultyCalibrationTelemetry';
import { prepareAIRequest } from '../../src/client/utils/aiOpponent';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/utils/aiOpponent', () => ({ prepareAIRequest: jest.fn() }));
jest.mock('../../src/client/utils/difficultyCalibrationTelemetry', () => ({
  storeDifficultyCalibrationSession: jest.fn(),
  sendDifficultyCalibrationEvent: jest.fn(),
}));
jest.mock('../../src/client/components/AILevelAvailability', () => ({
  AILevelAvailability: () => null,
}));
jest.mock('../../src/client/hooks/useMatchmaking', () => ({ useMatchmaking: () => ({}) }));
let mockViewer = 'first';
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: mockViewer, rating: 1400 } }),
}));
const mockRefresh = jest.fn();
const mockRemove = jest.fn();
jest.mock('../../src/client/hooks/useLobbyGames', () => ({
  useLobbyGames: () => ({
    activeGames: [],
    availableGames: [
      {
        id: 'room',
        status: 'waiting',
        boardType: 'square8',
        maxPlayers: 2,
        player1: { id: 'host', username: 'Host' },
        createdAt: '2026-12-01T00:00:00Z',
      },
    ],
    isLoadingGames: false,
    fetchAvailableGames: mockRefresh,
    removeGame: mockRemove,
  }),
}));

function app() {
  return (
    <StrictMode>
      <MemoryRouter initialEntries={['/lobby']}>
        <Link to="/help">Read rules</Link>
        <Routes>
          <Route path="/lobby" element={<LobbyPage />} />
          <Route path="/game/:id" element={<div>Game screen</div>} />
          <Route path="/help" element={<div>Rules screen</div>} />
        </Routes>
      </MemoryRouter>
    </StrictMode>
  );
}

function defer(request: jest.Mock) {
  let succeed!: () => void;
  let fail!: (error: Error) => void;
  request.mockReturnValueOnce(
    new Promise<void>((resolve, reject) => {
      succeed = resolve;
      fail = reject;
    })
  );
  return { succeed, fail };
}

describe('lobby navigation after a delayed reply', () => {
  beforeEach(() => {
    mockViewer = 'first';
    jest.resetAllMocks();
  });

  const join = () => fireEvent.click(screen.getByRole('button', { name: 'Join Game' }));

  it('keeps the chosen page open if Join finishes after leaving the lobby', async () => {
    const reply = defer(gameApi.joinGame as jest.Mock);
    render(app());
    join();
    expect(gameApi.joinGame).toHaveBeenCalledWith('room');
    fireEvent.click(screen.getByRole('link', { name: 'Read rules' }));
    expect(screen.getByText('Rules screen')).toBeVisible();
    await act(async () => reply.succeed());
    expect(screen.getByText('Rules screen')).toBeVisible();
    expect(gameApi.leaveGame).not.toHaveBeenCalled();
  });

  it('keeps a join through a profile refresh for the same account', async () => {
    const reply = defer(gameApi.joinGame as jest.Mock);
    const view = render(app());
    join();
    view.rerender(app());
    await act(async () => reply.succeed());
    expect(screen.getByText('Game screen')).toBeVisible();
  });

  it('lets a new player join the same room without inheriting a stale failure', async () => {
    const first = defer(gameApi.joinGame as jest.Mock);
    const second = defer(gameApi.joinGame as jest.Mock);
    const view = render(app());
    join();
    mockViewer = 'second';
    view.rerender(app());
    join();
    await act(async () => first.fail(new Error('Earlier join failed')));
    expect(screen.queryByText(/Earlier join failed/)).toBeNull();
    expect(mockRefresh).not.toHaveBeenCalled();
    expect(gameApi.joinGame).toHaveBeenCalledTimes(2);
    await act(async () => second.succeed());
    expect(screen.getByText('Game screen')).toBeVisible();
  });

  it('does not remove the next viewer’s room when an earlier cancellation finishes', async () => {
    mockViewer = 'host';
    const reply = defer(gameApi.leaveGame as jest.Mock);
    const view = render(app());
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(gameApi.leaveGame).toHaveBeenCalledWith('room', 'waiting');
    mockViewer = 'second';
    view.rerender(app());
    await act(async () => reply.succeed());
    expect(mockRemove).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
  });

  it('does not enroll a replacement account in an earlier calibration launch', async () => {
    let finish!: () => void;
    (gameApi.createGame as jest.Mock).mockReturnValueOnce(
      new Promise((resolve) => {
        finish = () => resolve({ id: 'earlier' });
      })
    );
    const view = render(app());
    await act(async () => {
      fireEvent.click(screen.getByTestId('guided-intro-button'));
    });
    expect(gameApi.createGame).toHaveBeenCalledTimes(1);
    mockViewer = 'second';
    view.rerender(app());
    await act(async () => finish());
    expect(storeDifficultyCalibrationSession).not.toHaveBeenCalled();
    expect(sendDifficultyCalibrationEvent).not.toHaveBeenCalled();
    expect(screen.getByTestId('guided-intro-button')).toBeEnabled();
  });

  it('discards a pending opponent choice before it can create a game for the next account', async () => {
    const check = defer(prepareAIRequest as jest.Mock);
    const view = render(app());
    fireEvent.click(screen.getByTestId('guided-intro-button'));
    expect(prepareAIRequest).toHaveBeenCalledTimes(1);
    mockViewer = 'second';
    view.rerender(app());
    await act(async () => check.succeed());
    expect(gameApi.createGame).not.toHaveBeenCalled();
    expect(screen.getByTestId('guided-intro-button')).toBeEnabled();
  });
});
