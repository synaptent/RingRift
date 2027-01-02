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
let mockGuestRoom = false;
let mockViewer = 'first';
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: mockViewer, rating: 1400 } }),
}));
const mockRefresh = jest.fn();
const mockRemove = jest.fn();
jest.mock('../../src/client/hooks/useLobbyGames', () => ({
  useLobbyGames: () => ({
    activeGames: [],
    checkingSeatIds: new Set<string>(),
    availableGames: [
      {
        id: 'room',
        inviteCode: 'abc123',
        status: 'waiting',
        boardType: 'square8',
        maxPlayers: 2,
        isRated: false,
        timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
        player1: { id: 'host', username: 'Host' },
        createdAt: '2026-12-01T00:00:00Z',
      },
      ...(mockGuestRoom
        ? [
            {
              id: 'guest-room',
              boardType: 'square8',
              status: 'waiting',
              maxPlayers: 3,
              isRated: false,
              timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
              player1: { id: 'other', username: 'Other' },
              player2: { id: 'host', username: 'Host' },
              createdAt: '2026-12-01T01:00:00Z',
            },
          ]
        : []),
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

function defer(request: jest.Mock, reply?: { id: string }) {
  let succeed!: () => void;
  let fail!: (error: Error) => void;
  request.mockReturnValueOnce(
    new Promise<typeof reply>((resolve, reject) => {
      succeed = () => resolve(reply);
      fail = reject;
    })
  );
  return { succeed, fail };
}

describe('lobby navigation after a delayed reply', () => {
  beforeEach(() => {
    mockViewer = 'first';
    jest.resetAllMocks();
    mockGuestRoom = false;
  });

  const join = () => fireEvent.click(screen.getByRole('button', { name: 'Join Game' }));

  it('keeps the chosen page open if Join finishes after leaving the lobby', async () => {
    const reply = defer(gameApi.joinGame as jest.Mock, { id: 'room' });
    render(app());
    join();
    expect(gameApi.joinGame).toHaveBeenCalledWith('room', 'first');
    fireEvent.click(screen.getByRole('link', { name: 'Read rules' }));
    expect(screen.getByText('Rules screen')).toBeVisible();
    await act(async () => reply.succeed());
    expect(screen.getByText('Rules screen')).toBeVisible();
    expect(gameApi.leaveGame).not.toHaveBeenCalled();
  });

  it('keeps a join through a profile refresh for the same account', async () => {
    const reply = defer(gameApi.joinGame as jest.Mock, { id: 'room' });
    const view = render(app());
    join();
    view.rerender(app());
    await act(async () => reply.succeed());
    expect(screen.getByText('Game screen')).toBeVisible();
  });

  it('lets a new player join the same room without inheriting a stale failure', async () => {
    const first = defer(gameApi.joinGame as jest.Mock, { id: 'room' });
    const second = defer(gameApi.joinGame as jest.Mock, { id: 'room' });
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

  describe('waiting-room departures', () => {
    const cancel = () => screen.getByRole('button', { name: 'Cancel' });
    const invite = /copy.*invite link/i;
    const uncertain = /could not confirm.*left/i;
    const expire = async () => act(() => jest.advanceTimersByTimeAsync(30_000));

    beforeEach(() => {
      jest.useFakeTimers();
      mockViewer = 'host';
      localStorage.setItem(
        'token',
        'header.' + btoa(JSON.stringify({ userId: mockViewer })) + '.sig'
      );
    });
    afterEach(() => {
      localStorage.removeItem('token');
      jest.restoreAllMocks();
      jest.useRealTimers();
    });

    it('retires only the departing room’s controls and guards a same-render double click', async () => {
      const first = defer(gameApi.leaveGame as jest.Mock);
      const second = defer(gameApi.leaveGame as jest.Mock);
      mockGuestRoom = true;
      render(app());
      expect(screen.getByRole('button', { name: invite })).toBeEnabled();
      const button = cancel();
      act(() => {
        button.click();
        button.click();
      });
      expect(gameApi.leaveGame).toHaveBeenCalledTimes(1);
      expect(screen.getByText('Leaving game…')).toBeVisible();
      expect(screen.queryByRole('button', { name: invite })).toBeNull();
      expect(screen.getByRole('button', { name: 'Return to game' })).toBeEnabled();
      fireEvent.click(screen.getByRole('button', { name: 'Leave game' }));
      expect(gameApi.leaveGame).toHaveBeenLastCalledWith('guest-room', 'waiting', 'host');
      expect(screen.getAllByText('Leaving game…')).toHaveLength(2);
      await act(async () => second.succeed());
      expect(mockRemove).toHaveBeenCalledWith('guest-room');
      expect(screen.getByText('Leaving game…')).toBeVisible();
      await act(async () => first.fail(new Error('Already started')));
      expect(screen.getByText('Already started')).toBeVisible();
      expect(cancel()).toBeEnabled();
      expect(mockRefresh).toHaveBeenCalledTimes(1);
      await expire();
      expect(mockRefresh).toHaveBeenCalledTimes(1);
    });

    it('refreshes on timeout and late success without removing a seat that may have been reclaimed', async () => {
      const late = defer(gameApi.leaveGame as jest.Mock);
      render(app());
      fireEvent.click(cancel());
      await expire();
      expect(mockRefresh).toHaveBeenCalledTimes(1);
      expect(screen.getByText(uncertain)).toBeVisible();
      expect(gameApi.leaveGame).toHaveBeenCalledTimes(1);
      expect(cancel()).toBeEnabled();
      await act(async () => late.succeed());
      expect(mockRefresh).toHaveBeenCalledTimes(2);
      expect(screen.queryByText(uncertain)).toBeNull();
      expect(mockRemove).not.toHaveBeenCalled();
    });

    it.each(['success', 'failure'])(
      'ignores a late %s when a newer action failed',
      async (outcome) => {
        const late = defer(gameApi.leaveGame as jest.Mock);
        const retry = defer(gameApi.leaveGame as jest.Mock);
        render(app());
        fireEvent.click(cancel());
        await expire();
        fireEvent.click(cancel());
        expect(gameApi.leaveGame).toHaveBeenCalledTimes(2);
        await act(async () => retry.fail(new Error('Check room')));
        await act(async () =>
          outcome === 'success' ? late.succeed() : late.fail(new Error('Old failure'))
        );
        expect(screen.getByText('Check room')).toBeVisible();
        expect(mockRemove).not.toHaveBeenCalled();
      }
    );

    it('clears the deadline and discards a late departure on account change', async () => {
      const late = defer(gameApi.leaveGame as jest.Mock);
      const view = render(app());
      const start = jest.spyOn(global, 'setTimeout');
      const stop = jest.spyOn(global, 'clearTimeout');
      fireEvent.click(cancel());
      const deadline = start.mock.calls.findIndex(([, ms]) => ms === 30_000);
      expect(deadline).toBeGreaterThanOrEqual(0);
      mockViewer = 'second';
      view.rerender(app());
      expect(stop).toHaveBeenCalledWith(start.mock.results[deadline].value);
      await expire();
      await act(async () => late.succeed());
      expect(mockRemove).not.toHaveBeenCalled();
      expect(mockRefresh).not.toHaveBeenCalled();
      expect(screen.queryByText(uncertain)).toBeNull();
    });
  });

  it('does not remove the next viewer’s room when an earlier cancellation finishes', async () => {
    mockViewer = 'host';
    const reply = defer(gameApi.leaveGame as jest.Mock);
    const view = render(app());
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(gameApi.leaveGame).toHaveBeenCalledWith('room', 'waiting', 'host');
    mockViewer = 'second';
    view.rerender(app());
    await act(async () => reply.succeed());
    expect(mockRemove).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
  });

  it.each([
    [/^Simple/, { level: 'simple' }],
    [/^Expert/, { level: 'expert' }],
    [/^Classic/, { classic: true }],
    [/^Skilled/, undefined],
  ])('creates the game with the rules picked as %s', async (label, choice) => {
    (gameApi.createGame as jest.Mock).mockResolvedValue({ id: 'new' });
    const { container } = render(app());
    fireEvent.click(screen.getAllByRole('button', { name: /create game/i })[0]);
    expect(screen.queryByText('Board edges')).toBeNull();
    fireEvent.click(screen.getByLabelText(label));
    await act(async () => {
      fireEvent.submit(container.querySelector('form') as HTMLFormElement);
    });
    const [payload] = (gameApi.createGame as jest.Mock).mock.calls[0];
    expect(payload.rulesChoice).toEqual(choice);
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
