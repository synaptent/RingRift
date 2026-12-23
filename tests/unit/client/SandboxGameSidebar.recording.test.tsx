import '@testing-library/jest-dom';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import { act, fireEvent, render, screen } from '@testing-library/react';
import {
  SandboxGameSidebar,
  type SandboxGameSidebarProps,
  type SyncState,
} from '../../../src/client/components/sandbox/SandboxGameSidebar';
import { createTestGameState, createTestPlayer } from '../../utils/fixtures';
import { GameSyncService } from '../../../src/client/services/GameSyncService';

jest.mock('../../../src/client/components/ReplayPanel', () => ({ ReplayPanel: () => null }));
jest.mock('../../../src/client/components/GameEventLog', () => ({ GameEventLog: () => null }));
jest.mock('../../../src/client/components/SandboxTouchControlsPanel', () => ({
  SandboxTouchControlsPanel: () => null,
}));
jest.mock('../../../src/client/services/GameSyncService', () => ({
  GameSyncService: { triggerSync: jest.fn() },
}));
const mockConfigured = jest.fn();
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({ isConfigured: mockConfigured }),
}));

function sidebar(
  count: number,
  status: SyncState['status'] = 'idle',
  nextRetryAt: number | null = null,
  overrides: Partial<SandboxGameSidebarProps> = {}
) {
  // No board or live game is mounted.
  const props: Partial<SandboxGameSidebarProps> = {
    config: {
      boardType: 'square8',
      numPlayers: 2,
      aiDifficulties: [4, 4],
      playerTypes: ['human', 'human'],
    },
    boardTypeValue: 'square8',
    gameState: null,
    isLoggedIn: true,
    showAdvancedSidebarPanels: true,
    onAdvancedPanelsToggle: jest.fn(),
    autoSaveGames: true,
    gameSaveStatus: 'saved-local',
    overlays: {
      showMovementGrid: false,
      showValidTargets: false,
      showLineOverlays: false,
      showTerritoryOverlays: false,
    },
    pendingLocalGames: count,
    syncState: { status, nextRetryAt },
    ...overrides,
  };
  return <SandboxGameSidebar {...(props as SandboxGameSidebarProps)} />;
}

describe('mobile clock row', () => {
  const gameState = createTestGameState({
    gameStatus: 'active',
    currentPlayer: 1,
    players: [
      createTestPlayer(1, { type: 'human', timeRemaining: 70_000 }),
      createTestPlayer(2, { type: 'ai', timeRemaining: 58_000 }),
    ],
  });
  const hudViewModel = toHUDViewModel(gameState, {
    isSpectator: false,
    lastHeartbeatAt: null,
    connectionStatus: 'connected',
  });
  const timed = {
    gameState,
    hudViewModel,
    isMobile: true,
    timeControl: { type: 'rapid' as const, initialTime: 300, increment: 0 },
  };

  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it.each([true, false])(
    'shows each seat once and only counts down the human turn (signed in %s)',
    (isLoggedIn) => {
      render(sidebar(0, 'idle', null, { ...timed, isLoggedIn }));
      const human = screen.getByTitle('Player 1 (current turn)');
      expect(human).toHaveTextContent('P1: 1:10');
      act(() => {
        jest.advanceTimersByTime(1000);
      });
      expect(human).toHaveTextContent('P1: 1:09');
      expect(screen.getByTitle('Player 2')).toHaveTextContent('P2: 0:58');
    }
  );

  it('removes the live clocks when replaying or disabling clocks', () => {
    const { rerender } = render(sidebar(0, 'idle', null, timed));
    expect(screen.getByText(/P1: 1:10/)).toBeVisible();
    for (const change of [
      { isInReplayMode: true },
      { timeControl: undefined },
      {
        hudViewModel: {
          ...hudViewModel,
          players: hudViewModel.players.map((p) => {
            const seat = { ...p };
            delete seat.timeRemaining;
            return seat;
          }),
        },
      },
    ]) {
      rerender(sidebar(0, 'idle', null, { ...timed, ...change }));
      expect(screen.queryByText(/P[12]: \d+:/)).toBeNull();
    }
  });

  it('keeps one existing compact row on desktop', () => {
    render(sidebar(0, 'idle', null, { ...timed, isMobile: false }));
    expect(screen.getByText(/P1: 1:10/)).toBeVisible();
  });
});

describe('sandbox notes', () => {
  const human = createTestPlayer(1);
  const service = createTestPlayer(2, {
    type: 'ai',
    aiProfile: { difficulty: 7, mode: 'service' },
  });
  const local = createTestPlayer(3, {
    type: 'ai',
    aiProfile: { difficulty: 8, mode: 'local_heuristic' },
  });
  const notes = () => screen.getByRole('heading', { name: 'Sandbox Notes' }).parentElement;
  const guest = {
    isLoggedIn: false,
    showAdvancedSidebarPanels: false,
    gameSaveStatus: 'idle' as const,
  };
  const live = (players: (typeof human)[]) =>
    sidebar(0, 'idle', null, { ...guest, gameState: createTestGameState({ players }) });

  it('distinguishes the board, the AI service and guest recording storage', () => {
    render(live([human, service]));
    expect(notes()).toHaveTextContent('1 human seat · 1 AI');
    expect(notes()).toHaveTextContent(/may send positions to the AI service for Player 2/i);
    expect(notes()).toHaveTextContent(/Automatic guest recordings stay in this browser/i);
    expect(notes()).not.toHaveTextContent(
      /local sandbox only|entirely in-browser|local AI|no backend/i
    );
  });

  it('follows the seats when an opponent switches to local play', () => {
    const { rerender } = render(live([human, service, local]));
    expect(notes()).toHaveTextContent(/AI service for Player 2/);
    expect(notes()).toHaveTextContent(/Player 3 uses weaker local AI/);
    rerender(live([human, { ...local, playerNumber: 2, id: service.id }, local]));
    expect(notes()).toHaveTextContent(/Player 2 uses weaker local AI/);
    expect(notes()).not.toHaveTextContent(/AI service/);
  });

  it('allows for a service call on older AI seats without a mode', () => {
    render(live([human, createTestPlayer(2, { type: 'ai' })]));
    expect(notes()).toHaveTextContent(/may send positions to the AI service/);
    expect(notes()).not.toHaveTextContent(/local AI/);
  });

  it('avoids inferring a local opponent before the engine is ready', () => {
    render(
      sidebar(0, 'idle', null, {
        ...guest,
        config: {
          boardType: 'square8',
          numPlayers: 2,
          aiDifficulties: [4, 7],
          playerTypes: ['human', 'ai'],
        },
      })
    );
    expect(notes()).toHaveTextContent('1 human seat · 1 AI');
    expect(notes()).not.toHaveTextContent(/parity|fallback|entirely|local AI|local sandbox only/i);
  });

  it('explains possible server sync independently of AI seats or an upload receipt', () => {
    const { rerender } = render(sidebar(0));
    expect(notes()).toHaveTextContent('Square 8×8 · 2 human seats · 0 AI');
    expect(notes()).toHaveTextContent(/recordings may sync to the server/i);
    expect(notes()).not.toHaveTextContent(/entirely|AI service|local AI|saved to server/i);
    rerender(sidebar(1, 'offline', null, { autoSaveGames: false }));
    expect(notes()).toHaveTextContent(/recordings may sync to the server/i);
    rerender(sidebar(0, 'idle', null, { autoSaveGames: false }));
    expect(notes()).not.toHaveTextContent(/sync to the server/);
    expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
  });

  it('does not describe an active opponent or game recording during replay', () => {
    render(
      sidebar(0, 'idle', null, {
        gameState: createTestGameState({ players: [human, service] }),
        isInReplayMode: true,
      })
    );
    expect(notes()).toHaveTextContent(/replay/i);
    expect(notes()).not.toHaveTextContent(/AI service|local AI|recordings|entirely/i);
  });
});

describe('recording sync availability', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockConfigured.mockReturnValue(true);
  });

  it.each([1, 2])('shows local storage instead of a dead upload for %i recording(s)', (count) => {
    mockConfigured.mockReturnValue(false);
    render(sidebar(count));
    expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
    expect(
      screen.getByText(count === 1 ? '1 game saved on this device' : '2 games saved on this device')
    ).toBeInTheDocument();
    expect(screen.queryByText(/pending/i)).toBeNull();
    expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
  });

  it('allows manual sync when configured again and removes the row after upload', () => {
    mockConfigured.mockReturnValue(false);
    const { rerender } = render(sidebar(2));
    mockConfigured.mockReturnValue(true);
    rerender(sidebar(2));
    expect(screen.getByText('2 games pending')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Sync' }));
    expect(GameSyncService.triggerSync).toHaveBeenCalledTimes(1);
    rerender(sidebar(0));
    expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
    expect(screen.queryByText(/pending|on this device/i)).toBeNull();
  });

  it.each(['offline', 'syncing'] as const)('keeps upload disabled while %s', (status) => {
    render(sidebar(1, status));
    const button = screen.getByRole('button', { name: 'Sync' });
    expect(button).toBeDisabled();
    fireEvent.click(button);
    expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
  });

  describe('retry availability', () => {
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    describe('unknown queue', () => {
      it('allows a timed retry after a failed first read without reporting an empty queue', () => {
        const { rerender } = render(sidebar(0, 'error', Date.now() + 30_000));
        expect(screen.getByText(/pending count unavailable/i)).toBeVisible();
        expect(screen.queryByText(/0 games pending/i)).toBeNull();
        const sync = screen.getByRole('button', { name: 'Sync' });
        expect(sync).toHaveAccessibleDescription(/sync failed/i);
        expect(sync).toBeDisabled();
        act(() => {
          jest.advanceTimersByTime(29_999);
        });
        expect(sync).toBeDisabled();
        act(() => {
          jest.advanceTimersByTime(1);
        });
        expect(sync).toBeEnabled();
        expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
        fireEvent.click(sync);
        expect(GameSyncService.triggerSync).toHaveBeenCalledTimes(1);
        rerender(sidebar(0, 'idle'));
        expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
        expect(screen.queryByText(/pending count unavailable|sync failed/i)).toBeNull();
      });

      it.each(['offline', 'idle'] as const)('keeps an empty %s queue quiet', (status) => {
        render(sidebar(0, status));
        expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
        expect(screen.queryByText(/pending count unavailable|sync failed/i)).toBeNull();
      });

      it('keeps account sync feedback out of guest and unconfigured sessions', () => {
        const { rerender } = render(sidebar(0, 'error', null, { isLoggedIn: false }));
        expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
        mockConfigured.mockReturnValue(false);
        rerender(sidebar(0, 'error'));
        expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
        expect(screen.queryByText(/pending count unavailable|sync failed/i)).toBeNull();
      });

      it('retires a failed count and retry timer when the panel closes', () => {
        const deadline = Date.now() + 30_000;
        const { rerender } = render(sidebar(0, 'error', deadline));
        expect(screen.getByText(/pending count unavailable/i)).toBeVisible();
        rerender(sidebar(0, 'error', deadline, { showAdvancedSidebarPanels: false }));
        expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
        expect(jest.getTimerCount()).toBe(0);
      });
    });

    it('gives a reason and enables a manual retry at the deadline without starting an upload', () => {
      const deadline = Date.now() + 30_000;
      render(sidebar(1, 'error', deadline));
      const sync = screen.getByRole('button', { name: 'Sync' });
      expect(sync).toBeDisabled();
      expect(sync).toHaveAccessibleDescription(/sync failed/i);
      expect(screen.getByText(/sync failed/i)).toHaveTextContent(
        new Date(deadline).toLocaleTimeString()
      );
      fireEvent.click(sync);
      act(() => {
        jest.advanceTimersByTime(29_999);
      });
      expect(sync).toBeDisabled();
      act(() => {
        jest.advanceTimersByTime(1);
      });
      expect(sync).toBeEnabled();
      expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
      fireEvent.click(sync);
      expect(GameSyncService.triggerSync).toHaveBeenCalledTimes(1);
    });

    it('honors a later deadline and clears the notice when the service resets', () => {
      const { rerender } = render(sidebar(1, 'error', Date.now() + 30_000));
      const sync = screen.getByRole('button', { name: 'Sync' });
      rerender(sidebar(1, 'error', Date.now() + 60_000));
      act(() => {
        jest.advanceTimersByTime(30_000);
      });
      expect(sync).toBeDisabled();
      rerender(sidebar(1, 'idle'));
      expect(sync).toBeEnabled();
      expect(screen.queryByText(/sync failed/i)).toBeNull();
      expect(jest.getTimerCount()).toBe(0);
    });

    it('does not prolong an expired wait', () => {
      render(sidebar(1, 'error', Date.now() - 1));
      expect(screen.getByRole('button', { name: 'Sync' })).toBeEnabled();
      expect(screen.getByText(/sync failed/i)).toHaveTextContent(/retry now/i);
    });
  });
});

it('does not save the panel opening that replay requires', () => {
  const change = jest.fn();
  const panel = (isInReplayMode: boolean) =>
    sidebar(0, 'idle', null, {
      isInReplayMode,
      showAdvancedSidebarPanels: false,
      onAdvancedPanelsToggle: change,
    });
  const view = render(panel(false));
  const details = screen.getByTestId('sandbox-advanced-sidebar-panels') as HTMLDetailsElement;
  expect(details.open).toBe(false);
  view.rerender(panel(true));
  expect(details.open).toBe(true);
  fireEvent(details, new Event('toggle'));
  expect(change).not.toHaveBeenCalled();
  view.rerender(panel(false));
  expect(details.open).toBe(false);
  details.open = true;
  fireEvent(details, new Event('toggle'));
  expect(change).toHaveBeenCalledWith(true);
});
