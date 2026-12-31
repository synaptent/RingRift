import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import {
  SandboxGameTools,
  type SandboxGameToolsProps,
  type SyncState,
} from '../../../src/client/components/sandbox/SandboxGameTools';
import { createTestGameState, createTestPlayer } from '../../utils/fixtures';
import { GameSyncService } from '../../../src/client/services/GameSyncService';
import { useSandboxPersistence } from '../../../src/client/hooks/useSandboxPersistence';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';

jest.mock('../../../src/client/components/ReplayPanel', () => ({ ReplayPanel: () => null }));
jest.mock('../../../src/client/components/GameEventLog', () => ({ GameEventLog: () => null }));
jest.mock('../../../src/client/services/GameSyncService', () => ({
  GameSyncService: {
    triggerSync: jest.fn(),
    start: jest.fn(),
    stop: jest.fn(),
    subscribe: () => () => {},
  },
}));
const mockConfigured = jest.fn();
const mockSave = jest.fn();
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({ isConfigured: mockConfigured, storeGame: mockSave }),
}));

function sidebar(
  count: number,
  status: SyncState['status'] = 'idle',
  nextRetryAt: number | null = null,
  overrides: Partial<SandboxGameToolsProps> = {}
) {
  // No board or live game is mounted.
  const props: Partial<SandboxGameToolsProps> = {
    config: {
      boardType: 'square8',
      numPlayers: 2,
      aiDifficulties: [4, 4],
      playerTypes: ['human', 'human'],
    },
    boardName: 'Small square',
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
  return <SandboxGameTools {...(props as SandboxGameToolsProps)} />;
}

it('folds board settings only for a live two-seat Hex8 game with a person', () => {
  const gameState = createTestGameState({ boardType: 'hex8', numPlayers: 2 });
  const onDeveloperMode = jest.fn();
  const view = (patch: Partial<SandboxGameToolsProps> = {}) =>
    sidebar(0, 'idle', null, { isBeginnerMode: true, gameState, onDeveloperMode, ...patch });
  const target = () => screen.queryByLabelText('Mark the spaces I can use');
  const { rerender } = render(view());
  expect(target()).toBeNull();
  fireEvent.click(screen.getByLabelText('Beginner view'));
  expect(target()).not.toBeChecked();
  fireEvent.click(screen.getByLabelText('Beginner view'));
  expect(target()).toBeNull();
  expect(onDeveloperMode).not.toHaveBeenCalled();

  for (const other of [
    view({ isViewingHistory: true }),
    view({ isInReplayMode: true }),
    view({ gameState: createTestGameState({ boardType: 'square8' }) }),
    view({ gameState: createTestGameState({ boardType: 'hex8', numPlayers: 3 }) }),
    view({
      gameState: {
        ...gameState,
        players: [1, 2].map((n) => createTestPlayer(n, { type: 'ai' })),
      },
    }),
  ]) {
    rerender(other);
    expect(screen.queryByLabelText('Beginner view')).toBeNull();
    expect(target()).toBeVisible();
  }
});

it.each(['isViewingHistory', 'isInReplayMode'] as const)(
  'keeps live evaluation out of review when %s is set',
  (reviewMode) => {
    const gameState = createTestGameState();
    const request = jest.fn();
    const tools = (reviewing: boolean) =>
      sidebar(0, 'idle', null, {
        developerToolsEnabled: true,
        isBeginnerMode: false,
        [reviewMode]: reviewing,
        gameState,
        sandboxEngine: { getGameState: () => gameState } as SandboxGameToolsProps['sandboxEngine'],
        onRequestEvaluation: request,
        evaluationHistory: [
          {
            gameId: gameState.id,
            boardType: gameState.boardType,
            moveNumber: 3,
            engineProfile: 'live-engine',
            evaluationScale: 'zero_sum_margin',
            perPlayer: { 1: { totalEval: 1 }, 2: { totalEval: -1 } },
          },
        ],
        evaluationError: 'Latest position failed',
      });
    const { rerender } = render(tools(false));
    expect(screen.getByTestId('evaluation-panel')).toHaveTextContent('live-engine');
    rerender(tools(true));
    const button = screen.getByRole('button', { name: 'Request evaluation' });
    fireEvent.click(button);
    expect(request).not.toHaveBeenCalled();
    expect(button).toBeDisabled();
    expect(screen.queryByTestId('evaluation-panel')).not.toBeInTheDocument();
    expect(screen.queryByText('Latest position failed')).not.toBeInTheDocument();
    expect(screen.getByText(/return to the current position/i)).toBeInTheDocument();
    expect(screen.getByText('AI Ladder Diagnostics (sandbox)')).toBeInTheDocument();

    rerender(tools(false));
    expect(screen.getByTestId('evaluation-panel')).toHaveTextContent('live-engine');
    fireEvent.click(screen.getByRole('button', { name: 'Request evaluation' }));
    expect(request).toHaveBeenCalledTimes(1);
  }
);

describe('about this game', () => {
  beforeEach(() => {
    mockConfigured.mockReturnValue(true);
  });

  const human = createTestPlayer(1);
  const service = createTestPlayer(2, {
    type: 'ai',
    aiProfile: { difficulty: 7, mode: 'service' },
  });
  const local = createTestPlayer(3, {
    type: 'ai',
    aiProfile: { difficulty: 8, mode: 'local_heuristic' },
  });
  const notes = () => screen.getByRole('heading', { name: 'About this game' }).parentElement;
  const guest = {
    isLoggedIn: false,
    gameSaveStatus: 'idle' as const,
  };
  const live = (players: (typeof human)[]) =>
    sidebar(0, 'idle', null, { ...guest, gameState: createTestGameState({ players }) });

  it('distinguishes the board, the AI service and guest recording storage', () => {
    render(live([human, service]));
    expect(notes()).toHaveTextContent('1 person and 1 computer');
    expect(notes()).toHaveTextContent(
      /sends positions to our server to choose moves for player 2/i
    );
    expect(notes()).toHaveTextContent(/Guest recordings stay in this browser/i);
    expect(notes()).not.toHaveTextContent(/entirely|weaker one|your account/i);
  });

  it('follows the seats when an opponent switches to local play', () => {
    const { rerender } = render(live([human, service, local]));
    expect(notes()).toHaveTextContent(/our server to choose moves for player 2/);
    expect(notes()).toHaveTextContent(/computer in seat 3 is the weaker one/);
    rerender(live([human, { ...local, playerNumber: 2, id: service.id }, local]));
    expect(notes()).toHaveTextContent(/computer in seat 2 is the weaker one/);
    expect(notes()).not.toHaveTextContent(/our server/);
  });

  it.each([2, 4])('names the practice opponent once for %i players', (count) => {
    const players = Array.from({ length: count }, (_, i) =>
      createTestPlayer(
        i + 1,
        i
          ? {
              type: 'ai',
              username: 'Best of two',
              aiProfile: { difficulty: 2, mode: 'local_heuristic', localAfterMove: 0 },
            }
          : {}
      )
    );
    render(sidebar(0, 'idle', null, { gameState: createTestGameState({ players }) }));
    const text = notes()?.textContent ?? '';
    expect(text.match(/Best of two chooses its moves in your browser\./g)).toHaveLength(1);
    expect(text).not.toMatch(/weaker one|our server/);
  });

  it('allows for a service call on older AI seats without a mode', () => {
    render(live([human, createTestPlayer(2, { type: 'ai' })]));
    expect(notes()).toHaveTextContent(/sends positions to our server/);
    expect(notes()).not.toHaveTextContent(/weaker one/);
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
    expect(notes()).toHaveTextContent('1 person and 1 computer');
    expect(notes()).not.toHaveTextContent(/parity|fallback|entirely|weaker one|sandbox/i);
  });

  it('explains possible server sync independently of AI seats or an upload receipt', () => {
    const { rerender } = render(sidebar(0));
    expect(notes()).toHaveTextContent('Small square with 2 people and 0 computers.');
    expect(notes()).toHaveTextContent(/recordings can sync to the replay server/i);
    expect(notes()).toHaveTextContent(/guest recordings stay in this browser/i);
    expect(notes()).not.toHaveTextContent(/saved to your account/i);
    expect(notes()).not.toHaveTextContent(/entirely|our server|weaker one|browser only/i);
    rerender(sidebar(1, 'offline', null, { autoSaveGames: false }));
    expect(notes()).not.toHaveTextContent(/saved to your account/i);
    expect(notes()).toHaveTextContent(/earlier recordings may still sync/i);
    expect(notes()).toHaveTextContent(/automatic saving is off/i);
    rerender(sidebar(0, 'idle', null, { autoSaveGames: false }));
    expect(notes()).toHaveTextContent(/automatic saving is off/i);
    expect(notes()).not.toHaveTextContent(/earlier recordings|may sync/i);
    expect(notes()).not.toHaveTextContent(/saved to your account/);
    expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
  });

  it('saves with the panel closed and shows the result only to the returning owner', async () => {
    const state = createTestGameState();
    let finished = false;
    const engine = {
      getGameState: () => state,
      getVictoryResult: () => (finished ? { winner: 1, reason: 'territory_control' } : null),
    } as unknown as ClientSandboxEngine;
    let finishUpload!: (value: { success: boolean }) => void;
    mockSave.mockReturnValueOnce(
      new Promise((resolve) => {
        finishUpload = resolve;
      })
    );
    function Panel({ accountId, open }: { accountId: string; open: boolean }) {
      const { gameSaveStatus } = useSandboxPersistence({
        engine,
        accountId,
        numPlayers: 2,
        playerTypes: ['human', 'human'],
      });
      return sidebar(0, 'idle', null, { gameSaveStatus, showAdvancedSidebarPanels: open });
    }
    const { rerender } = render(<Panel accountId="A" open={false} />);
    finished = true;
    rerender(<Panel accountId="A" open={false} />);
    expect(mockSave).toHaveBeenCalledTimes(1);
    expect(screen.queryByText('About this game')).toBeNull();
    expect(screen.queryByText(/sync is unavailable/i)).toBeNull();
    rerender(<Panel accountId="A" open />);
    expect(notes()).toHaveTextContent(/recordings can sync to the replay server/i);
    expect(screen.getByText('Saving…')).toBeVisible();
    rerender(<Panel accountId="B" open />);
    expect(screen.queryByText('Saving…')).toBeNull();
    await act(async () => finishUpload({ success: true }));
    expect(screen.queryByText('Saved to the replay server.')).toBeNull();
    rerender(<Panel accountId="A" open />);
    expect(screen.getByText('Saved to the replay server.')).toBeVisible();
    expect(mockSave).toHaveBeenCalledTimes(1);
  });

  it('does not promise a guest recording after turning automatic saving off', () => {
    render(sidebar(0, 'idle', null, { ...guest, autoSaveGames: false }));
    expect(notes()).toHaveTextContent(/automatic saving is off/i);
    expect(notes()).not.toHaveTextContent(/guest recordings|may sync|saved to your account/i);
  });

  it('does not promise a transfer when replay sync is unavailable', () => {
    mockConfigured.mockReturnValue(false);
    const { rerender } = render(sidebar(0));
    expect(notes()).toHaveTextContent(/replay sync is unavailable/i);
    expect(notes()).not.toHaveTextContent(/can sync|saved to your account/i);
    rerender(sidebar(1, 'idle', null, { autoSaveGames: false }));
    expect(notes()).toHaveTextContent(/automatic saving is off/i);
    expect(notes()).not.toHaveTextContent(/may still sync|can sync/i);
    expect(screen.getByText('1 game saved on this device')).toBeVisible();
  });

  it.each([{ boardEdges: 'joined' }, { territoryJoins: 'corners' }] as const)(
    'explains why a game with %j cannot be recorded without changing the preference or queue',
    (rulesOptions) => {
      const onToggleAutoSave = jest.fn();
      const { rerender } = render(
        sidebar(1, 'offline', null, {
          gameState: createTestGameState({ rulesOptions }),
          gameSaveStatus: 'idle',
          onToggleAutoSave,
        })
      );
      expect(notes()).toHaveTextContent(/automatic saving is unavailable for this board setup/i);
      expect(notes()).not.toHaveTextContent(/saved to your account|saving is on/i);
      expect(screen.getByText('1 game waiting for a connection')).toBeVisible();
      expect(
        screen.getByRole('checkbox', { name: 'Save finished games on supported boards' })
      ).toBeChecked();
      rerender(sidebar(0, 'idle', null, { gameState: createTestGameState(), onToggleAutoSave }));
      expect(notes()).toHaveTextContent(/automatic saving is on/i);
      expect(screen.getByRole('checkbox', { name: 'Save finished games' })).toBeChecked();
      expect(onToggleAutoSave).not.toHaveBeenCalled();
    }
  );

  it('does not describe an active opponent or game recording during replay', () => {
    render(
      sidebar(0, 'idle', null, {
        gameState: createTestGameState({ players: [human, service] }),
        isInReplayMode: true,
      })
    );
    expect(notes()).toHaveTextContent(/replay/i);
    expect(notes()).not.toHaveTextContent(/our server|weaker one|saved|entirely/i);
  });
});

describe('recording sync availability', () => {
  it('offers a local retry alongside the failed game only, never a replay', () => {
    const onRetryGuestSave = jest.fn();
    const view = (isInReplayMode: boolean) =>
      sidebar(0, 'idle', null, { gameSaveStatus: 'error', isInReplayMode, onRetryGuestSave });
    const { rerender } = render(view(false));
    const name = 'Try saving this game again';
    const retry = screen.getByRole('button', { name });
    expect(retry).toBeVisible();
    fireEvent.click(retry);
    expect(onRetryGuestSave).toHaveBeenCalledTimes(1);
    rerender(view(true));
    expect(screen.queryByRole('button', { name })).toBeNull();
  });

  beforeEach(() => {
    jest.clearAllMocks();
    mockConfigured.mockReturnValue(true);
  });

  it.each([
    ['saving', 'Saving…'],
    ['saved', 'Saved to the replay server.'],
    ['saved-local', 'Saved in this browser.'],
    ['error', 'This game could not be saved.'],
  ] as const)(
    'keeps the %s notice with its own recording during replay',
    (gameSaveStatus, note) => {
      const gameState = createTestGameState();
      const view = (isInReplayMode: boolean, isViewingHistory = false) =>
        sidebar(1, 'idle', null, { gameState, gameSaveStatus, isInReplayMode, isViewingHistory });

      const { rerender } = render(view(false));
      expect(screen.getByText(note)).toBeVisible();
      rerender(view(true));
      expect(screen.queryByText(note)).not.toBeInTheDocument();
      expect(screen.getByText('1 game pending')).toBeVisible();
      expect(screen.getByRole('button', { name: 'Sync' })).toBeEnabled();
      rerender(view(false, true));
      expect(screen.getByText(note)).toBeVisible();
      rerender(view(false));
      expect(screen.getByText(note)).toBeVisible();
      expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
    }
  );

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
