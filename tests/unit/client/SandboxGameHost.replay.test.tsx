/**
 * SandboxGameHost Tests - Replay & Autosave
 *
 * Tests for:
 * - Keyboard shortcuts ("?" and Escape)
 * - Replay mode entry/exit
 * - Replay state board type
 * - Fork from replay position
 * - Autosave failures
 * - Local storage fallback
 */

import React from 'react';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { createHistoryEntry } from '../../../src/shared/engine/historyHelpers';
import { enumerateChooseLineOptionsForLine } from '../../../src/shared/engine/aggregates/LineAggregate';
import { addMarker, createTestGameState } from '../../utils/fixtures';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import {
  reconstructStateAtMove,
  reconstructStateAtMoveWithOptions,
} from '../../../src/shared/engine/replayHelpers';
import type { GameRecord } from '../../../src/shared/types/gameRecord';
import { loadCustomScenarios } from '../../../src/client/sandbox/scenarioLoader';
import hosted from '../../fixtures/hosted-recovery-712.json';
import type { BoardState, GameResult, GameState, Position } from '../../../src/shared/types/game';

// ─────────────────────────────────────────────────────────────────────────────
// Mock State Variables
// ─────────────────────────────────────────────────────────────────────────────

const mockNavigate = jest.fn();
let mockAuthUser: { id: string; username: string } | null = { id: 'user-1', username: 'Alice' };
let mockSandboxValue: any;
let lastBoardViewProps: any = null;
let replayPanelProps: any = null;

const mockMaybeRunSandboxAiIfNeeded = jest.fn();
const mockChoiceResolve = jest.fn();
const mockStoreGame = jest.fn().mockResolvedValue({ success: true, totalMoves: 10 });
const mockStoreGameLocally = jest.fn();
const mockGetPendingCount = jest.fn();
const mockGameSyncTriggerSync = jest.fn();
let mockIsReplayConfigured = false;
let mockGameSyncSubscribeCallback: ((state: any) => void) | null = null;

// ─────────────────────────────────────────────────────────────────────────────
// Mocks
// ─────────────────────────────────────────────────────────────────────────────

jest.mock('../../../src/client/hooks/useIsMobile', () => ({
  __esModule: true,
  useIsMobile: jest.fn(() => false),
}));

jest.mock('../../../src/client/components/BoardView', () => {
  const React = require('react');
  return {
    __esModule: true,
    BoardView: jest.fn((props: any) => {
      lastBoardViewProps = props;
      const { board, boardType } = props;
      const cells: React.ReactNode[] = [];
      const size = board?.size ?? 8;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const key = `${x},${y}`;
          cells.push(
            React.createElement('button', {
              key,
              'data-x': x,
              'data-y': y,
              'data-testid': `cell-${x}-${y}`,
              onClick: () => props.onCellClick?.({ x, y }),
            })
          );
        }
      }
      const ariaLabel = boardType === 'hexagonal' ? 'Hexagonal game board' : 'Square game board';
      return React.createElement(
        'div',
        {
          'data-testid': 'board-view',
          'data-board-type': boardType,
          'aria-label': ariaLabel,
          className: 'board-container',
          tabIndex: 0,
        },
        cells
      );
    }),
  };
});

jest.mock('react-router-dom', () => ({
  __esModule: true,
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => mockNavigate,
  useSearchParams: () => [new URLSearchParams(), jest.fn()],
}));

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  __esModule: true,
  useAuth: () => ({ user: mockAuthUser }),
}));

jest.mock('../../../src/client/services/api');

jest.mock('../../../src/client/utils/aiOpponent', () => ({
  __esModule: true,
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn().mockResolvedValue('service'),
}));

jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  __esModule: true,
  storeGameLocally: (...args: unknown[]) => mockStoreGameLocally(...args),
  getPendingCount: (...args: unknown[]) => mockGetPendingCount(...args),
}));

jest.mock('../../../src/client/services/GameSyncService', () => ({
  __esModule: true,
  GameSyncService: {
    start: jest.fn(),
    stop: jest.fn(),
    subscribe: (cb: (state: any) => void) => {
      mockGameSyncSubscribeCallback = cb;
      cb({
        status: 'idle',
        pendingCount: 0,
        lastSyncAttempt: null,
        lastSuccessfulSync: null,
        consecutiveFailures: 0,
      });
      return jest.fn();
    },
    triggerSync: (...args: unknown[]) => mockGameSyncTriggerSync(...args),
    // The real service counts the saved games and tells its subscribers.
    refreshPendingCount: async (accountId?: string) => {
      const pendingCount = await mockGetPendingCount(accountId);
      mockGameSyncSubscribeCallback?.({
        status: 'idle',
        pendingCount,
        lastSyncAttempt: null,
        lastSuccessfulSync: null,
        consecutiveFailures: 0,
      });
    },
    getState: () => ({
      status: 'idle',
      pendingCount: 0,
      lastSyncAttempt: null,
      lastSuccessfulSync: null,
      consecutiveFailures: 0,
    }),
  },
}));

jest.mock('../../../src/client/services/ReplayService', () => ({
  __esModule: true,
  getReplayService: () => ({
    storeGame: mockStoreGame,
    isConfigured: () => mockIsReplayConfigured,
  }),
}));

jest.mock('../../../src/client/contexts/SandboxContext', () => ({
  __esModule: true,
  useSandbox: () => mockSandboxValue,
}));

jest.mock('../../../src/client/components/ScenarioPickerModal', () => ({
  __esModule: true,
  ScenarioPickerModal: () => null,
  default: () => null,
}));

jest.mock('../../../src/client/components/ReplayPanel', () => ({
  __esModule: true,
  ReplayPanel: (props: any) => {
    replayPanelProps = props;
    return null;
  },
}));

jest.mock('../../../src/client/components/VictoryModal', () => {
  const React = require('react');
  return {
    __esModule: true,
    VictoryModal: (props: any) =>
      props.isOpen
        ? React.createElement(
            'div',
            { 'data-testid': 'victory-modal' },
            React.createElement('button', { onClick: props.onReturnToLobby }, 'Return to Lobby'),
            props.saveStatus && React.createElement('span', null, props.saveStatus)
          )
        : null,
  };
});

jest.mock('../../../src/client/components/ChoiceDialog', () => ({
  __esModule: true,
  ChoiceDialog: () => null,
}));

jest.mock('../../../src/client/components/SelfPlayBrowser', () => ({
  __esModule: true,
  SelfPlayBrowser: () => null,
}));
jest.mock('../../../src/client/components/RingPlacementCountDialog', () => ({
  __esModule: true,
  RingPlacementCountDialog: () => null,
}));
jest.mock('../../../src/client/components/RecoveryLineChoiceDialog', () => ({
  __esModule: true,
  RecoveryLineChoiceDialog: () => null,
}));
jest.mock('../../../src/client/components/TerritoryRegionChoiceDialog', () => ({
  __esModule: true,
  TerritoryRegionChoiceDialog: () => null,
}));
jest.mock('../../../src/client/components/OnboardingModal', () => ({
  __esModule: true,
  OnboardingModal: () => null,
}));
jest.mock('../../../src/client/components/TeachingOverlay', () => ({
  __esModule: true,
  ...jest.requireActual('../../../src/client/components/TeachingOverlay'),
  TeachingOverlay: () => null,
}));
jest.mock('../../../src/client/components/AIServiceStatusBanner', () => ({
  __esModule: true,
  AIServiceStatusBanner: () => null,
}));
jest.mock('../../../src/client/components/ScreenReaderAnnouncer', () => ({
  __esModule: true,
  ScreenReaderAnnouncer: () => null,
  useGameAnnouncements: () => ({ announce: jest.fn() }),
  useGameStateAnnouncements: () => {},
}));

jest.mock('../../../src/client/hooks/useSandboxInteractions', () => ({
  __esModule: true,
  useSandboxInteractions: (options: any) => {
    if (options.choiceResolverRef) {
      options.choiceResolverRef.current = (response: any) => mockChoiceResolve(response);
    }
    return {
      ringToLeave: { shown: undefined, canChoose: false, now: () => ({}), next: () => {} },
      handleCellClick: (pos: Position) => {
        options.setSelected(pos);
        options.setValidTargets([{ x: pos.x, y: pos.y + 1 }]);
      },
      handleCellDoubleClick: jest.fn(),
      handleCellContextMenu: jest.fn(),
      recoveryChoices: [],
      maybeRunSandboxAiIfNeeded: () => mockMaybeRunSandboxAiIfNeeded(),
      clearSelection: () => {
        options.setSelected(undefined);
        options.setValidTargets([]);
      },
    };
  },
}));

jest.mock('../../../src/client/hooks/useFirstTimePlayer', () => ({
  __esModule: true,
  useFirstTimePlayer: () => ({
    shouldShowWelcome: false,
    markWelcomeSeen: jest.fn(),
    markGameCompleted: jest.fn(),
    isFirstTimePlayer: true,
    state: {
      seenTutorialPhases: [],
      tutorialHintsEnabled: false,
      hasCompletedFirstGame: false,
      hasSeenWelcome: false,
    },
    markPhaseHintSeen: jest.fn(),
    setTutorialHintsEnabled: jest.fn(),
  }),
}));

jest.mock('../../../src/client/hooks/useSandboxEvaluation', () => ({
  __esModule: true,
  useSandboxEvaluation: () => ({
    showEvaluation: false,
    evaluation: null,
    isEvaluating: false,
    toggleEvaluation: jest.fn(),
  }),
}));

jest.mock('../../../src/client/hooks/useSandboxClock', () => ({
  __esModule: true,
  useSandboxClock: () => ({
    clockP1: 300000,
    clockP2: 300000,
    clockP3: 300000,
    clockP4: 300000,
    activePlayer: null,
    isLowTime: false,
    isPaused: true,
  }),
}));

jest.mock('../../../src/client/hooks/useSandboxAITracking', () => ({
  __esModule: true,
  useSandboxAITracking: () => ({
    state: {
      isAiThinking: false,
      aiThinkingPlayer: null,
      aiMoveError: null,
      aiThinkingStartedAt: null,
      aiLadderHealth: null,
      aiLadderHealthError: null,
      aiLadderHealthLoading: false,
    },
    actions: {
      clearAiError: jest.fn(),
      refreshLadderHealth: jest.fn(),
      copyLadderHealth: jest.fn(),
    },
  }),
}));

jest.mock('../../../src/client/hooks/useSandboxAIServiceStatus', () => ({
  __esModule: true,
  useSandboxAIServiceStatus: () => ({
    state: { status: 'connected', message: null, isServiceConfigured: true },
    actions: { retryConnection: jest.fn(), dismissMessage: jest.fn(), resetForNewGame: jest.fn() },
  }),
}));

jest.mock('../../../src/client/contexts/AccessibilityContext', () => ({
  __esModule: true,
  useAccessibility: () => ({
    colorVisionMode: 'normal',
    effectiveReducedMotion: false,
    highContrastMode: false,
    setColorVisionMode: jest.fn(),
    setReducedMotion: jest.fn(),
    setHighContrastMode: jest.fn(),
  }),
}));

jest.mock('../../../src/client/hooks/useGameSoundEffects', () => ({
  __esModule: true,
  useGameSoundEffects: () => {},
}));
jest.mock('../../../src/client/contexts/SoundContext', () => ({
  __esModule: true,
  useSoundOptional: () => null,
}));

// Load component after mocks
const { SandboxGameHost } =
  require('../../../src/client/pages/SandboxGameHost') as typeof import('../../../src/client/pages/SandboxGameHost');

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

import {
  createPlayers,
  createSandboxGameState,
  createMockSandboxContext,
  getSquareCell,
} from './SandboxGameHost.testUtils';

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

// Split from SandboxGameHost.test.tsx for memory isolation. Hooks that own the behaviour under
// test (lifecycle, scenarios, persistence, diagnostics, board selection) run for real; only
// network, storage and heavy UI children are mocked.
describe('SandboxGameHost - Replay & Autosave', () => {
  let consoleErrorSpy: jest.SpyInstance;
  let consoleWarnSpy: jest.SpyInstance;

  beforeAll(() => {
    consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
    consoleWarnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
  });

  afterAll(() => {
    consoleErrorSpy.mockRestore();
    consoleWarnSpy.mockRestore();
  });

  afterEach(() => {
    lastBoardViewProps = null;
    mockSandboxValue = null;
    replayPanelProps = null;
    mockGameSyncSubscribeCallback = null;
  });

  beforeEach(() => {
    jest.clearAllMocks();
    localStorage.clear();
    localStorage.setItem('ringrift_sandbox_sidebar_show_advanced', 'true');
    mockAuthUser = { id: 'user-1', username: 'Alice' };
    lastBoardViewProps = null;
    mockSandboxValue = createMockSandboxContext();
    mockMaybeRunSandboxAiIfNeeded.mockReset();
    mockChoiceResolve.mockReset();
    mockStoreGame.mockClear();
    mockStoreGameLocally.mockReset();
    mockGetPendingCount.mockReset();
    mockGameSyncTriggerSync.mockReset();
    mockIsReplayConfigured = false;
    replayPanelProps = null;
    mockGameSyncSubscribeCallback = null;
  });

  it('keeps past boards read-only without losing the live selection on return', () => {
    const opening = createSandboxGameState({ currentPhase: 'ring_placement' });
    const live = createSandboxGameState({
      currentPhase: 'movement',
      moveHistory: [
        { type: 'place_ring', player: 1, moveNumber: 1, to: { x: 0, y: 0 } },
      ] as GameState['moveHistory'],
    });
    live.players[0].ringsInHand = 17;
    const engine = {
      getGameState: jest.fn(() => live),
      getStateAtMoveIndex: (index: number) => (index === 0 ? opening : live),
      getVictoryResult: jest.fn(() => null),
      getGameEndExplanation: jest.fn(() => null),
    };
    mockSandboxValue = createMockSandboxContext({ isConfigured: true, sandboxEngine: engine });
    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    const seek = (value: string) =>
      fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value } });
    fireEvent.click(getSquareCell(0, 0));
    expect(lastBoardViewProps.selectedPosition).toEqual({ x: 0, y: 0 });
    expect(lastBoardViewProps.stackDrag).toBeDefined();
    seek('0');
    expect(lastBoardViewProps.board).toBe(opening.board);
    fireEvent.click(getSquareCell(2, 2));
    seek('1');
    expect(lastBoardViewProps.board).toBe(live.board);
    expect(lastBoardViewProps.selectedPosition).toEqual({ x: 0, y: 0 });

    seek('0');
    expect(lastBoardViewProps.selectedPosition).toBeUndefined();
    expect(lastBoardViewProps.validTargets).toEqual([]);
    expect(lastBoardViewProps.viewModel).toBeUndefined();
    expect(lastBoardViewProps.stackDrag).toBeUndefined();
    expect(lastBoardViewProps.onCellClick).toBeUndefined();
    expect(lastBoardViewProps.onCellDoubleClick).toBeUndefined();
    expect(lastBoardViewProps.onCellContextMenu).toBeUndefined();
    expect(lastBoardViewProps.onCellLongPress).toBeUndefined();
    seek('1');
    fireEvent.click(getSquareCell(3, 3));
    expect(lastBoardViewProps.selectedPosition).toEqual({ x: 3, y: 3 });
  });

  it('toggles board controls overlay with "?" and Escape keyboard shortcuts during an active sandbox game', () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'movement',
      gameStatus: 'active',
    });
    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(screen.queryByTestId('board-controls-overlay')).toBeNull();

    fireEvent.keyDown(window, { key: '?' });
    expect(screen.getByTestId('board-controls-overlay')).toBeInTheDocument();

    const close = screen.getByTestId('board-controls-close-button');
    expect(close).toHaveFocus();
    fireEvent.keyDown(close, { key: 'Escape', keyCode: 229 });
    expect(close).toHaveFocus();
    fireEvent.keyDown(close, { key: 'Escape' });
    expect(screen.queryByTestId('board-controls-overlay')).toBeNull();
  });

  it('enters and exits replay mode via ReplayPanel callbacks, making the board read-only while active', () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'movement',
      gameStatus: 'active',
    });
    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(replayPanelProps).not.toBeNull();

    const replayState: GameState = {
      ...sandboxState,
    };

    act(() => {
      replayPanelProps.onStateChange(replayState);
      replayPanelProps.onReplayModeChange(true);
    });

    expect(screen.getByText('Watching a replay')).toBeInTheDocument();

    const sourceCell = getSquareCell(0, 0);
    fireEvent.click(sourceCell);

    const board = screen.getByTestId('board-view');
    expect(board.querySelector('[aria-pressed="true"]')).toBeNull();

    act(() => {
      replayPanelProps.onReplayModeChange(false);
      replayPanelProps.onStateChange(null);
    });

    fireEvent.click(getSquareCell(0, 0));
    expect(screen.getByTestId('turn-guide')).toHaveTextContent('Now move');
  });

  describe('player panels follow the board being viewed', () => {
    function openBoard(rulesOptions?: GameState['rulesOptions']) {
      const opening = createSandboxGameState({ currentPhase: 'ring_placement' });
      opening.board.stacks.clear();
      const live = createSandboxGameState({
        currentPlayer: 2,
        ...(rulesOptions && { rulesOptions }),
        moveHistory: [
          { type: 'place_ring', player: 1, moveNumber: 1, to: { x: 0, y: 0 } },
        ] as GameState['moveHistory'],
      });
      live.players[0].ringsInHand = 17;
      const engine = {
        getGameState: jest.fn(() => live),
        getStateAtMoveIndex: (index: number) => (index === 0 ? opening : live),
        getVictoryResult: jest.fn(() => null),
        getGameEndExplanation: jest.fn(() => null),
      };
      mockSandboxValue = createMockSandboxContext({ isConfigured: true, sandboxEngine: engine });
      render(
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );
      return { live, opening };
    }

    it.each(['pointer', 'Space'])(
      'keeps the last history tick from changing Save under %s',
      async (input) => {
        jest.useFakeTimers();
        try {
          openBoard();
          const slider = screen.getByLabelText('Move scrubber');
          fireEvent.change(slider, { target: { value: '0' } });
          fireEvent.click(screen.getByLabelText('Play'));
          act(() => jest.advanceTimersByTime(990));
          const button = screen.getByRole('button', { name: 'Save this position' });
          button.focus();
          if (input === 'pointer') {
            fireEvent(button, new MouseEvent('pointerdown', { bubbles: true, button: 0 }));
          } else {
            fireEvent.keyDown(button, { key: ' ' });
          }
          await act(() => jest.advanceTimersByTimeAsync(100));
          expect(screen.queryByText('Save Game State')).toBeNull();
          fireEvent.click(button, { detail: input === 'pointer' ? 1 : 0 });
          expect(screen.getByRole('dialog', { name: 'Save Game State' })).toHaveTextContent(
            'Move 0 · Player 1'
          );
          expect(slider).toHaveValue('0');
        } finally {
          jest.useRealTimers();
        }
      }
    );

    it('discards a Save press after seeking in a recording and accepts a new press', () => {
      openBoard();
      const frame = createSandboxGameState({ id: 'archive', currentPlayer: 1 });
      act(() => {
        replayPanelProps.onStateChange(frame);
        replayPanelProps.onReplayModeChange(true);
      });
      const button = screen.getByRole('button', { name: 'Save this position' });
      const press = () =>
        fireEvent(button, new MouseEvent('pointerdown', { bubbles: true, button: 0 }));
      press();
      act(() => replayPanelProps.onStateChange({ ...frame, currentPlayer: 2 }));
      fireEvent.click(button, { detail: 1 });
      expect(screen.queryByText('Save Game State')).toBeNull();
      press();
      fireEvent.click(button, { detail: 1 });
      expect(screen.getByRole('dialog', { name: 'Save Game State' })).toHaveTextContent('Player 2');
    });

    it('keeps practice land and movement rules out of ordinary replay help', () => {
      const { live } = openBoard({ landTarget: 'alone', realMoves: 'played' });
      const help = () => screen.getByTestId('victory-conditions-help');
      expect(help()).toHaveTextContent('Hold 33 spaces.');
      expect(help()).toHaveTextContent('makes real moves');
      const record = createSandboxGameState({ id: 'archive', victoryThreshold: 18 });
      act(() => {
        replayPanelProps.onStateChange(record);
        replayPanelProps.onReplayModeChange(true);
      });
      expect(help()).toHaveTextContent('Get 18 rings off the board');
      expect(help()).toHaveTextContent('Hold 33 spaces, and more than everyone else together.');
      expect(help()).toHaveTextContent('able to place, move or jump');
      expect(replayPanelProps.hostGame).toBe(live);
      act(() => {
        replayPanelProps.onReplayModeChange(false);
        replayPanelProps.onStateChange(null);
      });
      expect(help()).toHaveTextContent('Hold 33 spaces.');
      expect(help()).toHaveTextContent('makes real moves');
    });

    it('uses the selected snapshot for each victory rule independently', () => {
      openBoard();
      const record = createSandboxGameState({
        id: 'archive',
        rulesOptions: { realMoves: 'played' },
      });
      act(() => {
        replayPanelProps.onStateChange(record);
        replayPanelProps.onReplayModeChange(true);
      });
      const help = () => screen.getByTestId('victory-conditions-help');
      expect(help()).toHaveTextContent('makes real moves');
      expect(help()).toHaveTextContent('more than everyone else together');
      act(() => {
        replayPanelProps.onStateChange({ ...record, rulesOptions: { landTarget: 'alone' } });
      });
      expect(help()).toHaveTextContent('able to place, move or jump');
      expect(help()).toHaveTextContent('Hold 33 spaces.');
    });

    it('shows all recorded seats, scores and the recorded turn without assigning You', () => {
      const { live } = openBoard();
      const record = createSandboxGameState({ id: 'archive', currentPlayer: 3, maxPlayers: 3 });
      record.players[0].username = 'First visitor';
      record.players.push({
        ...record.players[0],
        id: 'visitor',
        playerNumber: 3,
        username: 'Third visitor',
        ringsInHand: 12,
        eliminatedRings: 5,
      });
      record.victoryThreshold = 24;
      record.territoryVictoryMinimum = 22;
      record.board.collapsedSpaces.set('1,2', 3);
      record.board.collapsedSpaces.set('3,2', 3);
      expect(screen.getByTestId('player-panel-1')).toHaveTextContent('You');
      act(() => {
        replayPanelProps.onStateChange(record);
        replayPanelProps.onReplayModeChange(true);
      });
      expect(lastBoardViewProps.board).toBe(record.board);
      const third = screen.getByTestId('player-panel-3');
      expect(third).toHaveAttribute('aria-current', 'true');
      expect(third).toHaveTextContent('Third visitor');
      expect(third).toHaveTextContent('12 rings to place');
      expect(third).toHaveTextContent(/Territory\s*2 of 22/);
      expect(third).toHaveTextContent(/Rings out\s*5 of 24/);
      expect(screen.getByTestId('player-panel-1')).toHaveTextContent('First visitor');
      expect(screen.queryByTestId('player-clock-1')).toBeNull();

      act(() => {
        replayPanelProps.onStateChange({ ...record, currentPlayer: 1 });
      });
      expect(screen.getByTestId('player-panel-1')).toHaveAttribute('aria-current', 'true');
      act(() => {
        replayPanelProps.onReplayModeChange(false);
        replayPanelProps.onStateChange(null);
      });
      expect(lastBoardViewProps.board).toBe(live.board);
      expect(screen.queryByTestId('player-panel-3')).toBeNull();
      expect(screen.getByTestId('player-panel-1')).toHaveTextContent('You');
      expect(screen.getByTestId('player-panel-2')).toHaveAttribute('aria-current', 'true');
    });

    it.each([false, true])(
      'returns focus from the history guide with tools closed = %s',
      (closed) => {
        const { live, opening } = openBoard();
        fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value: '0' } });
        expect(lastBoardViewProps.board).toBe(opening.board);
        const tools = screen.getByTestId('sandbox-advanced-sidebar-panels');
        if (closed) {
          tools.removeAttribute('open');
          fireEvent(tools, new Event('toggle'));
        }
        const back = screen.getAllByText('Back to the game').find((node) => !tools.contains(node));
        if (!back) throw new Error('No return button outside the history controls');
        back.focus();
        expect(back).toHaveFocus();
        fireEvent.click(back);
        expect(lastBoardViewProps.board).toBe(live.board);
        expect(screen.getByTestId('board-view')).toHaveFocus();
      }
    );

    it('leaves focus on the timeline when the guide did not have it', () => {
      openBoard();
      const slider = screen.getByLabelText('Move scrubber');
      fireEvent.change(slider, { target: { value: '0' } });
      slider.focus();
      const tools = screen.getByTestId('sandbox-advanced-sidebar-panels');
      const back = screen.getAllByText('Back to the game').find((node) => !tools.contains(node));
      if (!back) throw new Error('Missing guide action');
      fireEvent.click(back);
      expect(slider).toHaveValue('1');
      expect(slider).toHaveFocus();
    });

    it('rewinds the hand and turn with the history slider and restores both on exit', () => {
      const { live, opening } = openBoard();
      const first = () => screen.getByTestId('player-panel-1');
      expect(first()).toHaveTextContent('17 rings to place');
      fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value: '0' } });
      expect(lastBoardViewProps.board).toBe(opening.board);
      expect(first()).toHaveTextContent('18 rings to place');
      expect(first()).toHaveAttribute('aria-current', 'true');
      expect(screen.queryByTestId('player-clock-1')).toBeNull();
      fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value: '1' } });
      expect(lastBoardViewProps.board).toBe(live.board);
      expect(first()).toHaveTextContent('17 rings to place');
      expect(first()).not.toHaveAttribute('aria-current');
    });
  });

  function recordedAt(n: number) {
    return reconstructStateAtMove(hosted as unknown as GameRecord, n);
  }

  it.each(['complete', 'resumed', 'moves only'])(
    'keeps the practice log at the selected board with %s history',
    (source) => {
      const frames = Array.from({ length: 7 }, (_, i) => recordedAt(i));
      const live = frames[6];
      const entries = live.moveHistory.map((move, i) =>
        createHistoryEntry(frames[i], frames[i + 1], move)
      );
      // A resumed game can have entries only for the moves made since loading.
      live.history = source === 'complete' ? entries : source === 'resumed' ? entries.slice(5) : [];
      const result: GameResult = {
        winner: 1,
        reason: 'resignation',
        finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
      };
      live.gameStatus = 'completed';
      live.winner = 1;
      mockSandboxValue = createMockSandboxContext({
        isConfigured: true,
        sandboxEngine: {
          getGameState: () => live,
          getStateAtMoveIndex: (index: number) => frames[index],
          canCurrentPlayerSwapSides: () => false,
          getVictoryResult: () => result,
          getGameEndExplanation: () => null,
        },
      });
      render(
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );
      const log = () => screen.getByTestId('game-event-log');
      const seek = (step: number) =>
        fireEvent.change(screen.getByLabelText('Move scrubber'), {
          target: { value: String(step) },
        });
      expect(log()).toHaveTextContent(/P1 wins/);
      seek(0);
      expect(log()).toHaveTextContent('No events yet.');
      expect(log()).not.toHaveTextContent(/wins|#1/);
      expect(screen.getByTitle(/^Move 6:/)).toBeEnabled();
      seek(2);
      expect(log()).toHaveTextContent(/#2 .*#1 /);
      expect(log()).not.toHaveTextContent(/#3|#6|wins/);
      fireEvent.click(screen.getByTitle(/^Move 5:/));
      expect(log()).toHaveTextContent(/#5 .*swapped colours/);
      expect(log()).not.toHaveTextContent(/#6|wins/);
      seek(6);
      expect(log()).toHaveTextContent(/P1 wins.*#6 .*placed 3 rings.*#1 /);
    }
  );

  function openRecordedBoard() {
    const sandboxState = createSandboxGameState({
      currentPhase: 'movement',
      gameStatus: 'active',
    });
    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(replayPanelProps).not.toBeNull();

    const show = (state: GameState) => {
      act(() => {
        replayPanelProps.onStateChange(state);
        replayPanelProps.onReplayModeChange(true);
      });
      expect(lastBoardViewProps.validTargets).toEqual([]);
      expect(lastBoardViewProps.onCellClick).toBeUndefined();
      return lastBoardViewProps.decisionHighlights;
    };
    return { sandboxState, show };
  }

  it('marks the selected sandbox move even when its board was saved before the move list updated', () => {
    const live = recordedAt(153); // A recovery, different from the selected steps.
    const back = recordedAt(17);
    const frames = new Map([
      [0, recordedAt(0)],
      [1, recordedAt(1)],
      [2, recordedAt(2)],
      [17, { ...back, moveHistory: back.moveHistory.slice(0, -1) }],
      [18, recordedAt(18)],
      [131, recordedAt(131)],
      [153, live],
    ]);
    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: {
        getGameState: () => live,
        getStateAtMoveIndex: (index: number) => frames.get(index) ?? null,
        canCurrentPlayerSwapSides: () => false,
        getVictoryResult: () => null,
        getGameEndExplanation: () => null,
      },
    });
    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    const seek = (step: number) => {
      fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value: String(step) } });
      return lastBoardViewProps.decisionHighlights;
    };
    expect(seek(17)?.highlights).toEqual([
      { positionKey: '4,7', intensity: 'secondary', reviewLabel: 'Move started here' },
      { positionKey: '1,4', intensity: 'secondary', reviewLabel: 'Jumped over this cell' },
      { positionKey: '0,3', intensity: 'primary', reviewLabel: 'Move ended here' },
    ]);
    expect(lastBoardViewProps.board).toBe(back.board);
    expect(lastBoardViewProps.pendingAnimation).toBeUndefined();
    expect(lastBoardViewProps.onCellClick).toBeUndefined();
    expect(seek(18)).toBeUndefined();
    fireEvent.click(screen.getByTitle(/^Move 131:/));
    const rows = () => screen.getByTestId('game-event-log').querySelectorAll('li');
    expect(rows()).toHaveLength(40);
    expect(rows()[0]).toHaveTextContent(/^#131 /);
    expect(rows()[39]).toHaveTextContent(/^#92 /);
    expect(lastBoardViewProps.decisionHighlights?.highlights).toEqual([
      { positionKey: '1,1', intensity: 'primary', reviewLabel: 'Forced ring removal' },
    ]);
    expect(seek(2)?.highlights).toEqual([
      { positionKey: '5,5', intensity: 'secondary', reviewLabel: 'Move started here' },
      { positionKey: '7,7', intensity: 'primary', reviewLabel: 'Move ended here' },
    ]);
    expect(seek(1)?.highlights).toEqual([
      { positionKey: '5,5', intensity: 'primary', reviewLabel: 'Ring placement, 1 ring added' },
    ]);
    expect(seek(0)).toBeUndefined();
    seek(17);
    seek(153);
    expect(lastBoardViewProps.board).toBe(live.board);
    expect(lastBoardViewProps.onCellClick).toBeDefined();
    expect(lastBoardViewProps.decisionHighlights).toBeUndefined();
    seek(131);
    expect(seek(16)).toBeUndefined(); // The selected board is missing.
    expect(rows()[0]).toHaveTextContent(/^#153 /); // The live board is shown instead.
    expect(screen.getByLabelText('Move scrubber')).toBeDisabled();
  });

  it('marks only the last crossed cell on replay passes after a return jump', () => {
    const { show } = openRecordedBoard();
    const back = recordedAt(17);
    expect(back.board.stacks.has('1,4')).toBe(false);
    const marks = (from: string, to: string) => ({
      choiceKind: 'other',
      highlights: [
        { positionKey: from, intensity: 'secondary', reviewLabel: 'Move started here' },
        { positionKey: '1,4', intensity: 'secondary', reviewLabel: 'Jumped over this cell' },
        { positionKey: to, intensity: 'primary', reviewLabel: 'Move ended here' },
      ],
    });
    expect(show(recordedAt(16))).toEqual(marks('0,3', '4,7'));
    expect(show(back)).toEqual(marks('4,7', '0,3'));
    // Replay retains the last path through both passes. The history slider
    // above has no trace and still clears its marks at step 18.
    for (const step of [18, 19]) {
      expect(show(recordedAt(step))).toEqual({
        choiceKind: 'other',
        highlights: [
          {
            positionKey: '1,4',
            intensity: 'secondary',
            reviewLabel: 'Last jump crossed this cell',
          },
        ],
      });
    }
    expect(show(recordedAt(20))).toBeUndefined();
    expect(show(recordedAt(2))).toBeUndefined(); // Ordinary travel already has a trace.
  });

  it('replaces the payment mark when seeking between a recovery strike and a forced loss', () => {
    const { show } = openRecordedBoard();
    expect(show(recordedAt(153))).toEqual({
      choiceKind: 'other',
      highlights: [
        { positionKey: '0,6', intensity: 'secondary', reviewLabel: 'Marker started here' },
        { positionKey: '3,0', intensity: 'secondary', reviewLabel: 'Buried ring taken here' },
        { positionKey: '0,7', intensity: 'primary', reviewLabel: 'Stack struck here' },
      ],
    });
    expect(show(recordedAt(131))).toEqual({
      choiceKind: 'other',
      highlights: [
        { positionKey: '1,1', intensity: 'primary', reviewLabel: 'Forced ring removal' },
      ],
    });
    expect(show(recordedAt(5))).toBeUndefined(); // The swap has a placeholder coordinate.
  });

  it('marks only the recorded line or region in the sandbox replay, then clears it on seek', () => {
    const { sandboxState, show } = openRecordedBoard();
    const cells = [0, 1, 2, 3, 4].map((x) => ({ x, y: 2 }));
    const options = enumerateChooseLineOptionsForLine(
      sandboxState,
      1,
      {
        positions: cells,
        player: 1,
        length: 5,
        direction: { x: 1, y: 0 },
      },
      0
    );
    const chosen = options.find((m) => m.collapsedMarkers?.[0]?.x === 1);
    if (!chosen) throw new Error('Missing right segment');
    expect(chosen.to).toEqual(cells[0]);
    const marks = (spaces: Position[], reviewLabel = 'Selected line') => ({
      choiceKind: 'other',
      highlights: spaces.map(({ x, y }) => ({
        positionKey: x + ',' + y,
        intensity: 'primary',
        reviewLabel,
      })),
    });
    expect(show({ ...sandboxState, moveHistory: [chosen] })).toEqual(marks(cells.slice(1)));
    expect(
      show({ ...sandboxState, moveHistory: [{ ...chosen, collapsedMarkers: [] }] })
    ).toBeUndefined();
    const line = createTestGameState({
      boardType: 'square8',
      currentPhase: 'line_processing',
      currentPlayer: 1,
      numPlayers: 2,
    });
    const exact = cells.slice(0, 4);
    for (const position of exact) addMarker(line.board, position, 1);
    const score = getValidMoves(line).find((m) => m.type === 'process_line');
    if (!score) throw new Error('Missing exact line');
    expect(show({ ...processTurn(line, score).nextState, moveHistory: [score] })).toEqual(
      marks(exact)
    );

    // Take the six-space option in the synthetic game instead of declining.
    const before = reconstructStateAtMoveWithOptions(hosted as unknown as GameRecord, 104, {});
    const area = getValidMoves(before).find(
      (m) => m.type === 'choose_territory_option' && m.disconnectedRegions?.[0].spaces.length === 6
    );
    if (!area?.disconnectedRegions) throw new Error('Missing region');
    const after = processTurn(before, area).nextState;
    expect(show({ ...after, moveHistory: [...before.moveHistory, area] })).toEqual(
      marks(area.disconnectedRegions[0].spaces, 'Selected area')
    );
    expect(show({ ...sandboxState, moveHistory: [] })).toBeUndefined();
  });

  it('uses the replay state board type when in replay mode', () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'movement',
      gameStatus: 'active',
    });
    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(replayPanelProps).not.toBeNull();

    const replayBoard: BoardState = {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 3,
      type: 'hexagonal',
    };

    const replayState: GameState = {
      ...sandboxState,
      boardType: 'hexagonal',
      board: replayBoard,
    };

    act(() => {
      replayPanelProps.onStateChange(replayState);
      replayPanelProps.onReplayModeChange(true);
    });

    expect(screen.getByLabelText('Hexagonal game board')).toBeInTheDocument();
  });

  it.each(['move row', 'scrubber', 'outside'] as const)(
    'handles a missing frame with focus on the %s and restores a fresh recording',
    (origin) => {
      const live = createSandboxGameState({
        moveHistory: [
          { id: 'a', type: 'place_ring', player: 1, moveNumber: 1, to: { x: 0, y: 0 } },
          {
            id: 'b',
            type: 'move_stack',
            player: 1,
            moveNumber: 2,
            from: { x: 0, y: 0 },
            to: { x: 1, y: 1 },
          },
        ] as GameState['moveHistory'],
      });
      const prior = createSandboxGameState({ moveHistory: live.moveHistory.slice(0, 1) });
      const first = () => screen.getByTitle(/^Move 1:/);
      const second = () => screen.getByTitle(/^Move 2:/);
      const seek = jest.fn((index: number) => (index === 1 ? null : live));
      const engine = {
        getGameState: () => live,
        getStateAtMoveIndex: seek,
        getVictoryResult: () => null,
        getGameEndExplanation: () => null,
      };
      mockSandboxValue = createMockSandboxContext({ isConfigured: true, sandboxEngine: engine });
      const { rerender } = render(
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );
      expect(first()).toBeEnabled();
      const slider = screen.getByLabelText('Move scrubber');
      const outside = screen
        .getByTestId('sandbox-advanced-sidebar-panels')
        .querySelector('summary');
      if (origin === 'move row') {
        first().focus();
        fireEvent.click(first());
      } else {
        if (origin === 'scrubber') slider.focus();
        else {
          if (!outside) throw new Error('Missing panel toggle');
          outside.focus();
          expect(outside).toHaveFocus();
        }
        fireEvent.change(slider, { target: { value: '1' } });
      }
      expect(seek).toHaveBeenCalledWith(1);
      expect(lastBoardViewProps.board).toBe(live.board);
      expect(screen.getByLabelText('Move scrubber')).toBeDisabled();
      expect(first()).toBeDisabled();
      expect(second()).toBeDisabled();
      expect(second()).toHaveAttribute('aria-current', 'true');
      if (origin === 'outside') expect(outside).toHaveFocus();
      else expect(screen.getByText(/Earlier board positions are unavailable/)).toHaveFocus();

      mockSandboxValue = createMockSandboxContext({
        isConfigured: true,
        sandboxEngine: {
          ...engine,
          getStateAtMoveIndex: (index: number) => (index === 1 ? prior : live),
        },
      });
      rerender(
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );
      expect(first()).toBeEnabled();
      fireEvent.click(first());
      expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
      expect(lastBoardViewProps.board).toBe(prior.board);
    }
  );

  it.each([1, 2])('holds move %i when chosen from the list during playback', (move) => {
    jest.useFakeTimers();
    try {
      const live = createSandboxGameState({
        moveHistory: [
          { id: 'a', type: 'place_ring', player: 1, moveNumber: 1, to: { x: 0, y: 0 } },
          {
            id: 'b',
            type: 'move_stack',
            player: 1,
            moveNumber: 2,
            from: { x: 0, y: 0 },
            to: { x: 1, y: 1 },
          },
          { id: 'c', type: 'place_ring', player: 2, moveNumber: 3, to: { x: 4, y: 4 } },
        ] as GameState['moveHistory'],
      });
      const frames = live.moveHistory.map((_, index) =>
        createSandboxGameState({ moveHistory: live.moveHistory.slice(0, index) })
      );
      const engine = {
        getGameState: jest.fn(() => live),
        getStateAtMoveIndex: (index: number) => frames[index] ?? live,
        getVictoryResult: jest.fn(() => null),
        getGameEndExplanation: jest.fn(() => null),
      };
      mockSandboxValue = createMockSandboxContext({ isConfigured: true, sandboxEngine: engine });
      render(
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );

      fireEvent.click(screen.getByText('5x'));
      fireEvent.click(screen.getByLabelText('Play'));
      act(() => {
        jest.advanceTimersByTime(200);
      });
      expect(lastBoardViewProps.board).toBe(frames[1].board);

      // Choosing the highlighted move must pause too, even though its index doesn't change.
      fireEvent.click(screen.getByTitle(new RegExp(`^Move ${move}:`)));
      expect(lastBoardViewProps.board).toBe(frames[move].board);
      act(() => {
        jest.advanceTimersByTime(1000);
      });
      expect(screen.getByLabelText('Move scrubber')).toHaveValue(String(move));
      expect(lastBoardViewProps.board).toBe(frames[move].board);

      fireEvent.click(screen.getByLabelText('Play'));
      act(() => {
        jest.advanceTimersByTime(200);
      });
      expect(lastBoardViewProps.board).toBe((frames[move + 1] ?? live).board);
    } finally {
      jest.useRealTimers();
    }
  });

  it('forks a new sandbox game from a replay position and exits replay mode', async () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'movement',
      gameStatus: 'active',
    });
    const baseEngine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    const initLocalSandboxEngine = jest.fn();
    const fakeEngine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
      getLpsTrackingState: jest.fn(() => null),
      getValidMoves: jest.fn(() => []),
      initFromSerializedState: jest.fn(),
      configureOpponents: jest.fn(),
      takeEmptySteps: jest.fn(),
    };
    initLocalSandboxEngine.mockReturnValue(fakeEngine);

    const setConfig = jest.fn();

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: baseEngine,
      initLocalSandboxEngine,
      setConfig,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(replayPanelProps).not.toBeNull();

    const replayBoard: BoardState = {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 8,
      type: 'square8',
    };

    const replayState: GameState = {
      ...sandboxState,
      boardType: 'square8',
      board: replayBoard,
      players: createPlayers(),
    };

    act(() => {
      replayPanelProps.onStateChange(replayState);
      replayPanelProps.onReplayModeChange(true);
    });

    expect(screen.getByText('Watching a replay')).toBeInTheDocument();

    // Forking now waits for the opponent readiness check before it builds the engine.
    await act(async () => {
      replayPanelProps.onForkFromPosition(replayState);
    });

    await waitFor(() => {
      expect(initLocalSandboxEngine).toHaveBeenCalledTimes(1);
    });
    expect(initLocalSandboxEngine).toHaveBeenCalledWith(
      expect.objectContaining({
        boardType: 'square8',
        numPlayers: replayState.players.length,
        playerTypes: ['human', 'ai'],
      })
    );

    expect(screen.queryByText('Watching a replay')).not.toBeInTheDocument();
  });

  it.each(['live game', 'replay'])(
    'plays on from a replay while a move of the %s is still sliding',
    async (sliding) => {
      const stack = (x: number, y: number, player: number) => ({
        position: { x, y },
        rings: [player],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: player,
      });
      const position = (id: string, x: number, moves: GameState['moveHistory']): GameState => {
        const state = createSandboxGameState({ currentPhase: 'movement', gameStatus: 'active' });
        const stacks = new Map([
          [`${x},0`, stack(x, 0, 1)],
          ['5,5', stack(5, 5, 2)],
        ]);
        return { ...state, id, moveHistory: moves, board: { ...state.board, stacks } };
      };
      const engineOf = (state: GameState) => ({
        getGameState: jest.fn(() => state),
        getVictoryResult: jest.fn(() => null as GameResult | null),
        getGameEndExplanation: jest.fn(() => null),
        getLpsTrackingState: jest.fn(() => null),
        getValidMoves: jest.fn(() => []),
        initFromSerializedState: jest.fn(),
        configureOpponents: jest.fn(),
        takeEmptySteps: jest.fn(),
      });
      const move = {
        id: 'move-1',
        type: 'move_stack',
        player: 1,
        from: { x: 0, y: 0 },
        to: { x: 2, y: 0 },
        moveNumber: 1,
      } as unknown as GameState['moveHistory'][number];
      const page = () => (
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );

      const forked = position('sandbox-fork', 4, []);
      const initLocalSandboxEngine = jest.fn(() => {
        const engine = engineOf(forked);
        mockSandboxValue = { ...mockSandboxValue, sandboxEngine: engine };
        return engine;
      });
      mockSandboxValue = createMockSandboxContext({
        isConfigured: true,
        sandboxEngine: engineOf(position('live', 0, [])),
        initLocalSandboxEngine,
      });
      const { rerender } = render(page());
      if (sliding === 'live game') {
        mockSandboxValue = {
          ...mockSandboxValue,
          sandboxEngine: engineOf(position('live', 2, [move])),
        };
        rerender(page());
        expect(lastBoardViewProps.pendingAnimation).toMatchObject({ to: { x: 2, y: 0 } });
      }

      const chosen = position('old-game', 4, [move]);
      act(() => {
        replayPanelProps.onStateChange(chosen);
        replayPanelProps.onReplayModeChange(true);
        if (sliding === 'replay') {
          replayPanelProps.onAnimationChange({
            id: 'backend-replay-1',
            type: 'move',
            from: { x: 1, y: 0 },
            to: { x: 4, y: 0 },
            playerNumber: 1,
          });
        }
      });
      // The replay is on the board, and the live game's move no longer moves on it.
      expect(lastBoardViewProps.board.stacks.has('4,0')).toBe(true);
      expect(lastBoardViewProps.pendingAnimation?.id).toBe(
        sliding === 'replay' ? 'backend-replay-1' : undefined
      );

      await act(async () => {
        replayPanelProps.onForkFromPosition(chosen);
      });

      // The new game starts at the chosen position, still and ready to play.
      await waitFor(() => {
        expect(screen.queryByText('Watching a replay')).not.toBeInTheDocument();
      });
      expect(lastBoardViewProps.board).toBe(forked.board);
      expect(lastBoardViewProps.pendingAnimation).toBeUndefined();
      expect(lastBoardViewProps.claim).toBeUndefined();
      expect(lastBoardViewProps.leaving).toBeUndefined();

      // The replay panel sees the board is taken back and lets go of its replay.
      const letGo = () => {
        expect(replayPanelProps.hostInReplayMode).toBe(false);
        act(() => {
          replayPanelProps.onStateChange(null);
          replayPanelProps.onReplayModeChange(false);
          replayPanelProps.onAnimationChange(null);
        });
      };
      letGo();
      expect(lastBoardViewProps.board).toBe(forked.board);
      expect(lastBoardViewProps.pendingAnimation).toBeUndefined();

      // Its first move is shown like any other.
      mockSandboxValue = {
        ...mockSandboxValue,
        sandboxEngine: engineOf(
          position('sandbox-fork', 6, [{ ...move, from: { x: 4, y: 0 }, to: { x: 6, y: 0 } }])
        ),
      };
      rerender(page());
      expect(lastBoardViewProps.pendingAnimation).toMatchObject({ to: { x: 6, y: 0 } });

      // If it lets go this late, the move neither starts again nor ends early.
      const first = lastBoardViewProps.pendingAnimation;
      letGo();
      expect(lastBoardViewProps.pendingAnimation).toBe(first);
    }
  );

  it('lets the player finish naming a saved position before presenting a timeout', async () => {
    jest.useFakeTimers();
    try {
      const started = recordedAt(1);
      const ended: GameState = { ...started, gameStatus: 'completed', currentPhase: 'game_over' };
      const result: GameResult = {
        winner: 2,
        reason: 'timeout',
        finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
      };
      let finished = false;
      mockSandboxValue = createMockSandboxContext({
        isConfigured: true,
        sandboxEngine: {
          getGameState: () => (finished ? ended : started),
          getVictoryResult: () => (finished ? result : null),
          getGameEndExplanation: () => null,
          canCurrentPlayerSwapSides: () => false,
          getValidLandingPositionsForCurrentPlayer: () => [{ x: 7, y: 7 }],
          canAdjustPlacement: () => false,
        },
      });
      const page = () => (
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );
      const { rerender } = render(page());
      fireEvent.click(screen.getByText('Save this position'));
      const name = screen.getByLabelText(/Name/);
      fireEvent.change(name, { target: { value: 'Before the clock ran out' } });
      finished = true;
      mockSandboxValue = { ...mockSandboxValue, sandboxStateVersion: 1 };
      rerender(page());
      await act(() => jest.advanceTimersByTimeAsync(6000));
      expect(name).toHaveValue('Before the clock ran out');
      const dialog = screen.getByRole('dialog', { name: 'Save Game State' });
      expect(dialog).toHaveAccessibleDescription(/live game has ended/i);
      expect(screen.queryByRole('timer', { name: 'Time left in the live game' })).toBeNull();
      expect(screen.queryByTestId('victory-modal')).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
      expect(screen.getByTestId('victory-modal')).toBeInTheDocument();
    } finally {
      jest.useRealTimers();
    }
  });

  it('shows the completed move when saving mid-slide and never saves a board in transit', () => {
    const from = recordedAt(1);
    const arrived = recordedAt(2);
    let state = from;
    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: {
        getGameState: () => state,
        getVictoryResult: () => null,
        getGameEndExplanation: () => null,
        canCurrentPlayerSwapSides: () => false,
        getValidLandingPositionsForCurrentPlayer: () => [{ x: 7, y: 7 }],
        canAdjustPlacement: () => false,
      },
    });
    const page = () => (
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );
    const { rerender } = render(page());
    expect(screen.getByText('Save this position')).toBeEnabled();
    state = arrived;
    mockSandboxValue = { ...mockSandboxValue, sandboxStateVersion: 1 };
    rerender(page());
    expect(lastBoardViewProps.board.stacks.has('7,7')).toBe(false);
    const save = screen.getByRole('button', { name: 'Save latest position' });
    fireEvent.click(save);
    expect(lastBoardViewProps.board.stacks.has('7,7')).toBe(true);
    fireEvent.change(screen.getByLabelText(/Name/), { target: { value: 'Arrival' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    const [saved] = loadCustomScenarios();
    expect(Object.keys(saved.state.board.stacks)).toEqual(['7,7']);
    expect(saved.state.moveHistory.map((move) => move.type)).toEqual(['place_ring', 'move_stack']);
    expect(screen.getByText('Save this position')).toBeEnabled();
  });

  it('handles autosave failures from ReplayService.storeGame without breaking sandbox UI', async () => {
    const players = createPlayers();
    const activeState = createSandboxGameState({
      players,
      currentPhase: 'movement',
      gameStatus: 'active',
    });
    const completedState = createSandboxGameState({
      players,
      currentPhase: 'movement',
      gameStatus: 'completed',
    });

    // A real engine returns the same result object on every call. A fresh object per call
    // would look like a new result on every render and re-trigger the autosave effect.
    const victoryResult: GameResult = {
      winner: 1,
      reason: 'ring_elimination',
      finalScore: {
        ringsEliminated: {},
        territorySpaces: {},
        ringsRemaining: {},
      },
    };

    let completed = false;
    const engine = {
      getGameState: jest.fn(() => (completed ? completedState : activeState)),
      getVictoryResult: jest.fn(() => (completed ? victoryResult : null)),
      getGameEndExplanation: jest.fn(() => null),
    };

    mockStoreGame.mockResolvedValue({ success: false, totalMoves: 10 });

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
    });

    const { rerender } = render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    completed = true;
    mockSandboxValue = { ...mockSandboxValue, sandboxStateVersion: 1 };
    rerender(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(mockStoreGame).toHaveBeenCalled();
      expect(screen.getByText('This game could not be saved.')).toBeInTheDocument();
    });

    fireEvent.keyDown(document.body, { key: 'Enter' });
    fireEvent.keyUp(document.body, { key: 'Enter' });
    expect(screen.getByText('Return to Lobby')).toBeInTheDocument();
  });

  it('falls back to local storage on autosave failure and surfaces saved-local + pending sync UI', async () => {
    const players = createPlayers();
    const activeState = createSandboxGameState({
      players,
      currentPhase: 'movement',
      gameStatus: 'active',
    });
    const completedState = createSandboxGameState({
      players,
      currentPhase: 'movement',
      gameStatus: 'completed',
    });

    // A real engine returns the same result object on every call. A fresh object per call
    // would look like a new result on every render and re-trigger the autosave effect.
    const victoryResult: GameResult = {
      winner: 1,
      reason: 'ring_elimination',
      finalScore: {
        ringsEliminated: {},
        territorySpaces: {},
        ringsRemaining: {},
      },
    };

    let completed = false;
    const engine = {
      getGameState: jest.fn(() => (completed ? completedState : activeState)),
      getVictoryResult: jest.fn(() => (completed ? victoryResult : null)),
      getGameEndExplanation: jest.fn(() => null),
    };

    mockStoreGame.mockRejectedValueOnce(new Error('service down'));
    mockIsReplayConfigured = true;
    mockStoreGameLocally.mockResolvedValueOnce({ success: true, id: 'local-123' });
    mockGetPendingCount.mockResolvedValueOnce(1);

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
    });

    const { rerender } = render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    completed = true;
    mockSandboxValue = { ...mockSandboxValue, sandboxStateVersion: 1 };
    rerender(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(mockStoreGame).toHaveBeenCalled();
      expect(mockStoreGameLocally).toHaveBeenCalled();
      expect(screen.getByText(/1 game pending/)).toBeInTheDocument();
    });

    const syncButton = screen.getByRole('button', { name: 'Sync' });
    expect(syncButton).not.toBeDisabled();
    fireEvent.click(syncButton);
    expect(mockGameSyncTriggerSync).toHaveBeenCalled();

    if (mockGameSyncSubscribeCallback) {
      const callback = mockGameSyncSubscribeCallback;
      act(() => {
        callback({
          status: 'idle',
          pendingCount: 0,
          lastSyncAttempt: new Date(),
          lastSuccessfulSync: new Date(),
          consecutiveFailures: 0,
        });
      });
    }

    await waitFor(() => {
      expect(screen.queryByText(/game pending/)).toBeNull();
    });
  });
});
