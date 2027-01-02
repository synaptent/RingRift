/**
 * SandboxGameHost Tests - Pending Decisions
 *
 * Tests for:
 * - ChoiceDialog for pending sandbox choices
 * - Capture-direction targets and highlights
 * - Decision-phase highlights
 * - Territory region choices
 * - Self-play move replay
 */

import React from 'react';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import type {
  GameResult,
  GameState,
  Move,
  PlayerChoice,
  Position,
} from '../../../src/shared/types/game';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';

// ─────────────────────────────────────────────────────────────────────────────
// Mock State Variables
// ─────────────────────────────────────────────────────────────────────────────

const mockNavigate = jest.fn();
let mockAuthUser: { id: string; username: string } | null = { id: 'user-1', username: 'Alice' };
let mockSandboxValue: any;
let lastBoardViewProps: any = null;
let scenarioPickerProps: any = null;

const mockMaybeRunSandboxAiIfNeeded = jest.fn();
const mockChoiceResolve = jest.fn();
const mockStoreGame = jest.fn().mockResolvedValue({ success: true, totalMoves: 10 });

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
      // Mirror BoardView: the direct prop wins, the view model is the fallback.
      const highlights = props.decisionHighlights ?? props.viewModel?.decisionHighlights;
      const cells: React.ReactNode[] = [];
      const size = board?.size ?? 8;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const key = `${x},${y}`;
          const decisionHighlightEntry = highlights?.highlights?.find?.(
            (h: any) => h.positionKey === key
          );
          const decisionHighlight = decisionHighlightEntry
            ? { type: decisionHighlightEntry.intensity }
            : undefined;
          cells.push(
            React.createElement(
              'button',
              {
                key,
                'data-x': x,
                'data-y': y,
                'data-testid': `cell-${x}-${y}`,
                'data-decision-highlight': decisionHighlight?.type,
                className: [
                  decisionHighlight?.type === 'primary' &&
                  highlights?.choiceKind === 'capture_direction'
                    ? 'decision-pulse-capture'
                    : '',
                  decisionHighlight?.type === 'primary' &&
                  highlights?.choiceKind === 'ring_elimination'
                    ? 'decision-pulse-elimination'
                    : '',
                  decisionHighlight?.type === 'primary' &&
                  highlights?.choiceKind === 'territory_region_order'
                    ? 'decision-pulse-territory'
                    : '',
                  decisionHighlight?.type === 'secondary' &&
                  highlights?.choiceKind === 'capture_direction'
                    ? 'capture-target-pulse'
                    : '',
                ]
                  .filter(Boolean)
                  .join(' '),
                onClick: () => props.onCellClick?.({ x, y }),
                onDoubleClick: () => props.onCellDoubleClick?.({ x, y }),
                onContextMenu: (e: any) => {
                  e.preventDefault();
                  props.onCellContextMenu?.({ x, y });
                },
              },
              // Add child for elimination stack pulse
              decisionHighlight?.type === 'primary' && highlights?.choiceKind === 'ring_elimination'
                ? React.createElement('span', { className: 'decision-elimination-stack-pulse' })
                : null
            )
          );
        }
      }
      return React.createElement(
        'div',
        { role: 'grid', 'data-testid': 'board-view', 'data-board-type': boardType },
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
  storeGameLocally: jest.fn(),
  getPendingCount: jest.fn(),
}));

jest.mock('../../../src/client/services/GameSyncService', () => ({
  __esModule: true,
  GameSyncService: {
    start: jest.fn(),
    stop: jest.fn(),
    subscribe: (cb: any) => {
      cb({
        status: 'idle',
        pendingCount: 0,
        lastSyncAttempt: null,
        lastSuccessfulSync: null,
        consecutiveFailures: 0,
      });
      return jest.fn();
    },
    triggerSync: jest.fn(),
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
  getReplayService: () => ({ storeGame: mockStoreGame, isConfigured: () => true }),
}));

jest.mock('../../../src/client/contexts/SandboxContext', () => ({
  __esModule: true,
  useSandbox: () => mockSandboxValue,
}));

jest.mock('../../../src/client/components/ScenarioPickerModal', () => ({
  __esModule: true,
  ScenarioPickerModal: (props: any) => {
    scenarioPickerProps = props;
    return null;
  },
  default: (props: any) => {
    scenarioPickerProps = props;
    return null;
  },
}));

jest.mock('../../../src/client/components/ReplayPanel', () => ({
  __esModule: true,
  ReplayPanel: () => null,
}));

jest.mock('../../../src/client/components/VictoryModal', () => ({
  __esModule: true,
  VictoryModal: () => null,
}));

jest.mock('../../../src/client/components/ChoiceDialog', () => {
  const React = require('react');
  return {
    __esModule: true,
    ChoiceDialog: (props: any) =>
      props.choice
        ? React.createElement(
            'div',
            { 'data-testid': 'choice-dialog' },
            props.choice.options?.map?.((opt: any, i: number) =>
              React.createElement(
                'button',
                {
                  key: i,
                  // ChoiceDialog calls onSelectOption(choice, option); the host builds the response.
                  onClick: () => props.onSelectOption?.(props.choice, opt),
                },
                typeof opt === 'string'
                  ? opt === 'option_1_collapse_all_and_eliminate'
                    ? 'Full Collapse + Elimination Bonus'
                    : opt === 'option_2_min_collapse_no_elimination'
                      ? 'Minimum Collapse'
                      : opt
                  : opt?.label || opt?.id
              )
            )
          )
        : null,
  };
});

jest.mock('../../../src/client/components/BoardControlsOverlay', () => ({
  __esModule: true,
  BoardControlsOverlay: () => null,
}));
jest.mock('../../../src/client/components/SelfPlayBrowser', () => ({
  __esModule: true,
  SelfPlayBrowser: () => null,
}));
jest.mock('../../../src/client/components/SaveStateDialog', () => ({
  __esModule: true,
  SaveStateDialog: () => null,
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
      scheduleFollowUp: jest.fn(),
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

jest.mock('../../../src/client/hooks/useSandboxPersistence', () => ({
  __esModule: true,
  openRecording: () => undefined,
  useSandboxPersistence: () => ({
    saveStatus: 'idle',
    pendingLocalGames: 0,
    syncState: { status: 'idle', pendingCount: 0 },
    handleTriggerSync: jest.fn(),
    handleSaveGame: jest.fn().mockResolvedValue({ success: true }),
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
    timeControl: { initialTimeMs: 900_000, incrementMs: 10_000 },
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

jest.mock('../../../src/client/hooks/useSandboxDiagnostics', () => ({
  __esModule: true,
  useSandboxDiagnostics: () => ({
    state: { showDiagnostics: false, lpsTrackingState: null },
    actions: { toggleDiagnostics: jest.fn() },
  }),
}));

jest.mock('../../../src/client/hooks/useBoardViewProps', () => ({
  __esModule: true,
  useBoardOverlays: () => ({
    overlays: {
      showMovementGrid: false,
      showValidTargets: true,
      showCoordinateLabels: false,
      squareRankFromBottom: false,
      showLineOverlays: false,
      showTerritoryOverlays: false,
    },
    setShowMovementGrid: jest.fn(),
    setShowValidTargets: jest.fn(),
    setShowCoordinateLabels: jest.fn(),
    setSquareRankFromBottom: jest.fn(),
    setShowLineOverlays: jest.fn(),
    setShowTerritoryOverlays: jest.fn(),
    resetOverlays: jest.fn(),
  }),
}));

jest.mock('../../../src/client/hooks/useSandboxGameLifecycle', () => ({
  ...jest.requireActual('../../../src/client/hooks/useSandboxGameLifecycle'),
  __esModule: true,
  useSandboxGameLifecycle: () => ({
    actions: {
      startLocalGame: jest.fn(),
      startGame: jest.fn(),
      applyQuickStartPreset: jest.fn(),
      resetToSetup: jest.fn(),
      rematch: jest.fn(),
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
jest.mock('../../../src/client/hooks/useKeyboardNavigation', () => ({
  __esModule: true,
  useGlobalGameShortcuts: () => {},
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
  createEmptySquareBoard,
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
describe('SandboxGameHost - Pending Decisions', () => {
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
    scenarioPickerProps = null;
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
    scenarioPickerProps = null;
  });

  it('offers both ways to take a long line and resolves via stored resolver', () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'line_processing',
      gameStatus: 'active',
    });
    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    const pendingChoice: PlayerChoice = {
      id: 'choice-1',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'How do you want to process this line?',
      timeoutMs: undefined,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    } as any;

    const setSandboxPendingChoice = jest.fn();

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
      sandboxPendingChoice: pendingChoice,
      setSandboxPendingChoice,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(screen.getByRole('button', { name: 'Take part of it for free' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Take all of it for a ring' }));

    expect(mockChoiceResolve).toHaveBeenCalledTimes(1);
    const response = mockChoiceResolve.mock.calls[0][0];
    expect(response.choiceId).toBe('choice-1');
    expect(response.playerNumber).toBe(1);
    expect(response.choiceType).toBe('line_reward_option');
    expect(response.selectedOption).toBe('option_1_collapse_all_and_eliminate');

    expect(setSandboxPendingChoice).toHaveBeenCalledWith(null);
  });

  it('asks where to land and pulses the landing cells', () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'capture',
      gameStatus: 'active',
    });
    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
      getValidMoves: jest.fn(() => []),
    };

    const captureChoice: PlayerChoice = {
      id: 'cap-1',
      playerNumber: 1,
      type: 'capture_direction',
      prompt: 'Continue capture?',
      timeoutMs: undefined,
      options: [
        {
          targetPosition: { x: 0, y: 1 },
          landingPosition: { x: 0, y: 2 },
          capturedCapHeight: 1,
        },
      ],
    } as any;

    const captureTargets: Position[] = [
      { x: 0, y: 1 },
      { x: 1, y: 1 },
    ];

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
      sandboxCaptureChoice: captureChoice,
      sandboxCaptureTargets: captureTargets,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(screen.getByTestId('turn-guide')).toHaveTextContent('Choose where to land');

    const landingCell = getSquareCell(0, 2);
    expect(landingCell).toHaveAttribute('data-decision-highlight', 'primary');
    expect(landingCell.className).toContain('decision-pulse-capture');
  });

  it('wires capture_direction choices during chain_capture into both BoardView decision highlights and chainCapturePath', () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'chain_capture',
      currentPlayer: 1,
      gameStatus: 'active',
    });

    sandboxState.moveHistory = [
      {
        id: 'm1',
        type: 'overtaking_capture',
        player: 1,
        from: { x: 0, y: 0 },
        captureTarget: { x: 0, y: 1 },
        to: { x: 0, y: 2 },
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      } as any,
      {
        id: 'm2',
        type: 'continue_capture_segment',
        player: 1,
        from: { x: 0, y: 2 },
        captureTarget: { x: 0, y: 3 },
        to: { x: 0, y: 4 },
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 2,
      } as any,
    ];

    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    const captureChoice: PlayerChoice = {
      id: 'cap-2',
      playerNumber: 1,
      type: 'capture_direction',
      prompt: 'Continue capture?',
      timeoutMs: undefined,
      options: [
        {
          targetPosition: { x: 0, y: 3 },
          landingPosition: { x: 0, y: 4 },
          capturedCapHeight: 1,
        },
      ],
    } as any;

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
      sandboxCaptureChoice: captureChoice,
      sandboxCaptureTargets: [{ x: 0, y: 3 }],
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(lastBoardViewProps).not.toBeNull();
    const { chainCapturePath, viewModel } = lastBoardViewProps;

    expect(Array.isArray(chainCapturePath)).toBe(true);
    expect(chainCapturePath.length).toBeGreaterThanOrEqual(2);

    expect(viewModel?.decisionHighlights?.choiceKind).toBe('capture_direction');
  });

  it.each([
    [-493, 1],
    [20, 0],
  ])('marks jumps and brings the board back after declining (top %i)', async (top, scrolls) => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'capture',
      gameStatus: 'active',
    });

    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
      applyCanonicalMove: jest.fn().mockResolvedValue(undefined),
      getValidMoves: jest.fn(() => {
        const from: Position = { x: 0, y: 0 };
        const captureTarget: Position = { x: 0, y: 1 };
        const landing: Position = { x: 0, y: 2 };
        const baseMove: Partial<Move> = {
          id: 'm1',
          player: 1,
          from,
          captureTarget,
          to: landing,
          timestamp: new Date(),
          thinkTime: 0,
          moveNumber: 1,
        };
        return [
          { ...baseMove, type: 'overtaking_capture' } as Move,
          { ...baseMove, type: 'skip_capture' } as Move,
        ];
      }),
    };

    const captureTargets: Position[] = [{ x: 0, y: 1 }];

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
      sandboxCaptureTargets: captureTargets,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    const targetCell = getSquareCell(0, 1);
    expect(targetCell).toHaveAttribute('data-decision-highlight', 'secondary');
    expect(targetCell.className).toContain('capture-target-pulse');

    const landingCell = getSquareCell(0, 2);
    expect(landingCell).toHaveAttribute('data-decision-highlight', 'primary');
    expect(landingCell.className).toContain('decision-pulse-capture');

    expect(screen.getByTestId('turn-guide')).toHaveTextContent('You can jump a stack');

    const board = screen.getByTestId('board-view');
    const scroll = jest.fn();
    board.scrollIntoView = scroll;
    jest.spyOn(board, 'getBoundingClientRect').mockReturnValue({ top, height: 294 } as DOMRect);
    const decline = screen.getByRole('button', { name: "Don't jump" });
    decline.focus();
    await act(async () => {
      fireEvent.click(decline);
    });
    expect(engine.applyCanonicalMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'skip_capture' })
    );
    expect(scroll).toHaveBeenCalledTimes(scrolls);
    expect(decline).toHaveFocus();
  });

  it.each([
    ['human', 'capture'],
    ['ai', 'capture'],
    ['ai', 'chain_capture'],
  ] as const)('marks the jumps of a %s in the %s phase only for a person', (type, phase) => {
    const from: Position = { x: 0, y: 0 };
    const landing: Position = { x: 0, y: 2 };
    const sandboxState = createSandboxGameState({ currentPhase: phase, gameStatus: 'active' });
    sandboxState.players = sandboxState.players.map((p) =>
      p.playerNumber === sandboxState.currentPlayer ? { ...p, type } : p
    );
    const move = {
      id: 'm1',
      type: phase === 'capture' ? 'overtaking_capture' : 'continue_capture_segment',
      player: sandboxState.currentPlayer,
      from,
      captureTarget: { x: 0, y: 1 },
      to: landing,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as Move;
    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: {
        getGameState: jest.fn(() => sandboxState),
        getVictoryResult: jest.fn(() => null),
        getGameEndExplanation: jest.fn(() => null),
        getValidMoves: jest.fn(() => [move]),
        getChainCaptureContextForCurrentPlayer: jest.fn(() => ({ from, landings: [landing] })),
      },
    });
    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    const marked = document.querySelectorAll('[data-decision-highlight]');
    expect(marked).toHaveLength(type === 'human' ? 2 : 0);
    if (type === 'ai') {
      expect(lastBoardViewProps.validTargets).toEqual([]);
      expect(lastBoardViewProps.selectedPosition).toBeUndefined();
    }
  });

  it('brings a hidden board back once when a line needs a stack, without taking focus', () => {
    const state = createSandboxGameState({ currentPhase: 'line_processing', gameStatus: 'active' });
    const payment = {
      id: 'payment',
      gameId: state.id,
      playerNumber: 1,
      type: 'ring_elimination',
      eliminationContext: 'line',
      prompt: 'Pick a stack',
      options: [0, 1].map((x) => ({
        moveId: String(x),
        stackPosition: { x, y: 0 },
        capHeight: 1,
        totalHeight: 1,
        ringsToEliminate: 1,
      })),
    } as const;
    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: {
        getGameState: () => state,
        getVictoryResult: () => null,
        getGameEndExplanation: () => null,
      },
    });
    const game = () => (
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );
    const { rerender } = render(game());
    const board = screen.getByTestId('board-view');
    const scroll = jest.fn();
    board.scrollIntoView = scroll;
    const bounds = jest.spyOn(board, 'getBoundingClientRect');
    const focus = document.activeElement;
    bounds.mockReturnValue({ top: -320, bottom: -26, height: 294 } as DOMRect);
    mockSandboxValue.sandboxPendingChoice = { ...payment, eliminationContext: 'territory' };
    rerender(game());
    mockSandboxValue.sandboxPendingChoice = { ...payment, options: payment.options.slice(0, 1) };
    rerender(game());
    expect(scroll).not.toHaveBeenCalled();

    mockSandboxValue.sandboxPendingChoice = payment;
    rerender(game());
    expect(scroll).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(focus);
    rerender(game());
    expect(scroll).toHaveBeenCalledTimes(1);

    bounds.mockReturnValue({ top: 20, bottom: 314, height: 294 } as DOMRect);
    mockSandboxValue.sandboxPendingChoice = { ...payment, id: 'next' };
    rerender(game());
    expect(scroll).toHaveBeenCalledTimes(1);
  });

  it('applies decision-phase highlights to the sandbox BoardView when a pending choice is active', () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'territory_processing',
      gameStatus: 'active',
    });
    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    const pendingChoice: PlayerChoice = {
      id: 'elim-1',
      playerNumber: 1,
      type: 'ring_elimination',
      prompt: 'Choose elimination stack',
      timeoutMs: undefined,
      options: [
        {
          stackPosition: { x: 0, y: 0 },
          eliminatedFromStack: 1,
        },
      ],
    } as any;

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
      sandboxPendingChoice: pendingChoice,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    const highlightedCell = getSquareCell(0, 0);
    expect(highlightedCell).toHaveAttribute('data-decision-highlight', 'primary');
    expect(highlightedCell.className).toContain('decision-pulse-elimination');

    const stackPulse = highlightedCell.querySelector('.decision-elimination-stack-pulse');
    expect(stackPulse).toBeInTheDocument();
  });

  it('asks for the area to claim and highlights all of it on the board', () => {
    const board = createEmptySquareBoard(8);
    const regionSpaces: Position[] = [
      { x: 3, y: 3 },
      { x: 3, y: 4 },
      { x: 4, y: 3 },
    ];

    const territoryRegion = {
      spaces: regionSpaces,
      controllingPlayer: 1,
      isDisconnected: true,
    } as any;

    (board.territories as Map<string, any>).set('region-0', territoryRegion);

    const sandboxState = createSandboxGameState({
      board,
      currentPhase: 'territory_processing',
      gameStatus: 'active',
    });

    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    const pendingChoice: PlayerChoice = {
      id: 'territory-choice-1',
      playerNumber: 1,
      type: 'region_order',
      prompt: 'Choose which region to process',
      timeoutMs: undefined,
      options: [
        {
          regionId: '0',
          size: regionSpaces.length,
          representativePosition: regionSpaces[0],
          moveId: 'process-region-0-3,3',
        },
      ],
    } as any;

    mockSandboxValue = createMockSandboxContext({
      isConfigured: true,
      sandboxEngine: engine,
      sandboxPendingChoice: pendingChoice,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(screen.getByTestId('turn-guide')).toHaveTextContent('Claim an area');

    for (const p of regionSpaces) {
      const cell = getSquareCell(p.x, p.y);
      expect(cell).toHaveAttribute('data-decision-highlight', 'primary');
      expect(cell.className).toContain('decision-pulse-territory');
    }
  });

  it('replays canonical self-play moves into the sandbox engine for scenarios with selfPlayMeta.moves', async () => {
    const initFromSerializedState = jest.fn();

    const engine = {
      initFromSerializedState,
      configureOpponents: jest.fn(),
      getGameState: jest.fn(() => createSandboxGameState()),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
    };

    const setSandboxStateVersion = jest.fn();

    mockSandboxValue = createMockSandboxContext({
      initLocalSandboxEngine: jest.fn(() => engine),
      setSandboxStateVersion,
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(scenarioPickerProps).not.toBeNull();
    if (!scenarioPickerProps) {
      throw new Error('ScenarioPickerModal props were not captured');
    }

    // The host replays recordings through the real rules engine, so the recording
    // must be a legal game from a legal start: an empty board in ring placement.
    const initialState = createSandboxGameState({
      board: createEmptySquareBoard(8),
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      moveHistory: [],
      history: [],
    });
    const serializedState = serializeGameState(initialState);

    const now = new Date();

    const moves: Move[] = [
      {
        id: 'm1',
        type: 'place_ring',
        player: 1,
        from: undefined,
        to: { x: 0, y: 0 },
        placedOnStack: false,
        placementCount: 1,
        timestamp: now,
        thinkTime: 0,
        moveNumber: 1,
      },
      {
        id: 'm2',
        type: 'move_stack',
        player: 1,
        from: { x: 0, y: 0 },
        to: { x: 0, y: 1 },
        timestamp: now,
        thinkTime: 0,
        moveNumber: 2,
      },
    ];

    const scenario: LoadableScenario = {
      id: 'selfplay-fixture',
      name: 'Self-Play Fixture',
      description: 'Test self-play scenario',
      category: 'custom',
      tags: [],
      boardType: 'square8',
      playerCount: 2,
      createdAt: now.toISOString(),
      source: 'custom',
      state: serializedState,
      selfPlayMeta: {
        dbPath: '/tmp/test-selfplay.db',
        gameId: 'game-1',
        totalMoves: moves.length,
        moves,
      },
    };

    await act(async () => {
      scenarioPickerProps.onSelectScenario(scenario);
    });

    // The host now replays the recorded moves up front (prepareRecordedPlayback) and hands
    // the engine one snapshot per move, instead of applying each move to the engine.
    await waitFor(() => {
      expect(initFromSerializedState).toHaveBeenCalledTimes(1);
    });
    const playback = initFromSerializedState.mock.calls[0][4];
    expect(playback.snapshots).toHaveLength(moves.length);

    expect(setSandboxStateVersion).toHaveBeenCalled();
  });
});
