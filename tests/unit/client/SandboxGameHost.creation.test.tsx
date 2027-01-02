/**
 * SandboxGameHost Tests - Creation & Selection
 *
 * Tests for:
 * - Local sandbox start & backend game creation
 * - Active sandbox game: selection + touch controls wiring
 */

import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import type { GameResult, GameState, Move, Player, Position } from '../../../src/shared/types/game';
import { fingerprintGameState } from '../../../src/shared/engine/core';
import { replayGameNotation, serializeGameNotation } from '../../../src/shared/engine/gameNotation';
import { SAMPLE_HEX8_RGN } from '../../../src/client/components/NotationImportDialog';
import type { LocalConfig, LocalPlayerType } from '../../../src/client/contexts/SandboxContext';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { gameApi } from '../../../src/client/services/api';

// ─────────────────────────────────────────────────────────────────────────────
// Mock State Variables
// ─────────────────────────────────────────────────────────────────────────────

const mockNavigate = jest.fn();
let mockAuthUser: { id: string; username: string } | null = { id: 'user-1', username: 'Alice' };
let mockSandboxValue: any;
let lastBoardViewProps: any = null;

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
      const cells: React.ReactNode[] = [];
      const size = board?.size ?? 8;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const key = `${x},${y}`;
          const decisionHighlight = props.decisionHighlights?.cells?.get?.(key);
          cells.push(
            React.createElement('button', {
              key,
              'data-x': x,
              'data-y': y,
              'data-testid': `cell-${x}-${y}`,
              'data-decision-highlight': decisionHighlight?.type,
              className: decisionHighlight?.type === 'primary' ? 'decision-pulse-capture' : '',
              onClick: () => props.onCellClick?.({ x, y }),
              onDoubleClick: () => props.onCellDoubleClick?.({ x, y }),
              onContextMenu: (e: any) => {
                e.preventDefault();
                props.onCellContextMenu?.({ x, y });
              },
            })
          );
        }
      }
      return React.createElement(
        'div',
        { 'data-testid': 'board-view', 'data-board-type': boardType },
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
  ScenarioPickerModal: () => null,
  default: () => null,
}));

jest.mock('../../../src/client/components/ReplayPanel', () => ({
  __esModule: true,
  ReplayPanel: () => null,
}));

jest.mock('../../../src/client/components/VictoryModal', () => ({
  __esModule: true,
  VictoryModal: () => null,
}));

jest.mock('../../../src/client/components/ChoiceDialog', () => ({
  __esModule: true,
  ChoiceDialog: () => null,
}));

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
  createPlayers,
  createSandboxGameState,
  createLocalConfig,
  createMockSandboxContext as createBaseSandboxContext,
  getSquareCell,
} from './SandboxGameHost.testUtils';

// The shared helper predates SandboxContext.setSandboxMode, which the quick-start flow calls.
const createMockSandboxContext = (overrides: Record<string, unknown> = {}) =>
  createBaseSandboxContext({ setSandboxMode: jest.fn(), ...overrides });

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

// Split from SandboxGameHost.test.tsx for memory isolation. Hooks that own the behaviour under
// test (lifecycle, scenarios, persistence, diagnostics, board selection) run for real; only
// network, storage and heavy UI children are mocked.
describe('SandboxGameHost - Creation & Selection', () => {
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
  });

  // ─────────────────────────────────────────────────────────────────────────────
  // 1. Local sandbox start & backend game creation
  // ─────────────────────────────────────────────────────────────────────────────

  it.each(['guest', 'signed-in'])(
    'opens an active import locally from %s setup only after a valid preview',
    async (access) => {
      if (access === 'guest') mockAuthUser = null;
      const engine = new ClientSandboxEngine({
        config: { boardType: 'hex8', numPlayers: 2, playerKinds: ['human', 'ai'] },
        interactionHandler: { requestChoice: jest.fn() },
        traceMode: false,
      });
      const localId = engine.getGameState().id;
      const configureOpponents = jest.spyOn(engine, 'configureOpponents');
      const initFromSerializedState = jest.spyOn(engine, 'initFromSerializedState');
      mockSandboxValue = createMockSandboxContext({
        initLocalSandboxEngine: jest.fn(() => engine),
      });
      render(
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );
      fireEvent.click(screen.getByRole('button', { name: 'Import notation (.rgn)' }));
      const sample = () =>
        fireEvent.click(screen.getByRole('button', { name: 'Load sample Hex8 game' }));
      sample();
      expect(screen.getByTestId('notation-import-preview')).toHaveTextContent('9 moves');
      fireEvent.change(screen.getByLabelText('RingRift Game Notation input'), {
        target: { value: '[Board "hex8"]\n[Players "2"]\n1. P1:R z99' },
      });
      fireEvent.click(screen.getByRole('button', { name: 'Validate & Preview' }));
      expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/out of bounds/i);
      expect(screen.queryByRole('button', { name: 'Load into Sandbox' })).toBeNull();
      expect(checkOpponents).not.toHaveBeenCalled();
      expect(mockSandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
      sample();
      fireEvent.click(screen.getByRole('button', { name: 'Load into Sandbox' }));
      await waitFor(() => expect(configureOpponents).toHaveBeenCalledWith(false, undefined));
      expect(checkOpponents).toHaveBeenCalledTimes(1);
      // Both seats are people here, so there is no computer level to check.
      expect(checkOpponents).toHaveBeenCalledWith(
        'hex8',
        2,
        [],
        false,
        expect.any(AbortSignal),
        'setup'
      );
      expect(initFromSerializedState).toHaveBeenCalledTimes(1);
      expect(initFromSerializedState.mock.calls[0][0]).toMatchObject({
        gameId: localId,
        board: { type: 'hex8' },
        gameStatus: 'active',
        currentPlayer: 1,
      });
      expect(engine.getGameState().moveHistory).toHaveLength(9);
      expect(engine.getGameState().board.stacks.size).toBe(2);
      expect(gameApi.createGame).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
    }
  );

  it.each([
    [1, 1], // movement
    [2, 4], // no line or territory
    [3, 4], // no territory
    [6, 6], // the player can capture or pass
    [7, 9], // only after the recorded pass
  ])('resumes move %i of the Hex8 sample at the choice after move %i', async (at, end) => {
    const { moves, states } = replayGameNotation(SAMPLE_HEX8_RGN);
    const notation = (history: Move[]) =>
      serializeGameNotation({ boardType: 'hex8', numPlayers: 2, moves: history });
    const engine = new ClientSandboxEngine({
      config: { boardType: 'hex8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: { requestChoice: jest.fn() },
      traceMode: false,
    });
    mockSandboxValue = createMockSandboxContext({
      initLocalSandboxEngine: jest.fn(() => engine),
    });
    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );
    fireEvent.click(screen.getByRole('button', { name: 'Import notation (.rgn)' }));
    fireEvent.change(screen.getByLabelText('RingRift Game Notation input'), {
      target: { value: notation(moves.slice(0, at)) },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Validate & Preview' }));
    expect(mockSandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Load into Sandbox' }));
    await waitFor(() => expect(engine.getGameState().moveHistory).toHaveLength(end));
    expect(notation(engine.getGameState().moveHistory)).toBe(notation(moves.slice(0, end)));
    expect(fingerprintGameState(engine.getGameState())).toBe(fingerprintGameState(states[end]));
  });

  it.each([
    ['two people', ['human', 'human'], 2, ['human', 'human']],
    ['a person against the computer', ['human', 'ai'], 2, ['human', 'ai']],
    ['the computer first', ['ai', 'human'], 2, ['ai', 'human']],
    ['two people and a file for three', ['human', 'human'], 3, ['human', 'human', 'human']],
  ] as const)('keeps the chosen seats of %s for an imported game', async (_, chosen, n, seats) => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'hex8', numPlayers: n, playerKinds: [...seats] },
      interactionHandler: { requestChoice: jest.fn() },
      traceMode: false,
    });
    const init = jest.fn(() => engine);
    const base = createMockSandboxContext();
    mockSandboxValue = createMockSandboxContext({
      initLocalSandboxEngine: init,
      config: { ...base.config, numPlayers: 2, playerTypes: [...chosen, 'ai', 'ai'] },
    });
    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );
    fireEvent.click(screen.getByRole('button', { name: 'Import notation (.rgn)' }));
    fireEvent.change(screen.getByLabelText('RingRift Game Notation input'), {
      target: { value: `[Board "hex8"]\n[Players "${n}"]\n1. P1:R e5` },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Validate & Preview' }));
    fireEvent.click(screen.getByRole('button', { name: 'Load into Sandbox' }));
    await waitFor(() => expect(init).toHaveBeenCalled());
    expect(init).toHaveBeenCalledWith(expect.objectContaining({ playerTypes: [...seats] }));
    const levels = (checkOpponents as jest.Mock).mock.calls[0][2];
    expect(levels).toHaveLength(seats.filter((seat) => seat === 'ai').length);
  });

  it.each([
    ['square8', 2, 'RESIGN'],
    ['hex8', 2, 'RESIGN'],
    ['hex8', 3, 'TIMEOUT'],
    ['hex8', 4, 'RESIGN'],
  ] as const)(
    'keeps %s %i-seat %s imports available for review without starting another turn',
    async (board, seats, ending) => {
      render(
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );
      fireEvent.click(screen.getByRole('button', { name: 'Import notation (.rgn)' }));
      fireEvent.change(screen.getByLabelText('RingRift Game Notation input'), {
        target: { value: `[Board "${board}"]\n[Players "${seats}"]\n1. P1:${ending} *` },
      });
      fireEvent.click(screen.getByRole('button', { name: 'Validate & Preview' }));
      expect(screen.getByTestId('notation-import-preview')).toHaveTextContent('Finished');
      expect(screen.queryByRole('button', { name: 'Load into Sandbox' })).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
      expect(await screen.findByRole('button', { name: 'Export notation' })).toBeEnabled();
      fireEvent.click(screen.getByRole('button', { name: 'Back to import' }));
      expect(screen.getByTestId('notation-import-preview')).toHaveTextContent('Finished');
      expect(screen.queryByRole('button', { name: 'Load into Sandbox' })).toBeNull();
      expect(checkOpponents).not.toHaveBeenCalled();
      expect(mockSandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
      expect(gameApi.createGame).not.toHaveBeenCalled();
    }
  );

  it('attempts backend sandbox creation and navigates to /game/:id on success', async () => {
    (gameApi.createGame as jest.Mock).mockResolvedValue({ id: 'backend-123' });
    const { config } = createMockSandboxContext();
    mockSandboxValue = createMockSandboxContext({
      config: { ...config, numPlayers: 2, playerTypes: ['human', 'ai', 'ai', 'ai'] },
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));

    await waitFor(() => {
      expect(gameApi.createGame).toHaveBeenCalledTimes(1);
      expect(mockNavigate).toHaveBeenCalledWith('/game/backend-123');
    });

    expect(mockSandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
  });

  it('falls back to local sandbox when backend creation fails and triggers AI loop for AI first player', async () => {
    (gameApi.createGame as jest.Mock).mockRejectedValue(new Error('backend error'));

    const config: LocalConfig = {
      numPlayers: 2,
      boardType: 'square8',
      playerTypes: ['human', 'ai', 'ai', 'ai'] as LocalPlayerType[],
      aiDifficulties: [5, 5, 5, 5],
    };

    const aiPlayers: Player[] = createPlayers([
      { type: 'ai' } as Player,
      { type: 'human' } as Player,
    ]);

    const sandboxState = createSandboxGameState({
      players: aiPlayers,
      currentPlayer: 1,
      gameStatus: 'active',
    });

    const fakeEngine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
      getLpsTrackingState: jest.fn(() => null),
      getValidMoves: jest.fn(() => []),
    };

    mockSandboxValue = createMockSandboxContext({
      config,
      initLocalSandboxEngine: jest.fn(() => fakeEngine),
    });

    render(
      <MemoryRouter>
        <SandboxGameHost />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));

    await waitFor(() => {
      expect(mockSandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
    });

    expect(mockSandboxValue.setBackendSandboxError).toHaveBeenCalledWith(
      'Started local practice. Check your games in the lobby. An online game may also have started with its clock running.'
    );

    expect(mockMaybeRunSandboxAiIfNeeded).toHaveBeenCalled();
  });

  // ─────────────────────────────────────────────────────────────────────────────
  // 2. Active sandbox game: selection + touch controls wiring
  // ─────────────────────────────────────────────────────────────────────────────

  it('wires board clicks into the selection and what to do next', () => {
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

    const guide = screen.getByTestId('turn-guide');
    expect(guide).toHaveTextContent('pick a stack');

    const sourceCell = getSquareCell(0, 0);
    fireEvent.click(sourceCell);

    expect(guide).toHaveTextContent(/Now move \d or more spaces/);
  });

  it('tells the player to keep jumping when chain_capture has legal continuation segments', () => {
    const sandboxState = createSandboxGameState({
      currentPhase: 'chain_capture',
      gameStatus: 'active',
    });

    const engine = {
      getGameState: jest.fn(() => sandboxState),
      getVictoryResult: jest.fn(() => null as GameResult | null),
      getGameEndExplanation: jest.fn(() => null),
      getValidMoves: jest.fn(() => [
        {
          id: 'm1',
          type: 'continue_capture_segment',
          player: sandboxState.currentPlayer,
        } as Move,
      ]),
      getChainCaptureContextForCurrentPlayer: jest.fn(() => ({
        from: { x: 0, y: 0 },
        landings: [{ x: 1, y: 1 }],
      })),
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

    expect(screen.getByRole('heading', { name: 'Keep jumping' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Why is this forced?' })).toBeVisible();
  });
});
