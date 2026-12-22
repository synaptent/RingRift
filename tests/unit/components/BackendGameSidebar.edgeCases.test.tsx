import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  BackendGameSidebar,
  type BackendGameSidebarProps,
} from '../../../src/client/components/backend/BackendGameSidebar';
import type { GameState, PlayerChoice } from '../../../src/shared/types/game';
import type { EventLogViewModel, HUDViewModel } from '../../../src/client/adapters/gameViewModels';

jest.mock('../../../src/client/components/GameHUD', () => ({
  GameHUD: () => null,
  VictoryConditionsPanel: () => null,
}));

jest.mock('../../../src/client/components/MobileGameHUD', () => ({
  MobileGameHUD: () => null,
}));

jest.mock('../../../src/client/components/ChoiceDialog', () => ({
  ChoiceDialog: () => null,
}));

jest.mock('../../../src/client/components/LineRewardPanel', () => ({
  LineRewardPanel: () => null,
}));

jest.mock('../../../src/client/components/MoveHistory', () => ({
  MoveHistory: () => null,
}));

jest.mock('../../../src/client/components/GameEventLog', () => ({
  GameEventLog: () => null,
}));

jest.mock('../../../src/client/components/GameHistoryPanel', () => ({
  GameHistoryPanel: () => null,
}));

jest.mock('../../../src/client/components/EvaluationPanel', () => ({
  EvaluationPanel: () => null,
}));

jest.mock('../../../src/client/components/ResignButton', () => ({
  ResignButton: () => null,
}));

jest.mock('../../../src/client/components/backend/BackendTouchControlsPanel', () => ({
  BackendTouchControlsPanel: () => null,
}));

function buildBaseProps(overrides: Partial<BackendGameSidebarProps> = {}): BackendGameSidebarProps {
  const gameState = {
    id: 'game-sidebar-edge',
    boardType: 'square8',
    board: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 8,
      type: 'square8',
    },
    players: [
      {
        id: 'p1',
        username: 'Alice',
        playerNumber: 1,
        type: 'human',
        isReady: true,
        timeRemaining: 600_000,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
      {
        id: 'p2',
        username: 'Bob',
        playerNumber: 2,
        type: 'human',
        isReady: true,
        timeRemaining: 600_000,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
    ],
    currentPhase: 'territory_processing',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'active',
  } as unknown as GameState;

  const hudViewModel = {
    phase: { label: 'Territory Processing', description: '' },
    players: [],
  } as unknown as HUDViewModel;

  const eventLogViewModel = {
    entries: [],
  } as unknown as EventLogViewModel;

  return {
    hudViewModel,
    gameState,
    boardType: 'square8',
    timeControl: undefined,
    isMobile: false,
    isPlayer: true,
    isMyTurn: true,
    isConnectionActive: true,
    rulesUxContext: { boardType: 'square8', numPlayers: 2 },
    selectedPosition: undefined,
    selectedStackDetails: null,
    boardInteractionMessage: null,
    validTargets: [],
    isCaptureDirectionPending: false,
    phaseLabel: 'Territory Processing',
    onClearSelection: jest.fn(),
    pendingChoice: null,
    pendingChoiceView: null,
    choiceDeadline: null,
    reconciledDecisionTimeRemainingMs: null,
    isDecisionServerCapped: false,
    decisionAutoResolved: null,
    moveHistory: [],
    currentMoveIndex: -1,
    eventLogViewModel,
    showSystemEventsInLog: false,
    isResigning: false,
    isResignConfirmOpen: false,
    showAdvancedSidebarPanels: false,
    gameId: 'game-sidebar-edge',
    hasVictoryState: false,
    evaluationHistory: [],
    showSwapSidesPrompt: false,
    hudCurrentPlayer: undefined,
    chatMessages: [],
    chatInput: '',
    onRespondToChoice: jest.fn(),
    onResign: jest.fn(),
    onResignConfirmOpenChange: jest.fn(),
    onSwapSides: jest.fn(),
    onToggleSystemEventsInLog: jest.fn(),
    onAdvancedPanelsToggle: jest.fn(),
    onHistoryError: jest.fn(),
    onChatInputChange: jest.fn(),
    onChatSubmit: jest.fn(),
    onShowBoardControls: jest.fn(),
    isRingEliminationChoice: false,
    ...overrides,
  };
}

describe('BackendGameSidebar edge cases', () => {
  it('suppresses imperative ring-elimination, territory-order, and swap-sides prompts for spectators', () => {
    const regionChoice = {
      id: 'choice-region-1',
      gameId: 'game-sidebar-edge',
      playerNumber: 1,
      type: 'region_order',
      prompt: 'Select territory region',
      options: [{ regionId: 'r1', size: 3, representativePosition: { x: 0, y: 0 }, moveId: 'm1' }],
    } as unknown as PlayerChoice;

    render(
      <BackendGameSidebar
        {...buildBaseProps({
          isPlayer: false,
          isRingEliminationChoice: true,
          pendingChoice: regionChoice,
          showSwapSidesPrompt: true,
        })}
      />
    );

    expect(screen.queryByText(/Self-Elimination Required/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Territory Order Choice/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Swap colours/i })).not.toBeInTheDocument();
  });

  it('omits the decision countdown timer when reconciledDecisionTimeRemainingMs is non-finite', () => {
    const ringChoice = {
      id: 'choice-elim-1',
      gameId: 'game-sidebar-edge',
      playerNumber: 1,
      type: 'ring_elimination',
      prompt: 'Eliminate a ring',
      timeoutAction: 'auto-select a stack',
      options: [],
    } as unknown as PlayerChoice;

    render(
      <BackendGameSidebar
        {...buildBaseProps({
          isPlayer: true,
          isRingEliminationChoice: true,
          pendingChoice: ringChoice,
          reconciledDecisionTimeRemainingMs: Number.NaN,
        })}
      />
    );

    expect(
      screen.getByText(/When time runs out, the game will auto-select a stack/i)
    ).toBeInTheDocument();
    expect(screen.queryByRole('timer')).not.toBeInTheDocument();
    expect(screen.queryByText(/NaNs remaining/i)).not.toBeInTheDocument();
  });

  it('disables the Swap colours button when the connection is inactive', () => {
    render(
      <BackendGameSidebar
        {...buildBaseProps({
          isPlayer: true,
          showSwapSidesPrompt: true,
          isConnectionActive: false,
        })}
      />
    );

    const swapButton = screen.getByRole('button', { name: /Swap colours/i });
    expect(swapButton).toBeDisabled();
  });
});
