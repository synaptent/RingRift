import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { GameHUD } from '../../src/client/components/GameHUD';
import { toHUDViewModel } from '../../src/client/adapters/gameViewModels';
import { GameState, Player, BoardState, PlayerChoice } from '../../src/shared/types/game';
import type { GameEndExplanation } from '../../src/shared/engine/gameEndExplanation';
import { inferTotalRingsInPlay } from '../utils/fixtures';

// Helper to create a minimal test GameState
function createTestGameState(overrides: Partial<GameState> = {}): GameState {
  const defaultBoard: BoardState = {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8',
  };

  const defaultPlayers: Player[] = [
    {
      id: 'p1',
      username: 'Player 1',
      playerNumber: 1,
      type: 'human',
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'Player 2',
      playerNumber: 2,
      type: 'human',
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];
  const totalRingsInPlay = inferTotalRingsInPlay(defaultPlayers, defaultBoard);

  return {
    id: 'test-game',
    boardType: 'square8',
    board: defaultBoard,
    players: defaultPlayers,
    currentPhase: 'ring_placement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600000, increment: 0 },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay,
    totalRingsEliminated: 0,
    victoryThreshold: 10,
    territoryVictoryThreshold: 32,
    ...overrides,
  };
}

describe('GameHUD', () => {
  it('should display phase indicator', () => {
    const gameState = createTestGameState({ currentPhase: 'movement' });
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    expect(screen.getByText('Movement Phase')).toBeInTheDocument();
    expect(
      screen.getByText('Select one of your stacks and move it to a legal destination.')
    ).toBeInTheDocument();
  });

  it('should highlight current player', () => {
    const gameState = createTestGameState({ currentPlayer: 1 });
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} currentUserId="p1" />);

    expect(screen.getByText('Current Turn')).toBeInTheDocument();
  });

  it('should display ring statistics', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    // There is a ring stats block for each player, so these labels may
    // appear multiple times. We only assert that at least one is present.
    expect(screen.getAllByText('In Hand').length).toBeGreaterThan(0);
    expect(screen.getAllByText('On Board').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Rings Eliminated').length).toBeGreaterThan(0);
  });

  it('should show timer when time controls active', () => {
    const gameState = createTestGameState({
      timeControl: { type: 'rapid', initialTime: 300000, increment: 5000 },
    });
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    // Both players have timers; assert that at least one mm:ss time is shown.
    expect(screen.getAllByText(/\d+:\d{2}/).length).toBeGreaterThan(0);
  });

  it('shows critical styling on legacy timers under one minute', () => {
    const gameState = createTestGameState({
      timeControl: { type: 'rapid', initialTime: 60_000, increment: 0 },
      players: [
        {
          ...createTestGameState().players[0],
          timeRemaining: 55_000,
        },
        {
          ...createTestGameState().players[1],
          timeRemaining: 120_000,
        },
      ],
    });
    const currentPlayer = gameState.players[0];

    const { container } = render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    const timer = container.querySelector('.text-red-600.font-bold');
    expect(timer).toBeInTheDocument();
    expect(timer?.textContent).toMatch(/0:55/);
  });

  it('should display game progress turn counter', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    expect(screen.getByText('Turn')).toBeInTheDocument();
  });

  it('should show AI badge for AI players', () => {
    const gameState = createTestGameState({
      players: [
        {
          id: 'p1',
          username: 'Player 1',
          playerNumber: 1,
          type: 'human',
          isReady: true,
          timeRemaining: 600000,
          ringsInHand: 18,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'ai-1',
          username: 'AI Level 5',
          playerNumber: 2,
          type: 'ai',
          isReady: true,
          timeRemaining: 600000,
          ringsInHand: 18,
          eliminatedRings: 0,
          territorySpaces: 0,
          aiDifficulty: 5,
          aiProfile: { difficulty: 5, aiType: 'heuristic' },
        },
      ],
    });
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    expect(screen.getByText('🤖 AI')).toBeInTheDocument();
  });

  it('maps AI difficulty and type labels for legacy AI cards', () => {
    const gameState = createTestGameState({
      players: [
        {
          id: 'p1',
          username: 'AI Expert',
          playerNumber: 1,
          type: 'ai',
          isReady: true,
          timeRemaining: 55_000,
          ringsInHand: 10,
          eliminatedRings: 2,
          territorySpaces: 0,
          aiDifficulty: 7,
          aiProfile: { difficulty: 7, aiType: 'mcts' },
        },
      ],
    });
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    expect(screen.getByText(/Expert · D7/)).toBeInTheDocument();
    expect(screen.getAllByText(/Search AI/).length).toBeGreaterThan(0);
  });

  it('should display connection status', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    render(
      <GameHUD gameState={gameState} currentPlayer={currentPlayer} connectionStatus="connected" />
    );

    expect(screen.getByText(/Connected/)).toBeInTheDocument();
  });

  it('should render connecting connection status (legacy props path)', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    render(
      <GameHUD gameState={gameState} currentPlayer={currentPlayer} connectionStatus="connecting" />
    );

    expect(screen.getByText(/Connecting…/)).toBeInTheDocument();
  });

  it('should render reconnecting and disconnected connection statuses (legacy props path)', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    const { rerender } = render(
      <GameHUD
        gameState={gameState}
        currentPlayer={currentPlayer}
        connectionStatus="reconnecting"
      />
    );

    expect(screen.getByText(/Reconnecting…/)).toBeInTheDocument();

    rerender(
      <GameHUD
        gameState={gameState}
        currentPlayer={currentPlayer}
        connectionStatus="disconnected"
      />
    );

    expect(screen.getByText(/Disconnected/)).toBeInTheDocument();
  });

  it('should show spectator badge when spectating', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} isSpectator={true} />);

    expect(screen.getByText('Spectator Mode')).toBeInTheDocument();
  });

  it('should display instruction when provided', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    render(
      <GameHUD
        gameState={gameState}
        currentPlayer={currentPlayer}
        instruction="Place a ring on an empty edge space."
      />
    );

    expect(screen.getByText('Place a ring on an empty edge space.')).toBeInTheDocument();
  });

  it('should show territory count when player has territory', () => {
    const gameState = createTestGameState({
      players: [
        {
          id: 'p1',
          username: 'Player 1',
          playerNumber: 1,
          type: 'human',
          isReady: true,
          timeRemaining: 600000,
          ringsInHand: 18,
          eliminatedRings: 0,
          territorySpaces: 5,
        },
        {
          id: 'p2',
          username: 'Player 2',
          playerNumber: 2,
          type: 'human',
          isReady: true,
          timeRemaining: 600000,
          ringsInHand: 18,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    // Territory summary text should be rendered for the player with territory.
    expect(screen.getByText(/territory space/)).toBeInTheDocument();
  });

  it('should display different phase colors and icons', () => {
    const phases: Array<GameState['currentPhase']> = [
      'ring_placement',
      'movement',
      'capture',
      'chain_capture',
      'line_processing',
      'territory_processing',
      'forced_elimination',
    ];

    phases.forEach((phase) => {
      const gameState = createTestGameState({ currentPhase: phase });
      const currentPlayer = gameState.players[0];

      const { container } = render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

      // Should have phase-specific styling
      const phaseIndicator = container.querySelector('[class*="bg-"]');
      expect(phaseIndicator).toBeInTheDocument();
    });
  });

  it('should surface all three victory modes copy', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    const helper = screen.getByTestId('victory-conditions-help');
    expect(helper).toBeInTheDocument();
    // Updated to match new polished VictoryConditionsPanel layout
    expect(screen.getByText('Ring Elimination')).toBeInTheDocument();
    expect(screen.getByText('Territory Control')).toBeInTheDocument();
    expect(screen.getByText('Last Player Standing')).toBeInTheDocument();
  });

  it('renders legacy sub-phase detail copy for line and territory processing', () => {
    const baseState = createTestGameState();

    const lineGameState = createTestGameState({
      currentPhase: 'line_processing',
      board: {
        ...baseState.board,
        formedLines: [
          { positions: [{ x: 0, y: 0 }], player: 1, length: 1, direction: { x: 1, y: 0 } },
          { positions: [{ x: 1, y: 1 }], player: 2, length: 1, direction: { x: 0, y: 1 } },
        ],
      },
    });

    render(<GameHUD gameState={lineGameState} currentPlayer={lineGameState.players[0]} />);
    expect(screen.getByText(/Processing 2 lines/)).toBeInTheDocument();

    const territoryGameState = createTestGameState({
      ...baseState,
      currentPhase: 'territory_processing',
    });
    render(
      <GameHUD gameState={territoryGameState} currentPlayer={territoryGameState.players[0]} />
    );
    // Per RR-CANON-R145: territory elimination costs the entire cap
    expect(
      screen.getByText(/Processing disconnected regions; you must eliminate the entire cap/i)
    ).toBeInTheDocument();
  });

  it('renders contextual tooltips for each victory condition', () => {
    const gameState = createTestGameState();
    const currentPlayer = gameState.players[0];

    render(<GameHUD gameState={gameState} currentPlayer={currentPlayer} />);

    const eliminationTrigger = screen.getByTestId('victory-tooltip-elimination-trigger');
    const territoryTrigger = screen.getByTestId('victory-tooltip-territory-trigger');
    const lastPlayerTrigger = screen.getByTestId('victory-tooltip-last-player-standing-trigger');

    // Elimination tooltip
    fireEvent.mouseEnter(eliminationTrigger);
    let tooltip = screen.getByRole('tooltip');
    expect(tooltip).toHaveTextContent(/How rings get eliminated/i);
    expect(tooltip).toHaveTextContent(/Landing on a marker eliminates the top ring/i);
    expect(tooltip).toHaveTextContent(/whatever its colour/i);
    expect(tooltip).toHaveTextContent(/Forced elimination/i);
    fireEvent.mouseLeave(eliminationTrigger);
    expect(screen.queryByRole('tooltip')).toBeNull();

    // Territory tooltip
    fireEvent.mouseEnter(territoryTrigger);
    tooltip = screen.getByRole('tooltip');
    expect(tooltip).toHaveTextContent(/Territory = spaces you permanently control/i);
    expect(tooltip).toHaveTextContent(/fair share/i);
    expect(tooltip).toHaveTextContent(/more territory than all opponents combined/i);
    fireEvent.mouseLeave(territoryTrigger);
    expect(screen.queryByRole('tooltip')).toBeNull();

    // Last Player Standing tooltip
    fireEvent.mouseEnter(lastPlayerTrigger);
    tooltip = screen.getByRole('tooltip');
    expect(tooltip).toHaveTextContent(/only player who can actually move for 3 rounds/i);
    expect(tooltip).toHaveTextContent(/placing rings/i);
    expect(tooltip).toHaveTextContent(/forced eliminations/i);
    fireEvent.mouseLeave(lastPlayerTrigger);
    expect(screen.queryByRole('tooltip')).toBeNull();
  });

  describe('spectator banner (view model path)', () => {
    it('renders spectator mode banner with accessible status when spectating', () => {
      const gameState = createTestGameState({
        spectators: ['spectator-1'],
      });

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: true,
        currentUserId: 'spectator-1',
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      // Query the specific spectator status element by its accessible name (multiple elements now have role="status" after ARIA updates)
      const banner = screen.getByRole('status', { name: /Spectator Mode/i });
      expect(banner).toBeInTheDocument();
      expect(banner).toHaveAttribute('aria-live', 'polite');
      expect(screen.getByText('You are watching this game')).toBeInTheDocument();
      expect(screen.getByText('1 viewer total')).toBeInTheDocument();
    });

    it('renders phase tooltip with spectator-focused copy when spectating', () => {
      const gameState = createTestGameState({
        spectators: ['spectator-1'],
        currentPhase: 'ring_placement',
      });

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: true,
        currentUserId: 'spectator-1',
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const trigger = screen.getByTestId('phase-tooltip-trigger');
      fireEvent.mouseEnter(trigger);

      const tooltip = screen.getByRole('tooltip');

      // Assert view-model driven semantics rather than brittle full-string copy.
      expect(tooltip).toHaveTextContent(hudViewModel.phase.description);
      expect(tooltip).toHaveTextContent(`Spectators: ${hudViewModel.phase.spectatorHint}`);
    });

    it('renders spectator count chip with accessible label for non-spectator viewers', () => {
      const gameState = createTestGameState({
        spectators: ['spectator-1', 'spectator-2'],
      });

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const chip = screen.getByRole('status', { name: /2 spectators/ });
      expect(chip).toBeInTheDocument();
      expect(chip).toHaveAttribute('title', '2 people watching');
      expect(screen.getByText('2 watching')).toBeInTheDocument();
    });
  });

  describe('decision phase banner (view model path)', () => {
    it('renders acting-player decision banner with countdown and warning styling', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-1',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 4000,
        choiceTimeRemainingMs: 4000,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const banner = screen.getByTestId('decision-phase-banner');
      expect(banner).toBeInTheDocument();
      // Beginner-friendly title from choiceViewModels
      expect(banner).toHaveTextContent('Overlength Line! Choose Your Reward');

      // Countdown label should be visible with low-time warning styling.
      const timerLabel = screen.getByText('0:04');
      expect(timerLabel).toBeInTheDocument();

      const countdownPill = screen.getByTestId('decision-phase-countdown');
      expect(countdownPill).toHaveAttribute('data-severity', 'warning');
      expect(countdownPill).not.toHaveAttribute('data-server-capped');
    });

    it('applies server-capped styling and attributes when the decision countdown is capped by the server', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-server-capped',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 15_000,
        // Server has capped the effective countdown below the baseline 15s
        choiceTimeRemainingMs: 3_000,
        decisionIsServerCapped: true,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const countdownPill = screen.getByTestId('decision-phase-countdown');
      expect(countdownPill).toHaveAttribute('data-severity', 'critical');
      expect(countdownPill).toHaveAttribute('data-server-capped', 'true');
      expect(countdownPill).toHaveTextContent('Time limit');
    });

    it('applies normal severity when more than 10 seconds remain', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-normal',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 11_000,
        choiceTimeRemainingMs: 11_000,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const countdownPill = screen.getByTestId('decision-phase-countdown');
      expect(countdownPill).toHaveAttribute('data-severity', 'normal');
      expect(countdownPill).not.toHaveAttribute('data-server-capped');
    });

    it('removes the decision banner when the pending choice is cleared on rerender', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-rerender',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30_000,
      } as any;

      const hudWithDecision = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 5_000,
        choiceTimeRemainingMs: 5_000,
      });

      const { rerender } = render(
        <GameHUD viewModel={hudWithDecision} timeControl={gameState.timeControl} />
      );

      expect(screen.getByTestId('decision-phase-banner')).toBeInTheDocument();

      const hudWithoutDecision = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
      });

      rerender(<GameHUD viewModel={hudWithoutDecision} timeControl={gameState.timeControl} />);

      expect(screen.queryByTestId('decision-phase-banner')).toBeNull();
    });

    it('applies warning severity exactly at the 10 second threshold', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-warning-threshold',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 10_000,
        choiceTimeRemainingMs: 10_000,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const countdownPill = screen.getByTestId('decision-phase-countdown');
      expect(countdownPill).toHaveAttribute('data-severity', 'warning');
      expect(countdownPill).not.toHaveAttribute('data-server-capped');
    });

    it('omits the countdown pill when showCountdown is false in the decision phase', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-no-countdown',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: null,
        choiceTimeRemainingMs: null,
      });

      if (hudViewModel.decisionPhase) {
        hudViewModel.decisionPhase.showCountdown = false;
        hudViewModel.decisionPhase.timeRemainingMs = null;
      }

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      expect(screen.getByTestId('decision-phase-banner')).toBeInTheDocument();
      expect(screen.queryByTestId('decision-phase-countdown')).toBeNull();
    });

    it('applies critical severity when time has fully elapsed', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-zero',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now(),
        choiceTimeRemainingMs: 0,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const countdownPill = screen.getByTestId('decision-phase-countdown');
      expect(countdownPill).toHaveAttribute('data-severity', 'critical');
    });

    it('renders a HUD-level decision time-pressure chip with severity and copy', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-hud-pressure',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 4_000,
        choiceTimeRemainingMs: 4_000,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const chip = screen.getByTestId('hud-decision-time-pressure');
      expect(chip).toBeInTheDocument();
      expect(chip).toHaveAttribute('data-severity', 'warning');
      expect(chip).toHaveTextContent('Your decision timer: 0:04');
    });

    it('does not render the decision time-pressure chip when countdowns are hidden', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-hide-chip',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 4_000,
        choiceTimeRemainingMs: 4_000,
      });

      // Explicitly hide countdown chip
      if (hudViewModel.decisionPhase) {
        hudViewModel.decisionPhase.showCountdown = false;
      }

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      expect(screen.queryByTestId('hud-decision-time-pressure')).toBeNull();
    });

    it('renders critical decision time-pressure chip when only a few seconds remain', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-critical-chip',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
        timeoutMs: 30_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 2_500,
        choiceTimeRemainingMs: 2_500,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const chip = screen.getByTestId('hud-decision-time-pressure');
      expect(chip).toBeInTheDocument();
      expect(chip).toHaveAttribute('data-severity', 'critical');
      // 2,500 ms is three displayed seconds, still inside the critical threshold.
      expect(chip).toHaveTextContent('Your decision timer: 0:03');
    });

    it('renders spectator-oriented decision banner when user is not acting player', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-2',
        type: 'line_reward_option',
        playerNumber: 1,
        options: ['add_ring', 'add_stack'] as any,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'reconnecting',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p2',
        pendingChoice: choice,
        choiceDeadline: null,
        choiceTimeRemainingMs: null,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      // Connection banner should reflect reconnecting status while the
      // decision banner continues to surface spectator-oriented copy.
      expect(screen.getByText(/Connection: Reconnecting…/)).toBeInTheDocument();

      const banner = screen.getByTestId('decision-phase-banner');
      expect(banner).toBeInTheDocument();
      // Beginner-friendly spectator copy from choiceViewModels
      expect(banner).toHaveTextContent('is choosing their line reward');
      // No countdown label when timeRemainingMs is null.
      expect(screen.queryByLabelText('Decision timer')).toBeNull();
    });

    it('does not render decision banner when decisionPhase is absent', () => {
      const gameState = createTestGameState({
        currentPhase: 'movement',
      });

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      expect(screen.queryByTestId('decision-phase-banner')).toBeNull();
    });

    it('renders territory region-order decision banner for territory_processing', () => {
      const gameState = createTestGameState({
        currentPhase: 'territory_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'territory-choice-1',
        type: 'region_order',
        playerNumber: 1,
        options: [{}] as any,
        timeoutMs: 30_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 15_000,
        choiceTimeRemainingMs: 15_000,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const banner = screen.getByTestId('decision-phase-banner');
      expect(banner).toBeInTheDocument();
      // Beginner-friendly title from choiceViewModels
      expect(banner).toHaveTextContent('Territory Captured!');
    });

    it('surfaces skip hint and territory help during territory_processing decisions', () => {
      const gameState = createTestGameState({
        currentPhase: 'territory_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'territory-choice-skip',
        type: 'region_order',
        playerNumber: 1,
        options: [
          { regionId: 'region-a', size: 2, representativePosition: { x: 1, y: 1 } },
          { regionId: 'skip', size: 0, representativePosition: { x: 0, y: 0 } },
        ] as any,
        timeoutMs: 20_000,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 10_000,
        choiceTimeRemainingMs: 10_000,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      expect(screen.getByTestId('hud-decision-skip-hint')).toBeInTheDocument();
      expect(screen.getByTestId('hud-territory-help')).toBeInTheDocument();
    });

    it('renders decision status chip when provided by the view model', () => {
      const gameState = createTestGameState({
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const choice: PlayerChoice = {
        id: 'choice-status-chip',
        type: 'ring_elimination',
        playerNumber: 1,
        options: [
          { stackPosition: { x: 0, y: 0 }, capHeight: 1, totalHeight: 2 },
          { stackPosition: { x: 1, y: 1 }, capHeight: 2, totalHeight: 3 },
        ] as any,
      } as any;

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        pendingChoice: choice,
        choiceDeadline: Date.now() + 5_000,
        choiceTimeRemainingMs: 5_000,
      });

      // Inject a status chip to mimic attention-grabbing decisions.
      if (hudViewModel.decisionPhase) {
        hudViewModel.decisionPhase.statusChip = { text: 'Eliminate a stack', tone: 'attention' };
      }

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const chip = screen.getByTestId('hud-decision-status-chip');
      expect(chip).toBeInTheDocument();
      expect(chip).toHaveTextContent('Eliminate a stack');
    });

    it('renders phase tooltip with action-focused copy for the active player', () => {
      const gameState = createTestGameState({
        currentPhase: 'movement',
        currentPlayer: 1,
      });

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const trigger = screen.getByTestId('phase-tooltip-trigger');
      fireEvent.mouseEnter(trigger);

      const tooltip = screen.getByRole('tooltip');
      // Assert view-model driven semantics rather than brittle full-string copy.
      expect(tooltip).toHaveTextContent(hudViewModel.phase.description);
      expect(tooltip).toHaveTextContent(`On your turn: ${hudViewModel.phase.actionHint}`);
    });

    it('renders structural-stalemate weird-state banner using explanation-driven copy', () => {
      const gameState = createTestGameState({
        gameStatus: 'finished',
      });

      const explanation: GameEndExplanation = {
        outcomeType: 'structural_stalemate',
        victoryReasonCode: 'victory_structural_stalemate_tiebreak',
        primaryConceptId: 'structural_stalemate',
        uxCopy: {
          shortSummaryKey: 'game_end.structural_stalemate.short',
          detailedSummaryKey: 'game_end.structural_stalemate.detailed',
        },
        weirdStateContext: {
          reasonCodes: ['STRUCTURAL_STALEMATE_TIEBREAK'],
          rulesContextTags: ['structural_stalemate'],
        },
        boardType: 'square8',
        numPlayers: 2,
        winnerPlayerId: 'p1',
      };

      const hudViewModel = toHUDViewModel(gameState, {
        instruction: undefined,
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
        gameEndExplanation: explanation,
      });

      render(<GameHUD viewModel={hudViewModel} timeControl={gameState.timeControl} />);

      const weirdBanner = screen.getByTestId('hud-weird-state-banner');
      expect(weirdBanner).toBeInTheDocument();
      expect(weirdBanner).toHaveTextContent(/Stalemate/i);
      expect(weirdBanner).toHaveTextContent(/Nobody can move/i);
      expect(screen.getByTestId('hud-weird-state-help')).toBeInTheDocument();
    });

    describe('sandbox guest banner', () => {
      it.each(['service', 'local_heuristic', 'human'] as const)(
        'separates saved games from online features for a %s opponent',
        (mode) => {
          const gameState = createTestGameState({ currentPhase: 'movement', currentPlayer: 1 });
          if (mode !== 'human') {
            gameState.players[1] = {
              ...gameState.players[1],
              type: 'ai',
              aiProfile: { difficulty: 8, mode },
            };
          }
          const viewModel = toHUDViewModel(gameState, {
            instruction: undefined,
            connectionStatus: 'disconnected',
            lastHeartbeatAt: null,
            isSpectator: false,
            currentUserId: 'p1',
          });

          const { rerender } = render(
            <GameHUD viewModel={viewModel} timeControl={gameState.timeControl} isLocalSandboxOnly />
          );

          const banner = screen.getByTestId('sandbox-local-only-banner');
          expect(banner).toHaveAttribute('role', 'status');
          expect(banner).toHaveTextContent(/not logged in/i);
          expect(banner).not.toHaveTextContent(/local sandbox only|stay in this browser session/i);
          expect(banner).toHaveTextContent(/guest auto-saves stay in this browser/i);
          expect(banner).toHaveTextContent(
            /online AI moves and analysis may send your position to the server/i
          );
          expect(screen.getByTestId('hud-time-control-summary')).toBeInTheDocument();
          rerender(<GameHUD viewModel={viewModel} timeControl={gameState.timeControl} />);
          expect(screen.queryByTestId('sandbox-local-only-banner')).toBeNull();
        }
      );
    });
  });
});
