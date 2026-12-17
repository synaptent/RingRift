import { act, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { GameHUD } from '../../src/client/components/GameHUD';
import { toHUDViewModel, toVictoryViewModel } from '../../src/client/adapters/gameViewModels';
import type { GameState, Player, BoardState } from '../../src/shared/types/game';
import { inferTotalRingsInPlay } from '../utils/fixtures';

function createTestGameState(overrides: Partial<GameState> = {}): GameState {
  const board: BoardState = {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8',
  };

  const players: Player[] = [
    {
      id: 'p1',
      username: 'Alice',
      playerNumber: 1,
      type: 'human',
      isReady: true,
      timeRemaining: 5 * 60 * 1000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'Bob',
      playerNumber: 2,
      type: 'ai',
      isReady: true,
      timeRemaining: 4 * 60 * 1000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
      aiDifficulty: 5,
      aiProfile: { difficulty: 5, aiType: 'heuristic' },
    },
  ];
  const totalRingsInPlay = inferTotalRingsInPlay(players, board);

  const base: GameState = {
    id: 'game-1',
    boardType: 'square8',
    board,
    players,
    currentPhase: 'movement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: ['s1'],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay,
    totalRingsEliminated: 0,
    victoryThreshold: 10,
    territoryVictoryThreshold: 32,
  };

  return { ...base, ...overrides };
}

describe('GameHUD (view model path)', () => {
  it('asks the player to move once they have placed this turn', () => {
    const placed = {
      type: 'place_ring',
      player: 1,
      to: { x: 3, y: 3 },
    } as unknown as GameState['moveHistory'][number];
    const opts = {
      connectionStatus: 'connected' as const,
      isSpectator: false,
      currentUserId: 'p1',
    };

    const fresh = toHUDViewModel(
      createTestGameState({ currentPhase: 'ring_placement', currentPlayer: 1, moveHistory: [] }),
      opts
    );
    expect(fresh.phase.label).toBe('Place Rings');

    const afterPlacing = toHUDViewModel(
      createTestGameState({
        currentPhase: 'ring_placement',
        currentPlayer: 1,
        moveHistory: [placed],
      }),
      opts
    );
    expect(afterPlacing.phase.label).toBe('Now Move It');
    expect(afterPlacing.phase.phaseKey).toBe('ring_placement');

    const nextPlayer = toHUDViewModel(
      createTestGameState({
        currentPhase: 'ring_placement',
        currentPlayer: 2,
        moveHistory: [placed],
      }),
      opts
    );
    expect(nextPlayer.phase.label).toBe('Place Rings');
  });

  it('renders phase, connection status, and players from HUD view model', () => {
    const gameState = createTestGameState();
    const hud = toHUDViewModel(gameState, {
      instruction: 'Select a stack to move.',
      connectionStatus: 'connected',
      lastHeartbeatAt: Date.now(),
      isSpectator: false,
      currentUserId: 'p1',
    });

    render(<GameHUD viewModel={hud} timeControl={gameState.timeControl} />);

    expect(screen.getByTestId('game-hud')).toBeInTheDocument();

    // Assert stable, view-model-driven semantics (phase indicator + current-turn indicator)
    expect(screen.getByTestId('phase-indicator')).toBeInTheDocument();
    expect(screen.getByText(hud.phase.label)).toBeInTheDocument();
    expect(screen.getByText(/Connection: Connected/)).toBeInTheDocument();

    // Action hint should surface for the active local player
    expect(screen.getByTestId('phase-action-hint')).toHaveTextContent(hud.phase.actionHint);

    // Instruction banner is passed through from the view model
    expect(screen.getByText('Select a stack to move.')).toBeInTheDocument();

    // Player names appear in both player cards and score summary, so use getAllByText
    expect(screen.getAllByText('Alice').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('Bob').length).toBeGreaterThanOrEqual(1);
  });

  it('counts player turns separately from phase actions and never adds a phantom terminal turn', () => {
    const options = {
      connectionStatus: 'connected' as const,
      lastHeartbeatAt: Date.now(),
      isSpectator: false,
      currentUserId: 'p1',
    };
    const state = createTestGameState();
    expect(toHUDViewModel(state, options)).toMatchObject({ turnNumber: 1, moveNumber: 0 });
    state.moveHistory = ['place_ring', 'move_stack', 'no_line_action', 'no_territory_action'].map(
      (type, i) => ({ player: 1, type, moveNumber: i + 1 })
    ) as GameState['moveHistory'];
    state.currentPlayer = 2;
    expect(toHUDViewModel(state, options)).toMatchObject({ turnNumber: 2, moveNumber: 4 });
    state.moveHistory.push({
      type: 'swap_sides',
      player: 2,
      moveNumber: 5,
    } as GameState['moveHistory'][number]);
    expect(toHUDViewModel(state, options)).toMatchObject({ turnNumber: 2, moveNumber: 5 });
    state.currentPlayer = 1;
    state.gameStatus = 'completed';
    state.currentPhase = 'game_over';
    const result = {
      reason: 'resignation' as const,
      winner: 1,
      finalScore: { ringsEliminated: {}, ringsRemaining: {}, territorySpaces: {} },
    };
    expect(toVictoryViewModel(result, state.players, state)?.gameSummary.totalTurns).toBe(2);
  });

  it.each(['paused', 'waiting', 'completed', 'abandoned'] as const)(
    'keeps the last human time when game status is %s',
    (gameStatus) => {
      jest.useFakeTimers();
      try {
        const state = createTestGameState({ currentPlayer: 1, gameStatus });
        const hud = toHUDViewModel(state, {
          connectionStatus: 'connected',
          lastHeartbeatAt: Date.now(),
          isSpectator: false,
          currentUserId: 'p1',
        });
        render(<GameHUD viewModel={hud} timeControl={state.timeControl} />);
        act(() => {
          jest.advanceTimersByTime(5000);
        });
        expect(screen.getByLabelText(/Alice time remaining/)).toHaveTextContent('5:00');
        expect(screen.getByText(/P1: 5:00/)).toBeInTheDocument();
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it('keeps counting down the active human clock', () => {
    jest.useFakeTimers();
    try {
      const state = createTestGameState({ currentPlayer: 1 });
      const hud = toHUDViewModel(state, {
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
      });
      render(<GameHUD viewModel={hud} timeControl={state.timeControl} />);
      act(() => {
        jest.advanceTimersByTime(5000);
      });
      expect(screen.getAllByText('4:55').length).toBeGreaterThan(0);
    } finally {
      jest.useRealTimers();
    }
  });

  it("does not count down an AI player's clock (AI seats are off the clock)", () => {
    jest.useFakeTimers();
    try {
      const gameState = createTestGameState({ currentPlayer: 2 });
      const hud = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: Date.now(),
        isSpectator: false,
        currentUserId: 'p1',
      });
      render(<GameHUD viewModel={hud} timeControl={gameState.timeControl} />);
      expect(screen.getAllByText('4:00').length).toBeGreaterThanOrEqual(1);
      act(() => {
        jest.advanceTimersByTime(5_000);
      });
      expect(screen.getAllByText('4:00').length).toBeGreaterThanOrEqual(1);
      expect(screen.queryByText('3:55')).toBeNull();
    } finally {
      jest.useRealTimers();
    }
  });

  it('shows spectator badge and victory conditions helper when spectating', () => {
    const gameState = createTestGameState();
    const hud = toHUDViewModel(gameState, {
      instruction: undefined,
      connectionStatus: 'reconnecting',
      lastHeartbeatAt: Date.now() - 10_000,
      isSpectator: true,
      currentUserId: 'observer',
    });

    render(<GameHUD viewModel={hud} timeControl={gameState.timeControl} />);

    expect(screen.getByText('Spectator Mode')).toBeInTheDocument();
    expect(screen.getByTestId('victory-conditions-help')).toBeInTheDocument();
  });
});
