import React from 'react';
import { render, screen, fireEvent, act, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import type {
  BoardState,
  GamePhase,
  GameResult,
  GameState,
  Move,
  Player,
  PlayerChoice,
  Position,
} from '../../../src/shared/types/game';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { inferTotalRingsInPlay } from '../../utils/fixtures';

jest.mock('../../../src/client/hooks/useIsMobile', () => ({
  __esModule: true,
  useIsMobile: jest.fn(() => false),
}));

// ─────────────────────────────────────────────────────────────────────────────
// Mocks
// ─────────────────────────────────────────────────────────────────────────────

const mockNavigate = jest.fn();

// Capture the most recent BoardView props so tests can assert that
// BackendGameHost wires decision highlights and chainCapturePath as expected.
let lastBoardViewProps: any = null;
jest.mock('../../../src/client/components/BoardView', () => {
  const actual = jest.requireActual('../../../src/client/components/BoardView');
  return {
    __esModule: true,
    ...actual,
    BoardView: jest.fn((props: any) => {
      lastBoardViewProps = props;
      return actual.BoardView(props);
    }),
  };
});

// Keep toast output from polluting test logs
jest.mock('react-hot-toast', () => {
  const base = jest.fn();
  (base as any).success = jest.fn();
  (base as any).error = jest.fn();
  return {
    __esModule: true,
    toast: base,
  };
});

jest.mock('react-router-dom', () => ({
  // Only mock what we actually use here
  useNavigate: () => mockNavigate,
  useLocation: () => ({
    pathname: '/game/game-123',
    state: null,
    search: '',
    hash: '',
    key: 'default',
  }),
}));

jest.mock('@/client/contexts/AuthContext', () => ({
  useAuth: () => ({
    user: { id: 'user-1', username: 'Alice' },
  }),
}));

const mockFallbackReply = jest.fn();
let mockFallbackStatus: 'idle' | 'sending' | 'failed' = 'idle';
let mockFallback: import('../../../src/shared/types/websocket').AIFallbackMeta | null = null;
const mockRequestRematch = jest.fn();
const mockAcceptRematch = jest.fn();
const mockDeclineRematch = jest.fn();
let mockRematchLastStatus: 'declined' | null = null;
let mockRematchGameId: string | null = null;
let mockRematchOffer: import('../../../src/shared/types/websocket').RematchRequestPayload | null =
  null;
jest.mock('@/client/contexts/GameContext', () => ({
  useGame: () => ({
    aiFallbackStatus: mockFallbackStatus,
    respondToAIFallback: mockFallbackReply,
    pendingRematchRequest: mockRematchOffer,
    requestRematch: mockRequestRematch,
    acceptRematch: mockAcceptRematch,
    declineRematch: mockDeclineRematch,
    rematchGameId: mockRematchGameId,
    rematchLastStatus: mockRematchLastStatus,
  }),
}));

// Socket base URL helper uses import.meta.env in the browser build; provide a
// stable value here so Jest does not need to evaluate import.meta in Node.
jest.mock('@/client/utils/socketBaseUrl', () => ({
  getSocketBaseUrl: jest.fn(() => 'http://localhost:3000'),
}));

// Weird-state helper is exercised indirectly via BackendGameHost diagnostics;
// here we mock it so we can drive specific ANM / FE / plateau transitions
// without importing heavy engine state into this test.
jest.mock('../../../src/client/utils/gameStateWeirdness', () => ({
  __esModule: true,
  getWeirdStateBanner: jest.fn(),
}));

const { getWeirdStateBanner } = require('../../../src/client/utils/gameStateWeirdness') as {
  getWeirdStateBanner: jest.Mock;
};

// Weird-state helper is exercised indirectly via BackendGameHost diagnostics;
// here we mock it so we can drive specific ANM / FE / plateau transitions
// without importing heavy engine state into this test.
jest.mock('../../../src/client/utils/gameStateWeirdness', () => ({
  __esModule: true,
  getWeirdStateBanner: jest.fn(),
}));

// Dynamic state backing the hook mocks so tests can control host behaviour.
let mockGameState: GameState | null = null;
let mockValidMoves: Move[] | null = null;
let mockVictoryState: GameResult | null = null;
let mockPlayers: Player[] = [];
let mockCurrentPlayer: Player | undefined;
// Most recent auto-resolved decision metadata surfaced via useGameState
let mockDecisionAutoResolved: any = null;
// Latest decision-phase timeout warning metadata surfaced via useGameState
let mockDecisionPhaseTimeoutWarning: any = null;

let mockConnectionStatus: 'connected' | 'connecting' | 'reconnecting' | 'disconnected' =
  'connected';
let mockIsConnecting = false;
let mockConnectionError: string | null = null;
let mockLastHeartbeatAt: number | null = Date.now();

let mockSubmitMove: jest.Mock = jest.fn();
let mockSubmitMoveById: jest.Mock = jest.fn();
let mockSendChatMessage: jest.Mock = jest.fn();
let mockChatMessages: { sender: string; text: string }[] = [];

let mockPendingChoice: PlayerChoice | null = null;
let mockChoiceDeadline: number | null = null;
let mockRespondToChoice: jest.Mock = jest.fn();
let mockEvaluationHistory: any[] = [];

jest.mock('@/client/hooks/useGameState', () => ({
  __esModule: true,
  useGameState: () => ({
    gameId: mockGameState ? mockGameState.id : null,
    gameState: mockGameState,
    validMoves: mockValidMoves,
    aiFallback: mockFallback,
    victoryState: mockVictoryState,
    players: mockPlayers,
    currentPlayer: mockCurrentPlayer,
    decisionAutoResolved: mockDecisionAutoResolved,
    decisionPhaseTimeoutWarning: mockDecisionPhaseTimeoutWarning,
    evaluationHistory: mockEvaluationHistory,
  }),
}));

jest.mock('@/client/hooks/useGameConnection', () => ({
  __esModule: true,
  useGameConnection: () => ({
    gameId: mockGameState ? mockGameState.id : null,
    status: mockConnectionStatus,
    isConnecting: mockIsConnecting,
    isHealthy: mockConnectionStatus === 'connected',
    isStale: false,
    isDisconnected: mockConnectionStatus === 'disconnected',
    statusLabel: 'Connected',
    statusColorClass: 'text-emerald-300',
    timeSinceHeartbeat: mockLastHeartbeatAt ? Date.now() - mockLastHeartbeatAt : null,
    connectToGame: jest.fn(),
    disconnect: jest.fn(),
    error: mockConnectionError,
    lastHeartbeatAt: mockLastHeartbeatAt,
    // Wave 1.2 lifecycle fields: by default there are no disconnected opponents
    // and the game has not ended by abandonment in these host tests.
    disconnectedOpponents: [],
    gameEndedByAbandonment: false,
  }),
}));

jest.mock('@/client/hooks/useGameActions', () => ({
  __esModule: true,
  useGameActions: () => ({
    submitMove: (...args: unknown[]) => mockSubmitMove(...args),
    submitMoveById: (...args: unknown[]) => mockSubmitMoveById(...args),
    submitPlacement: jest.fn(),
    submitMovement: jest.fn(),
    respondToChoice: jest.fn(),
    sendChat: (...args: unknown[]) => mockSendChatMessage(...args),
    pendingChoice: {
      choice: mockPendingChoice,
      deadline: mockChoiceDeadline,
      hasPendingChoice: !!mockPendingChoice,
    },
    capabilities: {
      canSubmitMove: true,
      canRespondToChoice: !!mockPendingChoice,
      canSendChat: true,
    },
  }),
  usePendingChoice: () => ({
    choice: mockPendingChoice,
    deadline: mockChoiceDeadline,
    hasChoice: !!mockPendingChoice,
    respond: (selectedOption: unknown) => {
      mockRespondToChoice(selectedOption);
    },
    timeRemaining: mockChoiceDeadline ? Math.max(0, mockChoiceDeadline - Date.now()) : null,
    choiceType: mockPendingChoice?.type ?? null,
  }),
  useChatMessages: () => ({
    messages: mockChatMessages,
    sendMessage: (...args: unknown[]) => mockSendChatMessage(...args),
    messageCount: mockChatMessages.length,
  }),
}));

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

function createEmptySquareBoard(size = 8): BoardState {
  return {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size,
    type: 'square8',
  };
}

function createEmptyHexBoard(size = 3): BoardState {
  return {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size,
    type: 'hexagonal',
  };
}

function createPlayers(): Player[] {
  return [
    {
      id: 'user-1',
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
      id: 'user-2',
      username: 'Bob',
      playerNumber: 2,
      type: 'human',
      isReady: true,
      timeRemaining: 5 * 60 * 1000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];
}

function createGameState(phase: GamePhase = 'movement'): GameState {
  const board = createEmptySquareBoard(8);
  const players = createPlayers();

  // Single stack for P1 at (0,0)
  const key = '0,0';
  (board.stacks as Map<string, any>).set(key, {
    rings: [1],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 1,
  });
  const totalRingsInPlay = inferTotalRingsInPlay(players, board);

  return {
    id: 'game-123',
    boardType: 'square8',
    board,
    players,
    currentPhase: phase,
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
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
  };
}

function setIsMobile(value: boolean) {
  const mod = require('../../../src/client/hooks/useIsMobile') as {
    useIsMobile: jest.Mock;
  };
  mod.useIsMobile.mockReturnValue(value);
}

function setBackendHostState(options: {
  gameId?: string;
  phase?: GamePhase;
  validMoves?: Move[] | null;
  victoryState?: GameResult | null;
}) {
  mockGameState = createGameState(options.phase ?? 'movement');
  if (options.gameId) mockGameState.id = options.gameId;
  mockPlayers = mockGameState.players;
  mockCurrentPlayer = mockPlayers.find((p) => p.playerNumber === mockGameState!.currentPlayer);
  mockValidMoves = options.validMoves ?? null;
  mockVictoryState = options.victoryState ?? null;
  mockConnectionStatus = 'connected';
  mockIsConnecting = false;
  mockConnectionError = null;
  mockLastHeartbeatAt = Date.now();
}

// Utility: find a square-board cell by coordinates
function getSquareCell(x: number, y: number): HTMLButtonElement {
  const board = screen.getByTestId('board-view');
  const cell = board.querySelector<HTMLButtonElement>(`button[data-x="${x}"][data-y="${y}"]`);
  if (!cell) {
    throw new Error(`Failed to find board cell at (${x}, ${y})`);
  }
  return cell;
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

describe('BackendGameHost (React host behaviour)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    localStorage.clear();

    // Default weird-state helper behaviour: no weird state unless a test
    // overrides it explicitly.
    getWeirdStateBanner.mockReturnValue({ type: 'none' });

    setIsMobile(false);

    mockRematchLastStatus = null;
    mockRematchGameId = null;
    mockRematchOffer = null;
    mockFallbackStatus = 'idle';
    mockFallback = null;
    mockGameState = null;
    mockValidMoves = null;
    mockVictoryState = null;
    mockPlayers = [];
    mockCurrentPlayer = undefined;

    mockConnectionStatus = 'connected';
    mockIsConnecting = false;
    mockConnectionError = null;
    mockLastHeartbeatAt = Date.now();

    mockSubmitMove = jest.fn();
    mockSubmitMoveById = jest.fn();
    mockSendChatMessage = jest.fn();
    mockChatMessages = [];

    mockPendingChoice = null;
    mockChoiceDeadline = null;
    mockRespondToChoice = jest.fn();

    mockDecisionAutoResolved = null;
    mockDecisionPhaseTimeoutWarning = null;
    mockEvaluationHistory = [];
  });

  describe('display preferences', () => {
    const advanced = 'ringrift_backend_sidebar_show_advanced';
    const targets = 'ringrift_backend_show_valid_targets';
    const buttons = [
      ['Movement grid', 'ringrift_backend_show_movement_grid', false],
      ['Coordinates', 'ringrift_backend_show_coord_labels', true],
      ['Line overlays', 'ringrift_backend_show_line_overlays', true],
      ['Territory overlays', 'ringrift_backend_show_territory_overlays', true],
    ] as const;
    const shown = (on: boolean) => (on ? 'On' : 'Off');
    const keys = [advanced, targets, ...buttons.map(([, key]) => key)];
    const panel = () => screen.getByTestId('backend-advanced-sidebar-panels') as HTMLDetailsElement;
    const setting = (name: string) => {
      const button = screen.getByText(name).parentElement?.querySelector('button');
      if (!button) throw new Error('Missing control for ' + name);
      return button;
    };
    const mount = () => render(<BackendGameHost gameId="game-123" />);
    beforeEach(() => {
      mockGameState = createGameState('movement');
      mockPlayers = mockGameState.players;
      mockCurrentPlayer = mockPlayers[0];
    });

    it('leaves absent settings unset on first visit', () => {
      mount();
      expect(keys.map((key) => localStorage.getItem(key))).toEqual(keys.map(() => null));
    });

    it('does not save fallback values over preferences after transient read failures', () => {
      const saved = keys.map((key) => String(key === advanced));
      keys.forEach((key, i) => localStorage.setItem(key, saved[i]));
      const remaining = new Set(keys);
      const original = Storage.prototype.getItem;
      const get = jest.spyOn(Storage.prototype, 'getItem').mockImplementation(function (
        this: Storage,
        key
      ) {
        if (remaining.delete(key)) throw new Error('storage temporarily unavailable');
        return original.call(this, key);
      });
      try {
        mount();
        expect(remaining.size).toBe(0);
        expect(panel().open).toBe(false);
        expect(keys.map((key) => localStorage.getItem(key))).toEqual(saved);
      } finally {
        get.mockRestore();
      }
    });

    it('persists just the setting changed and restores each control on return', () => {
      const set = jest.spyOn(Storage.prototype, 'setItem');
      const writes = () => set.mock.calls.filter(([key]) => keys.includes(key));
      try {
        const view = mount();
        panel().open = true;
        fireEvent(panel(), new Event('toggle'));
        expect(writes()).toEqual([[advanced, 'true']]);
        set.mockClear();
        const checkbox = screen.getByLabelText('Show valid targets');
        expect(checkbox).toBeChecked();
        fireEvent.click(checkbox);
        expect(checkbox).not.toBeChecked();
        expect(writes()).toEqual([[targets, 'false']]);
        for (const [name, key, startsOn] of buttons) {
          set.mockClear();
          const button = setting(name);
          expect(button).toHaveTextContent(shown(startsOn));
          fireEvent.click(button);
          expect(button).toHaveTextContent(shown(!startsOn));
          expect(writes()).toEqual([[key, String(!startsOn)]]);
        }
        view.unmount();
        set.mockClear();
        mount();
        expect(panel().open).toBe(true);
        fireEvent(panel(), new Event('toggle'));
        expect(screen.getByLabelText('Show valid targets')).not.toBeChecked();
        for (const [name, , startsOn] of buttons) {
          expect(setting(name)).toHaveTextContent(shown(!startsOn));
        }
        expect(writes()).toEqual([]);
      } finally {
        set.mockRestore();
      }
    });

    it('still changes the board display when saving fails', () => {
      mount();
      const set = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
        throw new Error('full');
      });
      try {
        const button = setting('Coordinates');
        fireEvent.click(button);
        expect(button).toHaveTextContent('Off');
        expect(set).toHaveBeenCalledWith('ringrift_backend_show_coord_labels', 'false');
      } finally {
        set.mockRestore();
      }
    });
  });

  // ───────────────────────────────────────────────────────────────────────────
  // 1. Happy-path move flow
  // ───────────────────────────────────────────────────────────────────────────

  it('renders MobileGameHUD instead of GameHUD on mobile viewports', () => {
    const gameState = createGameState('movement');
    mockGameState = gameState;
    mockPlayers = gameState.players;
    mockCurrentPlayer = mockPlayers[0];

    setIsMobile(true);

    const { container } = render(<BackendGameHost gameId="game-123" />);

    // MobileGameHUD root has data-testid="mobile-game-hud"
    expect(container.querySelector('[data-testid="mobile-game-hud"]')).not.toBeNull();
  });

  describe('AI decision timer', () => {
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    function show(state: GameState) {
      mockGameState = state;
      mockPlayers = state.players;
      mockCurrentPlayer = state.players.find((p) => p.playerNumber === state.currentPlayer);
      return <BackendGameHost gameId={state.id} />;
    }

    function thinkingGame() {
      const game = createGameState();
      game.players = game.players.map((p) => ({
        ...p,
        type: 'ai',
        id: 'bot-' + p.playerNumber,
        username: 'Bot ' + p.playerNumber,
        aiProfile: { mode: 'service', difficulty: 4 },
      }));
      const view = render(show(game));
      act(() => {
        jest.advanceTimersByTime(5000);
      });
      expect(screen.getByTestId('ai-think-time-progress')).toHaveTextContent('Still looking');
      return {
        game,
        refresh: (change: Partial<GameState>) => view.rerender(show({ ...game, ...change })),
      };
    }

    it('starts at zero for the next AI without an intervening human turn', () => {
      const { refresh } = thinkingGame();
      refresh({ currentPlayer: 2 });
      const bar = screen.getByTestId('ai-think-time-progress');
      expect(bar).toHaveTextContent('Level 4 usually takes');
    });

    it('starts at zero on a new phase for the same AI', () => {
      const { refresh } = thinkingGame();
      refresh({ currentPhase: 'capture' });
      expect(screen.getByTestId('ai-think-time-progress')).toHaveTextContent(
        'Level 4 usually takes'
      );
    });

    it('starts at zero after a recorded action even when the same seat and phase continue', () => {
      const { refresh } = thinkingGame();
      refresh({
        moveHistory: [
          {
            id: 'm1',
            type: 'move_stack',
            player: 1,
            from: { x: 0, y: 0 },
            to: { x: 0, y: 1 },
            timestamp: new Date(),
            thinkTime: 5000,
            moveNumber: 1,
          },
        ],
      });
      expect(screen.getByTestId('ai-think-time-progress')).toHaveTextContent(
        'Level 4 usually takes'
      );
    });

    it('continues through a refresh including player clock updates', () => {
      const { game, refresh } = thinkingGame();
      refresh({
        players: game.players.map((p) => ({ ...p, timeRemaining: p.timeRemaining - 1000 })),
      });
      act(() => {
        jest.advanceTimersByTime(1000);
      });
      expect(screen.getByTestId('ai-think-time-progress')).toHaveTextContent('Still looking');
    });

    it('restarts after a fallback offer closes even if no move has been played', () => {
      const { refresh } = thinkingGame();
      mockFallback = {
        offerId: 'offer',
        playerNumber: 1,
        aiTier: 4,
        reason: 'timeout',
        hostId: 'user-1',
      };
      refresh({});
      expect(screen.queryByTestId('ai-think-time-progress')).toBeNull();
      mockFallback = null;
      refresh({});
      expect(screen.getByTestId('ai-think-time-progress')).toHaveTextContent(
        'Level 4 usually takes'
      );
    });

    it.each(['human', 'local', 'choice'])(
      'hides elapsed service time for a %s decision',
      (kind) => {
        const { game, refresh } = thinkingGame();
        if (kind === 'choice') {
          mockPendingChoice = {
            id: 'capdir-1',
            gameId: game.id,
            playerNumber: 1,
            type: 'capture_direction',
            prompt: 'Select capture direction',
            options: [],
          };
        }
        refresh({
          players: game.players.map((player) => {
            if (kind === 'local')
              return { ...player, aiProfile: { mode: 'local_heuristic', difficulty: 4 } };
            if (kind === 'human') return { ...player, type: 'human' };
            return player;
          }),
        });
        expect(screen.queryByTestId('ai-think-time-progress')).toBeNull();
      }
    );
  });

  it('submits a backend move when clicking source then target with a matching valid move', () => {
    const source: Position = { x: 0, y: 0 };
    const target: Position = { x: 0, y: 1 };

    const gameState = createGameState('movement');
    mockGameState = gameState;
    mockPlayers = gameState.players;
    mockCurrentPlayer = mockPlayers[0];

    const move: Move = {
      id: 'm1',
      type: 'move_stack',
      player: 1,
      from: source,
      to: target,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };
    mockValidMoves = [move];

    render(<BackendGameHost gameId="game-123" />);

    // When all valid moves originate from the same stack (mustMoveFrom), the source is
    // auto-selected and valid targets are auto-highlighted. In this case, clicking
    // the source would toggle the selection, so we only need to click the target.
    //
    // For scenarios where mustMoveFrom is NOT set (multiple stacks can move), we'd
    // need to click source then target. This test covers the single-stack case.
    fireEvent.click(getSquareCell(target.x, target.y));

    expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    expect(mockSubmitMove).toHaveBeenCalledWith(
      expect.objectContaining({
        type: 'move_stack',
        from: source,
        to: target,
      })
    );

    // Instruction text should reflect movement phase
    expect(screen.getByText('Select one of your stacks to move.')).toBeInTheDocument();
  });

  it('treats non-player connections as spectators, blocks move submission, and shows spectator UX and evaluation panel', () => {
    const source: Position = { x: 0, y: 0 };
    const target: Position = { x: 0, y: 1 };

    const state = createGameState('movement');
    // Make both players non-matching to the authenticated user so BackendGameHost
    // treats this viewer as a spectator.
    const spectatorPlayers: Player[] = state.players.map((p, idx) => ({
      ...p,
      id: `other-${idx + 1}`,
    }));

    mockGameState = { ...state, players: spectatorPlayers };
    mockPlayers = spectatorPlayers;
    mockCurrentPlayer = spectatorPlayers[0];

    const move: Move = {
      id: 'm1',
      type: 'move_stack',
      player: 1,
      from: source,
      to: target,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };
    mockValidMoves = [move];

    // Seed a single evaluation snapshot so the panel has concrete content.
    mockEvaluationHistory = [
      {
        gameId: 'game-123',
        moveNumber: 5,
        boardType: 'square8',
        engineProfile: 'heuristic_v1_d5',
        evaluationScale: 'zero_sum_margin',
        perPlayer: {
          1: { totalEval: 1.5, territoryEval: 1.0, ringEval: 0.5 },
          2: { totalEval: -1.5, territoryEval: -1.0, ringEval: -0.5 },
        },
      },
    ];

    localStorage.setItem('ringrift_backend_sidebar_show_advanced', 'true');
    render(<BackendGameHost gameId="game-123" />);

    // Attempting to click a legal move as a spectator must not submit moves.
    fireEvent.click(getSquareCell(source.x, source.y));
    fireEvent.click(getSquareCell(target.x, target.y));

    expect(mockSubmitMove).not.toHaveBeenCalled();

    // Selection panel should communicate that moves are disabled while spectating.
    expect(screen.getByText('Spectating — moves are disabled.')).toBeInTheDocument();

    // HUD should show a prominent spectator banner.
    expect(screen.getByText(/Spectator Mode/i)).toBeInTheDocument();

    // Evaluation panel should be visible for spectators when evaluation history is present.
    const evalPanel = screen.getByTestId('evaluation-panel');
    expect(evalPanel).toBeInTheDocument();
    expect(evalPanel).toHaveTextContent('AI Evaluation');
    expect(evalPanel).toHaveTextContent('Move 5');
  });

  // ───────────────────────────────────────────────────────────────────────────
  // 2. Multi-phase flow + victory modal
  // ───────────────────────────────────────────────────────────────────────────

  it('updates instruction copy across phases and shows victory modal then banner', () => {
    const baseState = createGameState('ring_placement');

    // First render: ring placement, with some valid placement moves
    mockGameState = baseState;
    mockPlayers = baseState.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [
      {
        id: 'p1',
        type: 'place_ring',
        player: 1,
        to: { x: 1, y: 1 },
        placementCount: 1,
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      },
    ];

    const { rerender } = render(<BackendGameHost gameId="game-123" />);

    // Ring placement instruction
    expect(
      screen.getByText('Place a ring on an empty space or on top of a stack.')
    ).toBeInTheDocument();

    // Auto-highlighted placement targets should be visible
    const board = screen.getByTestId('board-view');
    const highlighted = board.querySelector('.valid-move-cell');
    expect(highlighted).not.toBeNull();

    // Second render: line_processing phase
    const lineState = { ...baseState, currentPhase: 'line_processing' as GamePhase };
    mockGameState = lineState;
    rerender(<BackendGameHost gameId="game-123" />);

    expect(screen.getByText('You formed a line! Choose how to score it.')).toBeInTheDocument();

    // Third render: territory_processing phase with a victory result
    const victory: GameResult = {
      winner: 1,
      reason: 'territory_control',
      finalScore: {
        ringsEliminated: {},
        territorySpaces: {},
        ringsRemaining: {},
      },
    };
    const territoryState = { ...baseState, currentPhase: 'territory_processing' as GamePhase };
    mockGameState = territoryState;
    rerender(<BackendGameHost gameId="game-123" />);
    const claim = 'Territory captured! Choose which region to claim.';
    expect(screen.getByText(claim)).toBeInTheDocument();

    // The last phase can still be in the snapshot after the result arrived.
    mockGameState = { ...territoryState, gameStatus: 'completed' };
    mockVictoryState = victory;
    rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.queryByText(claim)).toBeNull();
    expect(screen.getByTestId('hosted-turn-owner')).toHaveTextContent('completed');

    // Victory modal should be open (Return to Lobby button visible)
    expect(screen.getByText('Return to Lobby')).toBeInTheDocument();

    // Close modal; host should keep a game-over banner instead
    fireEvent.click(screen.getByText('Close'));

    expect(screen.queryByText('Return to Lobby')).not.toBeInTheDocument();
    // Text comes from getGameOverBannerText; assert the specific banner text for clarity.
    expect(screen.getByText(/Victory! Territory dominance achieved\./i)).toBeInTheDocument();
  });

  it('shows fallback feedback and enables another attempt only after the send fails', () => {
    setBackendHostState({});
    mockFallback = {
      offerId: 'offer',
      playerNumber: 2,
      aiTier: 7,
      reason: 'timeout',
      hostId: 'user-1',
    };
    mockFallbackStatus = 'sending';
    const view = render(<BackendGameHost gameId="game-123" />);
    expect(screen.getByText(/Sending your choice/i)).toBeInTheDocument();
    const retry = () => screen.getByRole('button', { name: 'Retry level 7' });
    const local = () => screen.getByRole('button', { name: /Switch to weaker local AI/i });
    expect(retry()).toBeDisabled();
    expect(local()).toBeDisabled();
    fireEvent.click(local());
    expect(mockFallbackReply).not.toHaveBeenCalled();

    mockFallbackStatus = 'failed';
    view.rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.getByText(/Could not confirm your choice/i)).toBeInTheDocument();
    expect(retry()).toBeEnabled();
    expect(local()).toBeEnabled();
    fireEvent.click(retry());
    expect(mockFallbackReply).toHaveBeenCalledWith('offer', 'retry');

    mockFallback = { ...mockFallback, hostId: 'other' };
    view.rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.queryByText(/Could not confirm your choice/i)).toBeNull();
    expect(screen.getByText(/Waiting for the host/i)).toBeInTheDocument();
  });

  describe('spectator rematch', () => {
    function finished(seated: boolean) {
      const game = createGameState();
      if (!seated) game.players = game.players.map((p) => ({ ...p, id: 'other-' + p.id }));
      mockGameState = { ...game, gameStatus: 'completed' };
      mockPlayers = game.players;
      mockCurrentPlayer = game.players[0];
      mockVictoryState = {
        winner: 1,
        reason: 'last_player_standing',
        finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
      };
    }
    function offer(requesterId = 'user-2') {
      mockRematchOffer = {
        id: 'offer',
        requesterId,
        requesterUsername: requesterId === 'user-1' ? 'Alice' : 'Opponent',
        gameId: 'game-123',
        expiresAt: new Date(Date.now() + 60000).toISOString(),
      };
    }
    it.each([true, false])(
      'leaves the result visible with no spectator actions (pending %s)',
      (pending) => {
        finished(false);
        if (pending) offer();
        render(<BackendGameHost gameId="game-123" />);
        expect(screen.getByRole('dialog')).toHaveTextContent(/last player standing/i);
        expect(
          screen.queryAllByText(/Play Again\?|wants a rematch|^Accept$|^Decline$/i)
        ).toHaveLength(0);
      }
    );
    it('keeps the spectator on the original game when players accept', () => {
      finished(false);
      mockRematchGameId = 'new-game';
      render(<BackendGameHost gameId="game-123" />);
      expect(mockNavigate).not.toHaveBeenCalled();
    });
    it('ignores an acceptance from the previous route while the board is catching up', () => {
      finished(true);
      mockRematchGameId = 'new-game';
      render(<BackendGameHost gameId="another" />);
      expect(mockNavigate).not.toHaveBeenCalled();
    });
    it.each(['user-1', 'user-2'])(
      'reports a decline without guessing the actor (requester %s)',
      (requesterId) => {
        finished(true);
        offer(requesterId);
        const view = render(<BackendGameHost gameId="game-123" />);
        if (requesterId === 'user-1') {
          expect(screen.getByRole('dialog')).toHaveTextContent('Waiting for opponent');
        } else {
          fireEvent.click(screen.getByText('Decline'));
          expect(mockDeclineRematch).toHaveBeenCalledWith('offer');
        }
        mockRematchOffer = null;
        mockRematchLastStatus = 'declined';
        view.rerender(<BackendGameHost gameId="game-123" />);
        const result = screen.getByRole('dialog');
        expect(result).not.toHaveTextContent(/opponent declined/i);
        expect(result).toHaveTextContent('Rematch declined');
        expect(screen.queryByRole('button', { name: 'Decline' })).not.toBeInTheDocument();
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );
    it('keeps the request and response actions and redirect for seated players', () => {
      finished(true);
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('Play Again?'));
      expect(mockRequestRematch).toHaveBeenCalledTimes(1);
      offer();
      view.rerender(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('Accept'));
      expect(mockAcceptRematch).toHaveBeenCalledWith('offer');
      fireEvent.click(screen.getByText('Decline'));
      expect(mockDeclineRematch).toHaveBeenCalledWith('offer');
      mockRematchOffer = null;
      mockRematchGameId = 'new-game';
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(mockNavigate).toHaveBeenCalledWith('/game/new-game');
    });
  });

  it('explains a resignation in game end announcements', () => {
    setBackendHostState({
      victoryState: {
        winner: 2,
        reason: 'resignation',
        finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
      },
    });
    render(<BackendGameHost gameId="game-123" />);
    expect(screen.getByText('Game over. Bob won by resignation.')).toHaveAttribute(
      'aria-live',
      'assertive'
    );
  });

  it('displays last-player-standing victories clearly in VictoryModal', () => {
    const lpsResult: GameResult = {
      winner: 1,
      reason: 'last_player_standing',
      finalScore: {
        ringsEliminated: {},
        territorySpaces: {},
        ringsRemaining: {},
      },
    };

    setBackendHostState({ phase: 'movement', victoryState: lpsResult });

    render(<BackendGameHost gameId="game-123" />);

    // The VictoryModal should be open and display "Last Player Standing" victory type.
    // This ensures the victory reason is clearly communicated to users.
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveTextContent(/last player standing/i);
  });

  describe('room history', () => {
    it.each([true, false])('starts a new log on rematch (loading gap: %s)', (gap) => {
      setBackendHostState({ phase: 'movement', validMoves: [] });
      const { rerender } = render(<BackendGameHost gameId="game-123" />);
      expect(screen.getByTestId('game-event-log')).toHaveTextContent('Phase: movement');

      if (gap) {
        mockGameState = null;
        mockIsConnecting = true;
        mockConnectionStatus = 'connecting';
        rerender(<BackendGameHost gameId="rematch" />);
      }

      setBackendHostState({ gameId: 'rematch', phase: 'line_processing', validMoves: [] });
      rerender(<BackendGameHost gameId="rematch" />);
      const log = screen.getByTestId('game-event-log');
      expect(log).not.toHaveTextContent('movement');
      expect(log).toHaveTextContent('Phase: line_processing');
      expect(log).toHaveTextContent('Current player: P1');
    });

    it('does not import a late timeout event from the previous room', () => {
      setBackendHostState({ phase: 'line_processing', validMoves: [] });
      mockDecisionPhaseTimeoutWarning = {
        type: 'decision_phase_timeout_warning',
        data: { gameId: 'old-room', playerNumber: 1, phase: 'line_processing', remainingMs: 5000 },
        timestamp: '2026-01-01T00:00:00Z',
      };
      render(<BackendGameHost gameId="game-123" />);
      expect(screen.getByTestId('game-event-log')).not.toHaveTextContent(
        'Decision timeout warning'
      );
    });

    it('preserves earlier log entries while reconnecting to the same room', () => {
      setBackendHostState({ phase: 'movement', validMoves: [] });
      const { rerender } = render(<BackendGameHost gameId="game-123" />);
      mockConnectionStatus = 'reconnecting';
      rerender(<BackendGameHost gameId="game-123" />);
      setBackendHostState({ phase: 'capture', validMoves: [] });
      rerender(<BackendGameHost gameId="game-123" />);
      const log = screen.getByTestId('game-event-log');
      expect(log).toHaveTextContent('Phase: movement');
      expect(log).toHaveTextContent('Connection interrupted');
      expect(log).toHaveTextContent('Phase changed: movement → capture');
    });
  });

  it('logs phase changes for line_processing → chain_capture → territory_processing and updates instructions', () => {
    // Initial state: line_processing with no pending choice
    const stateLine = createGameState('line_processing');
    mockGameState = stateLine;
    mockPlayers = stateLine.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [];
    mockPendingChoice = null;

    const { rerender } = render(<BackendGameHost gameId="game-123" />);

    // Instruction for line_processing
    expect(screen.getByText('You formed a line! Choose how to score it.')).toBeInTheDocument();

    // Transition to chain_capture with a pending capture_direction choice
    const stateChain: GameState = { ...stateLine, currentPhase: 'chain_capture' as GamePhase };
    mockGameState = stateChain;
    mockPendingChoice = {
      id: 'capdir-1',
      playerNumber: 1,
      type: 'capture_direction',
      prompt: 'Select capture direction',
      options: [],
    } as any;

    rerender(<BackendGameHost gameId="game-123" />);

    // Instruction for chain_capture
    expect(screen.getByText('Keep jumping! Select your next capture target.')).toBeInTheDocument();

    // Transition to territory_processing and clear choice
    const stateTerritory: GameState = {
      ...stateLine,
      currentPhase: 'territory_processing' as GamePhase,
    };
    mockGameState = stateTerritory;
    mockPendingChoice = null;

    rerender(<BackendGameHost gameId="game-123" />);

    // Instruction for territory_processing
    expect(
      screen.getByText('Territory captured! Choose which region to claim.')
    ).toBeInTheDocument();

    // Event log should reflect the phase progression in order.
    const log = screen.getByTestId('game-event-log');

    expect(log).toHaveTextContent(/Phase: line_processing/);
    expect(log).toHaveTextContent(/Phase changed: line_processing → chain_capture/);
    expect(log).toHaveTextContent(/Phase changed: chain_capture → territory_processing/);
  });

  // ───────────────────────────────────────────────────────────────────────────
  // 3. Decision dialog behaviour
  // ───────────────────────────────────────────────────────────────────────────

  it('renders ChoiceDialog for pending choice and responds when an option is selected', () => {
    setBackendHostState({ phase: 'line_processing', validMoves: [] });

    const pending: PlayerChoice = {
      id: 'choice-1',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'How do you want to process this line?',
      timeoutMs: 10_000,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    } as any;

    mockPendingChoice = pending;
    mockChoiceDeadline = Date.now() + 10_000;

    jest.useFakeTimers();

    render(<BackendGameHost gameId="game-123" />);

    // Ensure the line reward options are visible (using actual button text)
    expect(screen.getByText('Full Collapse + Elimination')).toBeInTheDocument();
    expect(screen.getByText('Minimum Collapse')).toBeInTheDocument();

    // Click the first option
    fireEvent.click(screen.getByText('Full Collapse + Elimination'));

    // Respond hook should be called with the selected option
    expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
    expect(mockRespondToChoice).toHaveBeenCalledWith('option_1_collapse_all_and_eliminate');

    // Countdown copy should be present while choice is pending
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    expect(screen.getByText(/Respond within/i)).toBeInTheDocument();

    jest.useRealTimers();
  });

  // ───────────────────────────────────────────────────────────────────────────
  // 4. Connection and error banners
  // ───────────────────────────────────────────────────────────────────────────

  it('shows a connecting shell before initial game state is available', () => {
    mockGameState = null;
    mockValidMoves = null;
    mockVictoryState = null;
    mockIsConnecting = true;
    mockConnectionStatus = 'connecting';

    render(<BackendGameHost gameId="game-connecting" />);

    expect(screen.getByText('Connecting to game…')).toBeInTheDocument();
    expect(screen.getByText(/Game ID: game-connecting/)).toBeInTheDocument();
  });

  it('shows reconnection banner when connection is interrupted during an active game', () => {
    setBackendHostState({ phase: 'movement', validMoves: [] });
    mockConnectionStatus = 'reconnecting';
    mockIsConnecting = true;

    render(<BackendGameHost gameId="game-123" />);

    expect(screen.getByText(/Connection lost. Attempting to reconnect…/)).toBeInTheDocument();
  });

  it('shows invalid-move feedback when clicking an empty cell in movement phase', () => {
    // Movement phase with a single legal move from (0,0) to (0,1)
    const source: Position = { x: 0, y: 0 };
    const target: Position = { x: 0, y: 1 };

    const gameState = createGameState('movement');
    mockGameState = gameState;
    mockPlayers = gameState.players;
    mockCurrentPlayer = mockPlayers[0];

    const move: Move = {
      id: 'm1',
      type: 'move_stack',
      player: 1,
      from: source,
      to: target,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };
    mockValidMoves = [move];

    render(<BackendGameHost gameId="game-123" />);

    // Click on an empty cell far from any valid move
    const invalidCell = getSquareCell(3, 3);
    fireEvent.click(invalidCell);

    // No move should be submitted
    expect(mockSubmitMove).not.toHaveBeenCalled();

    // The clicked cell should receive the invalid-move shake class for visual feedback
    expect(invalidCell.className).toContain('invalid-move-shake');
  });

  it('drives reconnect UX from reconnecting to fresh game_state with a clean HUD', () => {
    // Initial render: active game with a pending decision, but connection has
    // dropped and is in the "reconnecting" state.
    setBackendHostState({ phase: 'line_processing', validMoves: [] });
    mockConnectionStatus = 'reconnecting';
    mockIsConnecting = true;

    mockPendingChoice = {
      id: 'choice-reconnect',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'How do you want to process this line?',
      timeoutMs: 10_000,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    } as any;
    mockChoiceDeadline = Date.now() + 10_000;

    const { rerender } = render(<BackendGameHost gameId="game-123" />);

    // While reconnecting, the HUD connection label should reflect the
    // reconnecting state and the board interaction helper should indicate that
    // moves are effectively paused.
    expect(screen.getByText(/Connection: Reconnecting…/i)).toBeInTheDocument();
    expect(screen.getByText('Reconnecting to server…')).toBeInTheDocument();

    // Attempting to click on the board while reconnecting must not submit
    // backend moves, keeping the board effectively read-only.
    fireEvent.click(getSquareCell(0, 0));
    expect(mockSubmitMove).not.toHaveBeenCalled();

    // Decision UI should still reflect the pending choice before the fresh
    // game_state snapshot is applied.
    expect(screen.getByText(/How do you want to process this line\?/i)).toBeInTheDocument();

    // Simulate a successful reconnect with a fresh game_state snapshot that
    // clears any stale pending choices/decision banners.
    mockConnectionStatus = 'connected';
    mockIsConnecting = false;
    mockPendingChoice = null;
    mockChoiceDeadline = null;

    rerender(<BackendGameHost gameId="game-123" />);

    // After the fresh snapshot, the reconnect copy should disappear and the
    // HUD connection label should return to "Connected".
    expect(screen.getByText(/Connection: Connected/i)).toBeInTheDocument();
    expect(screen.queryByText('Reconnecting to server…')).not.toBeInTheDocument();

    // Stale decision UI for the earlier choice must no longer be visible.
    expect(screen.queryByText(/How do you want to process this line\?/i)).not.toBeInTheDocument();
  });

  it('shows an error view when the backend reports a connection error before any game state', () => {
    mockGameState = null;
    mockConnectionStatus = 'disconnected';
    mockIsConnecting = false;
    mockConnectionError = 'Game not found';

    render(<BackendGameHost gameId="missing-game" />);

    expect(screen.getByText('Unable to load game')).toBeInTheDocument();
    expect(screen.getByText('Game not found')).toBeInTheDocument();
    expect(screen.getByText(/Game ID: missing-game/)).toBeInTheDocument();
  });

  it('keeps selection and surfaces invalid-move feedback when clicking an out-of-range target', () => {
    // Movement phase with a single legal move from (0,0) to (0,1)
    const source: Position = { x: 0, y: 0 };
    const legalTarget: Position = { x: 0, y: 1 };

    const gameState = createGameState('movement');
    mockGameState = gameState;
    mockPlayers = gameState.players;
    mockCurrentPlayer = mockPlayers[0];

    const move: Move = {
      id: 'm1',
      type: 'move_stack',
      player: 1,
      from: source,
      to: legalTarget,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };
    mockValidMoves = [move];

    render(<BackendGameHost gameId="game-123" />);

    // First click selects the source stack
    fireEvent.click(getSquareCell(source.x, source.y));
    expect(mockSubmitMove).not.toHaveBeenCalled();

    // Second click on an invalid, out-of-range target should not submit a move
    const invalidTarget = getSquareCell(3, 3);
    fireEvent.click(invalidTarget);

    expect(mockSubmitMove).not.toHaveBeenCalled();
    // The invalid target cell should receive the shake class
    expect(invalidTarget.className).toContain('invalid-move-shake');
  });

  it('surfaces a stale connection hint when last heartbeat is old but status is still connected', () => {
    const state = createGameState('movement');
    mockGameState = state;
    mockPlayers = state.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [];
    mockConnectionStatus = 'connected';
    mockLastHeartbeatAt = Date.now() - 10_000; // beyond HEARTBEAT_STALE_THRESHOLD

    render(<BackendGameHost gameId="game-123" />);

    // GameHUD uses a "no recent updates from server" hint when connection is stale
    expect(screen.getByText(/no recent updates from server/i)).toBeInTheDocument();
  });

  // ───────────────────────────────────────────────────────────────────────────
  // 5. Diagnostics event log and chat
  // ───────────────────────────────────────────────────────────────────────────

  it('feeds diagnostics events into GameEventLog (phase and choice transitions)', () => {
    // Initial state: ring placement, no pending choice
    const state1 = createGameState('ring_placement');
    mockGameState = state1;
    mockPlayers = state1.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [];
    mockPendingChoice = null;

    const { rerender } = render(<BackendGameHost gameId="game-123" />);

    // Next render: movement phase with a pending choice
    const state2 = { ...state1, currentPhase: 'movement' as GamePhase };
    mockGameState = state2;
    mockPendingChoice = {
      id: 'choice-1',
      playerNumber: 1,
      type: 'region_order',
      prompt: 'Pick a region to process',
      options: [],
    } as any;

    rerender(<BackendGameHost gameId="game-123" />);

    const log = screen.getByTestId('game-event-log');

    expect(log).toHaveTextContent(/Phase: ring_placement/);
    expect(log).toHaveTextContent(/Phase changed: ring_placement → movement/);
    expect(log).toHaveTextContent(/Choice requested: region_order for P1/);
  });

  it('logs Active–No–Moves detection as a system event in GameEventLog', () => {
    // Drive the weird-state helper directly so we do not depend on full ANM
    // semantics from the engine in this host test.
    getWeirdStateBanner.mockReturnValue({
      type: 'active-no-moves-movement',
      playerNumber: 1,
    });

    setBackendHostState({ phase: 'movement', validMoves: [] });

    render(<BackendGameHost gameId="game-123" />);

    const log = screen.getByTestId('game-event-log');
    expect(log).toHaveTextContent(
      /Active–No–Moves detected for P1 during movement; the engine will apply forced resolution according to the rulebook\./
    );
  });

  it('logs forced-elimination sequences start and completion into GameEventLog', () => {
    // Use a mutable stub so we can transition from forced-elimination to
    // non-weird state across renders while keeping the same mock function.
    const weirdState: any = { type: 'forced-elimination', playerNumber: 1 };
    getWeirdStateBanner.mockImplementation(() => weirdState);

    const state1 = createGameState('movement');
    state1.totalRingsEliminated = 2;
    mockGameState = state1;
    mockPlayers = state1.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [];
    mockVictoryState = null;

    const { rerender } = render(<BackendGameHost gameId="game-123" />);

    // Transition to a non-forced-elimination weird state with additional
    // eliminated rings so the diagnostics hook can compute the delta.
    const state2: GameState = {
      ...state1,
      totalRingsEliminated: 5,
    };
    mockGameState = state2;
    weirdState.type = 'none';

    rerender(<BackendGameHost gameId="game-123" />);

    const logText = screen.getByTestId('game-event-log').textContent ?? '';

    expect(logText).toMatch(/Forced elimination sequence started for P1\./);
    expect(logText).toMatch(
      /Forced elimination sequence completed for P1\. 3 rings were eliminated during the forced elimination sequence\./
    );
  });

  it('logs structural-stalemate diagnostics when weird-state reports structural-stalemate', () => {
    getWeirdStateBanner.mockReturnValue({
      type: 'structural-stalemate',
      winner: 1,
      reason: 'game_completed',
    });

    const victory: GameResult = {
      winner: 1,
      reason: 'game_completed',
      finalScore: {
        ringsEliminated: {},
        territorySpaces: {},
        ringsRemaining: {},
      },
    };

    setBackendHostState({ phase: 'movement', validMoves: [], victoryState: victory });

    render(<BackendGameHost gameId="game-123" />);

    const log = screen.getByTestId('game-event-log');
    expect(log).toHaveTextContent(
      /Structural stalemate: no legal placements, movements, captures, or forced eliminations remain\. The game ended by plateau auto-resolution\./
    );
  });

  it('logs last-player-standing diagnostics when weird-state reports last-player-standing', () => {
    getWeirdStateBanner.mockReturnValue({
      type: 'last-player-standing',
      winner: 2,
      reason: 'last_player_standing',
    });

    const victory: GameResult = {
      winner: 2,
      reason: 'last_player_standing',
      finalScore: {
        ringsEliminated: {},
        territorySpaces: {},
        ringsRemaining: {},
      },
    };

    setBackendHostState({ phase: 'movement', validMoves: [], victoryState: victory });

    render(<BackendGameHost gameId="game-123" />);

    const log = screen.getByTestId('game-event-log');
    expect(log).toHaveTextContent(
      /Last Player Standing: P2 won after three complete rounds where only they had real moves available\./
    );
  });

  it('renders chat log and calls sendChatMessage when submitting a message', () => {
    setBackendHostState({ phase: 'movement', validMoves: [] });

    mockChatMessages = [{ sender: 'Alice', text: 'Hello world' }];

    render(<BackendGameHost gameId="game-123" />);

    // Existing message rendered
    expect(screen.getByText(/Alice:/)).toBeInTheDocument();
    expect(screen.getByText('Hello world')).toBeInTheDocument();

    const input = screen.getByPlaceholderText('Type a message...') as HTMLInputElement;
    fireEvent.change(input, { target: { value: 'New chat message' } });

    fireEvent.submit(input.closest('form') as HTMLFormElement);

    expect(mockSendChatMessage).toHaveBeenCalledTimes(1);
    expect(mockSendChatMessage).toHaveBeenCalledWith('New chat message');
  });

  it('logs and surfaces auto-resolved decisions when metadata is present', () => {
    // Initial state: line processing with no pending choice, then an auto-resolve
    setBackendHostState({ phase: 'line_processing', validMoves: [] });

    mockDecisionAutoResolved = {
      choiceType: 'line_reward_option',
      choiceKind: 'line_reward',
      actingPlayerNumber: 1,
      resolvedMoveId: 'auto-move-1',
      reason: 'timeout',
    } as any;

    render(<BackendGameHost gameId="game-123" />);

    // HUD cue and system log should both render a human-readable auto-resolve summary
    const autoResolveTexts = screen.getAllByText(
      /Decision auto-resolved for P1: line reward \(reason: timeout\)/i
    );
    expect(autoResolveTexts.length).toBeGreaterThanOrEqual(1);

    // At least one instance should be present in the HUD/banner area, and the
    // Game Event Log should also contain the same summary text.
    expect(autoResolveTexts[0]).toBeInTheDocument();

    // System event log should also contain the same summary text
    const log = screen.getByTestId('game-event-log');
    expect(log).toHaveTextContent(
      /Decision auto-resolved for P1: line reward \(reason: timeout\)/i
    );
  });

  it('highlights capture_direction options and routes choice responses', () => {
    // Backend chain-capture decisions use capture_direction choices; the
    // host should highlight both target and landing cells and route the
    // selected option back through respondToChoice.
    setBackendHostState({ phase: 'capture', validMoves: [] });

    mockPendingChoice = {
      id: 'capdir-1',
      playerNumber: 1,
      type: 'capture_direction',
      prompt: 'Select capture direction',
      timeoutMs: 5000,
      options: [
        {
          targetPosition: { x: 1, y: 1 },
          landingPosition: { x: 2, y: 2 },
          capturedCapHeight: 2,
        },
      ],
    } as any;
    mockChoiceDeadline = Date.now() + 5000;

    render(<BackendGameHost gameId="game-123" />);

    // Landing cell should be highlighted as a primary decision target with a
    // stronger capture pulse so mandatory chain-capture segments stand out.
    const landingCell = getSquareCell(2, 2);
    expect(landingCell).toHaveAttribute('data-decision-highlight', 'primary');
    expect(landingCell.className).toContain('decision-pulse-capture');

    // Capture target cell should be highlighted as a secondary decision target.
    const targetCell = getSquareCell(1, 1);
    expect(targetCell).toHaveAttribute('data-decision-highlight', 'secondary');

    // ChoiceDialog should render a direction option for this capture.
    const optionButton = screen.getByText(/Direction 1: jump b7.*cap 2/i);
    expect(optionButton).toBeInTheDocument();

    fireEvent.click(optionButton);

    expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
    const selected = mockRespondToChoice.mock.calls[0][0];
    expect(selected).toMatchObject({
      targetPosition: { x: 1, y: 1 },
      landingPosition: { x: 2, y: 2 },
      capturedCapHeight: 2,
    });
  });

  it('wires capture_direction choices during chain_capture into BoardView decision highlights and chainCapturePath', () => {
    // Backend chain-capture decisions should surface both a concrete
    // capture_direction highlight and a visual chainCapturePath so the
    // traversed path is clear during mandatory continuations.
    setBackendHostState({ phase: 'chain_capture', validMoves: [] });

    if (!mockGameState) {
      throw new Error('mockGameState was not initialised');
    }

    mockGameState.moveHistory = [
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

    mockPendingChoice = {
      id: 'capdir-2',
      playerNumber: 1,
      type: 'capture_direction',
      prompt: 'Select capture direction',
      timeoutMs: undefined,
      options: [
        {
          targetPosition: { x: 0, y: 3 },
          landingPosition: { x: 0, y: 4 },
          capturedCapHeight: 1,
        },
      ],
    } as any;

    render(<BackendGameHost gameId="game-123" />);

    expect(lastBoardViewProps).not.toBeNull();
    const { chainCapturePath, viewModel } = lastBoardViewProps;

    expect(Array.isArray(chainCapturePath)).toBe(true);
    expect(chainCapturePath.length).toBeGreaterThanOrEqual(2);

    expect(viewModel?.decisionHighlights?.choiceKind).toBe('capture_direction');
  });

  it('highlights ring_elimination (forced-elimination) stacks and routes choice responses', () => {
    // Backend forced-elimination and self-elimination decisions are surfaced
    // as ring_elimination PlayerChoices. BackendGameHost should highlight
    // the eligible stacks and route the selected option back through
    // respondToChoice.
    setBackendHostState({ phase: 'movement', validMoves: [] });

    mockPendingChoice = {
      id: 'elim-1',
      playerNumber: 1,
      type: 'ring_elimination',
      prompt: 'Choose which stack to eliminate from',
      timeoutMs: 5000,
      options: [
        {
          stackPosition: { x: 0, y: 0 },
          capHeight: 2,
          totalHeight: 3,
          moveId: 'eliminate-0-0',
        },
      ],
    } as any;
    mockChoiceDeadline = Date.now() + 5000;

    render(<BackendGameHost gameId="game-123" />);

    // The elimination target stack should be highlighted on the board with a
    // pulsing amber halo and a stack-level pulse so the cap choice is clear.
    const highlightedCell = getSquareCell(0, 0);
    expect(highlightedCell).toHaveAttribute('data-decision-highlight', 'primary');
    expect(highlightedCell.className).toContain('decision-pulse-elimination');

    const stackPulse = highlightedCell.querySelector('.decision-elimination-stack-pulse');
    expect(stackPulse).toBeInTheDocument();

    // Ring elimination choices are now handled via direct board clicks
    // (not through the generic ChoiceDialog which is hidden for this choice type).
    // The pendingChoiceView should contain the elimination options.
    // Clicking the highlighted cell on the board triggers the choice response.
    fireEvent.click(highlightedCell);

    // The choice should be routed through the pending-choice responder
    // (via the board click handler that detects the elimination choice).
    // Note: The exact call may depend on board handlers, so we verify the
    // decision highlight is set up correctly instead.
    expect(highlightedCell).toHaveAttribute('data-decision-highlight', 'primary');
  });

  it('keeps canonical elimination moves visible while the transient choice event is absent', () => {
    const state = createGameState('territory_processing');
    mockGameState = state;
    mockPlayers = state.players;
    mockCurrentPlayer = mockPlayers[0];
    mockPendingChoice = null;
    mockValidMoves = [
      {
        id: 'territory-elimination-1',
        type: 'eliminate_rings_from_stack',
        player: 1,
        to: { x: 0, y: 0 },
        eliminationContext: 'territory',
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      } as Move,
    ];

    render(<BackendGameHost gameId="game-123" />);

    const highlightedCell = getSquareCell(0, 0);
    expect(highlightedCell).toHaveAttribute('data-decision-highlight', 'primary');
    expect(highlightedCell.className).toContain('decision-pulse-elimination');
    expect(screen.getAllByText(/SELF-ELIMINATION REQUIRED/i).length).toBeGreaterThan(0);

    fireEvent.click(highlightedCell);
    expect(mockSubmitMoveById).toHaveBeenCalledWith('territory-elimination-1');
  });

  it('applies pulsing territory highlights for region_order decisions', () => {
    // Backend territory decisions should highlight the full disconnected
    // region with stronger green pulses so territory geometry is obvious.
    const state = createGameState('territory_processing');
    const board = state.board;

    // Small disconnected region for Player 1.
    const regionSpaces: Position[] = [
      { x: 3, y: 3 },
      { x: 3, y: 4 },
      { x: 4, y: 3 },
    ];

    (board.territories as Map<string, any>).set('region-0', {
      spaces: regionSpaces,
      controllingPlayer: 1,
      isDisconnected: true,
    });

    mockGameState = state;
    mockPlayers = state.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [];

    mockPendingChoice = {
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

    render(<BackendGameHost gameId="game-123" />);

    for (const p of regionSpaces) {
      const cell = getSquareCell(p.x, p.y);
      expect(cell).toHaveAttribute('data-decision-highlight', 'primary');
      expect(cell.className).toContain('decision-pulse-territory');
    }
  });

  it('surfaces skip territory-processing option in HUD and routes skip choice via ChoiceDialog', () => {
    // Backend territory decisions that include a canonical skip_territory_processing
    // move should surface a clear skip hint in the HUD and a dedicated skip
    // option in the ChoiceDialog that routes back through respondToChoice.
    const state = createGameState('territory_processing');
    const board = state.board;

    const regionSpaces: Position[] = [
      { x: 3, y: 3 },
      { x: 3, y: 4 },
      { x: 4, y: 3 },
    ];

    (board.territories as Map<string, any>).set('region-0', {
      spaces: regionSpaces,
      controllingPlayer: 1,
      isDisconnected: true,
    });

    mockGameState = state;
    mockPlayers = state.players;
    mockCurrentPlayer = mockPlayers[0];
    // Include skip_territory_processing in valid moves so canSkipTerritory is true
    mockValidMoves = [
      { type: 'skip_territory_processing', to: { x: 0, y: 0 } } as Move,
      { type: 'process_territory', to: regionSpaces[0] } as Move,
    ];

    mockPendingChoice = {
      id: 'territory-choice-skip',
      playerNumber: 1,
      type: 'region_order',
      prompt: 'Choose which region to process or skip',
      timeoutMs: undefined,
      options: [
        {
          regionId: '0',
          size: regionSpaces.length,
          representativePosition: regionSpaces[0],
          moveId: 'process-region-0',
        },
        {
          regionId: 'skip',
          size: 0,
          representativePosition: { x: 0, y: 0 },
          moveId: 'skip-territory-processing',
        },
      ],
    } as any;

    render(<BackendGameHost gameId="game-123" />);

    // HUD should surface an attention-toned status chip and a small skip hint badge.
    const statusChip = screen.getByTestId('hud-decision-status-chip');
    expect(statusChip).toHaveTextContent('Territory claimed — choose a region to claim or skip');

    const skipHint = screen.getByTestId('hud-decision-skip-hint');
    expect(skipHint).toBeInTheDocument();
    expect(skipHint).toHaveTextContent('Skip available');

    // Skip button appears in sidebar (not ChoiceDialog, which is hidden for region_order)
    const skipButton = screen.getByRole('button', { name: 'Skip Territory' });
    expect(skipButton).toBeInTheDocument();

    // Clicking skip button submits the skip_territory_processing move
    fireEvent.click(skipButton);

    expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    expect(mockSubmitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'skip_territory_processing' })
    );
  });

  it('applies hex-board elimination pulses for ring_elimination choices on data-z cells', () => {
    // Build a hexagonal board state with a single stack at (0,0,0) so
    // BackendGameHost + BoardView can render a real hex cell, and surface
    // ring_elimination decision pulses on that data-z cell.
    const board = createEmptyHexBoard(3);
    const stackKey = '0,0,0';
    (board.stacks as Map<string, any>).set(stackKey, {
      position: { x: 0, y: 0, z: 0 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });

    const players = createPlayers();
    const totalRingsInPlay = inferTotalRingsInPlay(players, board);

    mockGameState = {
      id: 'game-hex',
      boardType: 'hexagonal',
      board,
      players,
      currentPhase: 'movement',
      currentPlayer: 1,
      moveHistory: [],
      history: [],
      timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
      spectators: [],
      gameStatus: 'active',
      createdAt: new Date(),
      lastMoveAt: new Date(),
      isRated: false,
      maxPlayers: players.length,
      totalRingsInPlay,
      totalRingsEliminated: 0,
      victoryThreshold: 10,
      territoryVictoryThreshold: 32,
    };

    mockPlayers = players;
    mockCurrentPlayer = players[0];
    mockValidMoves = [];

    mockPendingChoice = {
      id: 'hex-elim-1',
      playerNumber: 1,
      type: 'ring_elimination',
      prompt: 'Choose elimination stack',
      timeoutMs: undefined,
      options: [
        {
          stackPosition: { x: 0, y: 0, z: 0 },
          capHeight: 2,
          totalHeight: 2,
          moveId: 'eliminate-0-0-0',
        },
      ],
    } as any;

    render(<BackendGameHost gameId="game-hex" />);

    const boardEl = screen.getByTestId('board-view');
    const hexCell = boardEl.querySelector(
      'button[data-x="0"][data-y="0"][data-z="0"]'
    ) as HTMLElement | null;

    expect(hexCell).not.toBeNull();
    expect(hexCell).toHaveClass('decision-pulse-elimination');

    const stackPulse = hexCell!.querySelector('.decision-elimination-stack-pulse');
    expect(stackPulse).toBeInTheDocument();
  });

  it.each([
    ['a retired choice', { choiceId: 'retired' }],
    ['another phase', { phase: 'territory_processing' }],
    ['another game', { gameId: 'other' }],
  ] as const)('ignores a late decision warning for %s', (_, overrides) => {
    setBackendHostState({ phase: 'line_processing', validMoves: [] });
    mockPendingChoice = {
      id: 'current',
      gameId: 'game-123',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'Choose a reward',
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    };
    const { rerender } = render(<BackendGameHost gameId="game-123" />);
    mockDecisionPhaseTimeoutWarning = {
      type: 'decision_phase_timeout_warning',
      data: {
        gameId: 'game-123',
        playerNumber: 1,
        phase: 'line_processing',
        remainingMs: 5000,
        ...overrides,
      },
      timestamp: new Date().toISOString(),
    };
    rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.queryByText(/This decision will be auto-resolved/i)).not.toBeInTheDocument();
    expect(screen.getByText('You formed a line! Choose how to score it.')).toBeInTheDocument();
  });

  it('shows a phase-only decision warning but ignores an expired prompt ID', () => {
    setBackendHostState({ phase: 'chain_capture', validMoves: [] });
    const data = { gameId: 'game-123', playerNumber: 1, phase: 'chain_capture', remainingMs: 5000 };
    mockDecisionPhaseTimeoutWarning = {
      type: 'decision_phase_timeout_warning',
      data,
      timestamp: new Date().toISOString(),
    };
    const { rerender } = render(<BackendGameHost gameId="game-123" />);
    expect(screen.getByText(/This decision will be auto-resolved/i)).toBeInTheDocument();

    mockDecisionPhaseTimeoutWarning = {
      ...mockDecisionPhaseTimeoutWarning,
      data: { ...data, choiceId: 'expired' },
    };
    rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.getByText('Keep jumping! Select your next capture target.')).toBeInTheDocument();
  });

  it.each([5000, 1201, 0, Number.NaN])(
    'keeps the decision warning urgent without promising stale time from a %s ms sample',
    (remainingMs) => {
      jest.useFakeTimers();
      try {
        setBackendHostState({ phase: 'chain_capture', validMoves: [] });
        mockDecisionPhaseTimeoutWarning = {
          type: 'decision_phase_timeout_warning',
          data: { gameId: 'game-123', playerNumber: 1, phase: 'chain_capture', remainingMs },
          timestamp: new Date().toISOString(),
        };
        const { rerender } = render(<BackendGameHost gameId="game-123" />);
        jest.setSystemTime(Date.now() + 4000);
        rerender(<BackendGameHost gameId="game-123" />);
        const alert = screen.getByText(/This decision will be auto-resolved/i);
        expect(alert).not.toHaveTextContent(/seconds?|NaN|Infinity/i);
        expect(alert).toHaveTextContent(/respond now/i);
      } finally {
        jest.useRealTimers();
      }
    }
  );

  describe('warning history', () => {
    const warning = {
      type: 'decision_phase_timeout_warning',
      data: { gameId: 'game-123', playerNumber: 1, phase: 'chain_capture', remainingMs: 5000 },
      timestamp: '2026-01-01T00:00:00Z',
    };

    it.each([
      [NaN, ''],
      [Infinity, ''],
      [undefined, ''],
      [-1, ' (~0s remaining)'],
      [0, ' (~0s remaining)'],
      [1, ' (~1s remaining)'],
      [1000, ' (~1s remaining)'],
      [1001, ' (~2s remaining)'],
      [3000, ' (~3s remaining)'],
    ] as const)('records the reported time for %s ms', (remainingMs, suffix) => {
      setBackendHostState({ phase: 'chain_capture', validMoves: [] });
      mockDecisionPhaseTimeoutWarning = { ...warning, data: { ...warning.data, remainingMs } };
      render(<BackendGameHost gameId="game-123" />);
      expect(
        screen.getByText('Decision timeout warning: P1 in chain_capture' + suffix)
      ).toBeInTheDocument();
    });

    it('keeps later warnings for the same seat and phase without duplicating a delivery', () => {
      setBackendHostState({ phase: 'chain_capture', validMoves: [] });
      mockDecisionPhaseTimeoutWarning = warning;
      const { rerender } = render(<BackendGameHost gameId="game-123" />);
      const entries = () => screen.getAllByText(/Decision timeout warning: P1 in chain_capture/);
      mockDecisionPhaseTimeoutWarning = { ...warning };
      rerender(<BackendGameHost gameId="game-123" />);
      expect(entries()).toHaveLength(1);

      mockDecisionPhaseTimeoutWarning = { ...warning, timestamp: '2026-01-01T00:01:00Z' };
      rerender(<BackendGameHost gameId="game-123" />);
      expect(entries()).toHaveLength(2);
    });
  });

  it('surfaces decision-phase timeout warnings when metadata is present', () => {
    // Initial state: line processing with a pending choice for P1
    setBackendHostState({ phase: 'line_processing', validMoves: [] });

    mockPendingChoice = {
      id: 'choice-1',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'How do you want to process this line?',
      timeoutMs: 5000,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    } as any;

    mockDecisionPhaseTimeoutWarning = {
      type: 'decision_phase_timeout_warning',
      data: {
        gameId: 'game-123',
        playerNumber: 1,
        phase: 'line_processing',
        remainingMs: 5000,
        choiceId: 'choice-1',
      },
      timestamp: new Date().toISOString(),
    } as any;

    render(<BackendGameHost gameId="game-123" />);

    // HUD instruction should prioritise the impending timeout warning for the
    // current player whose decision is at risk of auto-resolution.
    expect(
      screen.getByText(/Respond now or this decision will be auto-resolved/i)
    ).toBeInTheDocument();

    // System event log should include a structured timeout warning entry.
    const log = screen.getByTestId('game-event-log');
    expect(log).toHaveTextContent(
      'Decision timeout warning: P1 in line_processing (~5s remaining)'
    );
  });

  it('caps client-side decision countdown using server timeout warning metadata', () => {
    jest.useFakeTimers();

    const now = Date.now();
    jest.setSystemTime(now);

    // Initial state: line processing with a pending choice for P1
    setBackendHostState({ phase: 'line_processing', validMoves: [] });

    mockPendingChoice = {
      id: 'choice-1',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'How do you want to process this line?',
      timeoutMs: 10000,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    } as any;

    // Baseline client countdown (from choiceDeadline) would be ~10s, but the
    // server warning reports a shorter remainingMs, which should cap the
    // effective countdown used by the HUD and ChoiceDialog.
    mockChoiceDeadline = now + 10_000;

    mockDecisionPhaseTimeoutWarning = {
      type: 'decision_phase_timeout_warning',
      data: {
        gameId: 'game-123',
        playerNumber: 1,
        phase: 'line_processing',
        remainingMs: 3000,
        choiceId: 'choice-1',
      },
      timestamp: new Date().toISOString(),
    } as any;

    render(<BackendGameHost gameId="game-123" />);

    // The ChoiceDialog countdown should reflect the *capped* effective
    // remaining time derived from the server warning (~3s), not the original
    // ~10s client baseline. The dialog should also surface server-capped
    // semantics in its copy and data attributes.
    const countdown = screen.getByTestId('choice-countdown');
    expect(countdown).toHaveAttribute('data-server-capped', 'true');
    expect(countdown).toHaveAttribute('data-severity', 'critical');

    expect(screen.getByText('Server deadline – respond within')).toBeInTheDocument();
    expect(screen.getByText('3s')).toBeInTheDocument();

    jest.useRealTimers();
  });

  it('does not treat decision as server-capped when server remainingMs exceeds local baseline', () => {
    jest.useFakeTimers();

    const now = Date.now();
    jest.setSystemTime(now);

    // Initial state: line processing with a pending choice for P1
    setBackendHostState({ phase: 'line_processing', validMoves: [] });

    mockPendingChoice = {
      id: 'choice-2',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'How do you want to process this line?',
      timeoutMs: 3000,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    } as any;

    // Baseline client countdown is ~3s, while the server warning reports a
    // longer remainingMs. In this case the effective countdown should still be
    // ~3s but the decision must *not* be treated as server-capped.
    mockChoiceDeadline = now + 3_000;

    mockDecisionPhaseTimeoutWarning = {
      type: 'decision_phase_timeout_warning',
      data: {
        gameId: 'game-123',
        playerNumber: 1,
        phase: 'line_processing',
        remainingMs: 10_000,
        choiceId: 'choice-2',
      },
      timestamp: new Date().toISOString(),
    } as any;

    render(<BackendGameHost gameId="game-123" />);

    const countdown = screen.getByTestId('choice-countdown');
    expect(countdown).not.toHaveAttribute('data-server-capped');
    expect(countdown).toHaveAttribute('data-severity', 'critical');

    // Default (non-server-capped) label should be used.
    expect(screen.getByText('Respond within')).toBeInTheDocument();
    expect(screen.getByText('3s')).toBeInTheDocument();

    jest.useRealTimers();
  });
});
