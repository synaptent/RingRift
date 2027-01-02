import React from 'react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { render as renderBare, screen, fireEvent, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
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
import {
  buildLineRewardChoice,
  groupLineDecisionOptions,
} from '../../../src/shared/engine/lineDecisionChoices';
import { logRulesUxEvent } from '../../../src/client/utils/rulesUxTelemetry';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { getValidMoves } from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { addStack, inferTotalRingsInPlay } from '../../utils/fixtures';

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
  ...jest.requireActual('react-router-dom'),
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

let mockBoardSession: AbortSignal | null = null;
const mockFallbackReply = jest.fn();
let mockFallbackStatus: 'idle' | 'sending' | 'failed' = 'idle';
let mockFallback: import('../../../src/shared/types/websocket').AIFallbackMeta | null = null;
const mockRequestRematch = jest.fn();
const mockAcceptRematch = jest.fn();
const mockDeclineRematch = jest.fn();
let mockRematchLastStatus: 'accepted' | 'declined' | null = null;
let mockRematchGameId: string | null = null;
let mockRematchOffer: import('../../../src/shared/types/websocket').RematchRequestPayload | null =
  null;
jest.mock('@/client/contexts/GameContext', () => ({
  useGame: () => ({
    boardSession: mockBoardSession,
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

jest.mock('../../../src/client/utils/rulesUxTelemetry', () => ({
  ...jest.requireActual('../../../src/client/utils/rulesUxTelemetry'),
  logRulesUxEvent: jest.fn().mockResolvedValue(undefined),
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
const mockJoinRoom = jest.fn();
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
    connectToGame: mockJoinRoom,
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

const render = (page: React.ReactElement) => renderBare(page, { wrapper: MemoryRouter });

/** What the page tells the player to do now. */
const guide = () => screen.getByTestId('turn-guide');

const morePanel = () => screen.getByTestId('backend-advanced-sidebar-panels') as HTMLDetailsElement;

function openMore() {
  const panel = morePanel();
  if (panel.open) return;
  panel.open = true;
  fireEvent(panel, new Event('toggle'));
}

/** The game log with the lines about the connection and the engine, which are off at first. */
function technicalLog(): HTMLElement {
  openMore();
  const notes = screen.getByLabelText('Include technical notes');
  if (!(notes as HTMLInputElement).checked) fireEvent.click(notes);
  return screen.getByTestId('game-event-log');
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

    mockBoardSession = null;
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
    const options = [
      ['Mark the spaces I can use', 'ringrift_backend_show_valid_targets', true],
      ['Draw the lines stacks move along', 'ringrift_backend_show_movement_grid', false],
      ['Show the names of rows and columns', 'ringrift_backend_show_coord_labels', true],
    ] as const;
    const keys = [advanced, ...options.map(([, key]) => key)];
    const setting = (name: string) => screen.getByLabelText<HTMLInputElement>(name);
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
        expect(morePanel().open).toBe(false);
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
        openMore();
        expect(writes()).toEqual([[advanced, 'true']]);
        for (const [name, key, startsOn] of options) {
          set.mockClear();
          expect(setting(name).checked).toBe(startsOn);
          fireEvent.click(setting(name));
          expect(setting(name).checked).toBe(!startsOn);
          expect(writes()).toEqual([[key, String(!startsOn)]]);
        }
        view.unmount();
        set.mockClear();
        mount();
        expect(morePanel().open).toBe(true);
        fireEvent(morePanel(), new Event('toggle'));
        for (const [name, , startsOn] of options) {
          expect(setting(name).checked).toBe(!startsOn);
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
        openMore();
        const names = 'Show the names of rows and columns';
        fireEvent.click(setting(names));
        expect(setting(names)).not.toBeChecked();
        expect(set).toHaveBeenCalledWith('ringrift_backend_show_coord_labels', 'false');
      } finally {
        set.mockRestore();
      }
    });
  });

  // ───────────────────────────────────────────────────────────────────────────
  // 1. Happy-path move flow
  // ───────────────────────────────────────────────────────────────────────────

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

    it('gives the level 6 time for the board of the game', () => {
      const game = createGameState();
      game.players = game.players.map((p) => ({
        ...p,
        type: 'ai',
        aiProfile: { mode: 'service', difficulty: 6 },
      }));
      render(show(game));
      expect(screen.getByTestId('ai-think-time-progress')).toHaveTextContent(
        'Level 6 usually takes about 6 seconds for each step'
      );
    });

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
    expect(guide()).toHaveTextContent('Now move 1 or more spaces');
    fireEvent.click(getSquareCell(target.x, target.y));

    expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    expect(mockSubmitMove).toHaveBeenCalledWith(
      expect.objectContaining({
        type: 'move_stack',
        from: source,
        to: target,
      })
    );
  });

  it('asks before a move that costs the last stack, and sends it only once confirmed', () => {
    const gameState = createGameState('movement');
    const source: Position = { x: 0, y: 0 };
    const marker: Position = { x: 0, y: 2 };
    gameState.board.stacks.get('0,0')!.position = source;
    gameState.board.markers.set('0,2', { position: marker, player: 2, type: 'regular' });
    mockGameState = gameState;
    mockPlayers = gameState.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [marker, { x: 0, y: 1 }].map((to, index) => ({
      id: `m${index}`,
      type: 'move_stack',
      player: 1,
      from: source,
      to,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    }));

    render(<BackendGameHost gameId="game-123" />);
    const question = () => screen.queryByRole('alertdialog', { name: /costs you your last stack/ });

    fireEvent.click(getSquareCell(marker.x, marker.y));
    expect(question()).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Choose another move' }));
    expect(question()).not.toBeInTheDocument();
    expect(mockSubmitMove).not.toHaveBeenCalled();

    // The stack is still picked, so the same space asks again.
    fireEvent.click(getSquareCell(marker.x, marker.y));
    fireEvent.click(screen.getByRole('button', { name: 'Move anyway' }));
    expect(question()).not.toBeInTheDocument();
    expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    expect(mockSubmitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'move_stack', from: source, to: marker })
    );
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

    expect(screen.getByText('Watching')).toBeInTheDocument();
    expect(guide()).toHaveTextContent(/^Alice to play$/);
    expect(screen.queryByTestId('resign-button')).toBeNull();

    // Evaluation panel should be visible for spectators when evaluation history is present.
    const evalPanel = screen.getByTestId('evaluation-panel');
    expect(evalPanel).toBeInTheDocument();
    expect(evalPanel).toHaveTextContent('AI Evaluation');
    expect(evalPanel).toHaveTextContent('Move 5');
  });

  it("never puts another player's choice to someone who only watches", () => {
    setBackendHostState({ phase: 'line_processing', validMoves: [] });
    mockPlayers = mockPlayers.map((p) => ({ ...p, id: 'other-' + p.id }));
    mockGameState = { ...mockGameState!, players: mockPlayers };
    mockPendingChoice = {
      id: 'choice-1',
      gameId: 'game-123',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'Choose a reward',
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    };
    render(<BackendGameHost gameId="game-123" />);
    expect(screen.queryByRole('group', { name: 'Ways to take this line' })).toBeNull();
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(guide()).toHaveTextContent(/^Alice to play$/);
  });

  it('offers the second player to swap colours once, while connected', () => {
    setBackendHostState({ phase: 'ring_placement', validMoves: [] });
    mockPlayers = mockPlayers.map((p) => ({ ...p, id: p.playerNumber === 2 ? 'user-1' : 'x' }));
    const opened = {
      ...mockGameState!,
      players: mockPlayers,
      currentPlayer: 2,
      rulesOptions: { swapRuleEnabled: true },
      moveHistory: [{ id: 'm1', type: 'place_ring', player: 1, to: { x: 1, y: 1 } } as Move],
    };
    mockGameState = opened;
    mockCurrentPlayer = mockPlayers[1];
    const swap = () => screen.queryByRole('button', { name: 'Swap colours' });
    const view = render(<BackendGameHost gameId="game-123" />);
    fireEvent.click(swap()!);
    expect(mockSubmitMove).toHaveBeenCalledWith(expect.objectContaining({ type: 'swap_sides' }));

    mockConnectionStatus = 'reconnecting';
    view.rerender(<BackendGameHost gameId="game-123" />);
    expect(swap()).toBeNull();

    mockConnectionStatus = 'connected';
    mockGameState = {
      ...opened,
      moveHistory: [
        ...opened.moveHistory,
        { id: 'm2', type: 'place_ring', player: 2, to: { x: 2, y: 2 } } as Move,
      ],
    };
    view.rerender(<BackendGameHost gameId="game-123" />);
    expect(swap()).toBeNull();
  });

  // ───────────────────────────────────────────────────────────────────────────
  // 2. Multi-phase flow + victory modal
  // ───────────────────────────────────────────────────────────────────────────

  it('lets the stack arrive before asking which line comes first', () => {
    const before = createGameState('movement');
    const stack = {
      position: { x: 0, y: 0 },
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    };
    before.board.stacks = new Map([['0,0', stack]]);
    mockGameState = before;
    mockPlayers = before.players;
    mockCurrentPlayer = mockPlayers[0];
    const { rerender } = render(<BackendGameHost gameId="game-123" />);

    // The server asks with the move made but not yet recorded.
    mockGameState = {
      ...before,
      currentPhase: 'line_processing',
      board: {
        ...before.board,
        stacks: new Map([['2,0', { ...stack, position: { x: 2, y: 0 } }]]),
        markers: new Map([['0,0', { player: 1, position: { x: 0, y: 0 }, type: 'regular' }]]),
      },
    };
    mockPendingChoice = {
      id: 'choice-1',
      gameId: before.id,
      playerNumber: 1,
      type: 'line_order',
      prompt: 'Which line first?',
      options: [0, 1].map((y) => ({
        lineId: `line-${y}`,
        moveId: `line-${y}`,
        markerPositions: [0, 1, 2, 3].map((x) => ({ x, y: y + 4 })),
      })),
    };
    mockChoiceDeadline = Date.now() + 30_000;
    rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.getByTestId('moving-stack')).toBeInTheDocument();
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    fireEvent.pointerDown(screen.getByTestId('board-view'));
    expect(screen.queryByTestId('moving-stack')).not.toBeInTheDocument();
    expect(screen.getByRole('dialog')).toBeInTheDocument();
  });

  const placementOffer = (to: Position, ...counts: number[]) =>
    counts.map((placementCount): Move => ({
      type: 'place_ring',
      id: 'place-' + placementCount,
      player: 1,
      to,
      placementCount,
      moveNumber: 1,
      timestamp: new Date(0),
      thinkTime: 0,
    }));

  it('ignores a one-option placement until the signed-in player has the turn', () => {
    const to = { x: 3, y: 4 };
    const moves = placementOffer(to, 1);
    setBackendHostState({
      phase: 'ring_placement',
      validMoves: moves.map((m) => ({ ...m, player: 2 })),
    });
    mockGameState = { ...createGameState('ring_placement'), currentPlayer: 2 };
    mockCurrentPlayer = mockPlayers[1];
    const { rerender } = render(<BackendGameHost gameId="game-123" />);
    const tap = () => fireEvent.click(getSquareCell(to.x, to.y));
    tap();
    expect(mockSubmitMove).not.toHaveBeenCalled();
    setBackendHostState({ phase: 'ring_placement', validMoves: moves });
    rerender(<BackendGameHost gameId="game-123" />);
    tap();
    expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    expect(mockSubmitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'place_ring', to, placementCount: 1 })
    );
  });

  describe('a finger held over a placement', () => {
    const to = { x: 3, y: 4 };
    const touch = () => {
      fireEvent.touchStart(getSquareCell(to.x, to.y), { touches: [{ clientX: 10, clientY: 10 }] });
      act(() => jest.advanceTimersByTime(250));
    };
    const release = () => {
      act(() => jest.advanceTimersByTime(300));
      fireEvent.touchEnd(getSquareCell(to.x, to.y), { touches: [] });
    };

    beforeEach(() => {
      jest.useFakeTimers();
      setBackendHostState({ phase: 'ring_placement', validMoves: placementOffer(to, 1) });
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    it.each(['turn change', 'reconnect', 'change in counts'])(
      'requires a new hold after a %s',
      (change) => {
        if (change === 'turn change') {
          mockGameState = { ...createGameState('ring_placement'), currentPlayer: 2 };
          mockCurrentPlayer = mockPlayers[1];
          mockValidMoves = placementOffer(to, 1).map((move) => ({ ...move, player: 2 }));
        }
        if (change === 'change in counts') mockValidMoves = placementOffer(to, 1, 2);
        const { rerender } = render(<BackendGameHost gameId="game-123" />);
        touch();
        if (change === 'reconnect') {
          mockConnectionStatus = 'reconnecting';
          rerender(<BackendGameHost gameId="game-123" />);
        }
        setBackendHostState({ phase: 'ring_placement', validMoves: placementOffer(to, 1) });
        rerender(<BackendGameHost gameId="game-123" />);
        release();
        // Browsers may deliver their own touch menu after the hold ends.
        const menu = new MouseEvent('contextmenu', { bubbles: true, cancelable: true });
        Object.defineProperty(menu, 'pointerType', { value: 'touch' });
        fireEvent(getSquareCell(to.x, to.y), menu);
        expect(mockSubmitMove).not.toHaveBeenCalled();
        touch();
        release();
        expect(mockSubmitMove).toHaveBeenCalledTimes(1);
        expect(mockSubmitMove).toHaveBeenCalledWith(
          expect.objectContaining({ type: 'place_ring', to, placementCount: 1 })
        );
      }
    );

    it('does not combine taps across a corrected placement offer', () => {
      mockValidMoves = placementOffer(to, 1, 2, 3);
      const { rerender } = render(<BackendGameHost gameId="game-123" />);
      const tap = () => {
        const cell = getSquareCell(to.x, to.y);
        fireEvent.touchStart(cell, { touches: [{ clientX: 10, clientY: 10 }] });
        fireEvent.touchEnd(cell, { touches: [] });
      };
      tap();
      mockValidMoves = placementOffer(to, 1, 2);
      rerender(<BackendGameHost gameId="game-123" />);
      tap();
      expect(mockSubmitMove).not.toHaveBeenCalled();
      mockValidMoves = placementOffer(to, 2, 1);
      rerender(<BackendGameHost gameId="game-123" />);
      tap();
      expect(mockSubmitMove).toHaveBeenCalledTimes(1);
      expect(mockSubmitMove).toHaveBeenCalledWith(
        expect.objectContaining({ type: 'place_ring', to, placementCount: 2 })
      );
    });

    it('keeps the hold when the same placement is reissued', () => {
      const { rerender } = render(<BackendGameHost gameId="game-123" />);
      touch();
      mockValidMoves = placementOffer(to, 1).map((move) => ({ ...move, id: 'again' }));
      rerender(<BackendGameHost gameId="game-123" />);
      release();
      expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    });
  });

  it('drops a withdrawn preview before Enter and allows a fresh selection on the same turn', () => {
    const to = { x: 3, y: 4 };
    setBackendHostState({ phase: 'ring_placement', validMoves: placementOffer(to, 1, 2, 3) });
    const { rerender } = render(<BackendGameHost gameId="game-123" />);
    const tap = () => fireEvent.click(getSquareCell(to.x, to.y));
    tap();
    tap();
    mockValidMoves = placementOffer(to, 1, 3);
    rerender(<BackendGameHost gameId="game-123" />);
    fireEvent.keyDown(document.body, { key: 'Enter' });
    expect(mockSubmitMove).not.toHaveBeenCalled();
    tap();
    tap();
    fireEvent.keyDown(document.body, { key: 'Enter' });
    expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    expect(mockSubmitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'place_ring', to, placementCount: 3 })
    );
  });

  it('requires a fresh Enter press after reopening a corrected placement menu', async () => {
    const user = userEvent.setup();
    const to = { x: 3, y: 4 };
    setBackendHostState({ phase: 'ring_placement', validMoves: placementOffer(to, 1, 2, 3) });
    const { rerender } = render(<BackendGameHost gameId="game-123" />);
    const openMenu = () => fireEvent.contextMenu(getSquareCell(to.x, to.y));
    openMenu();
    expect(screen.getByLabelText('Number of rings')).toBeInTheDocument();
    mockValidMoves = placementOffer(to, 3, 1);
    rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.queryByLabelText('Number of rings')).toBeNull();

    openMenu();
    const input = screen.getByLabelText('Number of rings');
    expect(input).toHaveFocus();
    expect(fireEvent.keyDown(input, { key: 'Enter', repeat: true })).toBe(false);
    expect(mockSubmitMove).not.toHaveBeenCalled();
    fireEvent.change(input, { target: { value: '3' } });
    await user.keyboard('{Enter}');
    expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    expect(mockSubmitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'place_ring', to, placementCount: 3 })
    );
    expect(screen.queryByLabelText('Number of rings')).toBeNull();
  });

  it('submits one ring from the placement menu even when the largest offer arrives first', () => {
    const to = { x: 3, y: 4 };
    const validMoves = placementOffer(to, 3, 1);
    setBackendHostState({ phase: 'ring_placement', validMoves });
    render(<BackendGameHost gameId="game-123" />);
    fireEvent.contextMenu(getSquareCell(to.x, to.y));
    const input = screen.getByLabelText('Number of rings');
    fireEvent.change(input, { target: { value: '1' } });
    fireEvent.click(screen.getByRole('button', { name: 'Place' }));
    expect(mockSubmitMove).toHaveBeenCalledTimes(1);
    expect(mockSubmitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'place_ring', to, placementCount: 1 })
    );
    expect(screen.queryByLabelText('Number of rings')).toBeNull();
    expect(validMoves.map((m) => m.placementCount)).toEqual([3, 1]);
  });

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

    expect(guide()).toHaveTextContent('Your turn: place a ring');

    // Auto-highlighted placement targets should be visible
    const board = screen.getByTestId('board-view');
    const highlighted = board.querySelector('.valid-move-cell');
    expect(highlighted).not.toBeNull();

    // Second render: line_processing phase
    const lineState = { ...baseState, currentPhase: 'line_processing' as GamePhase };
    mockGameState = lineState;
    rerender(<BackendGameHost gameId="game-123" />);

    expect(guide()).toHaveTextContent('You made a line');

    // Third render: territory_processing phase with a victory result
    const victory: GameResult = {
      winner: 1,
      reason: 'territory_control',
      finalScore: {
        ringsEliminated: {},
        territorySpaces: { 1: 40, 2: 3 },
        ringsRemaining: {},
      },
    };
    const territoryState = { ...baseState, currentPhase: 'territory_processing' as GamePhase };
    mockGameState = territoryState;
    rerender(<BackendGameHost gameId="game-123" />);
    const claim = 'You sealed off an area';
    expect(guide()).toHaveTextContent(claim);

    // The last phase can still be in the snapshot after the result arrived.
    mockGameState = { ...territoryState, gameStatus: 'completed' };
    mockVictoryState = victory;
    rerender(<BackendGameHost gameId="game-123" />);
    expect(guide()).not.toHaveTextContent(claim);
    // The final position stays up first. A press anywhere skips to the result.
    expect(guide()).toHaveTextContent('The last move');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    fireEvent.pointerDown(document.body);
    fireEvent.click(document.body);
    const why = 'You claimed 40 spaces of territory';
    expect(screen.getByRole('dialog')).toHaveTextContent(`You won${why}`);

    // Back at the board, the page still says who won and why.
    fireEvent.click(screen.getByText('See the board'));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(guide()).toHaveTextContent('You won');
    expect(guide()).toHaveTextContent(why);
    fireEvent.click(screen.getByRole('button', { name: 'See the result' }));
    expect(screen.getByRole('dialog')).toHaveTextContent(why);
  });

  describe('computer opponent handoff', () => {
    const offer = {
      offerId: 'first',
      playerNumber: 3,
      aiTier: 7,
      reason: 'timeout',
      hostId: 'user-1',
    };
    const retry = 'Try level 7 again';
    const local = 'Play a weaker opponent';

    function pauseGame(watching = false) {
      const state = createGameState();
      const [first, second] = state.players;
      if (!first || !second) throw new Error('Missing people');
      const computer: Player = {
        ...second,
        id: 'computer',
        username: 'Ada',
        playerNumber: 3,
        type: 'ai',
      };
      mockPlayers = [watching ? { ...first, id: 'user-4' } : first, second, computer];
      mockCurrentPlayer = computer;
      mockGameState = {
        ...state,
        players: mockPlayers,
        maxPlayers: 3,
        currentPlayer: 3,
        totalRingsInPlay: inferTotalRingsInPlay(mockPlayers, state.board),
      };
      mockFallback = { ...offer };
    }

    describe('paused computer guidance', () => {
      const prompt = () => screen.getByTestId('turn-guide');

      it('replaces the search message with a choice, then resumes after retry', () => {
        pauseGame();
        const view = render(<BackendGameHost gameId="game-123" />);
        expect(prompt()).not.toHaveTextContent(/is thinking|Player 3 to play/);
        expect(prompt()).toHaveTextContent('Choose how to continue');
        expect(screen.queryByTestId('ai-think-time-progress')).toBeNull();

        mockFallbackStatus = 'sending';
        view.rerender(<BackendGameHost gameId="game-123" />);
        expect(prompt()).toHaveTextContent('Waiting for confirmation');
        mockFallbackStatus = 'failed';
        view.rerender(<BackendGameHost gameId="game-123" />);
        expect(prompt()).toHaveTextContent('Check your choice');

        mockFallbackStatus = 'idle';
        mockFallback = null;
        view.rerender(<BackendGameHost gameId="game-123" />);
        expect(prompt()).toHaveTextContent('Computer is thinking');
        expect(screen.getByTestId('ai-think-time-progress')).toBeVisible();
      });

      it('describes only a retry in a retry-only game', () => {
        pauseGame();
        mockFallback = { ...offer, retryOnly: true };
        render(<BackendGameHost gameId="game-123" />);
        expect(prompt()).toHaveTextContent('Retry level 7 to continue');
        expect(screen.queryByRole('button', { name: local })).toBeNull();
      });

      it('tells the other seats who must choose without offering them a retry', () => {
        pauseGame();
        mockFallback = { ...offer, hostId: 'user-2' };
        render(<BackendGameHost gameId="game-123" />);
        expect(prompt()).toHaveTextContent('Bob needs to choose');
        expect(screen.queryByRole('button', { name: retry })).toBeNull();
      });

      it('never directs a spectator to decide for a missing host', () => {
        pauseGame(true);
        render(<BackendGameHost gameId="game-123" />);
        expect(prompt()).toHaveTextContent('The host needs to choose');
      });

      it('keeps a previous weak move separate from a pending offer', () => {
        pauseGame();
        mockFallback = { playerNumber: 3, aiTier: 7, reason: 'timeout' };
        render(<BackendGameHost gameId="game-123" />);
        expect(prompt()).toHaveTextContent('Computer is thinking');
        expect(screen.queryByRole('button', { name: retry })).toBeNull();
      });
    });

    it.each(['reconnecting', 'disconnected'] as const)(
      'waits for the active room before offering a level change while %s',
      (status) => {
        pauseGame();
        mockConnectionStatus = status;
        const view = render(<BackendGameHost gameId="game-123" />);
        expect(screen.queryByRole('button', { name: retry })).toBeNull();
        expect(screen.queryByRole('button', { name: local })).toBeNull();
        mockConnectionStatus = 'connected';
        mockFallback = { ...offer, offerId: 'fresh', retryOnly: true };
        view.rerender(<BackendGameHost gameId="game-123" />);
        expect(screen.queryByRole('button', { name: local })).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: retry }));
        expect(mockFallbackReply.mock.calls).toEqual([['fresh', 'retry']]);
      }
    );

    it.each([
      { name: retry, action: 'retry' },
      { name: local, action: 'local' },
    ])('does not carry a held $action click into a replacement offer', async ({ name, action }) => {
      const user = userEvent.setup();
      pauseGame();
      const view = render(<BackendGameHost gameId="game-123" />);
      const answer = () => screen.getByRole('button', { name });
      await user.pointer({ target: answer(), keys: '[MouseLeft>]' });
      mockFallback = { ...offer };
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(answer()).toHaveFocus();
      mockFallback = { ...offer, offerId: 'another' };
      view.rerender(<BackendGameHost gameId="game-123" />);
      await user.pointer({ target: answer(), keys: '[/MouseLeft]' });
      expect(mockFallbackReply).not.toHaveBeenCalled();
      await user.click(answer());
      expect(mockFallbackReply.mock.calls).toEqual([['another', action]]);
    });

    it('names the new host and retires the old controls', () => {
      pauseGame();
      const view = render(<BackendGameHost gameId="game-123" />);
      const old = screen.getByRole('button', { name: retry });
      mockFallback = { ...offer, hostId: 'user-2', offerId: 'new-host' };
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(screen.getByText(/waiting for Bob/i)).toBeVisible();
      expect(screen.queryByRole('button', { name: retry })).toBeNull();
      fireEvent.click(old);
      expect(mockFallbackReply).not.toHaveBeenCalled();
    });

    it('does not give an observer controls from an outdated host ID', () => {
      pauseGame(true);
      render(<BackendGameHost gameId="game-123" />);
      expect(screen.queryByRole('button', { name: retry })).toBeNull();
      expect(screen.queryByRole('button', { name: local })).toBeNull();
    });

    it('hides a computer choice left on the previous board during navigation', () => {
      pauseGame();
      render(<BackendGameHost gameId="another" />);
      expect(screen.queryByRole('button', { name: retry })).toBeNull();
      expect(screen.queryByRole('button', { name: local })).toBeNull();
    });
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
    const retry = () => screen.getByRole('button', { name: 'Try level 7 again' });
    const local = () => screen.getByRole('button', { name: 'Play a weaker opponent' });
    expect(retry()).toBeDisabled();
    expect(local()).toBeDisabled();
    fireEvent.click(local());
    expect(mockFallbackReply).not.toHaveBeenCalled();

    mockFallbackStatus = 'failed';
    view.rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.getByText(/may not have gone through/i)).toBeInTheDocument();
    expect(retry()).toBeEnabled();
    expect(local()).toBeEnabled();
    fireEvent.click(retry());
    expect(mockFallbackReply).toHaveBeenCalledWith('offer', 'retry');

    mockFallback = { ...mockFallback, hostId: 'other' };
    view.rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.queryByText(/may not have gone through/i)).toBeNull();
    expect(screen.getByText(/Waiting for the host/i)).toBeInTheDocument();
  });

  describe('rematch after a result', () => {
    function finished(seated: boolean, maxPlayers = 2, seatCount = maxPlayers) {
      const game = createGameState();
      const opponent = game.players[1];
      if (!opponent) throw new Error('Missing second seat');
      for (let seat = 3; seat <= seatCount; seat++) {
        game.players.push({
          ...opponent,
          playerNumber: seat,
          id: 'user-' + seat,
          username: 'Seat ' + seat,
        });
      }
      if (!seated) game.players = game.players.map((p) => ({ ...p, id: 'other-' + p.id }));
      mockGameState = {
        ...game,
        maxPlayers,
        gameStatus: 'completed',
        totalRingsInPlay: inferTotalRingsInPlay(game.players, game.board),
      };
      mockPlayers = game.players;
      mockCurrentPlayer = game.players[0];
      mockVictoryState = {
        winner: 1,
        reason: 'last_player_standing',
        finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
      };
    }
    function offer(requesterId = 'user-2', id = 'offer') {
      mockRematchOffer = {
        id,
        requesterId,
        requesterUsername: requesterId === 'user-1' ? 'Alice' : 'Opponent',
        gameId: 'game-123',
        expiresAt: new Date(Date.now() + 60000).toISOString(),
      };
    }
    it.each([2, 3])('surfaces an incoming rematch while inspecting the %i-seat board', (seats) => {
      finished(true, seats);
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      offer();
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
      expect(screen.getByText('Opponent invited you to a rematch.')).toBeVisible();
      // An invitation over the board must not replay the result explanation.
      const impressions = jest
        .mocked(logRulesUxEvent)
        .mock.calls.filter(
          ([event]) =>
            event.type === 'weird_state_banner_impression' && event.source === 'victory_modal'
        );
      expect(impressions).toHaveLength(1);
      fireEvent.click(screen.getByRole('button', { name: 'Review rematch' }));
      expect(screen.queryByText('Opponent invited you to a rematch.')).not.toBeInTheDocument();
      expect(mockAcceptRematch).not.toHaveBeenCalled();
      expect(mockDeclineRematch).not.toHaveBeenCalled();
      expect(mockRequestRematch).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: 'Accept' }));
      expect(mockAcceptRematch.mock.calls).toEqual([['offer']]);
    });
    it('announces a restored invitation without taking focus and lets Enter open the result', async () => {
      const user = userEvent.setup();
      finished(true, 3);
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      const lobby = screen.getByRole('button', { name: 'Back to lobby' });
      lobby.focus();
      offer();
      mockConnectionStatus = 'reconnecting';
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(screen.queryByRole('button', { name: 'Review rematch' })).toBeNull();
      mockConnectionStatus = 'connected';
      view.rerender(<BackendGameHost gameId="game-123" />);
      const notification = screen
        .getByText('Opponent invited you to a rematch.')
        .closest('[role="status"]');
      expect(notification).toHaveAttribute('aria-live', 'polite');
      expect(lobby).toHaveFocus();
      const review = screen.getByRole('button', { name: 'Review rematch' });
      expect(review.querySelector('[aria-hidden="true"]')).toHaveTextContent(/\d+s/);
      act(() => review.focus());
      await user.keyboard('{Enter}');
      expect(screen.getByRole('dialog')).toBeVisible();
      expect(screen.getByRole('button', { name: 'Accept' })).not.toHaveFocus();
      expect(screen.getByRole('button', { name: 'Decline' })).not.toHaveFocus();
      expect(screen.getByRole('button', { name: 'Decline' })).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Review rematch' })).toBeNull();
      expect(mockAcceptRematch).not.toHaveBeenCalled();
      expect(mockDeclineRematch).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it('focuses the final board when the result had no opener', async () => {
      const user = userEvent.setup();
      finished(true);
      render(<BackendGameHost gameId="game-123" />);
      await user.keyboard('{Escape}');
      expect(screen.getByRole('heading', { name: 'Final board' })).toHaveFocus();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it('lets the result restore a surviving opener instead of focusing the board', async () => {
      const user = userEvent.setup();
      render(<button type="button">Game list</button>);
      const opener = screen.getByRole('button', { name: 'Game list' });
      opener.focus();
      finished(true);
      render(<BackendGameHost gameId="game-123" />);
      expect(opener).not.toHaveFocus();
      await user.keyboard('{Escape}');
      expect(opener).toHaveFocus();
    });

    it.each(['button', 'Escape'] as const)(
      'returns from a rematch review to the board using %s without sending a reply',
      async (method) => {
        const user = userEvent.setup();
        finished(true, 3);
        offer();
        const view = render(<BackendGameHost gameId="game-123" />);
        fireEvent.click(screen.getByText('See the board'));
        const review = screen.getByRole('button', { name: 'Review rematch' });
        act(() => review.focus());
        await user.keyboard('{Enter}');
        expect(review).not.toBeInTheDocument();
        if (method === 'Escape') {
          screen.getByRole('button', { name: 'Accept' }).focus();
          mockRematchOffer = null;
          mockRematchLastStatus = 'declined';
          view.rerender(<BackendGameHost gameId="game-123" />);
          await user.keyboard('{Escape}');
        } else {
          screen.getByText('See the board').focus();
          await user.keyboard('{Enter}');
        }
        expect(screen.getByRole('heading', { name: 'Final board' })).toHaveFocus();
        await user.keyboard('{Enter}');
        expect(screen.queryByRole('dialog')).toBeNull();
        if (method === 'button') {
          await user.tab();
          expect(screen.getByRole('button', { name: 'Review rematch' })).toHaveFocus();
        }
        expect(mockRequestRematch).not.toHaveBeenCalled();
        expect(mockAcceptRematch).not.toHaveBeenCalled();
        expect(mockDeclineRematch).not.toHaveBeenCalled();
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );

    it('returns from the turn guide result to the board without reopening it', async () => {
      const user = userEvent.setup();
      finished(true);
      render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      const result = screen.getByRole('button', { name: 'See the result' });
      result.focus();
      await user.keyboard('{Enter}');
      expect(result).not.toBeInTheDocument();
      await user.keyboard('{Escape}');
      expect(screen.getByRole('heading', { name: 'Final board' })).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(screen.queryByRole('dialog')).toBeNull();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it.each(['decline', 'new offer', 'accept', 'disconnect'] as const)(
      'keeps keyboard focus on the final board after a rematch change: %s',
      async (change) => {
        const user = userEvent.setup();
        finished(true, 3);
        offer();
        const view = render(<BackendGameHost gameId="game-123" />);
        fireEvent.click(screen.getByText('See the board'));
        const review = screen.getByRole('button', { name: 'Review rematch' });
        act(() => review.focus());
        await user.keyboard('[Space>]');
        if (change === 'new offer') {
          offer('user-2', 'game-123');
        } else if (change === 'disconnect') {
          mockConnectionStatus = 'reconnecting';
        } else {
          mockRematchOffer = null;
          mockRematchLastStatus = change === 'accept' ? 'accepted' : 'declined';
          if (change === 'accept') mockRematchGameId = 'new-game';
        }
        view.rerender(<BackendGameHost gameId="game-123" />);
        await user.keyboard('[/Space]{Enter}');
        expect(review).not.toBeInTheDocument();
        expect(screen.getByRole('heading', { name: 'Final board' })).toHaveFocus();
        expect(screen.queryByRole('dialog')).toBeNull();
        expect(mockNavigate).not.toHaveBeenCalled();
        expect(mockAcceptRematch).not.toHaveBeenCalled();
        expect(mockDeclineRematch).not.toHaveBeenCalled();
        if (change === 'new offer') {
          await user.tab();
          expect(screen.getByRole('button', { name: 'Review rematch' })).toHaveFocus();
        }
      }
    );

    it('keeps focus off a replacement board destination until a deliberate activation', async () => {
      const user = userEvent.setup();
      finished(true, 3);
      mockRematchGameId = 'first-game';
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      const open = screen.getByRole('button', { name: 'Open rematch' });
      open.focus();
      offer();
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(open).toHaveAccessibleName('Open previous rematch');
      expect(open).toHaveFocus();
      mockRematchOffer = null;
      mockRematchGameId = 'next-game';
      view.rerender(<BackendGameHost gameId="game-123" />);
      await act(async () => {});
      expect(screen.getByRole('heading', { name: 'Final board' })).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(mockNavigate).not.toHaveBeenCalled();
      await user.tab();
      expect(screen.getByRole('button', { name: 'Open rematch' })).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(mockNavigate.mock.calls).toEqual([['/game/next-game']]);
    });

    it('preserves focus elsewhere when a board rematch changes', async () => {
      finished(true, 3);
      offer();
      mockRematchGameId = 'first-game';
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      const previous = screen.getByRole('button', { name: 'Open previous rematch' });
      previous.focus();
      mockRematchOffer = null;
      view.rerender(<BackendGameHost gameId="game-123" />);
      await act(async () => {});
      expect(previous).toHaveFocus();
      mockRematchGameId = 'next-game';
      view.rerender(<BackendGameHost gameId="game-123" />);
      const next = screen.getByRole('button', { name: 'Open rematch' });
      next.focus();
      await act(async () => {});
      expect(next).toHaveFocus();
    });

    it('removes a board invitation when another player answers', () => {
      finished(true, 4);
      offer();
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      expect(screen.getByRole('button', { name: 'Review rematch' })).toBeVisible();
      mockRematchOffer = null;
      mockRematchLastStatus = 'declined';
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(screen.queryByText(/invited you to a rematch/)).not.toBeInTheDocument();
      expect(screen.queryByRole('button', { name: 'Review rematch' })).not.toBeInTheDocument();
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    });
    it('keeps a keyboard user in place when the invitation expires, only until they move on', () => {
      jest.useFakeTimers();
      try {
        finished(true);
        offer();
        const view = render(<BackendGameHost gameId="game-123" />);
        fireEvent.click(screen.getByText('See the board'));
        const review = screen.getByRole('button', { name: 'Review rematch' });
        act(() => review.focus());
        act(() => {
          jest.advanceTimersByTime(60000);
        });
        expect(review).toHaveFocus();
        expect(review).toHaveAccessibleName('Invitation expired');
        expect(review).toHaveAttribute('aria-disabled', 'true');
        fireEvent.click(review);
        expect(screen.queryByRole('dialog')).toBeNull();
        const lobby = screen.getByRole('button', { name: 'Back to lobby' });
        act(() => lobby.focus());
        expect(lobby).toHaveFocus();
        expect(review).not.toBeInTheDocument();
        view.unmount();
      } finally {
        jest.useRealTimers();
      }
    });

    it('retires the board invitation at its original deadline, even after another look', () => {
      jest.useFakeTimers();
      try {
        finished(true);
        offer();
        const view = render(<BackendGameHost gameId="game-123" />);
        const close = () => fireEvent.click(screen.getByText('See the board'));
        const review = () => screen.queryByRole('button', { name: 'Review rematch' });
        close();
        expect(review()).toBeVisible();
        act(() => {
          jest.advanceTimersByTime(30000);
        });
        fireEvent.click(screen.getByRole('button', { name: 'Review rematch' }));
        close();
        act(() => {
          jest.advanceTimersByTime(29999);
        });
        expect(review()).toBeVisible();
        act(() => {
          jest.advanceTimersByTime(1);
        });
        expect(review()).not.toBeInTheDocument();
        expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
        expect(mockAcceptRematch).not.toHaveBeenCalled();
        view.unmount();
      } finally {
        jest.useRealTimers();
      }
    });
    it.each(['spectator', 'requester', 'disconnected'] as const)(
      'does not invite a %s viewer from the board',
      (viewer) => {
        finished(viewer !== 'spectator');
        const view = render(<BackendGameHost gameId="game-123" />);
        fireEvent.click(screen.getByText('See the board'));
        offer(viewer === 'requester' ? 'user-1' : 'user-2');
        if (viewer === 'disconnected') mockConnectionStatus = 'disconnected';
        view.rerender(<BackendGameHost gameId="game-123" />);
        expect(screen.queryByText(/invited you to a rematch/)).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Review rematch' })).not.toBeInTheDocument();
      }
    );
    it.each(['reconnecting', 'disconnected'] as const)(
      'keeps the result without rematch actions while %s',
      (status) => {
        finished(true);
        mockConnectionStatus = status;
        const view = render(<BackendGameHost gameId="game-123" />);
        expect(screen.getByRole('dialog')).toHaveTextContent('You won');
        expect(screen.queryByText('Ask for a rematch')).not.toBeInTheDocument();
        offer();
        view.rerender(<BackendGameHost gameId="game-123" />);
        expect(screen.queryAllByText(/wants a rematch|^Accept$|^Decline$/i)).toHaveLength(0);
        mockConnectionStatus = 'connected';
        view.rerender(<BackendGameHost gameId="game-123" />);
        fireEvent.click(screen.getByText('Accept'));
        expect(mockAcceptRematch).toHaveBeenCalledWith('offer');
      }
    );
    it.each([3, 4] as const)(
      'does not follow two other players into a %i-seat rematch',
      (seats) => {
        finished(true, seats);
        offer('user-2');
        const view = render(<BackendGameHost gameId="game-123" />);
        expect(screen.getByText('Accept')).toBeVisible();
        expect(mockAcceptRematch).not.toHaveBeenCalled();
        expect(mockRequestRematch).not.toHaveBeenCalled();
        mockRematchOffer = null;
        mockRematchLastStatus = 'accepted';
        mockRematchGameId = 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee';
        view.rerender(<BackendGameHost gameId="game-123" />);
        expect(mockNavigate).not.toHaveBeenCalled();
        expect(screen.getByRole('dialog')).not.toHaveTextContent(/joining|accept|decline/i);
        fireEvent.click(screen.getByRole('button', { name: 'Open rematch' }));
        expect(mockNavigate).toHaveBeenCalledTimes(1);
        expect(mockNavigate).toHaveBeenCalledWith('/game/aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee');
        expect(mockAcceptRematch).not.toHaveBeenCalled();
        expect(mockRequestRematch).not.toHaveBeenCalled();
      }
    );
    it('does not carry a held click into a different rematch room', async () => {
      const user = userEvent.setup();
      finished(true, 3);
      mockRematchGameId = 'first-game';
      const view = render(<BackendGameHost gameId="game-123" />);
      const open = () => screen.getByRole('button', { name: 'Open rematch' });
      await user.pointer({ target: open(), keys: '[MouseLeft>]' });
      mockRematchGameId = 'next-game';
      view.rerender(<BackendGameHost gameId="game-123" />);
      await user.pointer({ target: open(), keys: '[/MouseLeft]' });
      expect(mockNavigate).not.toHaveBeenCalled();
      await user.click(open());
      expect(mockNavigate.mock.calls).toEqual([['/game/next-game']]);
    });
    it('keeps a later invitation separate from the game that already opened', () => {
      finished(true, 3);
      mockRematchGameId = 'new-game';
      offer();
      render(<BackendGameHost gameId="game-123" />);
      const open = screen.getByRole('button', { name: 'Open previous rematch' });
      expect(screen.getByRole('button', { name: 'Accept' })).toBeVisible();
      expect(mockNavigate).not.toHaveBeenCalled();
      fireEvent.click(open);
      expect(mockNavigate).toHaveBeenCalledWith('/game/new-game');
      expect(mockAcceptRematch).not.toHaveBeenCalled();
      expect(mockRequestRematch).not.toHaveBeenCalled();
    });
    it.each([3, 4])('shows an accepted rematch while reviewing the %i-seat board', (seats) => {
      finished(true, seats);
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      mockRematchLastStatus = 'accepted';
      mockRematchGameId = 'new-game';
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
      expect(mockNavigate).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: 'Open rematch' }));
      expect(mockNavigate.mock.calls).toEqual([['/game/new-game']]);
      expect(mockRequestRematch).not.toHaveBeenCalled();
      expect(mockAcceptRematch).not.toHaveBeenCalled();
    });
    it('does not carry a held board click into a replacement rematch', async () => {
      const user = userEvent.setup();
      finished(true, 3);
      mockRematchGameId = 'first-game';
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      const open = () => screen.getByRole('button', { name: 'Open rematch' });
      await user.pointer({ target: open(), keys: '[MouseLeft>]' });
      mockRematchGameId = 'next-game';
      view.rerender(<BackendGameHost gameId="game-123" />);
      await user.pointer({ target: open(), keys: '[/MouseLeft]' });
      expect(mockNavigate).not.toHaveBeenCalled();
      await user.click(open());
      expect(mockNavigate.mock.calls).toEqual([['/game/next-game']]);
    });
    it('keeps an accepted room distinct from a later offer on the board', () => {
      finished(true, 3);
      mockRematchGameId = 'first-game';
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('See the board'));
      offer();
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(screen.queryByRole('button', { name: 'Open rematch' })).not.toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Open previous rematch' }));
      expect(mockNavigate.mock.calls).toEqual([['/game/first-game']]);
      expect(mockAcceptRematch).not.toHaveBeenCalled();
      expect(mockDeclineRematch).not.toHaveBeenCalled();
    });
    it('keeps the accepted room reachable after the next invitation expires', () => {
      jest.useFakeTimers();
      try {
        finished(true, 4);
        mockRematchGameId = 'first-game';
        offer();
        const view = render(<BackendGameHost gameId="game-123" />);
        expect(screen.getByRole('button', { name: 'Accept' })).toBeVisible();
        fireEvent.click(screen.getByText('See the board'));
        act(() => {
          jest.advanceTimersByTime(60000);
        });
        expect(screen.queryByRole('button', { name: 'Review rematch' })).not.toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Open previous rematch' }));
        expect(mockNavigate.mock.calls).toEqual([['/game/first-game']]);
        expect(mockAcceptRematch).not.toHaveBeenCalled();
        view.unmount();
      } finally {
        jest.useRealTimers();
      }
    });
    it.each(['spectator', 'offline', 'same room'] as const)(
      'hides the board rematch link for %s',
      (condition) => {
        finished(condition !== 'spectator', 3);
        const view = render(<BackendGameHost gameId="game-123" />);
        fireEvent.click(screen.getByText('See the board'));
        mockRematchGameId = condition === 'same room' ? 'game-123' : 'new-game';
        if (condition === 'offline') mockConnectionStatus = 'reconnecting';
        view.rerender(<BackendGameHost gameId="game-123" />);
        expect(
          screen.queryByRole('button', { name: /Open (previous )?rematch/ })
        ).not.toBeInTheDocument();
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );
    it('keeps a multiplayer rematch optional when reconnecting with fewer seats', () => {
      finished(true, 4, 2);
      mockRematchGameId = 'new-game';
      mockRematchLastStatus = 'accepted';
      mockConnectionStatus = 'reconnecting';
      const view = render(<BackendGameHost gameId="game-123" />);
      expect(screen.queryByRole('button', { name: 'Open rematch' })).not.toBeInTheDocument();
      mockConnectionStatus = 'connected';
      view.rerender(<BackendGameHost gameId="game-123" />);
      expect(screen.getByRole('button', { name: 'Open rematch' })).toBeVisible();
      expect(mockNavigate).not.toHaveBeenCalled();
    });
    it.each([true, false])(
      'leaves the result visible with no spectator actions (pending %s)',
      (pending) => {
        finished(false);
        if (pending) offer();
        render(<BackendGameHost gameId="game-123" />);
        expect(screen.getByRole('dialog')).toHaveTextContent('Alice won');
        expect(
          screen.queryAllByText(/Ask for a rematch|wants a rematch|^Accept$|^Decline$/i)
        ).toHaveLength(0);
      }
    );
    it.each([2, 4])(
      'keeps the spectator on the original game when players accept (%i seats)',
      (seats) => {
        finished(false, seats);
        mockRematchGameId = 'new-game';
        render(<BackendGameHost gameId="game-123" />);
        expect(screen.queryByRole('button', { name: 'Open rematch' })).not.toBeInTheDocument();
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );
    it.each([2, 4])(
      'ignores an acceptance from the previous route while the board is catching up (%i seats)',
      (seats) => {
        finished(true, seats);
        mockRematchGameId = 'new-game';
        render(<BackendGameHost gameId="another" />);
        expect(screen.queryByRole('button', { name: 'Open rematch' })).not.toBeInTheDocument();
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );
    it.each(['user-1', 'user-2'])(
      'reports a decline without guessing the actor (requester %s)',
      (requesterId) => {
        finished(true);
        offer(requesterId);
        const view = render(<BackendGameHost gameId="game-123" />);
        if (requesterId === 'user-1') {
          expect(screen.getByRole('dialog')).toHaveTextContent('Waiting for an answer');
        } else {
          fireEvent.click(screen.getByText('Decline'));
          expect(mockDeclineRematch).toHaveBeenCalledWith('offer');
        }
        mockRematchOffer = null;
        mockRematchLastStatus = 'declined';
        view.rerender(<BackendGameHost gameId="game-123" />);
        const result = screen.getByRole('dialog');
        expect(result).not.toHaveTextContent(/opponent declined/i);
        expect(result).toHaveTextContent('The rematch was declined.');
        expect(screen.queryByRole('button', { name: 'Decline' })).not.toBeInTheDocument();
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );
    it('keeps the request and response actions and redirect for seated players', () => {
      finished(true);
      const view = render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(screen.getByText('Ask for a rematch'));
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

  describe('room history', () => {
    it.each([true, false])('starts a new log on rematch (loading gap: %s)', (gap) => {
      setBackendHostState({ phase: 'movement', validMoves: [] });
      const { rerender } = render(<BackendGameHost gameId="game-123" />);
      expect(technicalLog()).toHaveTextContent('Phase: movement');

      if (gap) {
        mockGameState = null;
        mockIsConnecting = true;
        mockConnectionStatus = 'connecting';
        rerender(<BackendGameHost gameId="rematch" />);
      }

      setBackendHostState({ gameId: 'rematch', phase: 'line_processing', validMoves: [] });
      rerender(<BackendGameHost gameId="rematch" />);
      const log = technicalLog();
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
      expect(technicalLog()).not.toHaveTextContent('Decision timeout warning');
    });

    it('preserves earlier log entries while reconnecting to the same room', () => {
      setBackendHostState({ phase: 'movement', validMoves: [] });
      const { rerender } = render(<BackendGameHost gameId="game-123" />);
      mockConnectionStatus = 'reconnecting';
      rerender(<BackendGameHost gameId="game-123" />);
      setBackendHostState({ phase: 'capture', validMoves: [] });
      rerender(<BackendGameHost gameId="game-123" />);
      const log = technicalLog();
      expect(log).toHaveTextContent('Phase: movement');
      expect(log).toHaveTextContent('Connection interrupted');
      expect(log).toHaveTextContent('Phase changed: movement → capture');
    });
  });

  it('logs phase changes for line_processing → chain_capture → territory_processing and updates the guide', () => {
    // Initial state: line_processing with no pending choice
    const stateLine = createGameState('line_processing');
    mockGameState = stateLine;
    mockPlayers = stateLine.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [];
    mockPendingChoice = null;

    const { rerender } = render(<BackendGameHost gameId="game-123" />);

    expect(guide()).toHaveTextContent('You made a line');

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

    expect(guide()).toHaveTextContent('Choose where to land');

    // Transition to territory_processing and clear choice
    const stateTerritory: GameState = {
      ...stateLine,
      currentPhase: 'territory_processing' as GamePhase,
    };
    mockGameState = stateTerritory;
    mockPendingChoice = null;

    rerender(<BackendGameHost gameId="game-123" />);

    expect(guide()).toHaveTextContent('You sealed off an area');

    // Event log should reflect the phase progression in order.
    const log = technicalLog();

    expect(log).toHaveTextContent(/Phase: line_processing/);
    expect(log).toHaveTextContent(/Phase changed: line_processing → chain_capture/);
    expect(log).toHaveTextContent(/Phase changed: chain_capture → territory_processing/);
  });

  // ───────────────────────────────────────────────────────────────────────────
  // 3. Decision dialog behaviour
  // ───────────────────────────────────────────────────────────────────────────

  it('offers a line choice beside the board, with the time left, and sends the answer', () => {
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

    render(<BackendGameHost gameId="game-123" />);

    expect(screen.getByTestId('decision-countdown')).toHaveTextContent('0:10');
    expect(screen.queryByRole('dialog')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Take all of it for a ring' }));
    expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
    expect(mockRespondToChoice).toHaveBeenCalledWith('option_1_collapse_all_and_eliminate');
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
  });

  it('shows reconnection banner when connection is interrupted during an active game', () => {
    setBackendHostState({ phase: 'movement', validMoves: [] });
    mockConnectionStatus = 'reconnecting';
    mockIsConnecting = true;

    render(<BackendGameHost gameId="game-123" />);

    expect(screen.getByText(/Connection lost. Reconnecting…/)).toBeInTheDocument();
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

  it('offers a retry beside the board only after automatic reconnection stops', () => {
    setBackendHostState({ phase: 'ring_placement', validMoves: [] });
    mockConnectionStatus = 'disconnected';
    const { rerender } = render(<BackendGameHost gameId="game-123" />);
    mockJoinRoom.mockClear();

    const label = 'Reconnect';
    const retry = screen.getByRole('button', { name: label });
    expect(screen.getByTestId('turn-guide')).toContainElement(retry);
    fireEvent.click(retry);
    expect(mockJoinRoom.mock.calls).toEqual([['game-123']]);
    expect(mockSubmitMove).not.toHaveBeenCalled();

    mockConnectionStatus = 'reconnecting';
    mockIsConnecting = true;
    rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.queryByRole('button', { name: label })).toBeNull();

    mockConnectionStatus = 'connected';
    mockIsConnecting = false;
    rerender(<BackendGameHost gameId="game-123" />);
    expect(screen.queryByRole('button', { name: label })).toBeNull();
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

    expect(guide()).toHaveTextContent('Moves are paused');
    expect(screen.getByText(/Connection lost/)).toBeInTheDocument();

    // Attempting to click on the board while reconnecting must not submit
    // backend moves, keeping the board effectively read-only.
    fireEvent.click(getSquareCell(0, 0));
    expect(mockSubmitMove).not.toHaveBeenCalled();

    // A choice cannot reach the server now, so it is not on offer.
    expect(screen.queryByRole('group', { name: 'Ways to take this line' })).toBeNull();

    // Simulate a successful reconnect with a fresh game_state snapshot that
    // clears any stale pending choices/decision banners.
    mockConnectionStatus = 'connected';
    mockIsConnecting = false;
    mockPendingChoice = null;
    mockChoiceDeadline = null;

    rerender(<BackendGameHost gameId="game-123" />);

    // The fresh snapshot clears both the banner and the earlier choice.
    expect(guide()).not.toHaveTextContent('Moves are paused');
    expect(screen.queryByText(/Connection lost/)).toBeNull();
    expect(screen.queryByRole('group', { name: 'Ways to take this line' })).toBeNull();
  });

  it('shows an error view when the backend reports a connection error before any game state', () => {
    mockGameState = null;
    mockConnectionStatus = 'disconnected';
    mockIsConnecting = false;
    mockConnectionError = 'Game not found';

    render(<BackendGameHost gameId="missing-game" />);

    expect(screen.getByText('Unable to load game')).toBeInTheDocument();
    expect(screen.getByText('Game not found')).toBeInTheDocument();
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
    mockLastHeartbeatAt = Date.now() - 40_000; // the server's own check is overdue

    render(<BackendGameHost gameId="game-123" />);

    expect(screen.getByText(/this picture may be out of date/i)).toBeInTheDocument();
  });

  it('says nothing while a player thinks between two checks', () => {
    const state = createGameState('movement');
    mockGameState = state;
    mockPlayers = state.players;
    mockCurrentPlayer = mockPlayers[0];
    mockValidMoves = [];
    mockConnectionStatus = 'connected';
    mockLastHeartbeatAt = Date.now() - 25_000;

    render(<BackendGameHost gameId="game-123" />);

    expect(screen.queryByText(/this picture may be out of date/i)).toBeNull();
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

    const log = technicalLog();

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

    const log = technicalLog();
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

    const logText = technicalLog().textContent ?? '';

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

    const log = technicalLog();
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

    const log = technicalLog();
    expect(log).toHaveTextContent(
      /Last Player Standing: P2 won after three complete rounds where only they had real moves available\./
    );
  });

  it.each(['input', 'button'])(
    'requires a fresh Enter on the chat %s to retry a refused message',
    async (target) => {
      const user = userEvent.setup();
      setBackendHostState({ phase: 'movement', validMoves: [] });
      mockChatMessages = [{ sender: 'Alice', text: 'Hello' }];
      mockSendChatMessage.mockReturnValueOnce(false).mockReturnValue(true);
      render(<BackendGameHost gameId="game-123" />);

      const input = screen.getByLabelText('Chat message');
      await user.type(input, 'Draft');
      const control = target === 'input' ? input : screen.getByRole('button', { name: 'Send' });
      control.focus();
      await user.keyboard('{Enter>}');
      expect(mockSendChatMessage).toHaveBeenCalledTimes(1);
      expect(input).toHaveValue('Draft');

      // A held key can repeat after the connection returns.
      expect(fireEvent.keyDown(control, { key: 'Enter', repeat: true })).toBe(false);
      await user.keyboard('{/Enter}');
      expect(mockSendChatMessage).toHaveBeenCalledTimes(1);
      expect(input).toHaveValue('Draft');
      await user.keyboard('{Enter}');
      expect(mockSendChatMessage).toHaveBeenCalledTimes(2);
      expect(mockSendChatMessage).toHaveBeenLastCalledWith('Draft');
      expect(input).toHaveValue('');
    }
  );

  it('leaves chat editing and input composition to the browser', () => {
    setBackendHostState({ phase: 'movement', validMoves: [] });
    mockChatMessages = [{ sender: 'Alice', text: 'Hello' }];
    render(<BackendGameHost gameId="game-123" />);
    const input = screen.getByLabelText('Chat message');
    expect(fireEvent.keyDown(input, { key: 'Backspace', repeat: true })).toBe(true);
    expect(fireEvent.keyDown(input, { key: 'Enter', repeat: true, isComposing: true })).toBe(true);
    expect(fireEvent.keyDown(input, { key: 'Enter', repeat: true, keyCode: 229 })).toBe(true);
  });

  it('renders chat log and calls sendChatMessage when submitting a message', () => {
    setBackendHostState({ phase: 'movement', validMoves: [] });

    mockChatMessages = [{ sender: 'Alice', text: 'Hello world' }];

    render(<BackendGameHost gameId="game-123" />);

    // Existing message rendered
    expect(screen.getByText(/Alice:/)).toBeInTheDocument();
    expect(screen.getByText('Hello world')).toBeInTheDocument();

    const input = screen.getByPlaceholderText('Type a message') as HTMLInputElement;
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

    expect(guide()).toHaveTextContent('Time ran out, so the game chose for you.');
    expect(technicalLog()).toHaveTextContent(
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
    const optionButton = screen.getByRole('option', { name: /^Jump b7/ });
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

    expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
    expect(mockRespondToChoice).toHaveBeenCalledWith(
      expect.objectContaining({ moveId: 'eliminate-0-0' })
    );
    expect(mockSubmitMoveById).not.toHaveBeenCalled();
  });

  it('highlights and submits a canonical forced elimination without a transient question', () => {
    const state = createGameState('forced_elimination');
    state.players[0].ringsInHand = 0;
    addStack(state.board, { x: 0, y: 0 }, 1);
    for (const key of ['1,0', '0,1', '1,1']) state.board.collapsedSpaces.set(key, 2);
    mockGameState = state;
    mockPlayers = state.players;
    mockCurrentPlayer = mockPlayers[0];
    mockPendingChoice = null;
    const moves = getValidMoves(state);
    expect(moves.map((move) => move.type)).toEqual(['forced_elimination']);
    mockValidMoves = moves;

    render(<BackendGameHost gameId="game-123" />);
    const cell = getSquareCell(0, 0);
    expect(cell).toHaveAttribute('data-decision-highlight', 'primary');
    fireEvent.click(cell);
    expect(mockSubmitMoveById).toHaveBeenCalledTimes(1);
    expect(mockSubmitMoveById).toHaveBeenCalledWith(moves[0].id);
    expect(mockRespondToChoice).not.toHaveBeenCalled();
  });

  it('does not highlight an ordinary payment or a different player’s forced elimination', () => {
    const stale = {
      id: 'stale',
      type: 'eliminate_rings_from_stack',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as Move;
    setBackendHostState({
      phase: 'forced_elimination',
      validMoves: [stale, { ...stale, id: 'other', type: 'forced_elimination', player: 2 }],
    });
    render(<BackendGameHost gameId="game-123" />);
    const cell = getSquareCell(0, 0);
    expect(cell).not.toHaveAttribute('data-decision-highlight', 'primary');
    fireEvent.click(cell);
    expect(mockSubmitMoveById).not.toHaveBeenCalled();
  });

  describe.each(['square8', 'hex8'] as const)('%s claim touch', (boardType) => {
    it.each([
      'late moves',
      'another move',
      'different cells',
      'reissued question',
      'question instead of moves',
      'moves instead of question',
      'same moves',
      'same question',
    ])('answers the territory actually touched across %s', (change) => {
      setBackendHostState({ phase: 'territory_processing' });
      const state = mockGameState;
      if (!state) throw new Error('Missing territory board');
      const hex = boardType === 'hex8';
      if (hex) {
        state.boardType = boardType;
        state.board = { ...createEmptyHexBoard(9), type: boardType };
      }
      const offer = (fresh: boolean) => {
        const point = (x: number) => (hex && fresh ? { x, y: 0, z: -x } : { x, y: 0 });
        const replaced = fresh && change === 'different cells';
        const cells = [point(1), point(replaced ? 3 : 2)];
        const area = {
          regionId: 'area',
          size: cells.length,
          spaces: fresh ? [...cells].reverse() : cells,
          representativePosition: point(1),
          moveId: fresh && change === 'another move' ? 'new' : 'claim',
        };
        const skip = {
          regionId: 'skip',
          size: 0,
          representativePosition: point(0),
          moveId: 'skip',
        };
        const options = fresh ? [skip, area] : [area, skip];
        const ask =
          change === 'reissued question' ||
          change === 'same question' ||
          change === (fresh ? 'question instead of moves' : 'moves instead of question');
        mockPendingChoice = ask
          ? {
              gameId: state.id,
              id: fresh && change === 'reissued question' ? 'new' : 'question',
              playerNumber: 1,
              type: 'region_order',
              prompt: 'Claim?',
              options,
            }
          : null;
        mockValidMoves =
          !fresh && change === 'late moves'
            ? null
            : options.map((option): Move => ({
                id: option.moveId,
                player: 1,
                to: option.representativePosition,
                type: option === area ? 'choose_territory_option' : 'skip_territory_processing',
                ...(option === area
                  ? {
                      disconnectedRegions: [
                        { spaces: area.spaces, controllingPlayer: 1, isDisconnected: true },
                      ],
                    }
                  : {}),
                moveNumber: 1,
                thinkTime: 0,
                timestamp: new Date(0),
              }));
        return { ask, area };
      };
      offer(false);
      const { rerender } = render(<BackendGameHost gameId={state.id} />);
      const cell = getSquareCell(1, 0);
      const down = () => fireEvent.touchStart(cell, { touches: [{ clientX: 5, clientY: 5 }] });
      const up = () => fireEvent.touchEnd(cell, { touches: [] });
      const click = () => {
        const event = new MouseEvent('click', { bubbles: true, cancelable: true, detail: 1 });
        Object.defineProperty(event, 'pointerType', { value: 'touch' });
        fireEvent(cell, event);
      };
      down();
      const held = change === 'different cells' || change === 'reissued question';
      if (!held) up();
      const { ask, area } = offer(true);
      rerender(<BackendGameHost gameId={state.id} />);
      expect(getSquareCell(1, 0)).toBe(cell);
      if (held) up();
      click();
      if (!change.startsWith('same')) {
        expect(mockSubmitMoveById).not.toHaveBeenCalled();
        expect(mockRespondToChoice).not.toHaveBeenCalled();
        down();
        up();
        click();
      }
      if (ask) {
        expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
        expect(mockRespondToChoice.mock.calls[0][0]).toBe(area);
        expect(mockSubmitMoveById).not.toHaveBeenCalled();
      } else {
        expect(mockSubmitMoveById.mock.calls).toEqual([[area.moveId]]);
        expect(mockRespondToChoice).not.toHaveBeenCalled();
      }
    });
  });

  describe.each(['square8', 'hex8'] as const)('%s payment touch', (boardType) => {
    it.each([
      'late legal moves',
      'reconnect',
      'replacement move',
      'a higher price',
      'replacement choice',
      'same offer',
    ])('requires a fresh tap only when the payment changes across %s', (change) => {
      setBackendHostState({ phase: 'territory_processing' });
      const state = mockGameState;
      if (!state) throw new Error('Missing payment board');
      const hex = boardType === 'hex8';
      if (hex) {
        state.boardType = 'hex8';
        state.board = { ...createEmptyHexBoard(9), type: 'hex8' };
      }
      const here = hex ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
      const other = hex ? { x: 1, y: 0, z: -1 } : { x: 1, y: 0 };
      addStack(state.board, here, 1);
      addStack(state.board, other, 1);
      const payments = [here, other].map((to, index): Move => ({
        id: 'pay-' + index,
        eliminatedRings: [{ player: 1, count: 1 }],
        type: 'eliminate_rings_from_stack',
        player: 1,
        to,
        eliminationContext: 'territory',
        timestamp: new Date(0),
        thinkTime: 0,
        moveNumber: 1,
      }));
      const byChoice = change === 'replacement choice';
      const question = (moveId: string): PlayerChoice => ({
        gameId: state.id,
        id: 'payment',
        playerNumber: 1,
        type: 'ring_elimination',
        eliminationContext: 'territory',
        prompt: 'Pay for territory',
        options: payments.map((move, index) => ({
          stackPosition: move.to,
          capHeight: 1,
          totalHeight: 1,
          ringsToEliminate: 1,
          moveId: index === 0 ? moveId : move.id,
        })),
      });
      mockValidMoves = change === 'late legal moves' ? null : payments;
      if (byChoice) mockPendingChoice = question('pay-0');
      const { rerender } = render(<BackendGameHost gameId={state.id} />);
      const cell = getSquareCell(0, 0);
      const tap = () => {
        fireEvent.touchStart(cell, { touches: [{ clientX: 5, clientY: 5 }] });
        fireEvent.touchEnd(cell, { touches: [] });
      };
      const deliver = () => {
        const event = new MouseEvent('click', { bubbles: true, cancelable: true, detail: 1 });
        Object.defineProperty(event, 'pointerType', { value: 'touch' });
        fireEvent(cell, event);
      };
      tap();
      if (change === 'reconnect') {
        mockConnectionStatus = 'reconnecting';
        rerender(<BackendGameHost gameId={state.id} />);
        mockConnectionStatus = 'connected';
      }
      const current = byChoice || change === 'replacement move' ? 'reissued' : 'pay-0';
      if (change === 'a higher price') {
        const board = { ...state.board, stacks: new Map(state.board.stacks) };
        addStack(board, here, 1, 2);
        mockGameState = { ...state, board };
        payments[0] = { ...payments[0], eliminatedRings: [{ player: 1, count: 2 }] };
      }
      if (byChoice) mockPendingChoice = question(current);
      else mockValidMoves = [payments[1], { ...payments[0], id: current, timestamp: new Date(1) }];
      rerender(<BackendGameHost gameId={state.id} />);
      expect(getSquareCell(0, 0)).toBe(cell);
      deliver();
      if (change !== 'same offer') {
        expect(mockSubmitMoveById).not.toHaveBeenCalled();
        expect(mockRespondToChoice).not.toHaveBeenCalled();
        tap();
        deliver();
      }
      if (byChoice) {
        expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
        expect(mockRespondToChoice).toHaveBeenCalledWith(
          expect.objectContaining({ moveId: current })
        );
        expect(mockSubmitMoveById).not.toHaveBeenCalled();
      } else {
        expect(mockSubmitMoveById).toHaveBeenCalledTimes(1);
        expect(mockSubmitMoveById).toHaveBeenCalledWith(current);
        expect(mockRespondToChoice).not.toHaveBeenCalled();
      }
    });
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
    expect(guide()).toHaveTextContent('Pay for your territory');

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

  const tapAtSameSpot = (target: Element, time: number) => {
    for (const type of ['pointerdown', 'click']) {
      const event = new MouseEvent(type, {
        bubbles: true,
        cancelable: true,
        detail: 1,
        clientX: 207,
        clientY: 381,
      });
      Object.defineProperty(event, 'timeStamp', { value: time });
      fireEvent(target, event);
    }
  };

  it('keeps board controls open on a second tap over the backdrop', () => {
    setBackendHostState({});
    render(<BackendGameHost gameId="game-123" />);
    tapAtSameSpot(screen.getByTestId('board-controls-button'), 1000);
    const overlay = screen.getByTestId('board-controls-overlay');
    tapAtSameSpot(overlay, 1080);
    expect(overlay.isConnected).toBe(true);
    tapAtSameSpot(overlay, 1420);
    expect(overlay.isConnected).toBe(false);
  });

  it.each([
    ['resign-button', 'resign-dialog-overlay'],
    ['board-controls-button', 'board-controls-overlay'],
  ])('keeps a second tap on the %s backdrop from leaving the game', (button, overlay) => {
    setBackendHostState({});
    mockBoardSession = new AbortController().signal;
    renderBare(
      <MemoryRouter initialEntries={['/game/game-123']}>
        <Routes>
          <Route path="/game/:id" element={<BackendGameHost gameId="game-123" />} />
          <Route path="/" element={<p>Home page</p>} />
        </Routes>
      </MemoryRouter>
    );
    fireEvent.click(screen.getByTestId(button));
    tapAtSameSpot(screen.getByTestId(overlay), 1000);
    expect(screen.queryByTestId(overlay)).toBeNull();

    const home = screen.getByRole('link', { name: 'RingRift home' });
    tapAtSameSpot(home, 1080);
    expect(screen.queryByText('Home page')).toBeNull();
    tapAtSameSpot(home, 1430);
    expect(screen.getByText('Home page')).toBeInTheDocument();
  });

  it('keeps a second tap on a long line from picking the payment stack', () => {
    setBackendHostState({ phase: 'line_processing', validMoves: [] });
    const positions = Array.from({ length: 5 }, (_, x) => ({ x, y: 3 }));
    const owner = { playerNumber: 1, gameId: 'game-123' };
    mockPendingChoice = {
      ...owner,
      id: 'reward',
      type: 'line_reward_option',
      prompt: 'Take a line',
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
      segments: [
        { optionId: 'whole', positions, isCollapseAll: true },
        { optionId: 'left', positions: positions.slice(0, 4), isCollapseAll: false },
        { optionId: 'right', positions: positions.slice(1), isCollapseAll: false },
      ],
    };
    const { rerender } = render(<BackendGameHost gameId="game-123" />);
    tapAtSameSpot(screen.getByRole('button', { name: 'Take all 5 spaces for a ring' }), 1000);
    expect(mockRespondToChoice).toHaveBeenCalledWith('whole');

    const payment = {
      moveId: 'pay',
      stackPosition: { x: 0, y: 0 },
      capHeight: 1,
      totalHeight: 1,
      ringsToEliminate: 1,
    };
    mockPendingChoice = {
      ...owner,
      id: 'payment',
      type: 'ring_elimination',
      eliminationContext: 'line',
      prompt: 'Choose a stack',
      options: [payment],
    };
    rerender(<BackendGameHost gameId="game-123" />);
    tapAtSameSpot(getSquareCell(0, 0), 1080);
    expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
    tapAtSameSpot(getSquareCell(0, 0), 1430);
    expect(mockRespondToChoice).toHaveBeenCalledTimes(2);
    expect(mockRespondToChoice).toHaveBeenLastCalledWith(payment);
  });

  it.each([
    { reverse: false, buried: false },
    { reverse: true, buried: false },
    { reverse: true, buried: true },
  ])(
    'leaves an ambiguous line tap to the explicit buttons (reverse $reverse, buried $buried)',
    ({ reverse, buried }) => {
      const state = createGameState('line_processing');
      if (buried) {
        // Rings in hand and under another player's cap cannot pay for a line.
        state.board.stacks.clear();
        state.board.stacks.set('7,7', {
          position: { x: 7, y: 7 },
          controllingPlayer: 2,
          rings: [2, 1],
          stackHeight: 2,
          capHeight: 1,
        });
      }
      mockGameState = state;
      mockPlayers = state.players;
      mockCurrentPlayer = state.players[0];
      const positions = Array.from({ length: 5 }, (_, x) => ({ x, y: 3 }));
      for (const position of positions)
        state.board.markers.set(position.x + ',3', { player: 1, type: 'regular', position });
      const moves = [positions, positions.slice(0, 4), positions.slice(1)].map(
        (collapsedMarkers, i): Move => ({
          type: 'choose_line_option',
          id: ['whole', 'left', 'right'][i],
          player: 1,
          to: positions[0],
          formedLines: [{ player: 1, positions, length: 5, direction: { x: 1, y: 0 } }],
          collapsedMarkers,
          moveNumber: 1,
          thinkTime: 0,
          timestamp: new Date(0),
        })
      );
      if (reverse) moves.reverse();
      mockPendingChoice = buildLineRewardChoice(groupLineDecisionOptions(moves)[0], {
        id: 'line',
        playerNumber: 1,
        gameId: state.id,
      });
      render(<BackendGameHost gameId="game-123" />);
      fireEvent.click(getSquareCell(2, 3));
      expect(mockRespondToChoice).not.toHaveBeenCalled();
      expect(mockSubmitMove).not.toHaveBeenCalled();
      if (buried) {
        expect(screen.queryByText(/give up a ring/i)).toBeNull();
        expect(screen.getByText(/You control no stacks/i)).toBeInTheDocument();
      }
      const whole = buried ? 'Take all 5 spaces for free' : 'Take all 5 spaces for a ring';
      const name = reverse ? whole : 'Take 4 spaces for free (b5–e5)';
      fireEvent.click(screen.getByRole('button', { name }));
      expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
      expect(mockRespondToChoice).toHaveBeenCalledWith(reverse ? 'whole' : 'right');
    }
  );

  it('offers to leave a territory claim and answers the pending choice', () => {
    const state = createGameState('territory_processing');
    const representativePosition = { x: 3, y: 3 };
    const region = {
      spaces: [representativePosition, { x: 3, y: 4 }, { x: 4, y: 3 }],
      controllingPlayer: 1,
      isDisconnected: true,
    };
    state.board.territories.set('region-0', region);

    mockGameState = state;
    mockPlayers = state.players;
    mockCurrentPlayer = mockPlayers[0];
    const move = { player: 1, moveNumber: 1, timestamp: new Date(0), thinkTime: 0 };
    mockValidMoves = [
      {
        ...move,
        id: 'skip-territory-processing',
        type: 'skip_territory_processing',
        to: { x: 0, y: 0 },
      },
      {
        ...move,
        id: 'process-region-0',
        type: 'choose_territory_option',
        to: representativePosition,
        disconnectedRegions: [region],
      },
    ];

    mockPendingChoice = {
      id: 'territory-choice-skip',
      gameId: state.id,
      playerNumber: 1,
      type: 'region_order',
      prompt: 'Choose which region to process or skip',
      options: [
        {
          regionId: '0',
          size: region.spaces.length,
          representativePosition,
          moveId: 'process-region-0',
        },
        {
          regionId: 'skip',
          size: 0,
          representativePosition: { x: 0, y: 0 },
          moveId: 'skip-territory-processing',
        },
      ],
    };

    render(<BackendGameHost gameId="game-123" />);

    // The skip option carries a placeholder at the origin. Only the button may decline.
    fireEvent.click(getSquareCell(0, 0));
    expect(mockRespondToChoice).not.toHaveBeenCalled();
    expect(mockSubmitMove).not.toHaveBeenCalled();

    expect(guide()).toHaveTextContent('You can claim an area');
    fireEvent.click(screen.getByRole('button', { name: 'Leave it for now' }));

    // The server is waiting for an answer to its question, not for a separate move.
    expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
    expect(mockRespondToChoice).toHaveBeenCalledWith(
      expect.objectContaining({ regionId: 'skip', moveId: 'skip-territory-processing' })
    );
    expect(mockSubmitMove).not.toHaveBeenCalled();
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
    expect(guide()).not.toHaveTextContent(/Time is nearly up/);
    expect(guide()).toHaveTextContent('You made an extra-long line');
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
    expect(guide()).toHaveTextContent('Time is nearly up.');

    mockDecisionPhaseTimeoutWarning = {
      ...mockDecisionPhaseTimeoutWarning,
      data: { ...data, choiceId: 'expired' },
    };
    rerender(<BackendGameHost gameId="game-123" />);
    expect(guide()).toHaveTextContent('Keep jumping');
    expect(guide()).not.toHaveTextContent('Time is nearly up.');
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
        const alert = screen.getByText(/Time is nearly up/);
        expect(alert).not.toHaveTextContent(/\d|seconds?|NaN|Infinity/i);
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
      technicalLog();
      expect(
        screen.getByText('Decision timeout warning: P1 in chain_capture' + suffix)
      ).toBeInTheDocument();
    });

    it('keeps later warnings for the same seat and phase without duplicating a delivery', () => {
      setBackendHostState({ phase: 'chain_capture', validMoves: [] });
      mockDecisionPhaseTimeoutWarning = warning;
      const { rerender } = render(<BackendGameHost gameId="game-123" />);
      technicalLog();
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

    // The choice shows its own countdown, so the general warning would only repeat it.
    expect(screen.getByTestId('decision-countdown')).toHaveTextContent('0:05');
    expect(guide()).not.toHaveTextContent('Time is nearly up.');

    // System event log should include a structured timeout warning entry.
    const log = technicalLog();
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
    // effective countdown used beside the board.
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

    expect(screen.getByTestId('decision-countdown')).toHaveTextContent('0:03');

    jest.useRealTimers();
  });

  it('keeps the shorter time when the server reports more than this screen had left', () => {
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
    // ~3s.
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

    expect(screen.getByTestId('decision-countdown')).toHaveTextContent('0:03');

    jest.useRealTimers();
  });
});
