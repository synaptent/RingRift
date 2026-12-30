import React from 'react';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import {
  SandboxGameTools,
  type SandboxGameToolsProps,
} from '../../../src/client/components/sandbox/SandboxGameTools';

// ─────────────────────────────────────────────────────────────────────────────
// Mocks
// ─────────────────────────────────────────────────────────────────────────────

const mockGetUserGames = jest.fn();
const mockGetGameHistory = jest.fn();
const mockGetGameDetails = jest.fn();
const mockAdaptHistoryToGameRecord = jest.fn();
const mockReconstructStateAtMove = jest.fn();

// AuthContext: always provide a logged-in user so ReplayPanel will attempt to
// load backend games via /api/games/user/:id.
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({
    user: {
      id: 'user-1',
      username: 'TestUser',
      email: 'test@example.com',
      role: 'player',
      rating: 1500,
      gamesPlayed: 10,
      gamesWon: 5,
      createdAt: new Date(),
      lastActive: new Date(),
      status: 'online',
      avatar: null,
      preferences: {
        boardTheme: 'classic',
        pieceStyle: 'traditional',
        soundEnabled: true,
        animationsEnabled: true,
        autoPromoteQueen: true,
        showCoordinates: true,
        highlightLastMove: true,
        confirmMoves: false,
        timeZone: 'UTC',
        language: 'en',
      },
    },
    isLoading: false,
    login: jest.fn(),
    register: jest.fn(),
    logout: jest.fn(),
    updateUser: jest.fn(),
  }),
}));

// Backend Game API used by ReplayPanel for multi-game backend replay.
jest.mock('../../../src/client/services/api', () => ({
  gameApi: {
    getUserGames: (...args: any[]) => mockGetUserGames(...args),
    getGameHistory: (...args: any[]) => mockGetGameHistory(...args),
    getGameDetails: (...args: any[]) => mockGetGameDetails(...args),
  },
}));

// Shared adapter that projects backend history+details into canonical GameRecord
// + Move[] for replay. We stub this so tests don't depend on its internal mapping.
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({ isConfigured: () => true }),
  adaptHistoryToGameRecord: (...args: any[]) => mockAdaptHistoryToGameRecord(...args),
}));

// Canonical replay helper; for ReplayPanel tests we don't care about the exact
// GameState shape, only that callbacks are invoked, so we stub this as well.
jest.mock('../../../src/shared/engine/replayHelpers', () => ({
  reconstructStateAtMove: (...args: any[]) => mockReconstructStateAtMove(...args),
  reconstructStateAtMoveWithOptions: (...args: unknown[]) => mockReconstructStateAtMove(...args),
}));

// Mock MoveHistory component - keep the contract (moves + onMoveClick) but
// render a simple button list so we can trigger jump-to-move behaviour.
jest.mock('../../../src/client/components/MoveHistory', () => ({
  MoveHistory: function MockMoveHistory(props: {
    moves: any[];
    currentMoveIndex?: number;
    onMoveClick?: (index: number) => void;
  }) {
    const React = require('react');
    return React.createElement(
      'div',
      { 'data-testid': 'move-history', 'data-current-index': props.currentMoveIndex },
      props.moves.map((_: any, i: number) =>
        React.createElement(
          'button',
          {
            key: i,
            'data-testid': `move-${i}`,
            onClick: () => props.onMoveClick?.(i),
          },
          `Move ${i + 1}`
        )
      )
    );
  },
}));

// Capture GameList props so tests can assert on passed games and invoke
// onSelectGame directly without depending on its internal markup.
const mockGameListProps = jest.fn();

jest.mock('../../../src/client/components/ReplayPanel/GameList', () => ({
  GameList: function MockGameList(props: any) {
    mockGameListProps(props);

    const React = require('react');
    // We don't render individual game rows here; tests interact via props.
    return React.createElement('div', { 'data-testid': 'game-list' });
  },
}));

describe('ReplayPanel (backend multi-game replay browser)', () => {
  const mockOnStateChange = jest.fn();
  const mockOnReplayModeChange = jest.fn();
  const mockOnForkFromPosition = jest.fn();
  const mockOnAnimationChange = jest.fn();

  const defaultProps = {
    onStateChange: mockOnStateChange,
    onReplayModeChange: mockOnReplayModeChange,
    onForkFromPosition: mockOnForkFromPosition,
    onAnimationChange: mockOnAnimationChange,
  };

  beforeEach(() => {
    jest.clearAllMocks();

    // Stub backend user-games response
    mockGetUserGames.mockResolvedValue({
      games: [
        {
          id: 'game-1',
          boardType: 'square8',
          status: 'completed',
          playerCount: 2,
          maxPlayers: 2,
          // This row is shared by wins, draws and missing-result tests.
          winnerId: null,
          winnerName: null,
          createdAt: '2025-01-01T00:00:00Z',
          endedAt: '2025-01-01T00:30:00Z',
          moveCount: 2,
          numPlayers: 2,
          isRated: true,
          source: 'online_game',
          outcome: 'ring_elimination',
          resultReason: 'ring_elimination',
        },
        {
          id: 'game-2',
          boardType: 'hexagonal',
          status: 'completed',
          playerCount: 3,
          maxPlayers: 3,
          winnerId: null,
          winnerName: null,
          createdAt: '2025-01-02T00:00:00Z',
          endedAt: '2025-01-02T00:30:00Z',
          moveCount: 3,
          numPlayers: 3,
          isRated: false,
          source: 'self_play',
          outcome: 'timeout',
          resultReason: 'timeout',
        },
      ],
      pagination: {
        total: 2,
        limit: 100,
        offset: 0,
        hasMore: false,
      },
    });

    // Stub history/details; ReplayPanel will call these but we delegate projection
    // to adaptHistoryToGameRecord, which we also stub.
    mockGetGameHistory.mockResolvedValue({
      gameId: 'game-1',
      moves: [
        {
          moveNumber: 1,
          playerId: 'p1',
          playerName: 'P1',
          moveType: 'place_ring',
          moveData: { to: { x: 0, y: 0 } },
          timestamp: '2025-01-01T00:00:01Z',
        },
        {
          moveNumber: 2,
          playerId: 'p2',
          playerName: 'P2',
          moveType: 'place_ring',
          moveData: { to: { x: 1, y: 0 } },
          timestamp: '2025-01-01T00:00:05Z',
        },
      ],
      totalMoves: 2,
      result: {
        reason: 'ring_elimination',
        winner: 1,
      },
    });

    mockGetGameDetails.mockResolvedValue({
      id: 'game-1',
      status: 'completed',
      boardType: 'square8',
      maxPlayers: 2,
      isRated: true,
      allowSpectators: true,
      players: [
        { id: 'p1', username: 'P1', rating: 1500 },
        { id: 'p2', username: 'P2', rating: 1500 },
      ],
      winner: { id: 'p1', username: 'P1' },
      createdAt: '2025-01-01T00:00:00Z',
      updatedAt: '2025-01-01T00:30:00Z',
      startedAt: '2025-01-01T00:00:00Z',
      endedAt: '2025-01-01T00:30:00Z',
      moveCount: 2,
    });

    const mockRecord = {
      id: 'game-1',
      boardType: 'square8',
      numPlayers: 2,
      isRated: true,
      players: [
        { playerNumber: 1, userId: 'p1', username: 'P1', rating: 1500 },
        { playerNumber: 2, userId: 'p2', username: 'P2', rating: 1500 },
      ],
      winner: 1,
      outcome: 'ring_elimination',
      finalScore: {
        ringsEliminated: { 1: 3, 2: 0 },
        territorySpaces: { 1: 0, 2: 0 },
        ringsRemaining: { 1: 15, 2: 18 },
      },
      startedAt: '2025-01-01T00:00:00Z',
      endedAt: '2025-01-01T00:30:00Z',
      totalMoves: 2,
      totalDurationMs: 1000,
      moves: [
        {
          player: 1,
          type: 'place_ring',
          to: { x: 0, y: 0 },
          placementCount: 1,
        },
        {
          player: 2,
          type: 'place_ring',
          to: { x: 1, y: 0 },
          placementCount: 1,
        },
      ],
      metadata: {
        recordVersion: 'test',
        createdAt: '2025-01-01T00:30:00Z',
        source: 'online_game',
        sourceId: 'game-1',
        tags: [],
      },
    };

    const mockMovesForDisplay = [
      {
        id: 'm1',
        type: 'place_ring',
        player: 1,
        to: { x: 0, y: 0 },
        placementCount: 1,
        timestamp: new Date('2025-01-01T00:00:01Z'),
        thinkTime: 0,
        moveNumber: 1,
      },
      {
        id: 'm2',
        type: 'place_ring',
        player: 2,
        to: { x: 1, y: 0 },
        placementCount: 1,
        timestamp: new Date('2025-01-01T00:00:05Z'),
        thinkTime: 0,
        moveNumber: 2,
      },
    ];

    mockAdaptHistoryToGameRecord.mockReturnValue({
      record: mockRecord,
      movesForDisplay: mockMovesForDisplay,
    });

    // For these tests, we don't care about the exact GameState shape; just
    // return a simple object to satisfy callbacks.
    mockReconstructStateAtMove.mockReturnValue({} as any);
  });

  it('renders collapsed by default with header button', () => {
    render(<ReplayPanel {...defaultProps} />);

    expect(screen.getByText('Game Replay')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Game Replay' })).toHaveAttribute(
      'aria-expanded',
      'false'
    );
    // Content should be hidden while collapsed
    expect(
      screen.queryByText(/Browse and replay your completed backend games/i)
    ).not.toBeInTheDocument();
  });

  // The list first renders with a spinner. Wait for a real selection.
  const waitForFirstGame = () =>
    waitFor(() =>
      expect(mockGameListProps.mock.calls.at(-1)?.[0].games).toContainEqual(
        expect.objectContaining({ gameId: 'game-1' })
      )
    );

  it('ignores a selection outside the account list', async () => {
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
    await waitForFirstGame();
    act(() => mockGameListProps.mock.calls.at(-1)[0].onSelectGame('unlisted'));
    expect(mockGetGameHistory).not.toHaveBeenCalled();
    expect(mockGetGameDetails).not.toHaveBeenCalled();
  });

  it('loads and displays user games when expanded by default', async () => {
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);

    // Should request the logged-in user's completed games
    await waitFor(() => {
      expect(mockGetUserGames).toHaveBeenCalledWith(
        'user-1',
        expect.objectContaining({ status: 'completed' }),
        'user-1'
      );
    });

    await waitForFirstGame();
  });

  it('selecting a game loads replay data and enters replay mode', async () => {
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);

    // Wait for GameList to receive games
    await waitForFirstGame();

    const latestCall = mockGameListProps.mock.calls[mockGameListProps.mock.calls.length - 1][0] as {
      onSelectGame: (gameId: string) => void;
    };

    // Simulate selecting game-1 via GameList's onSelectGame callback
    await act(async () => {
      latestCall.onSelectGame('game-1');
    });

    await waitFor(() => {
      expect(mockGetGameHistory).toHaveBeenCalledWith('game-1', expect.any(AbortSignal), 'user-1');
      expect(mockGetGameDetails).toHaveBeenCalledWith('game-1', expect.any(AbortSignal), 'user-1');
      expect(mockAdaptHistoryToGameRecord).toHaveBeenCalled();
    });

    await waitFor(() => {
      expect(mockOnReplayModeChange).toHaveBeenCalledWith(true);
    });

    // Playback controls should be visible (speed buttons, etc.)
    await waitFor(() => {
      expect(screen.getByText('Speed:')).toBeInTheDocument();
    });
  });

  it('exits replay mode when Exit Replay is clicked', async () => {
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);

    // Load games and get GameList props
    await waitForFirstGame();

    const latestCall = mockGameListProps.mock.calls[mockGameListProps.mock.calls.length - 1][0] as {
      onSelectGame: (gameId: string) => void;
    };

    // Enter replay mode by selecting game-1
    await act(async () => {
      latestCall.onSelectGame('game-1');
    });

    await waitFor(() => {
      expect(mockOnReplayModeChange).toHaveBeenCalledWith(true);
    });

    // Clear previous state-change notifications
    mockOnReplayModeChange.mockClear();
    mockOnStateChange.mockClear();

    // Click Exit Replay
    await waitFor(() => screen.getByText('Exit Replay'));

    await act(async () => {
      fireEvent.click(screen.getByText('Exit Replay'));
    });

    expect(mockOnReplayModeChange).toHaveBeenCalledWith(false);
    expect(mockOnStateChange).toHaveBeenCalledWith(null);
  });

  it('clicking a move in MoveHistory jumps to that move index (via MoveInfo)', async () => {
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);

    // Load games and get GameList props
    await waitForFirstGame();

    const latestCall = mockGameListProps.mock.calls[mockGameListProps.mock.calls.length - 1][0] as {
      onSelectGame: (gameId: string) => void;
    };

    // Enter replay mode by selecting game-1
    await act(async () => {
      latestCall.onSelectGame('game-1');
    });

    // Initial move index should be at end (2), reflected in MoveInfo header
    await waitFor(() => {
      expect(screen.getAllByText(/Move 2/i).length).toBeGreaterThan(0);
    });

    // Click first move in mocked MoveHistory (index 0 → move number 1)
    await waitFor(() => screen.getByTestId('move-0'));

    await act(async () => {
      fireEvent.click(screen.getByTestId('move-0'));
    });

    // MoveInfo should now show Move 1 as the current move
    await waitFor(() => {
      expect(screen.getAllByText(/Move 1/i).length).toBeGreaterThan(0);
    });
  });

  it('supports keyboard controls: arrow keys step moves and Escape exits replay', async () => {
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);

    await waitForFirstGame();

    const latestCall = mockGameListProps.mock.calls[mockGameListProps.mock.calls.length - 1][0] as {
      onSelectGame: (gameId: string) => void;
    };

    await act(async () => {
      latestCall.onSelectGame('game-1');
    });

    await waitFor(() => {
      expect(screen.getByText('Speed:')).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getAllByText(/Move 2/i).length).toBeGreaterThan(0);
    });

    await act(async () => {
      fireEvent.keyDown(window, { key: 'ArrowLeft' });
    });

    await waitFor(() => {
      expect(screen.getAllByText(/Move 1/i).length).toBeGreaterThan(0);
    });

    mockOnReplayModeChange.mockClear();
    mockOnStateChange.mockClear();

    await act(async () => {
      fireEvent.keyDown(window, { key: 'Escape' });
    });

    expect(mockOnReplayModeChange).toHaveBeenCalledWith(false);
    expect(mockOnStateChange).toHaveBeenCalledWith(null);
  });

  it('supports Home/End keyboard shortcuts to jump to start/end of replay', async () => {
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);

    await waitForFirstGame();

    const latestCall = mockGameListProps.mock.calls[mockGameListProps.mock.calls.length - 1][0] as {
      onSelectGame: (gameId: string) => void;
    };

    await act(async () => {
      latestCall.onSelectGame('game-1');
    });

    await waitFor(() => {
      expect(screen.getByText('Speed:')).toBeInTheDocument();
    });

    // Clear initial reconstruct calls so we can assert on keyboard-driven ones.
    mockReconstructStateAtMove.mockClear();

    await act(async () => {
      fireEvent.keyDown(window, { key: 'Home' });
    });

    await waitFor(() => {
      expect(mockReconstructStateAtMove).toHaveBeenCalledWith(expect.any(Object), 0);
    });

    mockReconstructStateAtMove.mockClear();

    await act(async () => {
      fireEvent.keyDown(window, { key: 'End' });
    });

    await waitFor(() => {
      expect(mockReconstructStateAtMove).toHaveBeenCalledWith(expect.any(Object), 2);
    });
  });

  it('toggles play/pause via Space key and updates play button label', async () => {
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);

    await waitForFirstGame();

    const latestCall = mockGameListProps.mock.calls[mockGameListProps.mock.calls.length - 1][0] as {
      onSelectGame: (gameId: string) => void;
    };

    await act(async () => {
      latestCall.onSelectGame('game-1');
    });

    // Play button should initially show "Play"
    await waitFor(() => {
      expect(screen.getByLabelText('Play')).toBeInTheDocument();
    });

    await act(async () => {
      fireEvent.keyDown(window, { key: ' ' });
    });

    await waitFor(() => {
      expect(screen.getByLabelText('Pause')).toBeInTheDocument();
    });

    await act(async () => {
      fireEvent.keyDown(window, { key: ' ' });
    });

    await waitFor(() => {
      expect(screen.getByLabelText('Play')).toBeInTheDocument();
    });
  });

  describe('host replay exit', () => {
    beforeEach(() => {
      jest.useFakeTimers();
      mockReconstructStateAtMove.mockImplementation((_record, index) => ({
        gameStatus: 'active',
        currentPhase: 'movement',
        index,
      }));
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    type Engine = NonNullable<SandboxGameToolsProps['sandboxEngine']>;

    async function openBrowser(accepted: boolean, save = jest.fn()) {
      // The real tools panel stays expanded when the host makes the board playable.
      function Host({ engine }: { engine: Engine }) {
        const [replaying, setReplaying] = React.useState(false);
        const [frame, setFrame] = React.useState<SandboxGameToolsProps['reviewPosition']>(null);
        const props: Partial<SandboxGameToolsProps> = {
          reviewPosition: frame ?? null,
          onSaveState: () => save(frame),
          config: {
            boardType: 'square8',
            numPlayers: 2,
            aiDifficulties: [4, 4],
            playerTypes: ['human', 'human'],
          },
          boardName: 'Small square',
          gameState: null,
          isLoggedIn: true,
          pendingLocalGames: 0,
          syncState: { status: 'idle', nextRetryAt: null },
          autoSaveGames: true,
          gameSaveStatus: 'saved-local',
          overlays: {
            showMovementGrid: false,
            showValidTargets: false,
            showLineOverlays: false,
            showTerritoryOverlays: false,
          },
          showAdvancedSidebarPanels: true,
          onAdvancedPanelsToggle: jest.fn(),
          sandboxEngine: engine,
          isInReplayMode: replaying,
          onReplayModeChange: setReplaying,
          onReplayStateChange: (state) => {
            setFrame(state);
            mockOnStateChange(state);
          },
          onReplayAnimationChange: mockOnAnimationChange,
          onForkFromReplay: async (position) => {
            mockOnForkFromPosition(position);
            if (await Promise.resolve(accepted)) setReplaying(false);
          },
        };
        return <SandboxGameTools {...(props as SandboxGameToolsProps)} />;
      }
      const original = {} as Engine;
      const page = render(<Host engine={original} />);
      await act(async () => {
        fireEvent.click(screen.getByText('Game Replay'));
      });
      return (engine = original) => page.rerender(<Host engine={engine} />);
    }

    it('pauses a recording when Save is pressed before the next tick', async () => {
      const save = jest.fn();
      await openBrowser(false, save);
      await act(async () => mockGameListProps.mock.calls.at(-1)?.[0].onSelectGame('game-1'));
      fireEvent.click(screen.getByText('4x'));
      fireEvent.click(screen.getByLabelText('Play'));
      act(() => jest.advanceTimersByTime(249));
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
      const button = screen.getByRole('button', { name: 'Save this position' });
      await user.pointer({ keys: '[MouseLeft>]', target: button });
      act(() => jest.advanceTimersByTime(100));
      expect(save).not.toHaveBeenCalled();
      await user.pointer({ keys: '[/MouseLeft]', target: button });
      expect(save).toHaveBeenCalledWith(expect.objectContaining({ index: 0 }));
      expect(screen.getByLabelText('Play')).toBeEnabled();
    });

    it('keeps a delayed recording from taking over a replacement sandbox', async () => {
      const update = await openBrowser(false);
      let finish!: () => void;
      mockGetGameHistory.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve({ gameId: 'game-1', moves: [] });
        })
      );
      const select = () => mockGameListProps.mock.calls.at(-1)?.[0].onSelectGame('game-1');
      act(() => {
        select();
      });
      const signal = mockGetGameHistory.mock.calls[0][1] as AbortSignal;
      update();
      expect(signal.aborted).toBe(false);
      expect(screen.getByText(/Preparing replay/)).toBeVisible();

      update({} as Engine);
      await act(async () => finish());
      expect(mockAdaptHistoryToGameRecord).not.toHaveBeenCalled();
      expect(signal.aborted).toBe(true);
      expect(screen.queryByText(/Preparing replay/)).toBeNull();
      expect(screen.getByTestId('game-list')).toBeVisible();

      await act(async () => {
        select();
      });
      expect(screen.getByText('Exit Replay')).toBeEnabled();
    });

    it.each(['success', 'failure'])(
      'ignores a pending %s after More closes but before its toggle event',
      async (result) => {
        await openBrowser(false);
        let finish!: () => void;
        mockGetGameHistory.mockReturnValueOnce(
          new Promise((resolve, reject) => {
            finish = () => {
              if (result === 'success') resolve({ gameId: 'game-1', moves: [] });
              else reject(new Error('History unavailable'));
            };
          })
        );
        const select = () => mockGameListProps.mock.calls.at(-1)?.[0].onSelectGame('game-1');
        act(() => {
          select();
        });
        const details = screen.getByTestId('sandbox-advanced-sidebar-panels');
        const more = details.querySelector('summary');
        if (!more) throw new Error('Missing sidebar disclosure');
        expect(screen.getByText(/Preparing replay/)).toBeVisible();
        mockOnStateChange.mockClear();
        fireEvent.click(more);
        expect(details).not.toHaveAttribute('open');
        await act(async () => finish());
        expect(mockAdaptHistoryToGameRecord).not.toHaveBeenCalled();
        expect(mockOnAnimationChange).not.toHaveBeenCalled();
        expect(mockOnStateChange).not.toHaveBeenCalled();
        expect(mockGetGameHistory.mock.calls[0][1].aborted).toBe(true);
        expect(mockGetGameDetails.mock.calls[0][1].aborted).toBe(true);
        fireEvent.click(more);
        expect(screen.queryByText(/Preparing replay|History unavailable/)).toBeNull();
        expect(screen.getByTestId('game-list')).toBeVisible();
        expect(mockGameListProps.mock.calls.at(-1)?.[0].selectedGameId).toBeNull();
        await act(async () => {
          select();
        });
        expect(screen.getByText('Exit Replay')).toBeEnabled();
      }
    );

    async function startFork(accepted: boolean) {
      await openBrowser(accepted);
      const list = mockGameListProps.mock.calls.at(-1)?.[0];
      await act(async () => {
        list.onSelectGame('game-1');
      });
      fireEvent.click(screen.getByLabelText('Play'));
      act(() => {
        jest.advanceTimersByTime(1000);
      });
      expect(screen.getByTestId('move-history')).toHaveAttribute('data-current-index', '0');
      await act(async () => {
        fireEvent.click(screen.getByText('Fork'));
      });
      expect(mockOnForkFromPosition).toHaveBeenCalledWith(expect.objectContaining({ index: 1 }));
    }

    it('releases the controls, timer and keyboard when a fork succeeds', async () => {
      await startFork(true);
      expect(screen.queryByText('Exit Replay')).toBeNull();
      expect(screen.getByTestId('game-list')).toBeInTheDocument();
      expect(mockOnAnimationChange).toHaveBeenLastCalledWith(null);
      mockOnStateChange.mockClear();
      act(() => {
        jest.advanceTimersByTime(3000);
      });
      for (const key of [' ', 'ArrowRight', 'Escape']) {
        expect(fireEvent.keyDown(window, { key })).toBe(true);
      }
      expect(mockOnStateChange).not.toHaveBeenCalled();
    });

    it('keeps the selected position paused for retry after a refused fork', async () => {
      await startFork(false);
      act(() => {
        jest.advanceTimersByTime(3000);
      });
      expect(screen.getByTestId('move-history')).toHaveAttribute('data-current-index', '0');
      expect(screen.getByText('Fork')).toBeEnabled();
      expect(fireEvent.keyDown(window, { key: 'ArrowRight' })).toBe(false);
      expect(screen.getByTestId('move-history')).toHaveAttribute('data-current-index', '1');
    });
  });

  describe('hiding replay controls', () => {
    beforeEach(async () => {
      jest.useFakeTimers();
      await act(async () => {
        render(
          <details open data-testid="sandbox-advanced-sidebar-panels">
            <summary>More</summary>
            <ReplayPanel {...defaultProps} defaultCollapsed={false} />
          </details>
        );
      });
      await act(async () => {
        mockGameListProps.mock.calls.at(-1)?.[0].onSelectGame('game-1');
      });
    });

    afterEach(() => {
      jest.useRealTimers();
    });

    it.each(['Game Replay', 'More'])('holds the current position when closing %s', (label) => {
      fireEvent.click(screen.getByText('4x'));
      fireEvent.click(screen.getByLabelText('Play'));
      act(() => {
        jest.advanceTimersByTime(499);
      });
      const position = () => screen.getByLabelText('Playback position', { selector: 'input' });
      expect(position()).toHaveValue('1');
      mockReconstructStateAtMove.mockClear();
      fireEvent.click(screen.getByText(label));
      act(() => {
        jest.advanceTimersByTime(1000);
      });
      expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
      fireEvent.click(screen.getByText(label));
      expect(position()).toHaveValue('1');
      expect(screen.getByLabelText('Play')).toBeEnabled();
      fireEvent.click(screen.getByLabelText('Play'));
      act(() => {
        jest.advanceTimersByTime(250);
      });
      expect(position()).toHaveValue('2');
    });

    it('stays paused if More reopens before the next move is due', () => {
      const summary = screen.getByText('More');
      const disclosure = screen.getByTestId('sandbox-advanced-sidebar-panels');
      fireEvent.click(screen.getByLabelText('Play'));
      fireEvent.click(summary);
      fireEvent(disclosure, new Event('toggle'));
      fireEvent.click(summary);
      expect(screen.getByRole('button', { name: /Game Replay/ })).toHaveAttribute(
        'aria-expanded',
        'true'
      );
      expect(screen.getByLabelText('Play')).toBeEnabled();
      act(() => {
        jest.advanceTimersByTime(1500);
      });
      expect(screen.getByLabelText('Playback position', { selector: 'input' })).toHaveValue('0');
    });

    it.each(['Game Replay', 'More'])(
      'releases navigation keys but keeps Escape after closing %s',
      (label) => {
        fireEvent.click(screen.getByText(label));
        mockReconstructStateAtMove.mockClear();
        for (const key of ['Home', 'ArrowLeft', 'ArrowRight', 'End', ' ']) {
          expect(fireEvent.keyDown(window, { key })).toBe(true);
        }
        expect(fireEvent.keyDown(window, { key: ' ', repeat: true })).toBe(true);
        expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
        expect(fireEvent.keyDown(window, { key: 'Escape' })).toBe(false);
        expect(mockOnReplayModeChange).toHaveBeenLastCalledWith(false);
      }
    );
  });

  it.each([
    [undefined, 'Source unavailable'],
    [null, 'Source unavailable'],
    ['   ', 'Source unavailable'],
    ['online_game', 'Online game'],
    ['self_play', 'Self-play'],
    ['human_vs_ai', 'Human vs AI'],
    ['archive_2026', 'Other (archive_2026)'],
    [' constructor ', 'Other (constructor)'],
  ] as const)(
    'shows the recorded source %j in replay details without inferring one',
    async (source, label) => {
      mockGetUserGames.mockResolvedValueOnce({
        games: [
          {
            id: 'game-1',
            status: 'completed',
            boardType: 'square8',
            maxPlayers: 2,
            playerCount: 2,
            moveCount: 2,
            createdAt: '2025-01-01T00:00:00Z',
            ...(source !== undefined && { source }),
          },
        ],
        pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
      });
      render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
      await waitForFirstGame();
      await act(async () => {
        mockGameListProps.mock.calls.at(-1)?.[0].onSelectGame('game-1');
      });
      expect(screen.getByRole('group', { name: 'Replay details' })).toHaveTextContent(label);
    }
  );

  it('keeps the legacy fallback out of online results and the opened replay', async () => {
    const common = {
      status: 'completed',
      boardType: 'square8',
      maxPlayers: 2,
      playerCount: 2,
      moveCount: 2,
      createdAt: '2025-01-01T00:00:00Z',
      source: 'online_game',
    };
    mockGetUserGames.mockResolvedValueOnce({
      games: [
        { ...common, id: 'game-1', sourceAvailable: false },
        { ...common, id: 'recorded', sourceAvailable: true },
        { ...common, id: 'older-server' },
      ],
      pagination: { total: 3, limit: 100, offset: 0, hasMore: false },
    });
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
    await waitForFirstGame();
    const list = () => mockGameListProps.mock.calls.at(-1)?.[0];
    expect(list().games[0]).toMatchObject({ gameId: 'game-1', source: null });
    const select = screen.getByLabelText('Filter by source');
    fireEvent.change(select, { target: { value: 'online_game' } });
    expect(list().games).toEqual([
      expect.objectContaining({ gameId: 'recorded' }),
      expect.objectContaining({ gameId: 'older-server' }),
    ]);
    fireEvent.change(select, { target: { value: '' } });
    expect(list().games).toHaveLength(3);
    await act(async () => list().onSelectGame('game-1'));
    expect(screen.getByRole('group', { name: 'Replay details' })).toHaveTextContent(
      'Source unavailable'
    );
  });

  describe('recorded result label', () => {
    it.each([
      ['game_completed', 2, 'P2 won · Stalemate', 'draw'],
      ['game_completed', null, 'Stalemate', 'stalemate'],
      ['draw', null, 'draw', 'game_completed'],
      ['draw', 2, 'P2 won', 'draw'],
      ['timeout', 2, 'P2 won · timeout', 'timeout'],
      ['last_player_standing', 1, 'P1 won · last player standing', 'lps'],
      ['territory_control', 1, 'P1 won · territory control', 'territory'],
      ['ring_elimination', 1, 'P1 won · ring elimination', 'ring_elimination'],
      ['ring_elimination', 1, 'P1 won · Points (target 48)', 'ring_elimination', 48, 50],
      ['ring_elimination', 1, 'P1 won · Ring elimination tiebreak', 'ring_elimination', 48, 32],
      [
        'ring_elimination',
        1,
        'P1 won · Points or ring tiebreak (target 48)',
        'ring_elimination',
        48,
      ],
      ['territory_control', 1, 'P1 won · territory control', 'territory', 48],
      ['resignation', 2, 'P2 won · resignation', 'old_import'],
      [undefined, null, 'Result unavailable', 'timeout'],
      [undefined, null, 'Result unavailable', 'ring_elimination', 48],
    ] as const)(
      'displays %s with winner %s using the hosted adapter',
      async (...[reason, winner, label, outcome, target, points]) => {
        const { adaptHistoryToGameRecord } = jest.requireActual<
          typeof import('../../../src/client/services/ReplayService')
        >('../../../src/client/services/ReplayService');
        mockAdaptHistoryToGameRecord.mockImplementationOnce(adaptHistoryToGameRecord);
        if (reason === 'timeout') {
          const { reconstructStateAtMove } = jest.requireActual<
            typeof import('../../../src/shared/engine/replayHelpers')
          >('../../../src/shared/engine/replayHelpers');
          mockReconstructStateAtMove.mockImplementationOnce(reconstructStateAtMove);
        }
        if (points !== undefined) {
          mockReconstructStateAtMove.mockReturnValueOnce({
            gameStatus: 'completed',
            winner,
            players: [{ playerNumber: 1 }, { playerNumber: 2 }],
            board: { stacks: new Map() },
            rulesOptions: { scoring: 'multiplier', pointsTarget: target },
            turnPoints: { points: [points, 47], ringsAtTurnStart: 0 },
          });
        }
        // Use the two actions advertised by the selected game.
        const timestamp = '2025-01-01T00:00:00Z';
        const at = { x: 0, y: 0 };
        const moves = [
          { type: 'place_ring', player: 1, to: at, placementCount: 1 },
          { type: 'move_stack', player: 1, from: at, to: { x: 1, y: 0 } },
        ].map((moveData, index) => ({
          moveNumber: index + 1,
          playerId: 'p1',
          playerName: 'P1',
          moveType: moveData.type,
          moveData,
          timestamp,
        }));
        mockGetGameHistory.mockResolvedValueOnce({
          gameId: 'game-1',
          moves,
          totalMoves: moves.length,
          ...(target && { rulesOptions: { scoring: 'multiplier', pointsTarget: target } }),
          result: reason ? { reason, winner } : undefined,
        });
        mockGetGameDetails.mockResolvedValueOnce({
          id: 'game-1',
          status: 'completed',
          boardType: 'square8',
          maxPlayers: 2,
          isRated: false,
          allowSpectators: true,
          players: [
            { id: 'p1', username: 'P1', rating: 1200 },
            { id: 'p2', username: 'P2', rating: 1200 },
          ],
          winner: null,
          createdAt: timestamp,
          updatedAt: timestamp,
          startedAt: timestamp,
          endedAt: timestamp,
          moveCount: moves.length,
        });
        mockGetUserGames.mockResolvedValueOnce({
          games: [
            {
              id: 'game-1',
              status: 'completed',
              boardType: 'square8',
              maxPlayers: 2,
              playerCount: 2,
              moveCount: moves.length,
              createdAt: timestamp,
              outcome,
              resultReason: reason,
            },
          ],
          pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
        });
        render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
        await waitForFirstGame();
        await act(async () => {
          mockGameListProps.mock.calls.at(-1)?.[0].onSelectGame('game-1');
        });
        expect(screen.getByText(label)).toBeVisible();
        expect(screen.queryByText(/won.*draw/i)).toBeNull();
        if (points !== undefined) {
          fireEvent.keyDown(window, { key: 'Home' });
          expect(mockReconstructStateAtMove).toHaveBeenLastCalledWith(expect.any(Object), 0);
          expect(screen.getByText(label)).toBeVisible();
        }
      }
    );
  });

  describe('pending replay selection', () => {
    function select(id = 'game-1') {
      const list = mockGameListProps.mock.calls.at(-1)?.[0] as {
        onSelectGame: (gameId: string) => void;
      };
      list.onSelectGame(id);
    }
    function delayHistory(id = 'game-1') {
      let finish!: () => void;
      mockGetGameHistory.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve({ gameId: id, moves: [] });
        })
      );
      return finish;
    }
    beforeEach(async () => {
      await act(async () => {
        render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
      });
    });

    describe.each(['pointer', 'Space'])('holding Fork with %s', (input) => {
      beforeEach(async () => {
        mockReconstructStateAtMove.mockImplementation((_record, index) => ({
          gameStatus: 'active',
          currentPhase: 'ring_placement',
          index,
        }));
        await act(async () => select());
        jest.useFakeTimers();
      });

      afterEach(() => {
        jest.useRealTimers();
      });

      function gesture() {
        const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
        const button = screen.getByText('Fork');
        button.focus();
        return {
          button,
          down: () =>
            input === 'Space'
              ? user.keyboard('[Space>]')
              : user.pointer({ keys: '[MouseLeft>]', target: button }),
          up: () =>
            input === 'Space'
              ? user.keyboard('[/Space]')
              : user.pointer({ keys: '[/MouseLeft]', target: button }),
        };
      }

      it('pauses on press so release forks the position the player saw', async () => {
        fireEvent.click(screen.getByText('4x'));
        fireEvent.click(screen.getByLabelText('Play'));
        act(() => jest.advanceTimersByTime(249));
        const { down, up } = gesture();
        await down();
        act(() => jest.advanceTimersByTime(100));
        expect(mockOnForkFromPosition).not.toHaveBeenCalled();
        await up();
        expect(mockOnForkFromPosition).toHaveBeenCalledTimes(1);
        expect(mockOnForkFromPosition).toHaveBeenCalledWith(expect.objectContaining({ index: 0 }));
        expect(screen.getByLabelText('Play')).toBeEnabled();
      });

      it('keeps a different input independent of a held press', async () => {
        fireEvent.keyDown(window, { key: 'Home' });
        const { button, down, up } = gesture();
        await down();
        fireEvent.keyDown(button, { key: 'ArrowRight' });
        if (input === 'pointer') {
          button.blur();
          fireEvent.click(button, { detail: 0 });
        } else {
          fireEvent.click(button, { detail: 1 });
        }
        expect(mockOnForkFromPosition).toHaveBeenCalledWith(expect.objectContaining({ index: 1 }));
        await up();
        expect(mockOnForkFromPosition).toHaveBeenCalledTimes(1);
      });

      it('ignores a release after a seek and accepts a new press', async () => {
        fireEvent.keyDown(window, { key: 'Home' });
        const { button, down, up } = gesture();
        await down();
        fireEvent.keyDown(button, { key: 'ArrowRight' });
        expect(mockOnStateChange.mock.calls.at(-1)?.[0].index).toBe(1);
        await up();
        expect(mockOnForkFromPosition).not.toHaveBeenCalled();
        expect(button).toHaveFocus();
        await down();
        await up();
        expect(mockOnForkFromPosition).toHaveBeenCalledTimes(1);
        expect(mockOnForkFromPosition).toHaveBeenCalledWith(expect.objectContaining({ index: 1 }));
      });
    });

    it('replays a highlighted move without replacing the fork position', async () => {
      // A real reconstruction produces a new object even at the same move.
      mockReconstructStateAtMove.mockImplementation((_record, index) => ({
        gameStatus: 'active',
        currentPhase: 'movement',
        index,
      }));
      await act(async () => select());
      const current = screen.getByTestId('move-0');
      fireEvent.click(current);
      fireEvent.click(screen.getByText('Fork'));
      const fork = mockOnForkFromPosition.mock.calls[0][0];
      expect(fork.index).toBe(1);
      expect(mockOnStateChange.mock.calls.at(-1)?.[0]).toBe(fork);
      const animation = mockOnAnimationChange.mock.calls.at(-1)?.[0];

      fireEvent.click(current);
      const repeated = mockOnAnimationChange.mock.calls.at(-1)?.[0];
      expect(repeated.to).toEqual({ x: 0, y: 0 });
      expect(repeated.id).not.toBe(animation.id);
      expect(mockOnStateChange.mock.calls.at(-1)?.[0]).toBe(fork);

      fireEvent.click(screen.getByTestId('move-1'));
      expect(mockOnStateChange.mock.calls.at(-1)?.[0].index).toBe(2);
      fireEvent.click(screen.getByTestId('move-0'));
      expect(mockOnStateChange.mock.calls.at(-1)?.[0].index).toBe(1);
      expect(mockOnStateChange.mock.calls.at(-1)?.[0]).not.toBe(fork);
    });

    it('keeps a fork at the opening on repeated Home until the player seeks elsewhere', async () => {
      mockReconstructStateAtMove.mockImplementation((_record, index) => ({
        gameStatus: 'active',
        currentPhase: 'ring_placement',
        index,
      }));
      await act(async () => select());
      fireEvent.keyDown(window, { key: 'Home' });
      fireEvent.click(screen.getByText('Fork'));
      const fork = mockOnForkFromPosition.mock.calls[0][0];
      expect(fork.index).toBe(0);
      expect(mockOnStateChange.mock.calls.at(-1)?.[0]).toBe(fork);

      fireEvent.keyDown(window, { key: 'Home' });
      expect(mockOnStateChange.mock.calls.at(-1)?.[0]).toBe(fork);

      fireEvent.keyDown(window, { key: 'ArrowRight' });
      expect(mockOnStateChange.mock.calls.at(-1)?.[0].index).toBe(1);
      fireEvent.keyDown(window, { key: 'Home' });
      expect(mockOnStateChange.mock.calls.at(-1)?.[0].index).toBe(0);
      expect(mockOnStateChange.mock.calls.at(-1)?.[0]).not.toBe(fork);
    });

    it.each([
      ['current row', 1],
      ['step button', 1],
      ['arrow key', 1],
      ['scrubber', 1],
      ['scrubber press', 1],
      ['scrubber Home', 0],
      ['scrubber ArrowLeft', 0],
      ['scrubber ArrowRight', 1],
      ['start button', 0],
    ] as const)(
      'holds the position chosen with the %s until Play resumes',
      async (control, move) => {
        await act(async () => select());
        jest.useFakeTimers();
        try {
          fireEvent.click(screen.getByText('4x'));
          fireEvent.click(screen.getByLabelText('Play'));
          const advance = (ms: number) => {
            act(() => {
              jest.advanceTimersByTime(ms);
            });
          };
          const position = screen.getByLabelText('Playback position', { selector: 'input' });
          if (
            control === 'current row' ||
            control === 'start button' ||
            control === 'scrubber press'
          ) {
            advance(250);
            expect(position).toHaveValue('1');
          }
          advance(249);
          switch (control) {
            case 'current row':
              fireEvent.click(screen.getByTestId('move-0'));
              break;
            case 'step button':
              fireEvent.click(screen.getByLabelText('Step forward'));
              break;
            case 'arrow key':
              fireEvent.keyDown(window, { key: 'ArrowRight' });
              break;
            case 'scrubber press':
              fireEvent(position, new MouseEvent('pointerdown', { bubbles: true, button: 0 }));
              break;
            case 'scrubber':
              fireEvent.change(position, { target: { value: '1' } });
              break;
            case 'scrubber Home':
            case 'scrubber ArrowLeft':
            case 'scrubber ArrowRight': {
              position.focus();
              mockReconstructStateAtMove.mockClear();
              const key = control.slice('scrubber '.length);
              expect(fireEvent.keyDown(position, { key })).toBe(true);
              expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
              // The browser only changes the range when the thumb can move.
              if (key === 'ArrowRight') {
                fireEvent.input(position, { target: { value: '1' } });
                expect(mockReconstructStateAtMove).toHaveBeenCalledTimes(1);
              }
              expect(position).toHaveFocus();
              break;
            }
            case 'start button':
              fireEvent.click(screen.getByLabelText('Jump to start'));
              break;
          }
          expect(position).toHaveValue(String(move));
          advance(1000);
          expect(position).toHaveValue(String(move));

          fireEvent.click(screen.getByLabelText('Play'));
          advance(249);
          expect(position).toHaveValue(String(move));
          advance(1);
          expect(position).toHaveValue(String(move + 1));
        } finally {
          jest.useRealTimers();
        }
      }
    );

    describe('replay read lifetime', () => {
      beforeEach(() => {
        jest.useFakeTimers();
      });
      afterEach(() => {
        jest.useRealTimers();
      });

      it.each(['history', 'details'])('allows another selection after stalled %s', async (side) => {
        let finish!: () => void;
        const read = side === 'history' ? mockGetGameHistory : mockGetGameDetails;
        read.mockReturnValueOnce(
          new Promise((resolve) => {
            finish = () =>
              resolve(side === 'history' ? { gameId: 'game-1', moves: [] } : { id: 'game-1' });
          })
        );
        act(() => {
          select();
        });
        await act(async () => {
          jest.advanceTimersByTime(14999);
        });
        expect(screen.getByText(/Preparing replay/)).toBeVisible();
        await act(async () => {
          jest.advanceTimersByTime(1);
        });
        expect(screen.getByText(/replay request timed out/i)).toBeVisible();
        expect(screen.queryByText(/Preparing replay/)).toBeNull();
        expect(mockOnReplayModeChange).not.toHaveBeenCalledWith(true);
        const signal = mockGetGameHistory.mock.calls[0][1] as AbortSignal;
        expect(signal?.aborted).toBe(true);
        expect(mockGetGameDetails.mock.calls[0][1] === signal).toBe(true);
        await act(async () => {
          select();
        });
        expect(screen.getByText('Exit Replay')).toBeEnabled();
        await act(async () => {
          finish();
          jest.advanceTimersByTime(15000);
        });
        expect(mockAdaptHistoryToGameRecord).toHaveBeenCalledTimes(1);
        expect(screen.queryByRole('alert')).toBeNull();
      });

      it.each(['cancel', 'collapse', 'replace'])(
        'aborts both pending requests on %s',
        async (reason) => {
          delayHistory();
          mockGetGameDetails.mockReturnValueOnce(new Promise(() => {}));
          act(() => {
            select();
          });
          const signal = mockGetGameHistory.mock.calls[0][1] as AbortSignal;
          expect(signal?.aborted).toBe(false);
          expect(mockGetGameDetails.mock.calls[0][1] === signal).toBe(true);
          await act(async () => {
            if (reason === 'replace') select();
            else if (reason === 'collapse') fireEvent.click(screen.getByText('Game Replay'));
            else fireEvent.click(screen.getByLabelText('Cancel loading replay'));
          });
          expect(signal.aborted).toBe(true);
          if (reason === 'replace') expect(screen.getByText('Exit Replay')).toBeEnabled();
          else {
            // Flush React's queued microtask without advancing the deadline.
            jest.runAllTicks();
            expect(jest.getTimerCount()).toBe(0);
          }
          expect(screen.queryByRole('alert')).toBeNull();
        }
      );

      it('explains a blank replay failure and accepts a new selection', async () => {
        mockGetGameDetails.mockRejectedValueOnce(new Error('   '));
        await act(async () => select());
        expect(screen.getByRole('alert')).toHaveTextContent('Failed to load replay data');
        expect(mockOnReplayModeChange).not.toHaveBeenCalledWith(true);
        await act(async () => select());
        expect(screen.queryByRole('alert')).toBeNull();
        expect(screen.getByText('Exit Replay')).toBeEnabled();
      });

      it('aborts a stalled history when details fail without hiding the failure', async () => {
        delayHistory();
        mockGetGameDetails.mockRejectedValueOnce(new Error('Details unavailable'));
        await act(async () => {
          select();
        });
        expect(screen.getByText('Details unavailable')).toBeVisible();
        expect(mockGetGameHistory.mock.calls[0][1]?.aborted).toBe(true);
        jest.runAllTicks();
        expect(jest.getTimerCount()).toBe(0);
      });
    });

    it('pauses before reconstructing a replay move behind a dialog', async () => {
      await act(async () => select());
      jest.useFakeTimers();
      try {
        const advance = (ms: number) =>
          act(() => {
            jest.advanceTimersByTime(ms);
          });
        fireEvent.click(screen.getByText('4x'));
        fireEvent.click(screen.getByLabelText('Play'));
        advance(250);
        const position = screen.getByLabelText('Playback position', { selector: 'input' });
        expect(position).toHaveValue('1');
        mockReconstructStateAtMove.mockClear();
        const modal = render(
          <div role="dialog" aria-modal="true">
            Controls
          </div>
        );
        advance(250);
        modal.unmount();
        advance(500);
        expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
        expect(position).toHaveValue('1');
        fireEvent.click(screen.getByLabelText('Play'));
        advance(250);
        expect(position).toHaveValue('2');
      } finally {
        jest.useRealTimers();
      }
    });

    describe('replay shortcut ownership', () => {
      beforeEach(async () => {
        await act(async () => {
          select();
        });
        mockReconstructStateAtMove.mockClear();
      });

      it('lets the focused range seek once without also firing the replay shortcut', () => {
        const position = screen.getByRole('slider', { name: 'Playback position' });
        expect(position).toHaveValue('2');
        position.focus();
        expect(fireEvent.keyDown(position, { key: 'ArrowLeft' })).toBe(true);
        expect(mockReconstructStateAtMove).not.toHaveBeenCalled();

        // The browser updates the native range, then commits the same value.
        fireEvent.input(position, { target: { value: '1' } });
        fireEvent.change(position, { target: { value: '1' } });
        expect(mockReconstructStateAtMove).toHaveBeenCalledTimes(1);
        expect(position).toHaveValue('1');
        expect(position).toHaveFocus();
      });

      it('accepts a fresh Escape from the focused replay scrubber without seeking', () => {
        const position = screen.getByRole('slider', { name: 'Playback position' });
        position.focus();
        expect(position).toHaveFocus();
        expect(fireEvent.keyDown(position, { key: 'ArrowRight' })).toBe(true);
        fireEvent.keyDown(position, { key: 'Escape', repeat: true });
        expect(position).toHaveFocus();
        expect(fireEvent.keyDown(position, { key: 'Escape' })).toBe(false);
        expect(screen.getByTestId('game-list')).toBeVisible();
        expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
      });

      it('leaves Space on Exit Replay available for native activation', () => {
        const exit = screen.getByRole('button', { name: 'Exit Replay' });
        exit.focus();
        expect(fireEvent.keyDown(exit, { key: ' ' })).toBe(true);
        expect(screen.getByLabelText('Play')).toBeEnabled();
        expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
        fireEvent.click(exit);
        expect(screen.getByTestId('game-list')).toBeVisible();
      });

      it.each(['metaKey', 'altKey', 'ctrlKey', 'shiftKey', 'isComposing'])(
        'leaves %s navigation alone',
        (modifier) => {
          expect(fireEvent.keyDown(window, { key: 'ArrowLeft', [modifier]: true })).toBe(true);
          expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
        }
      );

      it('ignores an already handled Home key', () => {
        const event = new KeyboardEvent('keydown', {
          key: 'Home',
          bubbles: true,
          cancelable: true,
        });
        event.preventDefault();
        fireEvent(window, event);
        expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
        expect(screen.getByTestId('move-history')).toHaveAttribute('data-current-index', '1');
      });

      it('does not exit behind a modal and resumes shortcuts after dismissal', () => {
        const overlay = render(
          <div role="dialog" aria-modal="true">
            <button>Close</button>
          </div>
        );
        expect(fireEvent.keyDown(screen.getByText('Close'), { key: 'Escape' })).toBe(true);
        expect(screen.getByText('Exit Replay')).toBeEnabled();
        overlay.unmount();
        expect(fireEvent.keyDown(window, { key: 'Escape' })).toBe(false);
        expect(screen.getByTestId('game-list')).toBeVisible();
      });

      it.each(['selector', 'summary', 'edit child', 'slider', 'grid'])(
        'respects focused %s controls',
        (name) => {
          const { getByTestId } = render(
            <>
              <select data-testid="selector">
                <option>Size</option>
              </select>
              <details>
                <summary data-testid="summary">Options</summary>
              </details>
              <div contentEditable suppressContentEditableWarning>
                <span data-testid="edit child">Note</span>
              </div>
              <div data-testid="slider" role="slider" tabIndex={0} aria-valuenow={4} />
              <div role="grid">
                <div data-testid="grid" role="gridcell" tabIndex={0} />
              </div>
            </>
          );
          expect(
            fireEvent.keyDown(getByTestId(name), { key: name === 'summary' ? ' ' : 'Home' })
          ).toBe(true);
          expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
          expect(screen.getByTestId('move-history')).toHaveAttribute('data-current-index', '1');
        }
      );
    });

    it('passes an explicit opening highlight index before the first move', async () => {
      await act(async () => {
        select();
      });
      const list = screen.getByTestId('move-history');
      expect(list).toHaveAttribute('data-current-index', '1');
      fireEvent.keyDown(window, { key: 'Home' });
      expect(list).toHaveAttribute('data-current-index', '-1');
      fireEvent.keyDown(window, { key: 'ArrowRight' });
      expect(list).toHaveAttribute('data-current-index', '0');
      fireEvent.keyDown(window, { key: 'End' });
      expect(list).toHaveAttribute('data-current-index', '1');
    });

    describe('initial replay animation', () => {
      it('shows the final placement on open just as when stepping back and forward', async () => {
        await act(async () => {
          select();
        });
        const last = {
          id: expect.stringMatching(/^backend-replay-2-/),
          type: 'place',
          to: { x: 1, y: 0 },
          playerNumber: 2,
        };
        expect(mockOnAnimationChange).toHaveBeenLastCalledWith(last);
        fireEvent.click(screen.getByTestId('move-0'));
        expect(mockOnAnimationChange).toHaveBeenLastCalledWith(
          expect.objectContaining({
            id: expect.stringMatching(/^backend-replay-1-/),
            playerNumber: 1,
          })
        );
        fireEvent.click(screen.getByTestId('move-1'));
        expect(mockOnAnimationChange).toHaveBeenLastCalledWith(last);
      });

      it.each(['Home', 'ArrowLeft'])(
        'plays the same capture again after %s clears the animation',
        async (key) => {
          const fixture = mockAdaptHistoryToGameRecord();
          const [first, second] = fixture.movesForDisplay;
          const from = { x: 1, y: 3 };
          mockAdaptHistoryToGameRecord.mockReturnValueOnce({
            ...fixture,
            movesForDisplay: [
              { ...first, type: 'no_movement_action' },
              { ...second, type: 'overtaking_capture', from },
            ],
          });
          await act(async () => {
            select();
          });
          const capture = mockOnAnimationChange.mock.calls.at(-1)?.[0];
          expect(capture).toMatchObject({ type: 'capture', from, to: second.to });
          fireEvent.keyDown(window, { key });
          expect(mockOnAnimationChange).toHaveBeenLastCalledWith(null);
          fireEvent.keyDown(window, { key: 'End' });
          const repeated = mockOnAnimationChange.mock.calls.at(-1)?.[0];
          expect(repeated).toEqual({ ...capture, id: expect.any(String) });
          expect(repeated.id).not.toBe(capture.id);
        }
      );

      it('uses the origin and destination from a final capture', async () => {
        const fixture = mockAdaptHistoryToGameRecord();
        const [first, second] = fixture.movesForDisplay;
        const from = { x: 1, y: 3 };
        mockAdaptHistoryToGameRecord.mockReturnValueOnce({
          ...fixture,
          movesForDisplay: [first, { ...second, type: 'overtaking_capture', from }],
        });
        await act(async () => {
          select();
        });
        expect(mockOnAnimationChange).toHaveBeenLastCalledWith({
          id: expect.stringMatching(/^backend-replay-2-/),
          type: 'capture',
          from,
          to: second.to,
          playerNumber: 2,
        });
      });

      it.each([{ type: 'no_movement_action' }, { to: undefined }])(
        'keeps the preceding placement settled on a final action without a board target %j',
        async (change) => {
          const fixture = mockAdaptHistoryToGameRecord();
          const [first, second] = fixture.movesForDisplay;
          mockAdaptHistoryToGameRecord.mockReturnValueOnce({
            ...fixture,
            movesForDisplay: [first, { ...second, ...change }],
          });
          await act(async () => {
            select();
          });
          expect(mockOnAnimationChange).toHaveBeenLastCalledWith({
            id: expect.any(String),
            type: 'place',
            to: first.to,
            playerNumber: first.player,
            settled: true,
          });
        }
      );
    });

    it('suppresses a positionless animation when selecting a recorded pass', async () => {
      const fixture = mockAdaptHistoryToGameRecord();
      const [first, second] = fixture.movesForDisplay;
      mockAdaptHistoryToGameRecord.mockReturnValueOnce({
        ...fixture,
        movesForDisplay: [{ ...first, type: 'no_movement_action' }, second],
      });
      await act(async () => {
        select();
      });
      mockOnAnimationChange.mockClear();
      fireEvent.click(screen.getByTestId('move-0'));
      expect(mockOnAnimationChange).toHaveBeenLastCalledWith(null);
      fireEvent.click(screen.getByTestId('move-1'));
      expect(mockOnAnimationChange).toHaveBeenLastCalledWith(
        expect.objectContaining({ type: 'place', to: second.to })
      );
    });

    it('refuses two matching responses belonging to a game the player did not select', async () => {
      // The ordinary fixture supplies a matching pair for game-1.
      await act(async () => {
        select('game-2');
      });
      expect(screen.getByText(/does not match the selected game/i)).toBeVisible();
      expect(mockAdaptHistoryToGameRecord).not.toHaveBeenCalled();
      expect(mockOnReplayModeChange).not.toHaveBeenCalledWith(true);
      expect(screen.getByTestId('game-list')).toBeVisible();
      await act(async () => {
        select();
      });
      expect(screen.getByText('Exit Replay')).toBeEnabled();
    });

    it.each(['cancel', 'collapse'])(
      'retires a delayed response on %s and permits a new selection',
      async (method) => {
        const finish = delayHistory();
        act(() => {
          select();
        });
        if (method === 'cancel') {
          expect(screen.getByText(/Preparing replay/)).toBeVisible();
          fireEvent.click(screen.getByRole('button', { name: 'Cancel loading replay' }));
        } else {
          fireEvent.click(screen.getByText('Game Replay'));
        }
        expect(screen.queryByText(/Preparing replay/)).toBeNull();
        await act(async () => {
          finish();
        });
        if (method === 'collapse') fireEvent.click(screen.getByText('Game Replay'));
        expect(mockAdaptHistoryToGameRecord).not.toHaveBeenCalled();
        expect(mockOnReplayModeChange).not.toHaveBeenCalledWith(true);
        expect(screen.getByTestId('game-list')).toBeVisible();
        await act(async () => {
          select();
        });
        expect(screen.getByText('Exit Replay')).toBeEnabled();
      }
    );

    it.each([true, false])(
      'only projects the latest selection when the old reply arrives first = %s',
      async (oldFirst) => {
        const earlier = delayHistory('game-2');
        const latest = delayHistory();
        mockGetGameDetails.mockResolvedValueOnce({ id: 'game-2' });
        act(() => {
          select('game-2');
          select();
        });
        await act(async () => {
          if (oldFirst) earlier();
          else latest();
        });
        expect(mockAdaptHistoryToGameRecord).toHaveBeenCalledTimes(oldFirst ? 0 : 1);
        expect(mockOnAnimationChange).toHaveBeenCalledTimes(oldFirst ? 0 : 1);
        await act(async () => {
          if (oldFirst) latest();
          else earlier();
        });
        expect(mockOnAnimationChange).toHaveBeenCalledTimes(1);
        expect(mockAdaptHistoryToGameRecord).toHaveBeenCalledTimes(1);
        expect(mockAdaptHistoryToGameRecord).toHaveBeenCalledWith(
          expect.objectContaining({ gameId: 'game-1' }),
          expect.objectContaining({ id: 'game-1' })
        );
        expect(screen.getByText('Exit Replay')).toBeEnabled();
        expect(screen.queryByText(/Preparing replay/)).toBeNull();
      }
    );
  });

  describe('replay end controls', () => {
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    async function openRecording() {
      await act(async () => {
        render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
      });
      await act(async () => {
        const list = mockGameListProps.mock.calls.at(-1)?.[0] as {
          onSelectGame: (id: string) => void;
        };
        list.onSelectGame('game-1');
      });
      mockReconstructStateAtMove.mockClear();
    }

    it.each([false, true])(
      'does not restart the final capture on End at the last step (held: %s)',
      async (held) => {
        const fixture = mockAdaptHistoryToGameRecord();
        const [first, second] = fixture.movesForDisplay;
        mockAdaptHistoryToGameRecord.mockReturnValueOnce({
          ...fixture,
          movesForDisplay: [first, { ...second, type: 'overtaking_capture', from: { x: 1, y: 3 } }],
        });
        await openRecording();
        fireEvent.keyDown(window, { key: 'Home' });
        fireEvent.keyDown(window, { key: 'End' });
        expect(mockOnAnimationChange).toHaveBeenLastCalledWith(
          expect.objectContaining({ type: 'capture' })
        );
        mockOnAnimationChange.mockClear();
        mockReconstructStateAtMove.mockClear();
        for (let i = 0; i < (held ? 45 : 1); i++) {
          act(() => jest.advanceTimersByTime(33));
          fireEvent.keyDown(window, { key: 'End', repeat: held });
        }
        expect(mockOnAnimationChange).not.toHaveBeenCalled();
        expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
      }
    );

    it('keeps focus in the replay when a seek disables the focused control', async () => {
      await openRecording();
      const details = screen.getByRole('group', { name: 'Replay details' });
      for (const label of ['Jump to start', 'Step forward', 'Jump to end', 'Step backward']) {
        const control = screen.getByLabelText(label);
        control.focus();
        fireEvent.click(control);
        if (label.startsWith('Jump')) {
          expect(control).toBeDisabled();
          expect(details).toHaveFocus();
        } else {
          expect(control).toBeEnabled();
          expect(control).toHaveFocus();
        }
      }
    });

    it('keeps the current playback step across a quick app switch until Play is pressed', async () => {
      const hidden = jest.spyOn(document, 'hidden', 'get').mockReturnValue(false);
      try {
        await openRecording();
        fireEvent.click(screen.getByLabelText('Play'));
        act(() => jest.advanceTimersByTime(1000));
        expect(mockReconstructStateAtMove.mock.calls.map((call) => call[1])).toEqual([0, 1]);
        hidden.mockReturnValue(true);
        fireEvent(document, new Event('visibilitychange'));
        hidden.mockReturnValue(false);
        fireEvent(document, new Event('visibilitychange'));
        act(() => jest.advanceTimersByTime(2000));
        expect(mockReconstructStateAtMove.mock.calls.map((call) => call[1])).toEqual([0, 1]);
        fireEvent.click(screen.getByLabelText('Play'));
        act(() => jest.advanceTimersByTime(1000));
        expect(mockReconstructStateAtMove.mock.calls.map((call) => call[1])).toEqual([0, 1, 2]);
      } finally {
        hidden.mockRestore();
      }
    });

    it.each(['button', 'space'])(
      'can play from the final frame with %s and restart after completion',
      async (method) => {
        await openRecording();
        expect(screen.getByLabelText('Step forward')).toBeDisabled();
        expect(screen.getByLabelText('Jump to end')).toBeDisabled();
        if (method === 'button') {
          expect(screen.getByLabelText('Play')).toBeEnabled();
          fireEvent.click(screen.getByLabelText('Play'));
        } else {
          fireEvent.keyDown(window, { key: ' ' });
        }
        expect(screen.getByLabelText('Pause')).toBeEnabled();
        expect(screen.getByLabelText('Step backward')).toBeDisabled();
        act(() => {
          jest.advanceTimersByTime(1000);
        });
        act(() => {
          jest.advanceTimersByTime(1000);
        });
        expect(screen.getByLabelText('Step forward')).toBeDisabled();
        expect(screen.getByLabelText('Play')).toBeEnabled();
        fireEvent.click(screen.getByLabelText('Play'));
        fireEvent.click(screen.getByLabelText('Pause'));
        act(() => {
          jest.advanceTimersByTime(3000);
        });
        expect(mockReconstructStateAtMove.mock.calls.map((call) => call[1])).toEqual([0, 1, 2, 0]);
        expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
      }
    );

    it('does not start playback for an empty recording', async () => {
      mockAdaptHistoryToGameRecord.mockReturnValueOnce({
        record: { ...mockAdaptHistoryToGameRecord().record, moves: [], totalMoves: 0 },
        movesForDisplay: [],
      });
      await openRecording();
      expect(screen.getByLabelText('Play')).toBeDisabled();
      fireEvent.keyDown(window, { key: ' ' });
      expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
      expect(screen.getByText('Exit Replay')).toBeEnabled();
    });
  });

  describe('reconstruction recovery', () => {
    function select() {
      const list = mockGameListProps.mock.calls.at(-1)?.[0] as {
        onSelectGame: (id: string) => void;
      };
      list.onSelectGame('game-1');
    }

    let errorLog: jest.SpyInstance;
    beforeEach(() => {
      jest.useFakeTimers();
      errorLog = jest.spyOn(console, 'error').mockImplementation(() => {});
    });

    afterEach(() => {
      mockReconstructStateAtMove.mockReset();
      errorLog.mockRestore();
      jest.useRealTimers();
    });

    it.each(['initial', 'step', 'restart', 'timer'])(
      'returns to the browser and permits retry after a failed %s state',
      async (stage) => {
        await act(async () => {
          render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
        });
        if (stage !== 'initial')
          await act(async () => {
            select();
          });
        if (stage === 'timer') {
          fireEvent.click(screen.getByLabelText('Jump to start'));
          fireEvent.click(screen.getByLabelText('Play'));
        }
        mockReconstructStateAtMove.mockImplementationOnce(() => {
          throw new Error('Cannot replay move 1. Invalid actor.');
        });
        mockOnAnimationChange.mockClear();
        mockOnReplayModeChange.mockClear();
        if (stage === 'initial')
          await act(async () => {
            select();
          });
        else if (stage === 'step') fireEvent.click(screen.getByTestId('move-0'));
        else if (stage === 'restart') fireEvent.keyDown(window, { key: ' ' });
        else
          act(() => {
            jest.advanceTimersByTime(1000);
          });

        expect(screen.getByText('Cannot replay move 1. Invalid actor.')).toBeVisible();
        expect(screen.getByTestId('game-list')).toBeVisible();
        expect(mockOnReplayModeChange).not.toHaveBeenCalledWith(true);
        expect(mockOnReplayModeChange).toHaveBeenLastCalledWith(false);
        expect(mockOnStateChange).toHaveBeenLastCalledWith(null);
        expect(mockOnAnimationChange).toHaveBeenLastCalledWith(null);
        expect(screen.queryByText('Fork')).toBeNull();

        mockReconstructStateAtMove.mockClear();
        act(() => {
          jest.advanceTimersByTime(5000);
        });
        fireEvent.keyDown(window, { key: 'ArrowLeft' });
        expect(mockReconstructStateAtMove).not.toHaveBeenCalled();
        await act(async () => {
          select();
        });
        expect(screen.getByText('Exit Replay')).toBeEnabled();
        expect(screen.queryByText(/Cannot replay move/)).toBeNull();
        expect(errorLog).toHaveBeenCalledTimes(1);
        expect(errorLog).toHaveBeenCalledWith(
          'ReplayPanel: failed to reconstruct state from GameRecord',
          expect.any(Error)
        );
        expect(mockOnReplayModeChange).toHaveBeenLastCalledWith(true);
      }
    );

    it('discards a late history failure after a newer selection and exit', async () => {
      let fail!: (reason: Error) => void;
      mockGetGameHistory.mockReturnValueOnce(
        new Promise((_, reject) => {
          fail = reject;
        })
      );
      await act(async () => {
        render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
      });
      act(() => {
        select();
      });
      await act(async () => {
        select();
      });
      fireEvent.click(screen.getByText('Exit Replay'));
      await act(async () => {
        fail(new Error('Departed lookup'));
      });
      expect(screen.getByTestId('game-list')).toBeVisible();
      expect(screen.queryByText('Departed lookup')).toBeNull();
      expect(errorLog).not.toHaveBeenCalled();
      expect(mockOnReplayModeChange).toHaveBeenLastCalledWith(false);
    });
  });

  it('reports a corrupt history at its first bad move even when no record could be loaded', async () => {
    mockAdaptHistoryToGameRecord.mockImplementationOnce(() => {
      throw new Error('Missing move 7.');
    });
    render(<ReplayPanel {...defaultProps} defaultCollapsed={false} />);
    await waitForFirstGame();
    act(() => mockGameListProps.mock.calls.at(-1)[0].onSelectGame('game-1'));
    expect(await screen.findByText('Missing move 7.')).toBeInTheDocument();
  });
});
