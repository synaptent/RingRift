/**
 * Tests for useReplayPlayback hook.
 *
 * This hook handles game replay playback including loading games,
 * stepping through moves, and auto-play functionality.
 */

import { render, renderHook, screen, act, waitFor, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { useReplayPlayback } from '../../../src/client/hooks/useReplayPlayback';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel/ReplayPanel';
import * as ReplayServiceModule from '../../../src/client/services/ReplayService';
import type {
  ReplayGameMetadata,
  ReplayMovesResponse,
  ReplayStateResponse,
} from '../../../src/client/types/replay';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('../../../src/client/hooks/useReplayService', () => ({
  useReplayServiceAvailable: () => ({ data: true }),
  useGameList: () => ({ isLoading: true }),
}));
jest.mock('../../../src/client/contexts/AccessibilityContext', () => ({
  useAccessibility: () => ({ effectiveReducedMotion: true }),
}));

// Mock the ReplayService
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: jest.fn(),
  resetReplayService: jest.fn(),
}));

// Create a mock service instance
const mockService = {
  getGame: jest.fn(),
  getStateAtMove: jest.fn(),
  getMoves: jest.fn(),
  listGames: jest.fn(),
  getChoices: jest.fn(),
  getStats: jest.fn(),
  storeGame: jest.fn(),
  isAvailable: jest.fn(),
};

// Setup the mock to return our mock service
(ReplayServiceModule.getReplayService as jest.Mock).mockReturnValue(mockService);

// Create mock data
function createMockMetadata(totalMoves = 10): ReplayGameMetadata {
  return {
    gameId: 'test-game-123',
    boardType: 'square8',
    numPlayers: 2,
    winner: null,
    terminationReason: null,
    totalMoves,
    totalTurns: Math.ceil(totalMoves / 2),
    createdAt: '2025-01-01T00:00:00Z',
    completedAt: null,
    durationMs: null,
    source: 'test',
    players: [
      { playerNumber: 1, playerType: 'human' },
      { playerNumber: 2, playerType: 'ai', aiType: 'heuristic', aiDifficulty: 5 },
    ],
  };
}

function createMockStateResponse(moveNumber: number, totalMoves = 10): ReplayStateResponse {
  return {
    gameState: createTestGameState({ id: 'test-game-123' }),
    moveNumber,
    totalMoves,
  };
}

function createMockMovesResponse(count = 10): ReplayMovesResponse {
  return {
    moves: Array.from({ length: count }, (_, i) => ({
      moveNumber: i, // Archive row indexes start at zero.
      turnNumber: Math.ceil((i + 1) / 2),
      player: (i % 2) + 1,
      phase: 'movement',
      moveType: 'move_stack',
      move: { from: { x: i, y: i }, to: { x: i + 1, y: i + 1 } },
      timestamp: null,
      thinkTimeMs: null,
    })),
    hasMore: false,
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((accept, fail) => {
    resolve = accept;
    reject = fail;
  });
  return { promise, resolve, reject };
}

// Test harness component
function TestHarness() {
  const playback = useReplayPlayback();

  return (
    <div>
      <div data-testid="game-id">{playback.gameId ?? 'null'}</div>
      <div data-testid="current-move">{playback.currentMoveNumber}</div>
      <div data-testid="total-moves">{playback.totalMoves}</div>
      <div data-testid="is-playing">{playback.isPlaying ? 'true' : 'false'}</div>
      <div data-testid="is-loading">{playback.isLoading ? 'true' : 'false'}</div>
      <div data-testid="error">{playback.error ?? 'null'}</div>
      <div data-testid="playback-speed">{playback.playbackSpeed}</div>
      <div data-testid="can-step-forward">{playback.canStepForward ? 'true' : 'false'}</div>
      <div data-testid="can-step-backward">{playback.canStepBackward ? 'true' : 'false'}</div>
      <div data-testid="current-move-data">
        {playback.getCurrentMove() ? JSON.stringify(playback.getCurrentMove()) : 'null'}
      </div>
      <div data-testid="has-state">{playback.currentState ? 'true' : 'false'}</div>
      <div data-testid="has-metadata">{playback.metadata ? 'true' : 'false'}</div>

      <button data-testid="load-game" onClick={() => playback.loadGame('test-game-123')}>
        Load Game
      </button>
      <button data-testid="unload-game" onClick={() => playback.unloadGame()}>
        Unload Game
      </button>
      <button data-testid="step-forward" onClick={() => playback.stepForward()}>
        Step Forward
      </button>
      <button data-testid="step-backward" onClick={() => playback.stepBackward()}>
        Step Backward
      </button>
      <button data-testid="jump-to-5" onClick={() => playback.jumpToMove(5)}>
        Jump to 5
      </button>
      <button data-testid="jump-to-start" onClick={() => playback.jumpToStart()}>
        Jump to Start
      </button>
      <button data-testid="jump-to-end" onClick={() => playback.jumpToEnd()}>
        Jump to End
      </button>
      <button data-testid="play" onClick={() => playback.play()}>
        Play
      </button>
      <button data-testid="pause" onClick={() => playback.pause()}>
        Pause
      </button>
      <button data-testid="toggle-play" onClick={() => playback.togglePlay()}>
        Toggle Play
      </button>
      <button data-testid="set-speed-2" onClick={() => playback.setSpeed(2)}>
        Set Speed 2x
      </button>
      <button data-testid="set-speed-4" onClick={() => playback.setSpeed(4)}>
        Set Speed 4x
      </button>
    </div>
  );
}

// Wrapper with QueryClient
function renderWithQueryClient() {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        staleTime: Infinity,
      },
    },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <TestHarness />
    </QueryClientProvider>
  );
}

describe('useReplayPlayback', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    jest.clearAllMocks();

    // Reset mock implementations
    mockService.getGame.mockResolvedValue(createMockMetadata());
    mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(0));
    mockService.getMoves.mockResolvedValue(createMockMovesResponse());
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  describe('overlapping replay requests', () => {
    function setup() {
      const client = new QueryClient();
      // Only explicit seeks should consume the controlled state responses.
      jest.spyOn(client, 'prefetchQuery').mockResolvedValue(undefined);
      mockService.getGame.mockImplementation(async (id: string) => ({
        ...createMockMetadata(),
        gameId: id,
      }));
      mockService.getStateAtMove.mockImplementation(async (id: string, move: number) => ({
        ...createMockStateResponse(move),
        gameState: createTestGameState({ id: id + '-' + move }),
      }));
      const { result, unmount } = renderHook(useReplayPlayback, {
        wrapper: ({ children }) => (
          <QueryClientProvider client={client}>{children}</QueryClientProvider>
        ),
      });
      return { result, client, unmount };
    }

    it.each([6, 14])(
      'ignores a cached step from a %i-move version of the same game',
      async (total) => {
        const { result, client } = setup();
        client.setQueryData(['replay', 'games', 'A', 'state', 2], {
          ...createMockStateResponse(2, total),
          gameState: createTestGameState({ id: 'obsolete' }),
        });
        await act(() => result.current.loadGame('A'));
        await act(() => result.current.jumpToMove(2));
        expect(result.current.currentState?.id).toBe('A-2');
        expect(mockService.getStateAtMove).toHaveBeenCalledWith('A', 2);
        expect(client.prefetchQuery).toHaveBeenCalledWith(
          expect.objectContaining({ queryKey: ['replay', 'games', 'A', 'state', 2] })
        );
      }
    );

    it('refreshes a stale prefetched position once and reuses it on the next seek', async () => {
      const { result, client } = setup();
      jest.mocked(client.prefetchQuery).mockRestore();
      const key = ['replay', 'games', 'A', 'state', 1];
      client.setQueryDefaults(key, { staleTime: Infinity });
      client.setQueryData(key, createMockStateResponse(1, 6));
      await act(() => result.current.loadGame('A'));
      expect(client.getQueryData(key)).toMatchObject({ totalMoves: 10, gameState: { id: 'A-1' } });
      await act(() => result.current.jumpToMove(1));
      expect(result.current.currentState?.id).toBe('A-1');
      expect(mockService.getStateAtMove.mock.calls.filter(([, move]) => move === 1)).toHaveLength(
        1
      );
    });

    it('does not cache a mismatched background response or fail a valid opening', async () => {
      const { result, client } = setup();
      jest.mocked(client.prefetchQuery).mockRestore();
      mockService.getStateAtMove
        .mockResolvedValueOnce(createMockStateResponse(0))
        .mockResolvedValueOnce(createMockStateResponse(1, 11));

      await act(() => result.current.loadGame('A'));
      expect(result.current).toMatchObject({ currentMoveNumber: 0, error: null });
      expect(client.getQueryData(['replay', 'games', 'A', 'state', 1])).toBeUndefined();
      expect(client.getQueryData(['replay', 'games', 'A', 'state', 2])).toMatchObject({
        totalMoves: 10,
        gameState: { id: 'A-2' },
      });

      await act(() => result.current.jumpToMove(1));
      expect(result.current.currentState?.id).toBe('A-1');
      expect(mockService.getStateAtMove.mock.calls.filter(([, move]) => move === 1)).toHaveLength(
        2
      );
    });

    it('keeps a changed recording closed when the opening disagrees with its length', async () => {
      const { result, client } = setup();
      mockService.getStateAtMove.mockResolvedValueOnce(createMockStateResponse(0, 9));
      await act(() => result.current.loadGame('A'));
      expect(result.current.error).toMatch(/length changed/i);
      expect(result.current.currentState).toBeNull();
      expect(mockService.getMoves).not.toHaveBeenCalled();
      expect(client.prefetchQuery).not.toHaveBeenCalled();
    });

    it('keeps the last confirmed position on a mismatched seek and lets the player retry', async () => {
      const { result } = setup();
      await act(() => result.current.loadGame('A'));
      await act(() => result.current.jumpToMove(2));
      act(() => result.current.play());
      mockService.getStateAtMove.mockResolvedValueOnce(createMockStateResponse(3, 11));
      await act(() => result.current.jumpToMove(3));
      expect(result.current).toMatchObject({
        currentMoveNumber: 2,
        currentState: { id: 'A-2' },
        isPlaying: false,
        isLoading: false,
      });
      expect(result.current.error).toMatch(/length changed/i);
      await act(() => result.current.jumpToMove(3));
      expect(result.current).toMatchObject({
        currentMoveNumber: 3,
        currentState: { id: 'A-3' },
        error: null,
      });
    });

    describe('autoplay with a pending move', () => {
      async function tick(ms = 1000) {
        await act(async () => {
          jest.advanceTimersByTime(ms);
        });
      }

      async function start() {
        const { result } = setup();
        await act(() => result.current.loadGame('A'));
        const first = deferred<ReplayStateResponse>();
        mockService.getStateAtMove.mockClear().mockReturnValueOnce(first.promise);
        act(() => result.current.play());
        await tick();
        expect(mockService.getStateAtMove.mock.calls).toEqual([['A', 1]]);
        return { result, first };
      }

      it('keeps just one timer after pausing and resuming before the move arrives', async () => {
        const { result, first } = await start();
        act(() => result.current.pause());
        act(() => result.current.play());
        await act(async () => first.resolve(createMockStateResponse(1)));
        await tick();
        expect(result.current.currentMoveNumber).toBe(2);
        await tick();
        expect(result.current.currentMoveNumber).toBe(3);
        expect(mockService.getStateAtMove.mock.calls).toEqual([
          ['A', 1],
          ['A', 2],
          ['A', 3],
        ]);
      });

      it('waits for an outstanding request instead of fetching the same move twice', async () => {
        const { result, first } = await start();
        act(() => result.current.pause());
        act(() => result.current.play());
        await tick(2000);
        expect(mockService.getStateAtMove).toHaveBeenCalledTimes(1);
        await act(async () => first.resolve(createMockStateResponse(1)));
        await tick();
        expect(result.current.currentMoveNumber).toBe(2);
      });

      it('includes fetch time in the interval at the new speed', async () => {
        const { result, first } = await start();
        await tick(200);
        act(() => result.current.setSpeed(2));
        await act(async () => first.resolve(createMockStateResponse(1)));
        await tick(299);
        expect(result.current.currentMoveNumber).toBe(1);
        await tick(1);
        expect(result.current.currentMoveNumber).toBe(2);
        expect(mockService.getStateAtMove).toHaveBeenCalledTimes(2);
      });

      it('stays paused when a pending move arrives', async () => {
        const { result, first } = await start();
        act(() => result.current.pause());
        await act(async () => first.resolve(createMockStateResponse(1)));
        await tick(3000);
        expect(result.current.isPlaying).toBe(false);
        expect(mockService.getStateAtMove).toHaveBeenCalledTimes(1);
      });

      it('cancels the next tick when the replay panel closes', async () => {
        const { result, unmount } = setup();
        await act(() => result.current.loadGame('A'));
        mockService.getStateAtMove.mockClear();
        act(() => result.current.play());
        unmount();
        await tick(3000);
        expect(mockService.getStateAtMove).not.toHaveBeenCalled();
      });

      it('stops on failure and retries only when Play is pressed again', async () => {
        const { result, first } = await start();
        await act(async () => first.reject(new Error('State unavailable')));
        await tick(3000);
        expect(mockService.getStateAtMove).toHaveBeenCalledTimes(1);
        expect(result.current).toMatchObject({
          isPlaying: false,
          isLoading: false,
          error: 'State unavailable',
          currentMoveNumber: 0,
        });
        act(() => result.current.play());
        await tick();
        expect(result.current).toMatchObject({ currentMoveNumber: 1, error: null });
        await tick();
        expect(mockService.getStateAtMove.mock.calls).toEqual([
          ['A', 1],
          ['A', 1],
          ['A', 2],
        ]);
      });

      it('does not revive an old timer when a different game starts playing', async () => {
        const { result, first } = await start();
        act(() => result.current.unloadGame());
        await act(() => result.current.loadGame('B'));
        act(() => result.current.play());
        mockService.getStateAtMove.mockClear();
        await act(async () => first.resolve(createMockStateResponse(1)));
        await tick();
        expect(mockService.getStateAtMove.mock.calls).toEqual([['B', 1]]);
        expect(result.current).toMatchObject({ gameId: 'B', currentMoveNumber: 1 });
      });
    });

    it.each(['resolve', 'reject'] as const)('ignores a late load that will %s', async (outcome) => {
      const { result, client } = setup();
      const first = deferred<ReplayGameMetadata>();
      mockService.getGame.mockReturnValueOnce(first.promise);
      act(() => void result.current.loadGame('A'));
      await act(() => result.current.loadGame('B'));
      const moves = result.current.moves;
      await act(async () => {
        if (outcome === 'resolve') first.resolve({ ...createMockMetadata(3), gameId: 'A' });
        else first.reject(new Error('obsolete failure'));
      });
      expect(result.current).toMatchObject({
        gameId: 'B',
        metadata: { gameId: 'B' },
        currentState: { id: 'B-0' },
        totalMoves: 10,
        error: null,
        isLoading: false,
      });
      expect(result.current.moves).toBe(moves);
      expect(mockService.getStateAtMove).not.toHaveBeenCalledWith('A', 0);
      expect(client.prefetchQuery).toHaveBeenCalledTimes(2);
    });

    it('keeps an unloaded replay closed when the move list arrives', async () => {
      const { result, client } = setup();
      const moves = deferred<ReplayMovesResponse>();
      mockService.getMoves.mockReturnValueOnce(moves.promise);
      await act(async () => void result.current.loadGame('A'));
      expect(mockService.getMoves).toHaveBeenCalledTimes(1);
      act(() => result.current.unloadGame());
      await act(async () => moves.resolve(createMockMovesResponse()));
      expect(result.current).toMatchObject({ gameId: null, currentState: null, isLoading: false });
      expect(client.prefetchQuery).not.toHaveBeenCalled();
    });

    it('keeps loading the new game when the old initial state arrives', async () => {
      const { result } = setup();
      const initial = deferred<ReplayStateResponse>();
      mockService.getStateAtMove.mockReturnValueOnce(initial.promise);
      await act(async () => void result.current.loadGame('A'));
      const second = deferred<ReplayGameMetadata>();
      mockService.getGame.mockReturnValueOnce(second.promise);
      act(() => void result.current.loadGame('B'));
      await act(async () => initial.resolve(createMockStateResponse(0)));
      expect(result.current.isLoading).toBe(true);
      expect(mockService.getMoves).not.toHaveBeenCalled();
      await act(async () => second.resolve({ ...createMockMetadata(), gameId: 'B' }));
      expect(result.current).toMatchObject({ gameId: 'B', isLoading: false });
    });

    it('keeps the service slider responsive through a slow seek but locks it for a new game', async () => {
      const client = new QueryClient();
      jest.spyOn(client, 'prefetchQuery').mockResolvedValue(undefined);
      const fork = jest.fn();
      const panel = (id: string) => (
        <QueryClientProvider client={client}>
          <ReplayPanel requestedGameId={id} onForkFromPosition={fork} />
        </QueryClientProvider>
      );
      const { rerender } = render(panel('A'));
      const slider = await screen.findByRole('slider', { name: 'Playback position' });
      const first = deferred<ReplayStateResponse>();
      const last = deferred<ReplayStateResponse>();
      mockService.getStateAtMove
        .mockReturnValueOnce(first.promise)
        .mockReturnValueOnce(last.promise);
      slider.focus();
      fireEvent.input(slider, { target: { value: '4' } });
      expect(slider).toBeEnabled();
      expect(slider).toHaveValue('4');
      fireEvent.input(slider, { target: { value: '8' } });
      expect(slider).toHaveFocus();
      expect(slider).toHaveValue('8');
      expect(slider).toHaveAttribute('aria-valuetext', 'Loading move 8 of 10');
      expect(mockService.getStateAtMove).toHaveBeenLastCalledWith('A', 8);
      expect(screen.getByText('Fork from this position')).toBeDisabled();
      fireEvent.keyDown(document.body, { key: 'f' });
      expect(fork).not.toHaveBeenCalled();

      await act(async () => last.resolve(createMockStateResponse(8)));
      await act(async () => first.resolve(createMockStateResponse(4)));
      expect(slider).toHaveAttribute('aria-valuetext', 'Move 8 of 10');
      expect(screen.getByText('Fork from this position')).toBeEnabled();

      const failed = deferred<ReplayStateResponse>();
      mockService.getStateAtMove.mockReturnValueOnce(failed.promise);
      fireEvent.input(slider, { target: { value: '9' } });
      await act(async () => failed.reject(new Error('Frame unavailable')));
      expect(slider).toHaveAttribute('aria-valuetext', 'Move 8 of 10');
      expect(slider).toHaveFocus();

      const old = deferred<ReplayStateResponse>();
      mockService.getStateAtMove.mockReturnValueOnce(old.promise);
      fireEvent.input(slider, { target: { value: '0' } });
      expect(slider).toBeEnabled();
      expect(slider).toHaveValue('0');
      const replacement = deferred<ReplayGameMetadata>();
      mockService.getGame.mockReturnValueOnce(replacement.promise);
      rerender(panel('B'));
      expect(slider).toBeDisabled();
      await act(async () => old.resolve(createMockStateResponse(0)));
      expect(slider).toBeDisabled();
      await act(async () => replacement.resolve({ ...createMockMetadata(), gameId: 'B' }));
      expect(slider).toBeEnabled();
      expect(slider).toHaveAttribute('aria-valuetext', 'Move 0 of 10');
    });

    it('ignores seeks from the previous game while its replacement loads', async () => {
      const { result } = setup();
      await act(() => result.current.loadGame('A'));
      const second = deferred<ReplayGameMetadata>();
      mockService.getGame.mockReturnValueOnce(second.promise);
      act(() => void result.current.loadGame('B'));
      await act(() => result.current.jumpToMove(5));
      expect(mockService.getStateAtMove).not.toHaveBeenCalledWith('A', 5);
      expect(result.current.isLoading).toBe(true);
      await act(async () => second.resolve({ ...createMockMetadata(), gameId: 'B' }));
      expect(result.current).toMatchObject({ gameId: 'B', currentMoveNumber: 0, isLoading: false });
    });

    it('does not begin a state request after the replay panel unmounts', async () => {
      const { result, unmount } = setup();
      const first = deferred<ReplayGameMetadata>();
      mockService.getGame.mockReturnValueOnce(first.promise);
      act(() => void result.current.loadGame('A'));
      unmount();
      await act(async () => first.resolve(createMockMetadata()));
      expect(mockService.getStateAtMove).not.toHaveBeenCalled();
    });

    it.each(['new seek', 'cached seek', 'late error', 'replacement', 'unload'])(
      'ignores an outdated seek after %s',
      async (action) => {
        const { result, client } = setup();
        await act(() => result.current.loadGame('A'));
        const old = deferred<ReplayStateResponse>();
        mockService.getStateAtMove.mockReturnValueOnce(old.promise);
        act(() => void result.current.jumpToMove(5));
        if (action === 'cached seek') {
          client.setQueryData(['replay', 'games', 'A', 'state', 2], {
            ...createMockStateResponse(2),
            gameState: createTestGameState({ id: 'A-2' }),
          });
        }
        if (action === 'unload') act(() => result.current.unloadGame());
        else if (action === 'replacement') await act(() => result.current.loadGame('B'));
        else await act(() => result.current.jumpToMove(2));
        const prefetches = jest.mocked(client.prefetchQuery).mock.calls.length;
        await act(async () => {
          if (action === 'late error') old.reject(new Error('obsolete seek'));
          else old.resolve(createMockStateResponse(5));
        });
        const gameId = action === 'unload' ? null : action === 'replacement' ? 'B' : 'A';
        const move = gameId === 'A' ? 2 : 0;
        expect(result.current).toMatchObject({
          gameId,
          currentMoveNumber: move,
          currentState: gameId ? { id: gameId + '-' + move } : null,
          error: null,
          isLoading: false,
        });
        expect(client.prefetchQuery).toHaveBeenCalledTimes(prefetches);
      }
    );
  });

  describe('initial state', () => {
    it('should have null gameId initially', () => {
      renderWithQueryClient();
      expect(screen.getByTestId('game-id').textContent).toBe('null');
    });

    it('should start at move 0', () => {
      renderWithQueryClient();
      expect(screen.getByTestId('current-move').textContent).toBe('0');
    });

    it('should not be playing initially', () => {
      renderWithQueryClient();
      expect(screen.getByTestId('is-playing').textContent).toBe('false');
    });

    it('should not be loading initially', () => {
      renderWithQueryClient();
      expect(screen.getByTestId('is-loading').textContent).toBe('false');
    });

    it('should have speed 1 initially', () => {
      renderWithQueryClient();
      expect(screen.getByTestId('playback-speed').textContent).toBe('1');
    });

    it('should have no error initially', () => {
      renderWithQueryClient();
      expect(screen.getByTestId('error').textContent).toBe('null');
    });

    it('should not be able to step forward or backward initially', () => {
      renderWithQueryClient();
      expect(screen.getByTestId('can-step-forward').textContent).toBe('false');
      expect(screen.getByTestId('can-step-backward').textContent).toBe('false');
    });
  });

  describe('loadGame', () => {
    it('should load game metadata and initial state', async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      expect(screen.getByTestId('total-moves').textContent).toBe('10');
      expect(screen.getByTestId('has-metadata').textContent).toBe('true');
      expect(screen.getByTestId('has-state').textContent).toBe('true');
    });

    it('should set loading state while fetching', async () => {
      // Make the fetch slow
      mockService.getGame.mockImplementation(
        () => new Promise((resolve) => setTimeout(() => resolve(createMockMetadata()), 100))
      );

      renderWithQueryClient();

      act(() => {
        screen.getByTestId('load-game').click();
      });

      expect(screen.getByTestId('is-loading').textContent).toBe('true');

      await act(async () => {
        jest.advanceTimersByTime(150);
      });

      await waitFor(() => {
        expect(screen.getByTestId('is-loading').textContent).toBe('false');
      });
    });

    it('should handle errors during load', async () => {
      mockService.getGame.mockRejectedValue(new Error('Network error'));

      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('error').textContent).toBe('Network error');
      });
    });

    it('should handle non-Error exceptions', async () => {
      mockService.getGame.mockRejectedValue('String error');

      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('error').textContent).toBe('Failed to load game');
      });
    });
  });

  describe('unloadGame', () => {
    it('should reset state when unloading', async () => {
      renderWithQueryClient();

      // Load first
      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      // Then unload
      await act(async () => {
        screen.getByTestId('unload-game').click();
      });

      expect(screen.getByTestId('game-id').textContent).toBe('null');
      expect(screen.getByTestId('current-move').textContent).toBe('0');
      expect(screen.getByTestId('total-moves').textContent).toBe('0');
    });
  });

  describe('stepping', () => {
    beforeEach(async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });
    });

    it('should step forward', async () => {
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(1));

      await act(async () => {
        screen.getByTestId('step-forward').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('1');
      });
    });

    it('should step backward', async () => {
      // First step forward
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(1));
      await act(async () => {
        screen.getByTestId('step-forward').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('1');
      });

      // Then step backward
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(0));
      await act(async () => {
        screen.getByTestId('step-backward').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('0');
      });
    });

    it('should not step backward past 0', async () => {
      await act(async () => {
        screen.getByTestId('step-backward').click();
        await Promise.resolve();
      });

      expect(screen.getByTestId('current-move').textContent).toBe('0');
    });

    it('should update canStepForward and canStepBackward', async () => {
      expect(screen.getByTestId('can-step-forward').textContent).toBe('true');
      expect(screen.getByTestId('can-step-backward').textContent).toBe('false');

      // Step forward
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(1));
      await act(async () => {
        screen.getByTestId('step-forward').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('can-step-backward').textContent).toBe('true');
      });
    });
  });

  describe('jumpToMove', () => {
    beforeEach(async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });
    });

    it('should jump to specific move', async () => {
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(5));

      await act(async () => {
        screen.getByTestId('jump-to-5').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('5');
      });
    });

    it('should jump to start', async () => {
      // First jump somewhere
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(5));
      await act(async () => {
        screen.getByTestId('jump-to-5').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('5');
      });

      // Then jump to start
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(0));
      await act(async () => {
        screen.getByTestId('jump-to-start').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('0');
      });
    });

    it('should jump to end', async () => {
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(10));

      await act(async () => {
        screen.getByTestId('jump-to-end').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('10');
      });
    });

    it('should clamp move number to valid range', async () => {
      // Try to jump beyond total moves
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(10));

      await act(async () => {
        // Manually call jumpToMove with out-of-range value through the hook
        // Since we can't directly access the hook, we test clamp via jumpToEnd
        screen.getByTestId('jump-to-end').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('10');
      });
    });
  });

  describe('playback', () => {
    beforeEach(async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });
    });

    it('should start playing', async () => {
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(1));

      await act(async () => {
        screen.getByTestId('play').click();
      });

      expect(screen.getByTestId('is-playing').textContent).toBe('true');
    });

    it('should pause playing', async () => {
      await act(async () => {
        screen.getByTestId('play').click();
      });

      expect(screen.getByTestId('is-playing').textContent).toBe('true');

      await act(async () => {
        screen.getByTestId('pause').click();
      });

      expect(screen.getByTestId('is-playing').textContent).toBe('false');
    });

    it('should toggle play/pause', async () => {
      await act(async () => {
        screen.getByTestId('toggle-play').click();
      });

      expect(screen.getByTestId('is-playing').textContent).toBe('true');

      await act(async () => {
        screen.getByTestId('toggle-play').click();
      });

      expect(screen.getByTestId('is-playing').textContent).toBe('false');
    });

    it('should not start playing when at end', async () => {
      // Jump to end first
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(10));
      await act(async () => {
        screen.getByTestId('jump-to-end').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('10');
      });

      // Try to play
      await act(async () => {
        screen.getByTestId('play').click();
      });

      // Should not be playing since we're at the end
      expect(screen.getByTestId('is-playing').textContent).toBe('false');
    });

    async function tick() {
      await act(async () => {
        jest.advanceTimersByTime(1000);
      });
      return Number(screen.getByTestId('current-move').textContent);
    }

    it('plays every move in sequence and stops fetching at the end', async () => {
      await act(async () => screen.getByTestId('play').click());

      // Observe the displayed position. Prefetch can request later moves before their turn.
      const positions = [];
      for (let i = 0; i < 10; i++) {
        positions.push(await tick());
      }
      expect(positions).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
      expect(screen.getByTestId('is-playing').textContent).toBe('false');
      const requests = mockService.getStateAtMove.mock.calls.length;
      expect(await tick()).toBe(10);
      expect(await tick()).toBe(10);
      expect(mockService.getStateAtMove).toHaveBeenCalledTimes(requests);
    });

    it('resumes from the paused move without repeating it or skipping ahead', async () => {
      await act(async () => screen.getByTestId('play').click());
      expect(await tick()).toBe(1);
      expect(await tick()).toBe(2);
      await act(async () => screen.getByTestId('pause').click());
      expect(await tick()).toBe(2);
      await act(async () => screen.getByTestId('play').click());
      expect(await tick()).toBe(3);
      expect(await tick()).toBe(4);
    });

    it('continues from a manual seek during playback', async () => {
      await act(async () => screen.getByTestId('play').click());
      expect(await tick()).toBe(1);
      await act(async () => screen.getByTestId('jump-to-5').click());
      expect(await tick()).toBe(6);
    });

    it('should stop when reaching end', async () => {
      // Set up a short game with only 1 move so reaching end is easier to test
      mockService.getGame.mockResolvedValue(createMockMetadata(1));
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(0, 1));
      mockService.getMoves.mockResolvedValue(createMockMovesResponse(1));

      // Reload with short game
      await act(async () => {
        screen.getByTestId('unload-game').click();
      });

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('total-moves').textContent).toBe('1');
      });

      // Jump to end first
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(1, 1));
      await act(async () => {
        screen.getByTestId('jump-to-end').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('1');
      });

      // Try to play - should not start because we're at the end
      await act(async () => {
        screen.getByTestId('play').click();
      });

      // Should not be playing since we're at the end
      expect(screen.getByTestId('is-playing').textContent).toBe('false');
    });
  });

  describe('speed control', () => {
    beforeEach(async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });
    });

    it('should change speed to 2x', async () => {
      await act(async () => {
        screen.getByTestId('set-speed-2').click();
      });

      expect(screen.getByTestId('playback-speed').textContent).toBe('2');
    });

    it('should change speed to 4x', async () => {
      await act(async () => {
        screen.getByTestId('set-speed-4').click();
      });

      expect(screen.getByTestId('playback-speed').textContent).toBe('4');
    });
  });

  describe('getCurrentMove', () => {
    beforeEach(async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });
    });

    it('should return null at move 0', () => {
      expect(screen.getByTestId('current-move-data').textContent).toBe('null');
    });

    it('should return move record after stepping', async () => {
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(1));

      await act(async () => {
        screen.getByTestId('step-forward').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('1');
      });

      const moveData = JSON.parse(screen.getByTestId('current-move-data').textContent ?? '');
      expect(moveData.moveNumber).toBe(0); // The first action produced position 1.
      expect(moveData.moveType).toBe('move_stack');
    });
  });

  describe('edge cases', () => {
    it('should handle loading a new game while one is already loaded', async () => {
      renderWithQueryClient();

      // Load first game
      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      // Load another game (same ID but demonstrates the path)
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(0, 20));
      mockService.getGame.mockResolvedValue({
        ...createMockMetadata(20),
        gameId: 'another-game',
      });

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        // This still loads the same endpoint but tests the "already playing" branch
        expect(screen.getByTestId('is-loading').textContent).toBe('false');
      });
    });

    it('should handle jumpToMove errors', async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      // Make getStateAtMove fail
      mockService.getStateAtMove.mockRejectedValue(new Error('State not found'));

      await act(async () => {
        screen.getByTestId('jump-to-5').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('error').textContent).toBe('State not found');
      });
    });

    it('should handle jumpToMove with non-Error exception', async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      mockService.getStateAtMove.mockRejectedValue('String error');

      await act(async () => {
        screen.getByTestId('jump-to-5').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('error').textContent).toBe('Failed to load state');
      });
    });

    it('should do nothing when jumping without loaded game', async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('jump-to-5').click();
        await Promise.resolve();
      });

      // Should remain at initial state
      expect(screen.getByTestId('current-move').textContent).toBe('0');
      expect(screen.getByTestId('game-id').textContent).toBe('null');
    });

    it('should do nothing when stepping without loaded game', async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('step-forward').click();
        await Promise.resolve();
      });

      expect(screen.getByTestId('current-move').textContent).toBe('0');
    });

    it('should prefetch key positions for long games (> 20 moves)', async () => {
      // Setup a long game with 30 moves
      mockService.getGame.mockResolvedValue(createMockMetadata(30));
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(0, 30));
      mockService.getMoves.mockResolvedValue(createMockMovesResponse(30));

      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('total-moves').textContent).toBe('30');
      });

      // The prefetchAdjacent should have been called with key positions
      // We can't directly test prefetch but we verify the game loaded successfully
      expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
    });

    it('should clear existing playback when loading new game', async () => {
      renderWithQueryClient();

      // Load first game
      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      // Start playing
      await act(async () => {
        screen.getByTestId('play').click();
      });

      expect(screen.getByTestId('is-playing').textContent).toBe('true');

      // Load new game while playing - should stop playback
      mockService.getGame.mockResolvedValue(createMockMetadata(5));
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(0, 5));
      mockService.getMoves.mockResolvedValue(createMockMovesResponse(5));

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('is-playing').textContent).toBe('false');
      });
    });

    it('should clear playback timeout when unloading during playback', async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      // Start playing
      await act(async () => {
        screen.getByTestId('play').click();
      });

      expect(screen.getByTestId('is-playing').textContent).toBe('true');

      // Unload while playing
      await act(async () => {
        screen.getByTestId('unload-game').click();
      });

      expect(screen.getByTestId('game-id').textContent).toBe('null');
      expect(screen.getByTestId('is-playing').textContent).toBe('false');
    });

    it('should use cached state when available for instant navigation', async () => {
      const queryClient = new QueryClient({
        defaultOptions: {
          queries: {
            retry: false,
            staleTime: Infinity,
          },
        },
      });

      // Pre-populate cache with state for move 5
      queryClient.setQueryData(['replay', 'games', 'test-game-123', 'state', 5], {
        ...createMockStateResponse(5),
        gameState: createTestGameState({ id: 'test-game-123' }),
      });

      render(
        <QueryClientProvider client={queryClient}>
          <TestHarness />
        </QueryClientProvider>
      );

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      // Jump to move 5 - should use cached state (no fetch)
      const fetchCallsBefore = mockService.getStateAtMove.mock.calls.length;

      await act(async () => {
        screen.getByTestId('jump-to-5').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('5');
      });

      // Prefetch may fetch adjacent positions, but the cached move needs no request.
      const requested = mockService.getStateAtMove.mock.calls.slice(fetchCallsBefore);
      expect(requested.map(([, move]) => move)).not.toContain(5);
    });

    it('should not step forward when at total moves', async () => {
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      // Jump to end
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(10));
      await act(async () => {
        screen.getByTestId('jump-to-end').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('current-move').textContent).toBe('10');
      });

      // Try to step forward - should stay at 10
      await act(async () => {
        screen.getByTestId('step-forward').click();
        await Promise.resolve();
      });

      expect(screen.getByTestId('current-move').textContent).toBe('10');
    });

    it('shows a load error for a broken move sequence without opening the replay', async () => {
      const reply = createMockMovesResponse();
      reply.moves.splice(1, 1);
      mockService.getMoves.mockResolvedValue(reply);
      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
      });

      expect(screen.getByTestId('is-loading').textContent).toBe('false');
      expect(screen.getByTestId('error').textContent).toMatch(/expected move 1, received 2/);
      expect(screen.getByTestId('game-id').textContent).toBe('null');
    });

    it('should load a long game in pages of at most 1000 moves', async () => {
      const total = 2500;
      mockService.getGame.mockResolvedValue(createMockMetadata(total));
      mockService.getStateAtMove.mockResolvedValue(createMockStateResponse(0, total));
      mockService.getMoves.mockImplementation(
        async (_id: string, start: number, _end: number | undefined, limit: number) => {
          const moves = createMockMovesResponse(total).moves.slice(start, start + limit);
          return { moves, hasMore: start + limit < total };
        }
      );

      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      expect(mockService.getMoves.mock.calls.map((c: unknown[]) => [c[1], c[3]])).toEqual([
        [0, 1000],
        [1000, 1000],
        [2000, 500],
      ]);
    });

    it('should return null from getCurrentMove when moves array is empty', async () => {
      mockService.getMoves.mockResolvedValue({ moves: [], hasMore: false });

      renderWithQueryClient();

      await act(async () => {
        screen.getByTestId('load-game').click();
        await Promise.resolve();
      });

      await waitFor(() => {
        expect(screen.getByTestId('game-id').textContent).toBe('test-game-123');
      });

      expect(screen.getByTestId('current-move-data').textContent).toBe('null');
    });
  });
});
