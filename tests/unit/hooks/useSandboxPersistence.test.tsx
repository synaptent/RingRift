import { renderHook, act, waitFor } from '@testing-library/react';
import toast from 'react-hot-toast';
import { useSandboxPersistence } from '../../../src/client/hooks/useSandboxPersistence';
import type { ClientSandboxEngine } from '../../../src/client/services/ClientSandboxEngine';
import type { GameState } from '../../../src/shared/types/game';

// Mock toast
jest.mock('react-hot-toast', () => ({
  __esModule: true,
  default: {
    success: jest.fn(),
    error: jest.fn(),
  },
}));

// Mock ReplayService
const mockStoreGame = jest.fn();
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({
    storeGame: mockStoreGame,
  }),
}));

// Mock LocalGameStorage
const mockStoreGameLocally = jest.fn();
const mockGetPendingCount = jest.fn();
jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  storeGameLocally: (...args: unknown[]) => mockStoreGameLocally(...args),
  getPendingCount: () => mockGetPendingCount(),
}));

// Mock GameSyncService
const mockSubscribers: Array<(state: { pendingCount: number }) => void> = [];
jest.mock('../../../src/client/services/GameSyncService', () => ({
  GameSyncService: {
    start: jest.fn(),
    stop: jest.fn(),
    refreshPendingCount: () => Promise.resolve(mockGetPendingCount()).catch(() => undefined),
    subscribe: jest.fn((callback: (state: { pendingCount: number }) => void) => {
      mockSubscribers.push(callback);
      return () => {
        const idx = mockSubscribers.indexOf(callback);
        if (idx >= 0) mockSubscribers.splice(idx, 1);
      };
    }),
  },
}));

// Hook under test has no timers: flush queued promise callbacks instead of sleeping on the real clock.
const flushMicrotasks = async (): Promise<void> => {
  for (let i = 0; i < 20; i++) {
    await Promise.resolve();
  }
};

describe('useSandboxPersistence', () => {
  // Create mock engine
  const createMockEngine = (
    overrides: {
      gameState?: Partial<GameState>;
      victoryResult?: { winner: number; reason: string } | null;
    } = {}
  ): ClientSandboxEngine => {
    const defaultGameState: GameState = {
      gameId: 'test-game-id',
      board: { type: 'square8', cells: {} },
      players: [
        { number: 1, rings: [], markers: [], victoryCondition: null },
        { number: 2, rings: [], markers: [], victoryCondition: null },
      ],
      currentPlayer: 1,
      currentPhase: 'placement',
      moveHistory: [],
      placedRingCount: 0,
      ...overrides.gameState,
    } as GameState;

    return {
      getGameState: jest.fn().mockReturnValue(defaultGameState),
      getVictoryResult: jest.fn().mockReturnValue(overrides.victoryResult ?? null),
    } as unknown as ClientSandboxEngine;
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockSubscribers.length = 0;
    mockStoreGame.mockReset();
    mockStoreGameLocally.mockReset();
    mockGetPendingCount.mockReset();
  });

  describe('initial state', () => {
    it('returns correct default state with no engine', () => {
      const { result } = renderHook(() =>
        useSandboxPersistence({
          engine: null,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      expect(result.current.autoSaveGames).toBe(true);
      expect(result.current.gameSaveStatus).toBe('idle');
      expect(result.current.pendingLocalGames).toBe(0);
      expect(result.current.syncState).toBeNull();
      expect(typeof result.current.setAutoSaveGames).toBe('function');
      expect(typeof result.current.cloneInitialGameState).toBe('function');
    });

    it('respects defaultAutoSave option', () => {
      const { result } = renderHook(() =>
        useSandboxPersistence({
          engine: null,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
          defaultAutoSave: false,
        })
      );

      expect(result.current.autoSaveGames).toBe(false);
    });

    it('returns correct default state with engine', () => {
      const mockEngine = createMockEngine();

      const { result } = renderHook(() =>
        useSandboxPersistence({
          engine: mockEngine,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      expect(result.current.autoSaveGames).toBe(true);
      expect(result.current.gameSaveStatus).toBe('idle');
    });
  });

  describe('setAutoSaveGames', () => {
    it('toggles auto-save setting', () => {
      const { result } = renderHook(() =>
        useSandboxPersistence({
          engine: null,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      expect(result.current.autoSaveGames).toBe(true);

      act(() => {
        result.current.setAutoSaveGames(false);
      });

      expect(result.current.autoSaveGames).toBe(false);

      act(() => {
        result.current.setAutoSaveGames(true);
      });

      expect(result.current.autoSaveGames).toBe(true);
    });
  });

  describe('initial state capture', () => {
    it('captures initial game state when engine is provided with empty move history', () => {
      const mockEngine = createMockEngine({
        gameState: { moveHistory: [] },
      });

      const { result } = renderHook(() =>
        useSandboxPersistence({
          engine: mockEngine,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      expect(result.current.initialGameStateRef.current).not.toBeNull();
      expect(result.current.initialGameStateRef.current?.gameId).toBe('test-game-id');
    });

    it('does not overwrite initial state if already captured', () => {
      const mockEngine = createMockEngine({
        gameState: { moveHistory: [] },
      });

      const { result, rerender } = renderHook(() =>
        useSandboxPersistence({
          engine: mockEngine,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      const capturedState = result.current.initialGameStateRef.current;
      expect(capturedState).not.toBeNull();

      // Re-render shouldn't change the captured state
      rerender();

      expect(result.current.initialGameStateRef.current).toBe(capturedState);
    });
  });

  describe('engine destruction', () => {
    it('resets refs and status when engine becomes null', () => {
      const mockEngine = createMockEngine({
        gameState: { moveHistory: [] },
      });

      const { result, rerender } = renderHook(
        ({ engine }) =>
          useSandboxPersistence({
            engine,
            playerTypes: ['human', 'human'],
            numPlayers: 2,
          }),
        { initialProps: { engine: mockEngine as ClientSandboxEngine | null } }
      );

      // Initial state captured
      expect(result.current.initialGameStateRef.current).not.toBeNull();
      expect(result.current.gameSavedRef.current).toBe(false);

      // Engine destroyed
      rerender({ engine: null });

      expect(result.current.initialGameStateRef.current).toBeNull();
      expect(result.current.gameSavedRef.current).toBe(false);
      expect(result.current.gameSaveStatus).toBe('idle');
    });
  });

  describe('guest sync boundary', () => {
    const { GameSyncService } = jest.requireMock(
      '../../../src/client/services/GameSyncService'
    ) as { GameSyncService: { start: jest.Mock; stop: jest.Mock } };

    function mount(enabled: boolean) {
      const engine = createMockEngine();
      const hook = renderHook(
        (serverPersistenceEnabled: boolean) =>
          useSandboxPersistence({
            engine,
            playerTypes: ['human', 'ai'],
            numPlayers: 2,
            serverPersistenceEnabled,
          }),
        { initialProps: enabled }
      );
      function finish() {
        (engine.getVictoryResult as jest.Mock).mockReturnValue({ winner: 1, reason: 'territory' });
      }
      return { ...hook, finish };
    }

    it('saves at once, but says so only when the last move has been shown', async () => {
      mockStoreGameLocally.mockResolvedValue({ success: true });
      const engine = createMockEngine();
      const { result, rerender } = renderHook(
        (ending: boolean) =>
          useSandboxPersistence({
            engine,
            playerTypes: ['human', 'ai'],
            numPlayers: 2,
            serverPersistenceEnabled: false,
            ending,
          }),
        { initialProps: false }
      );
      (engine.getVictoryResult as jest.Mock).mockReturnValue({ winner: 1, reason: 'territory' });
      await act(async () => rerender(true));
      expect(mockStoreGameLocally).toHaveBeenCalledTimes(1);
      expect(result.current.gameSaveStatus).toBe('saved-local');
      expect(toast.success).not.toHaveBeenCalled();
      await act(async () => rerender(false));
      expect(toast.success).toHaveBeenCalledTimes(1);
      expect(toast.success).toHaveBeenCalledWith('Game saved on this device');
    });

    it('never reads the account queue after saving a guest game', async () => {
      mockStoreGameLocally.mockResolvedValue({ success: true });
      mockGetPendingCount.mockResolvedValue(4);
      const { result, rerender, finish } = mount(false);
      finish();
      await act(async () => rerender(false));
      expect(result.current).toMatchObject({
        gameSaveStatus: 'saved-local',
        pendingLocalGames: 0,
        syncState: null,
      });
      expect(mockGetPendingCount).not.toHaveBeenCalled();
      expect(mockStoreGame).not.toHaveBeenCalled();
      expect(GameSyncService.start).not.toHaveBeenCalled();
      expect(toast.success).toHaveBeenCalledWith('Game saved on this device');
      rerender(true);
      expect(mockStoreGameLocally).toHaveBeenCalledTimes(1);
      expect(mockStoreGame).not.toHaveBeenCalled();
    });

    it('starts and stops the subscription as persistence changes without remounting', () => {
      const { result, rerender, unmount } = mount(false);
      expect(mockSubscribers).toHaveLength(0);
      rerender(true);
      rerender(true);
      expect(GameSyncService.start).toHaveBeenCalledTimes(1);
      expect(mockSubscribers).toHaveLength(1);
      act(() => mockSubscribers.forEach((cb) => cb({ pendingCount: 3 })));
      expect(result.current.pendingLocalGames).toBe(3);
      rerender(false);
      expect(GameSyncService.stop).toHaveBeenCalledTimes(1);
      expect(mockSubscribers).toHaveLength(0);
      expect(result.current).toMatchObject({ pendingLocalGames: 0, syncState: null });
      unmount();
      expect(GameSyncService.stop).toHaveBeenCalledTimes(1);
    });

    it('hides the account queue on the very first guest render', () => {
      const observed: number[] = [];
      const { rerender } = renderHook(
        (enabled: boolean) => {
          const state = useSandboxPersistence({
            engine: null,
            playerTypes: ['human', 'human'],
            numPlayers: 2,
            serverPersistenceEnabled: enabled,
          });
          if (!enabled) observed.push(state.pendingLocalGames);
        },
        { initialProps: true }
      );
      act(() => mockSubscribers.forEach((cb) => cb({ pendingCount: 2 })));
      rerender(false);
      expect(observed[0]).toBe(0);
      expect(mockSubscribers).toHaveLength(0);
    });

    it.each([false, true])(
      'discards a recount started before sign-out with sync restarted=%s',
      async (restart) => {
        let resolveCount!: (value: number) => void;
        mockGetPendingCount.mockReturnValue(
          new Promise<number>((resolve) => {
            resolveCount = resolve;
          })
        );
        mockStoreGame.mockResolvedValue({ success: false });
        mockStoreGameLocally.mockResolvedValue({ success: true });
        const { result, rerender, finish } = mount(true);
        finish();
        await act(async () => rerender(true));
        expect(mockGetPendingCount).toHaveBeenCalledTimes(1);
        rerender(false);
        if (restart) rerender(true);
        act(() => mockSubscribers.forEach((cb) => cb({ pendingCount: 1 })));
        await act(async () => resolveCount(5));
        expect(result.current.pendingLocalGames).toBe(restart ? 1 : 0);
        expect(mockStoreGame).toHaveBeenCalledTimes(1);
        expect(mockStoreGameLocally).toHaveBeenCalledTimes(1);
      }
    );
  });

  describe('GameSyncService subscription', () => {
    it('subscribes to GameSyncService on mount', () => {
      const { GameSyncService } = jest.requireMock(
        '../../../src/client/services/GameSyncService'
      ) as { GameSyncService: { start: jest.Mock; subscribe: jest.Mock } };

      renderHook(() =>
        useSandboxPersistence({
          engine: null,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      expect(GameSyncService.start).toHaveBeenCalled();
      expect(GameSyncService.subscribe).toHaveBeenCalled();
    });

    it('updates syncState when GameSyncService emits', async () => {
      const { result } = renderHook(() =>
        useSandboxPersistence({
          engine: null,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      expect(result.current.syncState).toBeNull();
      expect(result.current.pendingLocalGames).toBe(0);

      // Simulate sync service update
      act(() => {
        mockSubscribers.forEach((cb) => cb({ pendingCount: 5 }));
      });

      expect(result.current.pendingLocalGames).toBe(5);
    });

    it('unsubscribes on unmount', () => {
      const { GameSyncService } = jest.requireMock(
        '../../../src/client/services/GameSyncService'
      ) as { GameSyncService: { stop: jest.Mock } };

      const { unmount } = renderHook(() =>
        useSandboxPersistence({
          engine: null,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      expect(mockSubscribers.length).toBe(1);

      unmount();

      expect(mockSubscribers.length).toBe(0);
      expect(GameSyncService.stop).toHaveBeenCalled();
    });
  });

  describe('auto-save on victory', () => {
    it('keeps a committed local save and the previous count on queue read failure', async () => {
      const engine = createMockEngine();
      mockStoreGame.mockResolvedValue({ success: false });
      mockStoreGameLocally.mockResolvedValue({ success: true });
      mockGetPendingCount.mockRejectedValue(new Error('recount failed'));
      const { result, rerender } = renderHook(() =>
        useSandboxPersistence({ engine, playerTypes: ['human', 'human'], numPlayers: 2 })
      );
      act(() => mockSubscribers.forEach((cb) => cb({ pendingCount: 3 })));
      (engine.getVictoryResult as jest.Mock).mockReturnValue({ winner: 1, reason: 'territory' });
      await act(async () => rerender());
      expect(result.current.gameSaveStatus).toBe('saved-local');
      expect(result.current.pendingLocalGames).toBe(3);
      expect(toast.success).toHaveBeenCalledWith(
        'Game saved on this device. It joins your account when the connection is back.'
      );
      expect(toast.error).not.toHaveBeenCalled();
    });

    it('does not save when autoSaveGames is false', async () => {
      // Create engine that simulates game that started and ended (victory)
      // Note: The hook captures initial state when moveHistory is empty,
      // so we need an engine that transitions from empty to victory
      const mockEngine = createMockEngine({
        gameState: { moveHistory: [] },
        victoryResult: null,
      });

      const { rerender } = renderHook(
        ({ victoryResult }) => {
          // Update the mock return value
          (mockEngine.getVictoryResult as jest.Mock).mockReturnValue(victoryResult);
          return useSandboxPersistence({
            engine: mockEngine,
            playerTypes: ['human', 'human'],
            numPlayers: 2,
            defaultAutoSave: false,
          });
        },
        { initialProps: { victoryResult: null as { winner: number; reason: string } | null } }
      );

      // Simulate victory
      rerender({ victoryResult: { winner: 1, reason: 'five_in_row' } });

      await act(async () => {
        await flushMicrotasks();
      });

      expect(mockStoreGame).not.toHaveBeenCalled();
    });

    it('does not save when no victory result', async () => {
      const mockEngine = createMockEngine({
        gameState: { moveHistory: [] },
        victoryResult: null,
      });

      renderHook(() =>
        useSandboxPersistence({
          engine: mockEngine,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      await act(async () => {
        await flushMicrotasks();
      });

      expect(mockStoreGame).not.toHaveBeenCalled();
    });

    it('saves game to server when victory detected', async () => {
      // Create an engine that persists but whose game state changes
      const gameStateMock = {
        gameId: 'test-game-id',
        board: { type: 'square8', cells: {} },
        players: [
          { number: 1, rings: [], markers: [], victoryCondition: null },
          { number: 2, rings: [], markers: [], victoryCondition: null },
        ],
        currentPlayer: 1,
        currentPhase: 'placement',
        moveHistory: [] as unknown[],
        placedRingCount: 0,
      } as GameState;

      const mockEngine = {
        getGameState: jest.fn().mockReturnValue(gameStateMock),
        getVictoryResult: jest.fn().mockReturnValue(null),
      } as unknown as ClientSandboxEngine;

      mockStoreGame.mockResolvedValue({ success: true, totalMoves: 2 });

      const { result, rerender } = renderHook(
        ({ stateVersion }) =>
          useSandboxPersistence({
            engine: mockEngine,
            playerTypes: ['human', 'ai'],
            numPlayers: 2,
            stateVersion,
          }),
        { initialProps: { stateVersion: 0 } }
      );

      // Verify initial state was captured
      expect(result.current.initialGameStateRef.current).not.toBeNull();

      // Simulate game progressing to victory
      gameStateMock.moveHistory = [{ type: 'place_ring' }, { type: 'move' }];
      (mockEngine.getVictoryResult as jest.Mock).mockReturnValue({
        winner: 1,
        reason: 'five_in_row',
      });

      rerender({ stateVersion: 1 });

      await waitFor(() => {
        expect(mockStoreGame).toHaveBeenCalled();
      });
    });

    it('updates status to saved on successful server save', async () => {
      const gameStateMock = {
        gameId: 'test-game-id',
        board: { type: 'square8', cells: {} },
        players: [
          { number: 1, rings: [], markers: [], victoryCondition: null },
          { number: 2, rings: [], markers: [], victoryCondition: null },
        ],
        currentPlayer: 1,
        currentPhase: 'placement',
        moveHistory: [] as unknown[],
        placedRingCount: 0,
      } as GameState;

      const mockEngine = {
        getGameState: jest.fn().mockReturnValue(gameStateMock),
        getVictoryResult: jest.fn().mockReturnValue(null),
      } as unknown as ClientSandboxEngine;

      mockStoreGame.mockResolvedValue({ success: true, totalMoves: 1 });

      const { result, rerender } = renderHook(
        ({ stateVersion }) =>
          useSandboxPersistence({
            engine: mockEngine,
            playerTypes: ['human', 'human'],
            numPlayers: 2,
            stateVersion,
          }),
        { initialProps: { stateVersion: 0 } }
      );

      expect(result.current.gameSaveStatus).toBe('idle');

      // Simulate victory
      gameStateMock.moveHistory = [{ type: 'place_ring' }];
      (mockEngine.getVictoryResult as jest.Mock).mockReturnValue({
        winner: 1,
        reason: 'five_in_row',
      });

      rerender({ stateVersion: 1 });

      await waitFor(() => {
        expect(result.current.gameSaveStatus).toBe('saved');
      });
    });

    it('falls back to local storage when server save fails', async () => {
      const gameStateMock = {
        gameId: 'test-game-id',
        board: { type: 'square8', cells: {} },
        players: [
          { number: 1, rings: [], markers: [], victoryCondition: null },
          { number: 2, rings: [], markers: [], victoryCondition: null },
        ],
        currentPlayer: 1,
        currentPhase: 'placement',
        moveHistory: [] as unknown[],
        placedRingCount: 0,
      } as GameState;

      const mockEngine = {
        getGameState: jest.fn().mockReturnValue(gameStateMock),
        getVictoryResult: jest.fn().mockReturnValue(null),
      } as unknown as ClientSandboxEngine;

      mockStoreGame.mockRejectedValue(new Error('Server unavailable'));
      mockStoreGameLocally.mockResolvedValue({ success: true });
      mockGetPendingCount.mockResolvedValue(1);

      const { result, rerender } = renderHook(
        ({ stateVersion }) =>
          useSandboxPersistence({
            engine: mockEngine,
            playerTypes: ['human', 'human'],
            numPlayers: 2,
            stateVersion,
          }),
        { initialProps: { stateVersion: 0 } }
      );

      // Simulate victory
      gameStateMock.moveHistory = [{ type: 'place_ring' }];
      (mockEngine.getVictoryResult as jest.Mock).mockReturnValue({
        winner: 1,
        reason: 'five_in_row',
      });

      rerender({ stateVersion: 1 });

      await waitFor(() => {
        expect(result.current.gameSaveStatus).toBe('saved-local');
      });

      expect(mockStoreGameLocally).toHaveBeenCalled();
    });

    it('saves anonymous sandbox autosaves locally without calling the replay service', async () => {
      const gameStateMock = {
        gameId: 'anonymous-game-id',
        id: 'anonymous-game-id',
        board: { type: 'square8', cells: {} },
        players: [
          { number: 1, rings: [], markers: [], victoryCondition: null },
          { number: 2, rings: [], markers: [], victoryCondition: null },
        ],
        currentPlayer: 1,
        currentPhase: 'placement',
        moveHistory: [] as unknown[],
        placedRingCount: 0,
      } as GameState;

      const mockEngine = {
        getGameState: jest.fn().mockReturnValue(gameStateMock),
        getVictoryResult: jest.fn().mockReturnValue(null),
      } as unknown as ClientSandboxEngine;

      mockStoreGameLocally.mockResolvedValue({ success: true });
      mockGetPendingCount.mockResolvedValue(0);

      const { result, rerender } = renderHook(
        ({ stateVersion }) =>
          useSandboxPersistence({
            engine: mockEngine,
            playerTypes: ['human', 'ai'],
            numPlayers: 2,
            stateVersion,
            serverPersistenceEnabled: false,
          }),
        { initialProps: { stateVersion: 0 } }
      );

      gameStateMock.moveHistory = [{ type: 'place_ring' }];
      (mockEngine.getVictoryResult as jest.Mock).mockReturnValue({
        winner: 1,
        reason: 'ring_elimination',
      });

      rerender({ stateVersion: 1 });

      await waitFor(() => {
        expect(result.current.gameSaveStatus).toBe('saved-local');
      });

      expect(mockStoreGame).not.toHaveBeenCalled();
      expect(mockStoreGameLocally).toHaveBeenCalledWith(
        expect.anything(),
        gameStateMock,
        gameStateMock.moveHistory,
        expect.objectContaining({
          localOnly: true,
          skipServerSync: true,
          syncPolicy: 'local_only',
        }),
        undefined,
        expect.any(AbortSignal)
      );
      expect(result.current.pendingLocalGames).toBe(0);
    });

    it('sets error status when both server and local save fail', async () => {
      const gameStateMock = {
        gameId: 'test-game-id',
        board: { type: 'square8', cells: {} },
        players: [
          { number: 1, rings: [], markers: [], victoryCondition: null },
          { number: 2, rings: [], markers: [], victoryCondition: null },
        ],
        currentPlayer: 1,
        currentPhase: 'placement',
        moveHistory: [] as unknown[],
        placedRingCount: 0,
      } as GameState;

      const mockEngine = {
        getGameState: jest.fn().mockReturnValue(gameStateMock),
        getVictoryResult: jest.fn().mockReturnValue(null),
      } as unknown as ClientSandboxEngine;

      mockStoreGame.mockRejectedValue(new Error('Server unavailable'));
      mockStoreGameLocally.mockRejectedValue(new Error('IndexedDB unavailable'));

      const { result, rerender } = renderHook(
        ({ stateVersion }) =>
          useSandboxPersistence({
            engine: mockEngine,
            playerTypes: ['human', 'human'],
            numPlayers: 2,
            stateVersion,
          }),
        { initialProps: { stateVersion: 0 } }
      );

      // Simulate victory
      gameStateMock.moveHistory = [{ type: 'place_ring' }];
      (mockEngine.getVictoryResult as jest.Mock).mockReturnValue({
        winner: 1,
        reason: 'five_in_row',
      });

      rerender({ stateVersion: 1 });

      await waitFor(() => {
        expect(result.current.gameSaveStatus).toBe('error');
      });
    });

    it('does not save twice for the same game (gameSavedRef prevents re-save)', async () => {
      const gameStateMock = {
        gameId: 'test-game-id',
        board: { type: 'square8', cells: {} },
        players: [
          { number: 1, rings: [], markers: [], victoryCondition: null },
          { number: 2, rings: [], markers: [], victoryCondition: null },
        ],
        currentPlayer: 1,
        currentPhase: 'placement',
        moveHistory: [] as unknown[],
        placedRingCount: 0,
      } as GameState;

      const mockEngine = {
        getGameState: jest.fn().mockReturnValue(gameStateMock),
        getVictoryResult: jest.fn().mockReturnValue(null),
      } as unknown as ClientSandboxEngine;

      mockStoreGame.mockResolvedValue({ success: true, totalMoves: 1 });

      const { result, rerender } = renderHook(
        ({ stateVersion }) =>
          useSandboxPersistence({
            engine: mockEngine,
            playerTypes: ['human', 'human'],
            numPlayers: 2,
            stateVersion,
          }),
        { initialProps: { stateVersion: 0 } }
      );

      // Simulate victory
      gameStateMock.moveHistory = [{ type: 'place_ring' }];
      (mockEngine.getVictoryResult as jest.Mock).mockReturnValue({
        winner: 1,
        reason: 'five_in_row',
      });

      rerender({ stateVersion: 1 });

      // Wait for the first save to COMPLETE (status becomes 'saved')
      await waitFor(() => {
        expect(result.current.gameSaveStatus).toBe('saved');
      });

      // Track how many times it was called during initial save
      const callCountAfterFirstSave = mockStoreGame.mock.calls.length;

      // Re-render again with same victory state after save completed
      rerender({ stateVersion: 2 });

      await act(async () => {
        await flushMicrotasks();
      });

      // Should not have been called again (gameSavedRef prevents re-save)
      expect(mockStoreGame.mock.calls.length).toBe(callCountAfterFirstSave);
    });
  });

  it.each(['server', 'local'])(
    'owns a single unfinished %s save per game and isolates rematches',
    async (target) => {
      const first = createMockEngine({ gameState: { id: 'first' } });
      const second = createMockEngine({ gameState: { id: 'second' } });
      const save = target === 'local' ? mockStoreGameLocally : mockStoreGame;
      let settle!: (result: unknown) => void;
      save
        .mockImplementationOnce(
          () =>
            new Promise((resolve) => {
              settle = resolve;
            })
        )
        .mockResolvedValue({ success: true });
      mockGetPendingCount.mockResolvedValue(0);
      const { result, rerender } = renderHook(
        ({ engine, version }) =>
          useSandboxPersistence({
            engine,
            stateVersion: version,
            playerTypes: ['human', 'ai'],
            numPlayers: 2,
            serverPersistenceEnabled: target === 'server',
          }),
        { initialProps: { engine: first, version: 0 } }
      );
      const end = { reason: 'ring_elimination', winner: 2 };
      (first.getVictoryResult as jest.Mock).mockReturnValue(end);
      rerender({ engine: first, version: 1 });
      rerender({ engine: first, version: 2 });
      expect(save).toHaveBeenCalledTimes(1);
      rerender({ engine: second, version: 0 });
      expect(result.current.initialGameStateRef.current?.id).toBe('second');
      await act(async () => settle({ success: true }));
      expect(result.current.gameSaveStatus).toBe('idle');
      expect(result.current.gameSavedRef.current).toBe(false);
      (second.getVictoryResult as jest.Mock).mockReturnValue(end);
      rerender({ engine: second, version: 1 });
      await waitFor(() => expect(result.current.gameSavedRef.current).toBe(true));
      expect(save).toHaveBeenCalledTimes(2);
      const [payload] = save.mock.calls[1];
      expect((target === 'local' ? payload : payload.initialState).id).toBe('second');
    }
  );

  it('takes a fresh opening snapshot when one engine replaces another without unmounting', () => {
    const first = createMockEngine({ gameState: { id: 'a' } });
    const { result, rerender } = renderHook(
      (engine) => useSandboxPersistence({ engine, playerTypes: ['human', 'human'], numPlayers: 2 }),
      { initialProps: first }
    );
    rerender(createMockEngine({ gameState: { id: 'b' } }));
    expect(result.current.initialGameStateRef.current?.id).toBe('b');
  });

  it('keeps Map and Set fields and nested rings in browsers without structuredClone', () => {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'structuredClone');
    Object.defineProperty(globalThis, 'structuredClone', { configurable: true, value: undefined });
    try {
      const stack = { rings: [1, 2] };
      const state = { board: { stacks: new Map([['1,1', stack]]) }, visited: new Set(['1,1']) };
      const { result } = renderHook(() =>
        useSandboxPersistence({ engine: null, playerTypes: ['ai', 'ai'], numPlayers: 2 })
      );
      const copy = result.current.cloneInitialGameState(
        state as unknown as GameState
      ) as unknown as typeof state;
      stack.rings.pop();
      expect(copy.board.stacks.get('1,1')?.rings).toEqual([1, 2]);
      expect(copy.visited.has('1,1')).toBe(true);
    } finally {
      if (descriptor) Object.defineProperty(globalThis, 'structuredClone', descriptor);
      else Reflect.deleteProperty(globalThis, 'structuredClone');
    }
  });

  it('exports actual final seats and local boundary even when the original setup differs', async () => {
    const players = [
      {
        type: 'ai',
        playerNumber: 1,
        aiDifficulty: 9,
        aiProfile: { mode: 'local_heuristic', difficulty: 9, localAfterMove: 0 },
      },
      { type: 'human', playerNumber: 2 },
    ] as unknown as GameState['players'];
    const engine = createMockEngine({
      gameState: { id: 'swapped', players },
      victoryResult: { winner: 2, reason: 'ring_elimination' },
    });
    mockStoreGame.mockResolvedValue({ success: true });
    const { result } = renderHook(() =>
      useSandboxPersistence({ engine, playerTypes: ['human', 'ai'], numPlayers: 2 })
    );
    await waitFor(() => expect(result.current.gameSavedRef.current).toBe(true));
    const meta = mockStoreGame.mock.calls[0][0].metadata;
    expect(meta.playerTypes).toEqual(['ai', 'human']);
    expect(meta.players[0]).toEqual({
      playerNumber: 1,
      playerType: 'ai',
      aiMode: 'local_heuristic',
      requestedDifficulty: 9,
      localAfterMove: 0,
    });
    expect(meta.players[0]).not.toHaveProperty('aiDifficulty');
    expect(meta.players[1]).toEqual({ playerNumber: 2, playerType: 'human' });
  });

  describe('cloneInitialGameState', () => {
    it('creates a deep clone of game state', () => {
      const { result } = renderHook(() =>
        useSandboxPersistence({
          engine: null,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      const original: GameState = {
        gameId: 'test',
        board: { type: 'square8', cells: { a1: { ring: 1 } } },
        players: [{ number: 1, rings: [], markers: [], victoryCondition: null }],
        currentPlayer: 1,
        currentPhase: 'placement',
        moveHistory: [],
        placedRingCount: 0,
      } as GameState;

      const cloned = result.current.cloneInitialGameState(original);

      // Should be equal in value
      expect(cloned.gameId).toBe(original.gameId);
      expect(cloned.board.cells).toEqual(original.board.cells);

      // But different references
      expect(cloned).not.toBe(original);
      expect(cloned.board).not.toBe(original.board);
      expect(cloned.board.cells).not.toBe(original.board.cells);
    });
  });

  describe('callback stability', () => {
    it('setAutoSaveGames and cloneInitialGameState have stable references', () => {
      const { result, rerender } = renderHook(() =>
        useSandboxPersistence({
          engine: null,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
        })
      );

      const setAutoSaveGames1 = result.current.setAutoSaveGames;
      const cloneInitialGameState1 = result.current.cloneInitialGameState;

      rerender();

      expect(result.current.setAutoSaveGames).toBe(setAutoSaveGames1);
      expect(result.current.cloneInitialGameState).toBe(cloneInitialGameState1);
    });
  });
});
