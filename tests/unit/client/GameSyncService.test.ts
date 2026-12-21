/**
 * GameSyncService tests
 *
 * Focused unit coverage for:
 * - Basic status transitions (idle/offline/error)
 * - Backoff behaviour on repeated failures
 * - Successful, partial, and failed sync attempts
 *
 * These tests stub LocalGameStorage and ReplayService so we can exercise the
 * sync state machine deterministically without touching IndexedDB or the
 * real network.
 */

import { GameSyncService } from '../../../src/client/services/GameSyncService';
import type { LocalGameRecord } from '../../../src/client/services/LocalGameStorage';
import { createTestGameState } from '../../utils/fixtures';

// LocalGameStorage is stubbed to avoid IndexedDB usage in these tests.
jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  getPendingCount: jest.fn(),
  getUnsyncedGames: jest.fn(),
  markGameSynced: jest.fn(),
  deleteGame: jest.fn(),
  cleanupSyncedGames: jest.fn(),
}));

// ReplayService is stubbed so we can control storeGame outcomes.
const mockStoreGame = jest.fn();
const mockIsConfigured = jest.fn().mockReturnValue(true);
jest.mock('../../../src/client/services/ReplayService', () => ({
  __esModule: true,
  getReplayService: () => ({
    storeGame: mockStoreGame,
    isConfigured: mockIsConfigured,
  }),
}));

type LocalGameStorageModule = typeof import('../../../src/client/services/LocalGameStorage');
const localGameStorage = jest.requireMock(
  '../../../src/client/services/LocalGameStorage'
) as jest.Mocked<LocalGameStorageModule>;

describe('GameSyncService', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    localGameStorage.markGameSynced.mockResolvedValue(true);

    // Reset singleton internal state between tests where needed.
    const serviceAny = GameSyncService as any;
    serviceAny.state = {
      status: 'idle',
      pendingCount: 0,
      lastSyncAttempt: null,
      lastSuccessfulSync: null,
      consecutiveFailures: 0,
    };
    serviceAny.isSyncing = false;
  });

  afterEach(() => {
    GameSyncService.stop();
  });

  function pendingUpload(...extraIds: string[]) {
    const games = ['only-copy', ...extraIds].map((id): LocalGameRecord => {
      const state = createTestGameState({ id });
      return {
        id,
        initialState: state,
        finalState: state,
        metadata: {
          gameId: id,
          source: 'sandbox',
          boardType: state.boardType,
          numPlayers: 2,
          playerTypes: ['human', 'ai'],
        },
        moves: [],
        synced: false,
        createdAt: '2026-01-01T00:00:00Z',
      };
    });
    localGameStorage.getUnsyncedGames.mockResolvedValue(games);
    localGameStorage.getPendingCount.mockResolvedValue(games.length);
    mockStoreGame.mockResolvedValue({ success: true });
    return games;
  }

  describe('retry availability', () => {
    let warn: jest.SpyInstance;
    beforeEach(() => {
      warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
      jest.useFakeTimers();
      pendingUpload();
    });
    afterEach(() => {
      warn.mockRestore();
      GameSyncService.stop();
      jest.useRealTimers();
    });

    it('publishes the exact manual retry deadline through the five-minute cap', async () => {
      const delays = [30, 60, 120, 240, 300, 300];
      mockStoreGame.mockResolvedValue({ success: false });

      for (const [index, seconds] of delays.entries()) {
        const retryAt = Date.now() + seconds * 1000;
        await GameSyncService.triggerSync();
        expect(GameSyncService.getState()).toMatchObject({
          status: 'error',
          nextRetryAt: retryAt,
          consecutiveFailures: index + 1,
        });
        jest.advanceTimersByTime(seconds * 1000 - 1);
        await GameSyncService.triggerSync();
        expect(mockStoreGame).toHaveBeenCalledTimes(index + 1);
        jest.advanceTimersByTime(1);
      }

      mockStoreGame.mockResolvedValue({ success: true });
      localGameStorage.getPendingCount.mockResolvedValue(0);
      await GameSyncService.triggerSync();
      expect(mockStoreGame).toHaveBeenCalledTimes(delays.length + 1);
      expect(warn).toHaveBeenCalledTimes(delays.length);
      expect(GameSyncService.getState()).toMatchObject({ status: 'idle', nextRetryAt: null });
    });

    it('clears the wait on reconnect without waiting for the next timer', async () => {
      mockStoreGame.mockResolvedValueOnce({ success: false });
      GameSyncService.start();
      await jest.advanceTimersByTimeAsync(0);
      expect(GameSyncService.getState().nextRetryAt).toBe(Date.now() + 30_000);
      window.dispatchEvent(new Event('offline'));
      localGameStorage.getPendingCount.mockResolvedValue(0);
      window.dispatchEvent(new Event('online'));
      expect(GameSyncService.getState().nextRetryAt).toBeNull();
      await jest.advanceTimersByTimeAsync(0);
      expect(mockStoreGame).toHaveBeenCalledTimes(2);
      expect(GameSyncService.getState().status).toBe('idle');
    });
  });

  describe('sync lifetime', () => {
    function deferred<T>() {
      let resolve!: (value: T) => void;
      const promise = new Promise<T>((done) => {
        resolve = done;
      });
      return { promise, resolve };
    }

    beforeEach(() => {
      jest.useFakeTimers();
    });

    afterEach(() => {
      GameSyncService.stop();
      jest.useRealTimers();
    });

    describe('pending count ownership', () => {
      it('ignores an initial count that arrives after both receipts have cleared the queue', async () => {
        pendingUpload('second');
        const initial = deferred<number>();
        localGameStorage.getPendingCount.mockReturnValueOnce(initial.promise).mockResolvedValue(0);
        GameSyncService.start();
        await jest.advanceTimersByTimeAsync(0);
        expect(localGameStorage.deleteGame).toHaveBeenCalledTimes(2);
        const listener = jest.fn();
        const unsubscribe = GameSyncService.subscribe(listener);
        listener.mockClear();
        try {
          initial.resolve(2);
          await jest.advanceTimersByTimeAsync(0);
          expect(GameSyncService.getState()).toMatchObject({ status: 'idle', pendingCount: 0 });
          expect(listener).not.toHaveBeenCalled();
        } finally {
          unsubscribe();
        }
      });

      it('keeps a fresh empty read even if the prior total was also zero', async () => {
        const initial = deferred<number>();
        localGameStorage.getPendingCount.mockReturnValueOnce(initial.promise);
        localGameStorage.getUnsyncedGames.mockResolvedValue([]);
        GameSyncService.start();
        await jest.advanceTimersByTimeAsync(0);
        initial.resolve(5);
        await jest.advanceTimersByTimeAsync(0);
        expect(GameSyncService.getState().pendingCount).toBe(0);
      });

      it('keeps the loaded queue size while the first upload is pending', async () => {
        pendingUpload('second');
        const initial = deferred<number>();
        const upload = deferred<{ success: boolean }>();
        localGameStorage.getPendingCount.mockReturnValueOnce(initial.promise).mockResolvedValue(0);
        mockStoreGame.mockReturnValueOnce(upload.promise);
        GameSyncService.start();
        await jest.advanceTimersByTimeAsync(0);
        initial.resolve(1);
        await jest.advanceTimersByTimeAsync(0);
        const during = GameSyncService.getState();
        upload.resolve({ success: true });
        await jest.advanceTimersByTimeAsync(0);
        expect(during).toMatchObject({ status: 'syncing', pendingCount: 2 });
      });

      it.each([
        { online: false, configured: true, status: 'offline' },
        { online: true, configured: false, status: 'idle' },
      ])(
        'uses the startup count when sync is unavailable %j',
        async ({ online, configured, status }) => {
          const spy = jest.spyOn(navigator, 'onLine', 'get').mockReturnValue(online);
          try {
            mockIsConfigured.mockReturnValue(configured);
            localGameStorage.getPendingCount.mockResolvedValue(2);
            GameSyncService.start();
            await jest.advanceTimersByTimeAsync(0);
            expect(GameSyncService.getState()).toMatchObject({ status, pendingCount: 2 });
            expect(localGameStorage.getUnsyncedGames).not.toHaveBeenCalled();
          } finally {
            spy.mockRestore();
            mockIsConfigured.mockReturnValue(true);
          }
        }
      );
    });

    describe('network changes', () => {
      let online: jest.SpyInstance;
      const connect = (value: boolean) => {
        online.mockReturnValue(value);
        window.dispatchEvent(new Event(value ? 'online' : 'offline'));
      };

      beforeEach(() => {
        online = jest.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(true);
      });

      afterEach(() => {
        online.mockRestore();
      });

      describe('missed reconnect', () => {
        let warn: jest.SpyInstance;

        beforeEach(() => {
          warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
          pendingUpload();
        });

        afterEach(() => {
          warn.mockRestore();
          mockIsConfigured.mockReturnValue(true);
        });

        async function startWithFailure() {
          mockStoreGame.mockResolvedValueOnce({ success: false });
          GameSyncService.start();
          await jest.advanceTimersByTimeAsync(0);
          expect(GameSyncService.getState().nextRetryAt).toBe(Date.now() + 30_000);
        }

        function reconnectWhileStopped() {
          connect(false);
          GameSyncService.stop();
          online.mockReturnValue(true);
          GameSyncService.start();
        }

        it('recovers immediately when the network returned while stopped', async () => {
          await startWithFailure();
          localGameStorage.getPendingCount.mockResolvedValue(0);
          reconnectWhileStopped();
          await jest.advanceTimersByTimeAsync(0);
          expect(GameSyncService.getState()).toMatchObject({
            status: 'idle',
            consecutiveFailures: 0,
            nextRetryAt: null,
            pendingCount: 0,
          });
          expect(mockStoreGame).toHaveBeenCalledTimes(2);
        });

        it.each([true, false])(
          'waits for the prior receipt (success %s) before a single fresh queue read',
          async (success) => {
            await startWithFailure();
            const retry = deferred<{ success: boolean }>();
            mockStoreGame.mockReturnValueOnce(retry.promise);
            await jest.advanceTimersByTimeAsync(30_000);
            expect(mockStoreGame).toHaveBeenCalledTimes(2);
            if (success) localGameStorage.getUnsyncedGames.mockResolvedValueOnce([]);
            localGameStorage.getPendingCount.mockResolvedValue(0);
            reconnectWhileStopped();
            const during = GameSyncService.getState();
            const reads = localGameStorage.getUnsyncedGames.mock.calls.length;
            retry.resolve({ success });
            await jest.advanceTimersByTimeAsync(0);

            expect(during).toMatchObject({ status: 'syncing', nextRetryAt: null });
            expect(reads).toBe(2);
            expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(3);
            expect(mockStoreGame).toHaveBeenCalledTimes(success ? 2 : 3);
            expect(localGameStorage.markGameSynced).toHaveBeenCalledTimes(1);
            expect(GameSyncService.getState()).toMatchObject({
              status: 'idle',
              nextRetryAt: null,
              pendingCount: 0,
            });
          }
        );

        it('clears stale offline status even when the replay service is unavailable', async () => {
          mockIsConfigured.mockReturnValue(false);
          GameSyncService.start();
          reconnectWhileStopped();
          await jest.advanceTimersByTimeAsync(0);
          expect(GameSyncService.getState()).toMatchObject({ status: 'idle', pendingCount: 1 });
          expect(mockStoreGame).not.toHaveBeenCalled();
        });

        it('remains offline across a restart without a network', async () => {
          GameSyncService.start();
          connect(false);
          GameSyncService.stop();
          GameSyncService.start();
          await jest.advanceTimersByTimeAsync(0);
          expect(GameSyncService.getState().status).toBe('offline');
          expect(mockStoreGame).not.toHaveBeenCalled();
        });

        it.each([true, false])(
          'keeps backoff without a network change (remount %s)',
          async (remount) => {
            await startWithFailure();
            mockStoreGame.mockResolvedValueOnce({ success: false });
            await jest.advanceTimersByTimeAsync(30_000);
            const nextRetryAt = Date.now() + 60_000;
            if (remount) {
              GameSyncService.stop();
              GameSyncService.start();
            }
            await jest.advanceTimersByTimeAsync(59_999);
            await GameSyncService.triggerSync();
            expect(GameSyncService.getState()).toMatchObject({ status: 'error', nextRetryAt });
            expect(mockStoreGame).toHaveBeenCalledTimes(2);
            await jest.advanceTimersByTimeAsync(1);
            expect(mockStoreGame).toHaveBeenCalledTimes(3);
          }
        );
      });

      it('keeps a failed upload queued without sending the next game or applying backoff', async () => {
        pendingUpload('second');
        const first = deferred<{ success: boolean }>();
        mockStoreGame.mockReturnValueOnce(first.promise);
        GameSyncService.start();
        await jest.advanceTimersByTimeAsync(0);
        connect(false);
        first.resolve({ success: false });
        await jest.advanceTimersByTimeAsync(0);

        expect(mockStoreGame).toHaveBeenCalledTimes(1);
        expect(localGameStorage.markGameSynced).not.toHaveBeenCalled();
        expect(GameSyncService.getState()).toMatchObject({
          status: 'offline',
          pendingCount: 2,
          consecutiveFailures: 0,
          lastSuccessfulSync: null,
        });
      });

      it('records the durable receipt and updated pending count while staying offline', async () => {
        pendingUpload('second');
        localGameStorage.getPendingCount.mockResolvedValueOnce(2).mockResolvedValue(1);
        const first = deferred<{ success: boolean }>();
        mockStoreGame.mockReturnValueOnce(first.promise);
        GameSyncService.start();
        await jest.advanceTimersByTimeAsync(0);
        connect(false);
        first.resolve({ success: true });
        await jest.advanceTimersByTimeAsync(0);

        expect(GameSyncService.getState()).toMatchObject({
          status: 'offline',
          pendingCount: 1,
          consecutiveFailures: 0,
          lastSuccessfulSync: expect.any(Date),
        });
        expect(mockStoreGame).toHaveBeenCalledTimes(1);
        expect(localGameStorage.markGameSynced.mock.calls).toEqual([['only-copy']]);
        expect(localGameStorage.deleteGame.mock.calls).toEqual([['only-copy']]);
      });

      it('resumes once from fresh storage after a fast reconnect and a late receipt', async () => {
        const games = pendingUpload('second');
        const first = deferred<{ success: boolean }>();
        localGameStorage.getUnsyncedGames
          .mockResolvedValueOnce(games)
          .mockResolvedValue(games.slice(1));
        localGameStorage.getPendingCount.mockResolvedValueOnce(2).mockResolvedValue(0);
        mockStoreGame.mockReturnValueOnce(first.promise);
        GameSyncService.start();
        await jest.advanceTimersByTimeAsync(0);
        connect(false);
        connect(true);
        connect(true);
        const during = GameSyncService.getState().status;
        expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(1);
        first.resolve({ success: true });
        await jest.advanceTimersByTimeAsync(0);

        expect(during).toBe('syncing');
        expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(2);
        expect(localGameStorage.deleteGame.mock.invocationCallOrder[0]).toBeLessThan(
          localGameStorage.getUnsyncedGames.mock.invocationCallOrder[1]
        );
        expect(mockStoreGame.mock.calls.map(([game]) => game.gameId)).toEqual([
          'only-copy',
          'second',
        ]);
        expect(GameSyncService.getState()).toMatchObject({ status: 'idle', pendingCount: 0 });
      });

      it('does not dispatch if the network goes down during the initial read', async () => {
        const games = pendingUpload();
        const queue = deferred<LocalGameRecord[]>();
        localGameStorage.getUnsyncedGames.mockReturnValueOnce(queue.promise);
        GameSyncService.start();
        connect(false);
        queue.resolve(games);
        await jest.advanceTimersByTimeAsync(0);
        expect(mockStoreGame).not.toHaveBeenCalled();
        expect(GameSyncService.getState()).toMatchObject({ status: 'offline', pendingCount: 1 });
      });

      it('keeps the receipt count when the offline recount also fails', async () => {
        pendingUpload('second');
        const log = jest.spyOn(console, 'error').mockImplementation(() => undefined);
        const first = deferred<{ success: boolean }>();
        localGameStorage.getPendingCount
          .mockResolvedValueOnce(2)
          .mockRejectedValueOnce(new Error('read failed'));
        mockStoreGame.mockReturnValueOnce(first.promise);
        try {
          GameSyncService.start();
          await jest.advanceTimersByTimeAsync(0);
          connect(false);
          first.resolve({ success: true });
          await jest.advanceTimersByTimeAsync(0);
          expect(GameSyncService.getState()).toMatchObject({
            status: 'offline',
            pendingCount: 1,
            consecutiveFailures: 0,
            lastSuccessfulSync: expect.any(Date),
          });
        } finally {
          log.mockRestore();
        }
      });

      it('cancels a deferred reconnect on stop but honors the dispatched receipt', async () => {
        pendingUpload('second');
        const first = deferred<{ success: boolean }>();
        mockStoreGame.mockReturnValueOnce(first.promise);
        GameSyncService.start();
        await jest.advanceTimersByTimeAsync(0);
        connect(false);
        connect(true);
        GameSyncService.stop();
        first.resolve({ success: true });
        await jest.advanceTimersByTimeAsync(0);
        expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(1);
        expect(localGameStorage.markGameSynced.mock.calls).toEqual([['only-copy']]);
        expect(mockStoreGame).toHaveBeenCalledTimes(1);
      });

      it('does not replace offline status with idle after a late recount', async () => {
        pendingUpload();
        const count = deferred<number>();
        localGameStorage.getPendingCount
          .mockResolvedValueOnce(1)
          .mockReturnValueOnce(count.promise);
        GameSyncService.start();
        await jest.advanceTimersByTimeAsync(0);
        connect(false);
        count.resolve(0);
        await jest.advanceTimersByTimeAsync(0);
        expect(GameSyncService.getState()).toMatchObject({ status: 'offline', pendingCount: 0 });
      });
    });

    it('does not start an upload when the queue opens after stop', async () => {
      const games = pendingUpload();
      const read = deferred<LocalGameRecord[]>();
      localGameStorage.getUnsyncedGames.mockReturnValueOnce(read.promise);
      GameSyncService.start();
      expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(1);
      GameSyncService.stop();
      read.resolve(games);
      await jest.advanceTimersByTimeAsync(0);
      expect(mockStoreGame).not.toHaveBeenCalled();
      expect(localGameStorage.markGameSynced).not.toHaveBeenCalled();
      expect(localGameStorage.deleteGame).not.toHaveBeenCalled();
    });

    it('finishes an acknowledged write but never starts the next game after stop', async () => {
      pendingUpload('second');
      const first = deferred<{ success: boolean }>();
      mockStoreGame.mockReturnValueOnce(first.promise);
      GameSyncService.start();
      await jest.advanceTimersByTimeAsync(0);
      expect(mockStoreGame).toHaveBeenCalledTimes(1);
      GameSyncService.stop();
      first.resolve({ success: true });
      await jest.advanceTimersByTimeAsync(0);
      expect(mockStoreGame).toHaveBeenCalledTimes(1);
      expect(localGameStorage.markGameSynced.mock.calls).toEqual([['only-copy']]);
      expect(localGameStorage.deleteGame.mock.calls).toEqual([['only-copy']]);
      expect(GameSyncService.getState().status).not.toBe('syncing');
    });

    it('serializes a rapid restart behind the old receipt and reads a fresh queue once', async () => {
      const games = pendingUpload('second');
      const first = deferred<{ success: boolean }>();
      mockStoreGame.mockReturnValueOnce(first.promise);
      localGameStorage.getUnsyncedGames.mockResolvedValueOnce(games).mockResolvedValue([games[1]]);
      localGameStorage.getPendingCount
        .mockResolvedValueOnce(2)
        .mockResolvedValueOnce(2)
        .mockResolvedValue(0);
      GameSyncService.start();
      await jest.advanceTimersByTimeAsync(0);
      GameSyncService.stop();
      GameSyncService.start();
      await jest.advanceTimersByTimeAsync(0);
      expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(1);
      expect(mockStoreGame).toHaveBeenCalledTimes(1);
      first.resolve({ success: true });
      await jest.advanceTimersByTimeAsync(0);
      expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(2);
      expect(localGameStorage.deleteGame.mock.invocationCallOrder[0]).toBeLessThan(
        localGameStorage.getUnsyncedGames.mock.invocationCallOrder[1]
      );
      expect(mockStoreGame).toHaveBeenCalledTimes(2);
      expect(mockStoreGame).toHaveBeenLastCalledWith(expect.objectContaining({ gameId: 'second' }));
      expect(GameSyncService.getState()).toMatchObject({ status: 'idle', pendingCount: 0 });
    });

    it('does not publish a delayed initial count after stop', async () => {
      const count = deferred<number>();
      localGameStorage.getPendingCount.mockReturnValueOnce(count.promise);
      localGameStorage.getUnsyncedGames.mockResolvedValue([]);
      GameSyncService.start();
      GameSyncService.stop();
      count.resolve(8);
      await jest.advanceTimersByTimeAsync(0);
      expect(GameSyncService.getState().pendingCount).toBe(0);
    });

    it('ignores a late recount after an upload and stop', async () => {
      pendingUpload();
      const count = deferred<number>();
      localGameStorage.getPendingCount.mockResolvedValueOnce(1).mockReturnValueOnce(count.promise);
      GameSyncService.start();
      await jest.advanceTimersByTimeAsync(0);
      expect(localGameStorage.getPendingCount).toHaveBeenCalledTimes(2);
      GameSyncService.stop();
      const stopped = GameSyncService.getState();
      const listener = jest.fn();
      const unsubscribe = GameSyncService.subscribe(listener);
      listener.mockClear();
      try {
        count.resolve(9);
        await jest.advanceTimersByTimeAsync(0);
        expect(listener).not.toHaveBeenCalled();
        expect(GameSyncService.getState()).toEqual(stopped);
      } finally {
        unsubscribe();
      }
    });
  });

  it('serializes simultaneous manual and online triggers before the first read', async () => {
    pendingUpload();
    await Promise.all([GameSyncService.triggerSync(), GameSyncService.triggerSync()]);
    expect(mockStoreGame).toHaveBeenCalledTimes(1);
    expect(localGameStorage.deleteGame).toHaveBeenCalledTimes(1);
  });
  it('keeps the original and retries if the receipt cannot be committed', async () => {
    pendingUpload();
    localGameStorage.markGameSynced.mockResolvedValueOnce(false);
    await GameSyncService.triggerSync();
    expect(localGameStorage.deleteGame).not.toHaveBeenCalled();
    expect(GameSyncService.getState()).toMatchObject({ status: 'error', pendingCount: 1 });
  });

  it('starts in idle status with zero pending games', () => {
    const state = GameSyncService.getState();
    expect(state.status).toBe('idle');
    expect(state.pendingCount).toBe(0);
  });

  it('marks service offline when navigator reports offline and start() is called', () => {
    const onlineSpy = jest.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(false);

    GameSyncService.start();

    const state = GameSyncService.getState();
    expect(state.status).toBe('offline');

    onlineSpy.mockRestore();
  });

  it('does not attempt sync when offline', async () => {
    const onlineSpy = jest.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(false);
    localGameStorage.getPendingCount.mockResolvedValue(3);

    const serviceAny = GameSyncService as any;
    await serviceAny.attemptSync();

    expect(localGameStorage.getUnsyncedGames).not.toHaveBeenCalled();
    const state = GameSyncService.getState();
    expect(state.status === 'offline' || state.status === 'idle').toBe(true);

    onlineSpy.mockRestore();
  });

  it('does not attempt sync when replay service is not configured', async () => {
    const onlineSpy = jest.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(true);
    mockIsConfigured.mockReturnValue(false);
    localGameStorage.getPendingCount.mockResolvedValue(3);

    const serviceAny = GameSyncService as any;
    await serviceAny.attemptSync();

    expect(mockIsConfigured).toHaveBeenCalled();
    expect(localGameStorage.getUnsyncedGames).not.toHaveBeenCalled();

    onlineSpy.mockRestore();
    mockIsConfigured.mockReturnValue(true); // Reset for other tests
  });

  it('skips sync while in backoff window after previous failures', async () => {
    const onlineSpy = jest.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(true);

    const serviceAny = GameSyncService as any;
    // Simulate a prior failed sync very recently.
    serviceAny.state = {
      status: 'error',
      pendingCount: 5,
      lastSyncAttempt: new Date(),
      lastSuccessfulSync: null,
      consecutiveFailures: 2,
    };

    await serviceAny.attemptSync();

    // Backoff logic should prevent a new fetch of unsynced games.
    expect(localGameStorage.getUnsyncedGames).not.toHaveBeenCalled();

    onlineSpy.mockRestore();
  });

  it('preserves the last count on queue read failure and recovers after backoff', async () => {
    jest.useFakeTimers();
    const listener = jest.fn();
    const unsubscribe = GameSyncService.subscribe(listener);
    const log = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      pendingUpload();
      mockStoreGame.mockResolvedValueOnce({ success: false });
      await GameSyncService.triggerSync();
      expect(GameSyncService.getState().pendingCount).toBe(1);
      jest.advanceTimersByTime(30_000);
      localGameStorage.getUnsyncedGames.mockRejectedValueOnce(new Error('read aborted'));
      listener.mockClear();
      await GameSyncService.triggerSync();
      expect(listener).toHaveBeenLastCalledWith(
        expect.objectContaining({ status: 'error', pendingCount: 1, consecutiveFailures: 2 })
      );
      expect(mockStoreGame).toHaveBeenCalledTimes(1);
      jest.advanceTimersByTime(59_999);
      await GameSyncService.triggerSync();
      expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(2);
      jest.advanceTimersByTime(1);
      localGameStorage.getUnsyncedGames.mockResolvedValueOnce([]);
      await GameSyncService.triggerSync();
      expect(GameSyncService.getState()).toMatchObject({
        status: 'idle',
        pendingCount: 0,
        consecutiveFailures: 0,
      });
    } finally {
      log.mockRestore();
      unsubscribe();
      jest.useRealTimers();
    }
  });

  it('reports a queue read failure after one upload without losing the remaining count', async () => {
    pendingUpload('second');
    mockStoreGame
      .mockResolvedValueOnce({ success: true })
      .mockResolvedValueOnce({ success: false });
    localGameStorage.getPendingCount.mockRejectedValueOnce(new Error('recount failed'));
    const log = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      await GameSyncService.triggerSync();
      expect(localGameStorage.deleteGame).toHaveBeenCalledTimes(1);
      expect(localGameStorage.deleteGame).toHaveBeenCalledWith('only-copy');
      expect(GameSyncService.getState()).toMatchObject({
        status: 'error',
        pendingCount: 1,
        consecutiveFailures: 1,
        lastSuccessfulSync: expect.any(Date),
      });
    } finally {
      log.mockRestore();
    }
  });

  it('performs a no-op sync when there are no pending games', async () => {
    const onlineSpy = jest.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(true);
    localGameStorage.getUnsyncedGames.mockResolvedValue([]);
    localGameStorage.getPendingCount.mockResolvedValue(0);

    const serviceAny = GameSyncService as any;
    await serviceAny.attemptSync();

    expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(1);
    expect(mockStoreGame).not.toHaveBeenCalled();

    const state = GameSyncService.getState();
    expect(state.status).toBe('idle');
    expect(state.pendingCount).toBe(0);

    onlineSpy.mockRestore();
  });

  describe('recording identity', () => {
    let warn: jest.SpyInstance;
    beforeEach(() => {
      warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    });
    afterEach(() => {
      warn.mockRestore();
    });

    it.each(['metadata', 'final', 'initial', 'placeholder'])(
      'preserves the original on a conflicting %s ID',
      async (source) => {
        const [row] = pendingUpload();
        if (source === 'metadata') row.metadata.gameId = 'other-game';
        if (source === 'initial') row.initialState = { ...row.initialState, id: 'other-game' };
        if (source === 'final') row.finalState = { ...row.finalState, id: 'other-game' };
        if (source === 'placeholder') row.metadata.gameId = 'sandbox-local';
        await GameSyncService.triggerSync();
        expect(mockStoreGame).not.toHaveBeenCalled();
        expect(localGameStorage.markGameSynced).not.toHaveBeenCalled();
        expect(localGameStorage.deleteGame).not.toHaveBeenCalled();
        expect(GameSyncService.getState()).toMatchObject({
          pendingCount: 1,
          consecutiveFailures: 1,
          status: 'error',
          lastSuccessfulSync: null,
        });
        expect(warn).toHaveBeenCalledWith(expect.stringMatching(/identity/i), row.id);
      }
    );

    it('continues with the healthy neighbors of a conflicted record', async () => {
      const [, conflict] = pendingUpload('conflict', 'last');
      conflict.metadata.gameId = 'last';
      localGameStorage.getPendingCount.mockResolvedValueOnce(1);
      await GameSyncService.triggerSync();
      expect(mockStoreGame.mock.calls.map(([request]) => request.gameId)).toEqual([
        'only-copy',
        'last',
      ]);
      expect(localGameStorage.markGameSynced.mock.calls).toEqual([['only-copy'], ['last']]);
      expect(localGameStorage.deleteGame.mock.calls).toEqual([['only-copy'], ['last']]);
      expect(GameSyncService.getState()).toMatchObject({
        pendingCount: 1,
        consecutiveFailures: 0,
        status: 'idle',
        lastSuccessfulSync: expect.any(Date),
      });
    });

    it.each(['metadata', 'final', 'both'])(
      'keeps the agreed ID supplied by %s when syncing',
      async (source) => {
        const [row] = pendingUpload();
        row.id = 'local-key';
        if (source === 'final') delete row.metadata.gameId;
        if (source === 'metadata') row.finalState = { ...row.finalState, id: '' };
        await GameSyncService.triggerSync();
        expect(mockStoreGame).toHaveBeenCalledWith(
          expect.objectContaining({
            gameId: 'only-copy',
            initialState: expect.objectContaining({ id: 'only-copy' }),
            finalState: expect.objectContaining({ id: 'only-copy' }),
            metadata: expect.objectContaining({ gameId: 'only-copy' }),
          })
        );
        if (source === 'metadata') expect(row.finalState.id).toBe('');
        if (source === 'final') expect(row.metadata.gameId).toBeUndefined();
        expect(localGameStorage.deleteGame.mock.calls).toEqual([['local-key']]);
      }
    );
  });

  it('gives each legacy sandbox-local recording its own stable offline ID', async () => {
    const pendingGames = ['local-a', 'local-b'].map((id) => ({
      id,
      initialState: { id: 'sandbox-local' },
      finalState: { id: 'sandbox-local' },
      moves: [],
      metadata: {
        gameId: 'sandbox-local',
        source: 'sandbox',
        boardType: 'hex8',
        numPlayers: 2,
        playerTypes: ['human', 'ai'],
      },
    }));
    localGameStorage.getUnsyncedGames.mockResolvedValue(pendingGames as any);
    localGameStorage.getPendingCount.mockResolvedValue(2);
    mockStoreGame.mockResolvedValue({ success: false });
    await (GameSyncService as any).attemptSync();
    expect(mockStoreGame.mock.calls.map(([request]) => request.gameId)).toEqual([
      'local-a',
      'local-b',
    ]);
    for (const [request] of mockStoreGame.mock.calls) {
      expect(request.metadata.gameId).toBe(request.gameId);
      expect(request.initialState.id).toBe(request.gameId);
      expect(request.finalState.id).toBe(request.gameId);
    }
    expect(localGameStorage.deleteGame).not.toHaveBeenCalled();
    expect(pendingGames[0].finalState.id).toBe('sandbox-local');
  });

  it('marks games as synced and clears them on successful sync', async () => {
    const pendingGames = [
      {
        id: 'local-1',
        initialState: {} as any,
        finalState: { moveHistory: [] } as any,
        moves: [],
        metadata: {
          source: 'sandbox',
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'ai'],
          victoryReason: 'elimination',
          winnerPlayerNumber: 1,
        },
      },
      {
        id: 'local-2',
        initialState: {} as any,
        finalState: { moveHistory: [] } as any,
        moves: [],
        metadata: {
          source: 'sandbox',
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'ai'],
          victoryReason: 'timeout',
          winnerPlayerNumber: 2,
        },
      },
    ];

    localGameStorage.getUnsyncedGames.mockResolvedValue(pendingGames as any);
    // After syncing both, there should be no remaining pending games.
    localGameStorage.getPendingCount.mockResolvedValue(0);
    mockStoreGame.mockResolvedValue({ success: true, totalMoves: 10 });

    const serviceAny = GameSyncService as any;
    await serviceAny.attemptSync();

    expect(localGameStorage.getUnsyncedGames).toHaveBeenCalledTimes(1);
    expect(mockStoreGame).toHaveBeenCalledTimes(2);

    // Each successfully synced game should be marked synced and deleted.
    expect(localGameStorage.markGameSynced).toHaveBeenCalledWith('local-1');
    expect(localGameStorage.markGameSynced).toHaveBeenCalledWith('local-2');
    expect(localGameStorage.deleteGame).toHaveBeenCalledWith('local-1');
    expect(localGameStorage.deleteGame).toHaveBeenCalledWith('local-2');

    const state = GameSyncService.getState();
    expect(state.status).toBe('idle');
    expect(state.pendingCount).toBe(0);
    expect(state.consecutiveFailures).toBe(0);
    expect(state.lastSuccessfulSync).not.toBeNull();
  });

  it('treats partial success as success and resets failure backoff', async () => {
    const pendingGames = [
      {
        id: 'local-ok',
        initialState: {} as any,
        finalState: { moveHistory: [] } as any,
        moves: [],
        metadata: {
          source: 'sandbox',
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'ai'],
        },
      },
      {
        id: 'local-fail',
        initialState: {} as any,
        finalState: { moveHistory: [] } as any,
        moves: [],
        metadata: {
          source: 'sandbox',
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'ai'],
        },
      },
    ];

    localGameStorage.getUnsyncedGames.mockResolvedValue(pendingGames as any);
    // After partial success we still expect at least one pending game.
    localGameStorage.getPendingCount.mockResolvedValue(1);

    mockStoreGame
      .mockResolvedValueOnce({ success: true, totalMoves: 5 })
      .mockResolvedValueOnce({ success: false, totalMoves: 0 });

    const serviceAny = GameSyncService as any;
    // Seed prior failure state to ensure backoff is reset on partial success.
    serviceAny.state.consecutiveFailures = 2;

    await serviceAny.attemptSync();

    expect(mockStoreGame).toHaveBeenCalledTimes(2);
    expect(localGameStorage.markGameSynced).toHaveBeenCalledWith('local-ok');
    expect(localGameStorage.deleteGame).toHaveBeenCalledWith('local-ok');

    const state = GameSyncService.getState();
    expect(state.status).toBe('idle');
    expect(state.pendingCount).toBe(1);
    expect(state.consecutiveFailures).toBe(0);
    expect(state.lastSuccessfulSync).not.toBeNull();
  });

  it('marks status as error and increments consecutiveFailures when all syncs fail', async () => {
    const pendingGames = [
      {
        id: 'local-err-1',
        initialState: {} as any,
        finalState: { moveHistory: [] } as any,
        moves: [],
        metadata: { source: 'sandbox', boardType: 'square8', numPlayers: 2, playerTypes: [] },
      },
    ];

    localGameStorage.getUnsyncedGames.mockResolvedValue(pendingGames as any);
    localGameStorage.getPendingCount.mockResolvedValue(1);

    // Simulate a hard failure from ReplayService.
    mockStoreGame.mockRejectedValue(new Error('Service unavailable'));

    const serviceAny = GameSyncService as any;
    expect(GameSyncService.getState().consecutiveFailures).toBe(0);

    await serviceAny.attemptSync();

    expect(mockStoreGame).toHaveBeenCalledTimes(1);
    expect(localGameStorage.markGameSynced).not.toHaveBeenCalled();
    expect(localGameStorage.deleteGame).not.toHaveBeenCalled();

    const state = GameSyncService.getState();
    expect(state.status).toBe('error');
    expect(state.pendingCount).toBe(1);
    expect(state.consecutiveFailures).toBe(1);
  });
});
