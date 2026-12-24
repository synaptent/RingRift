import { act, renderHook } from '@testing-library/react';
import toast from 'react-hot-toast';
import { useSandboxPersistence } from '../../../src/client/hooks/useSandboxPersistence';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { GameSyncService } from '../../../src/client/services/GameSyncService';
import {
  getPendingCount,
  getUnsyncedGames,
  retryAccountUpload,
  storeGameLocally,
} from '../../../src/client/services/LocalGameStorage';
import { createTestGameState } from '../../utils/fixtures';

const mockUpload = jest.fn();
const mockConfigured = jest.fn();
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({ storeGame: mockUpload, isConfigured: mockConfigured }),
}));
jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  storeGameLocally: jest.fn(),
  getPendingCount: jest.fn(),
  getUnsyncedGames: jest.fn(),
  retryAccountUpload: jest.fn(),
  markGameSynced: jest.fn(async () => true),
  deleteGame: jest.fn(async () => true),
}));
jest.mock('react-hot-toast', () => ({ success: jest.fn(), error: jest.fn() }));

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

// Keep the real subscription and sync service. Only storage and uploads are faked.
async function openGame() {
  const opening = createTestGameState();
  let finished = false;
  const engine = {
    getGameState: () => opening,
    getVictoryResult: () => (finished ? { winner: 1, reason: 'timeout' } : null),
  } as unknown as ClientSandboxEngine;
  const { result, rerender } = renderHook(
    (enabled: boolean) =>
      useSandboxPersistence({
        engine,
        playerTypes: ['human', 'human'],
        numPlayers: 2,
        serverPersistenceEnabled: enabled,
      }),
    { initialProps: true }
  );
  await act(async () => {});
  return {
    result,
    rerender,
    save: async () => {
      finished = true;
      await act(async () => rerender(true));
      expect(result.current.gameSaveStatus).toBe('saved-local');
      expect(storeGameLocally).toHaveBeenCalledTimes(1);
    },
  };
}

describe('sandbox queue after a local save', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockConfigured.mockReturnValue(false);
    mockUpload.mockResolvedValue({ success: false });
    jest.mocked(storeGameLocally).mockResolvedValue({ success: true, id: 'local' });
    jest.mocked(getPendingCount).mockResolvedValueOnce(0).mockResolvedValue(1);
    jest.mocked(getUnsyncedGames).mockResolvedValue([]);
  });

  it('hides the previous account count even on the first render after switching accounts', async () => {
    jest.mocked(getPendingCount).mockReset().mockResolvedValueOnce(2).mockResolvedValue(0);
    const observed: number[] = [];
    const view = renderHook(
      (accountId: string) => {
        const result = useSandboxPersistence({
          engine: null,
          numPlayers: 2,
          playerTypes: ['human', 'human'],
          accountId,
        });
        if (accountId === 'next') {
          observed.push(result.pendingLocalGames, result.syncState?.pendingCount ?? 0);
        }
        return result;
      },
      { initialProps: 'first' }
    );
    await act(async () => {});
    expect(view.result.current.pendingLocalGames).toBe(2);
    await act(async () => view.rerender('next'));
    expect(observed.length).toBeGreaterThan(0);
    expect(observed).not.toContain(2);
    expect(view.result.current.pendingLocalGames).toBe(0);
    expect(getPendingCount).toHaveBeenLastCalledWith('next');
    expect(mockUpload).not.toHaveBeenCalled();
  });

  it('keeps the new queue visible across status changes until an actual empty read', async () => {
    const game = await openGame();
    await game.save();
    expect(game.result.current.pendingLocalGames).toBe(1);
    act(() => {
      window.dispatchEvent(new Event('offline'));
    });
    expect(game.result.current).toMatchObject({
      pendingLocalGames: 1,
      syncState: { pendingCount: 1, status: 'offline' },
    });
    act(() => {
      window.dispatchEvent(new Event('online'));
    });
    expect(game.result.current.pendingLocalGames).toBe(1);
    expect(getUnsyncedGames).not.toHaveBeenCalled();
    mockConfigured.mockReturnValue(true);
    await act(async () => GameSyncService.triggerSync());
    expect(game.result.current.pendingLocalGames).toBe(0);
  });

  it('does not lose a later save when an earlier queue scan returns empty', async () => {
    const scan = deferred<Awaited<ReturnType<typeof getUnsyncedGames>>>();
    jest.mocked(getUnsyncedGames).mockReturnValueOnce(scan.promise);
    mockConfigured.mockReturnValue(true);
    const game = await openGame();
    expect(getUnsyncedGames).toHaveBeenCalledTimes(1);
    await game.save();
    expect(game.result.current.pendingLocalGames).toBe(1);
    await act(async () => scan.resolve([]));
    expect(game.result.current.pendingLocalGames).toBe(1);
    expect(game.result.current.syncState?.status).toBe('idle');
  });

  it.each(['empty', 'failed'] as const)(
    'preserves the save when the previous upload recount is %s',
    async (outcome) => {
      const uploaded = createTestGameState({ id: 'previous' });
      jest.mocked(getUnsyncedGames).mockResolvedValueOnce([
        {
          id: 'previous',
          initialState: uploaded,
          finalState: uploaded,
          metadata: {
            source: 'sandbox',
            boardType: uploaded.boardType,
            numPlayers: 2,
            playerTypes: ['human', 'human'],
          },
          moves: [],
          createdAt: '2026-01-01T00:00:00Z',
          synced: false,
        },
      ]);
      mockConfigured.mockReturnValue(true);
      mockUpload.mockResolvedValueOnce({ success: true });
      const wait = deferred<void>();
      jest.mocked(getPendingCount).mockImplementationOnce(async () => {
        await wait.promise;
        if (outcome === 'failed') throw new Error('old snapshot failed');
        return 0;
      });
      const game = await openGame();
      expect(getPendingCount).toHaveBeenCalledTimes(2);
      expect(game.result.current.syncState?.status).toBe('syncing');
      await game.save();
      expect(getPendingCount).toHaveBeenCalledTimes(3);
      await act(async () => wait.resolve());
      expect(game.result.current.pendingLocalGames).toBe(1);
      expect(game.result.current.syncState?.status).toBe(outcome === 'failed' ? 'error' : 'idle');
      // Clear the real service's backoff before the next mount without starting another upload.
      mockConfigured.mockReturnValue(false);
      act(() => {
        window.dispatchEvent(new Event('online'));
      });
      expect(game.result.current.pendingLocalGames).toBe(1);
    }
  );

  it.each(['empty scan', 'sign-out'] as const)(
    'ignores a delayed save count after %s',
    async (event) => {
      const count = deferred<number>();
      jest.mocked(getPendingCount).mockReturnValueOnce(count.promise);
      const game = await openGame();
      await game.save();
      expect(getPendingCount).toHaveBeenCalledTimes(2);
      if (event === 'empty scan') {
        mockConfigured.mockReturnValue(true);
        await act(async () => GameSyncService.triggerSync());
        expect(getUnsyncedGames).toHaveBeenCalledTimes(1);
      } else {
        game.rerender(false);
        jest.mocked(getPendingCount).mockResolvedValueOnce(0);
        await act(async () => game.rerender(true));
      }
      await act(async () => count.resolve(1));
      expect(game.result.current.pendingLocalGames).toBe(0);
      expect(game.result.current.syncState?.pendingCount).toBe(0);
      expect(mockUpload).toHaveBeenCalledTimes(1);
    }
  );

  it('does not leak syncing status into an empty second account on reconnect during first account upload', async () => {
    const uploaded = createTestGameState({ id: 'account-a-game' });
    const pendingRow = {
      id: 'account-a-row',
      accountId: 'first',
      initialState: uploaded,
      finalState: uploaded,
      metadata: {
        source: 'sandbox',
        boardType: uploaded.boardType,
        numPlayers: 2,
        playerTypes: ['human', 'human'],
      },
      moves: [],
      createdAt: '2026-01-01T00:00:00Z',
      synced: false,
    };
    const inFlight = deferred<{ success: boolean }>();
    jest.mocked(getPendingCount).mockReset().mockResolvedValueOnce(1).mockResolvedValue(0);
    jest.mocked(getUnsyncedGames).mockResolvedValueOnce([pendingRow]).mockResolvedValue([]);
    jest
      .mocked(retryAccountUpload)
      .mockImplementationOnce(async (_id, _accountId, send) => send(pendingRow));
    mockConfigured.mockReturnValue(true);
    mockUpload.mockReturnValueOnce(inFlight.promise);

    const view = renderHook(
      (accountId: string) =>
        useSandboxPersistence({
          engine: null,
          numPlayers: 2,
          playerTypes: ['human', 'human'],
          accountId,
        }),
      { initialProps: 'first' }
    );
    await act(async () => {});
    expect(mockUpload).toHaveBeenCalledTimes(1);

    // Direct switch to empty B while A's upload is still in flight.
    await act(async () => view.rerender('next'));
    expect(view.result.current.pendingLocalGames).toBe(0);

    // Reconnect while A's abandoned pass still holds isSyncing.
    mockConfigured.mockReturnValue(false);
    act(() => {
      window.dispatchEvent(new Event('offline'));
      window.dispatchEvent(new Event('online'));
    });
    expect(view.result.current.syncState?.status).toBe('idle');
    expect(view.result.current.pendingLocalGames).toBe(0);

    await act(async () => inFlight.resolve({ success: true }));
    expect(view.result.current.syncState?.status).toBe('idle');
    expect(view.result.current.pendingLocalGames).toBe(0);
    expect(mockUpload).toHaveBeenCalledTimes(1);
  });

  it('does not emit a saved toast into a second account when the first account upload succeeds late', async () => {
    const opening = createTestGameState({ id: 'late-success' });
    let finished = false;
    const engine = {
      getGameState: () => opening,
      getVictoryResult: () => (finished ? { winner: 1, reason: 'timeout' } : null),
    } as unknown as ClientSandboxEngine;
    const upload = deferred<{ success: boolean; totalMoves: number }>();
    mockUpload.mockReturnValueOnce(upload.promise);
    jest.mocked(getPendingCount).mockReset().mockResolvedValue(0);

    const view = renderHook(
      (accountId: string) =>
        useSandboxPersistence({
          engine,
          numPlayers: 2,
          playerTypes: ['human', 'human'],
          accountId,
        }),
      { initialProps: 'first' }
    );
    await act(async () => {});
    finished = true;
    await act(async () => view.rerender('first'));
    expect(mockUpload).toHaveBeenCalledTimes(1);

    await act(async () => view.rerender('next'));
    await act(async () => upload.resolve({ success: true, totalMoves: 1 }));
    expect(toast.success).not.toHaveBeenCalled();
  });

  it.each([
    ['first', 1],
    ['next', 0],
  ])(
    'shows a message that waited for the last move only to its owner (%s)',
    async (shown, times) => {
      const opening = createTestGameState({ id: 'waiting-message' });
      let finished = false;
      const engine = {
        getGameState: () => opening,
        getVictoryResult: () => (finished ? { winner: 1, reason: 'timeout' } : null),
      } as unknown as ClientSandboxEngine;
      mockUpload.mockResolvedValueOnce({ success: true, totalMoves: 1 });
      jest.mocked(getPendingCount).mockReset().mockResolvedValue(0);

      const view = renderHook(
        (props: { accountId: string; ending: boolean }) =>
          useSandboxPersistence({
            engine,
            numPlayers: 2,
            playerTypes: ['human', 'human'],
            ...props,
          }),
        { initialProps: { accountId: 'first', ending: false } }
      );
      await act(async () => {});
      finished = true;
      await act(async () => view.rerender({ accountId: 'first', ending: true }));
      expect(view.result.current.gameSaveStatus).toBe('saved');
      expect(toast.success).not.toHaveBeenCalled();

      await act(async () => view.rerender({ accountId: shown, ending: true }));
      await act(async () => view.rerender({ accountId: shown, ending: false }));
      expect(toast.success).toHaveBeenCalledTimes(times);
    }
  );
});
