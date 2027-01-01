import { act, renderHook } from '@testing-library/react';
import { useSandboxPersistence } from '../../../src/client/hooks/useSandboxPersistence';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { storeGameLocally } from '../../../src/client/services/LocalGameStorage';
import { createTestGameState, createTestMove } from '../../utils/fixtures';

const mockUpload = jest.fn();
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({ storeGame: mockUpload }),
}));
jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  storeGameLocally: jest.fn(),
}));
const mockRefreshPendingCount = jest.fn();
jest.mock('../../../src/client/services/GameSyncService', () => ({
  GameSyncService: {
    start: jest.fn(),
    stop: jest.fn(),
    subscribe: () => jest.fn(),
    refreshPendingCount: () => mockRefreshPendingCount(),
  },
}));
jest.mock('react-hot-toast', () => ({ success: jest.fn(), error: jest.fn() }));

function fixture() {
  const opening = createTestGameState();
  let finished = false;
  let moves = opening.moveHistory;
  const engine = {
    getGameState: () => ({
      ...opening,
      moveHistory: moves,
      ...(finished ? { gameStatus: 'completed', winner: 1 } : {}),
    }),
    getVictoryResult: () => (finished ? { winner: 1, reason: 'timeout' } : null),
  } as unknown as ClientSandboxEngine;
  const mount = (serverPersistenceEnabled: boolean, defaultAutoSave = true) =>
    renderHook(() =>
      useSandboxPersistence({
        engine,
        numPlayers: 2,
        playerTypes: ['human', 'human'],
        serverPersistenceEnabled,
        defaultAutoSave,
      })
    );
  return {
    engine,
    mount,
    advance: () => {
      moves = [
        ...moves,
        {
          ...createTestMove(1, {
            id: 'fixture-' + (moves.length + 1),
            moveNumber: moves.length + 1,
          }),
          type: 'place_ring',
        },
      ];
    },
    finish: () => {
      finished = true;
    },
  };
}

describe('retained recording choice', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockUpload.mockResolvedValue({ success: true });
    jest.mocked(storeGameLocally).mockResolvedValue({ success: true, id: 'test' });
  });

  describe('guest opening', () => {
    it.each([false, true])(
      'keeps the move-zero snapshot and guest-only save on return (sync %s)',
      async (sync) => {
        const board = fixture();
        const first = board.mount(false);
        const opening = first.result.current.initialGameStateRef.current;
        expect(opening?.moveHistory).toEqual([]);
        board.advance();
        first.rerender();
        first.unmount();
        board.advance();
        const returned = board.mount(sync);
        board.finish();
        await act(async () => returned.rerender());
        expect(storeGameLocally).toHaveBeenCalledTimes(1);
        const [initial, final, moves, metadata] = jest.mocked(storeGameLocally).mock.calls[0];
        expect(initial).toEqual(opening);
        expect(initial.moveHistory).toHaveLength(0);
        expect(moves).toHaveLength(2);
        expect(final.moveHistory).toEqual(moves);
        expect(metadata).toMatchObject({
          syncPolicy: 'local_only',
          localOnly: true,
          skipServerSync: true,
        });
        expect(returned.result.current.gameSaveStatus).toBe('saved-local');
        expect(mockUpload).not.toHaveBeenCalled();
        expect(mockRefreshPendingCount).not.toHaveBeenCalled();
      }
    );

    it('never promotes an unplayed guest board when a user returns signed in', async () => {
      const board = fixture();
      board.mount(false).unmount();
      const returned = board.mount(true);
      board.finish();
      await act(async () => returned.rerender());
      expect(mockUpload).not.toHaveBeenCalled();
      expect(storeGameLocally).toHaveBeenCalledTimes(1);
      expect(jest.mocked(storeGameLocally).mock.calls[0][3].syncPolicy).toBe('local_only');
    });

    it('does not borrow a guest opening from another engine with the same ID', async () => {
      fixture().mount(false).unmount();
      const unseen = fixture();
      unseen.advance();
      const late = unseen.mount(false);
      expect(late.result.current.initialGameStateRef.current).toBeNull();
      unseen.finish();
      await act(async () => late.rerender());
      expect(mockUpload).not.toHaveBeenCalled();
      expect(storeGameLocally).not.toHaveBeenCalled();
    });

    it('keeps recording disabled after leaving part way through the game', async () => {
      const board = fixture();
      const first = board.mount(false);
      act(() => first.result.current.setAutoSaveGames(false));
      board.advance();
      first.unmount();
      const returned = board.mount(true);
      board.finish();
      await act(async () => returned.rerender());
      expect(returned.result.current.autoSaveGames).toBe(false);
      expect(mockUpload).not.toHaveBeenCalled();
      expect(storeGameLocally).not.toHaveBeenCalled();
    });
  });

  describe('completed recording', () => {
    it.each([
      [false, false, 'saved-local'],
      [true, false, 'saved'],
      [false, true, 'saved-local'],
      [true, true, 'saved'],
    ] as const)('remembers sync %s with moves %s', async (sync, hasMoves, status) => {
      const board = fixture();
      const first = board.mount(sync);
      if (hasMoves) board.advance();
      board.finish();
      await act(async () => first.rerender());
      expect(first.result.current.gameSaveStatus).toBe(status);
      first.unmount();
      const returned = board.mount(sync);
      await act(async () => returned.rerender());
      expect(mockUpload).toHaveBeenCalledTimes(sync ? 1 : 0);
      expect(storeGameLocally).toHaveBeenCalledTimes(sync ? 0 : 1);
      expect(returned.result.current.gameSavedRef.current).toBe(true);
      expect(returned.result.current.gameSaveStatus).toBe(status);
      expect(returned.result.current.initialGameStateRef.current?.gameStatus).toBe('active');
    });

    it('never uploads an already saved guest game on account remount', async () => {
      const board = fixture();
      const first = board.mount(false);
      board.finish();
      await act(async () => first.rerender());
      first.unmount();
      const returned = board.mount(true);
      await act(async () => returned.rerender());
      expect(mockUpload).not.toHaveBeenCalled();
      expect(storeGameLocally).toHaveBeenCalledTimes(1);
      expect(returned.result.current.gameSaveStatus).toBe('saved-local');
    });

    it('follows one outstanding receipt through a remount', async () => {
      let finish!: (result: { success: boolean }) => void;
      mockUpload.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = resolve;
        })
      );
      const board = fixture();
      const first = board.mount(true);
      board.finish();
      first.rerender();
      expect(first.result.current.gameSaveStatus).toBe('saving');
      first.unmount();
      const returned = board.mount(true);
      expect(returned.result.current.gameSaveStatus).toBe('saving');
      await act(async () => finish({ success: true }));
      expect(mockUpload).toHaveBeenCalledTimes(1);
      expect(returned.result.current.gameSaveStatus).toBe('saved');
      expect(returned.result.current.gameSavedRef.current).toBe(true);
    });

    it('requires an explicit retry of a failed save after returning', async () => {
      jest.mocked(storeGameLocally).mockResolvedValueOnce({ success: false, id: '' });
      const board = fixture();
      const first = board.mount(false);
      board.finish();
      await act(async () => first.rerender());
      expect(first.result.current.gameSaveStatus).toBe('error');
      first.unmount();
      const returned = board.mount(false);
      expect(storeGameLocally).toHaveBeenCalledTimes(1);
      expect(returned.result.current.gameSaveStatus).toBe('error');
      act(() => returned.result.current.setAutoSaveGames(false));
      await act(async () => returned.result.current.setAutoSaveGames(true));
      expect(storeGameLocally).toHaveBeenCalledTimes(2);
      expect(returned.result.current.gameSaveStatus).toBe('saved-local');
      expect(jest.mocked(storeGameLocally).mock.calls[1][0].gameStatus).toBe('active');
    });

    it('retries only the failed guest save without cancelling a previous game', async () => {
      const store = jest.mocked(storeGameLocally);
      let finish!: () => void;
      store
        .mockReturnValueOnce(
          new Promise((resolve) => {
            finish = () => resolve({ success: true, id: 'first' });
          })
        )
        .mockResolvedValueOnce({ success: false, id: '' });
      const first = fixture();
      const previous = first.mount(false);
      first.finish();
      previous.rerender();
      previous.unmount();
      const signal = store.mock.calls[0][5];

      const second = fixture();
      const current = second.mount(false);
      second.finish();
      await act(async () => current.rerender());
      expect(current.result.current.gameSaveStatus).toBe('error');
      current.unmount();
      const returned = second.mount(true);
      const retry = returned.result.current.retryGuestSave;
      expect(retry).toBeDefined();
      await act(async () => {
        retry?.();
        retry?.();
      });
      expect(store).toHaveBeenCalledTimes(3);
      expect(store.mock.calls[2].slice(0, 5)).toEqual(store.mock.calls[1].slice(0, 5));
      expect(signal?.aborted).toBe(false);
      expect(returned.result.current.gameSaveStatus).toBe('saved-local');
      expect(returned.result.current.retryGuestSave).toBeUndefined();
      await act(async () => finish());
      expect(mockUpload).not.toHaveBeenCalled();
    });

    it('keeps an explicit retry local if the first attempt was a guest save', async () => {
      const board = fixture();
      const first = board.mount(false);
      jest.mocked(storeGameLocally).mockResolvedValueOnce({ success: false, id: '' });
      board.finish();
      await act(async () => first.rerender());
      first.unmount();

      const returned = board.mount(true);
      expect(returned.result.current.gameSaveStatus).toBe('error');
      act(() => returned.result.current.setAutoSaveGames(false));
      await act(async () => returned.result.current.setAutoSaveGames(true));
      expect(returned.result.current.gameSaveStatus).toBe('saved-local');
      expect(storeGameLocally).toHaveBeenCalledTimes(2);
      expect(jest.mocked(storeGameLocally).mock.calls[1][3]).toMatchObject({
        syncPolicy: 'local_only',
        skipServerSync: true,
        localOnly: true,
      });
      expect(mockUpload).not.toHaveBeenCalled();
    });

    it.each([false, true])(
      'does not start a syncable fallback after opt-out during an upload (returned %s)',
      async (remount) => {
        const board = fixture();
        let fail!: (result: { success: boolean }) => void;
        mockUpload.mockReturnValueOnce(
          new Promise((resolve) => {
            fail = resolve;
          })
        );
        const first = board.mount(true);
        board.finish();
        first.rerender();
        expect(mockUpload).toHaveBeenCalledTimes(1);
        expect(first.result.current.gameSaveStatus).toBe('saving');
        act(() => first.result.current.setAutoSaveGames(false));
        if (remount) first.unmount();
        const view = remount ? board.mount(true) : first;
        expect(view.result.current.autoSaveGames).toBe(false);
        await act(async () => fail({ success: false }));
        expect(storeGameLocally).not.toHaveBeenCalled();
        expect(view.result.current.gameSaveStatus).toBe('idle');
        expect(mockUpload).toHaveBeenCalledTimes(1);
        await act(async () => view.result.current.setAutoSaveGames(true));
        expect(mockUpload).toHaveBeenCalledTimes(2);
        expect(view.result.current.gameSaveStatus).toBe('saved');
      }
    );

    it('keeps the receipt for an upload that succeeded after opt-out', async () => {
      const board = fixture();
      let finish!: (result: { success: boolean }) => void;
      mockUpload.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = resolve;
        })
      );
      const first = board.mount(true);
      board.finish();
      first.rerender();
      act(() => first.result.current.setAutoSaveGames(false));
      first.unmount();
      await act(async () => finish({ success: true }));
      const back = board.mount(true);
      expect(back.result.current.autoSaveGames).toBe(false);
      expect(back.result.current.gameSaveStatus).toBe('saved');
      act(() => back.result.current.setAutoSaveGames(true));
      expect(mockUpload).toHaveBeenCalledTimes(1);
      expect(storeGameLocally).not.toHaveBeenCalled();
    });

    it('keeps a late local fallback separate from a new engine with the same ID', async () => {
      const board = fixture();
      let fail!: (result: { success: boolean }) => void;
      mockUpload.mockReturnValueOnce(
        new Promise((resolve) => {
          fail = resolve;
        })
      );
      const first = board.mount(true);
      board.finish();
      first.rerender();
      first.unmount();
      const fresh = fixture().mount(true);
      await act(async () => fail({ success: false }));
      expect(fresh.result.current.gameSaveStatus).toBe('idle');
      expect(fresh.result.current.gameSavedRef.current).toBe(false);
      const previous = board.mount(true);
      expect(previous.result.current.gameSaveStatus).toBe('saved-local');
      expect(previous.result.current.gameSavedRef.current).toBe(true);
      expect(mockUpload).toHaveBeenCalledTimes(1);
      expect(storeGameLocally).toHaveBeenCalledTimes(1);
    });

    it('does not treat a terminal state as a new opening', async () => {
      const board = fixture();
      board.finish();
      const late = board.mount(true);
      await act(async () => late.rerender());
      expect(late.result.current.initialGameStateRef.current).toBeNull();
      expect(mockUpload).not.toHaveBeenCalled();
      expect(storeGameLocally).not.toHaveBeenCalled();
    });
  });

  it.each([true, false])(
    'keeps OFF when the retained engine arrives after mount (sync %s)',
    async (sync) => {
      const board = fixture();
      const first = board.mount(sync);
      act(() => first.result.current.setAutoSaveGames(false));
      first.unmount();

      const view = renderHook(
        (engine: ClientSandboxEngine | null) =>
          useSandboxPersistence({
            engine,
            numPlayers: 2,
            playerTypes: ['human', 'human'],
            serverPersistenceEnabled: sync,
          }),
        { initialProps: null as ClientSandboxEngine | null }
      );
      expect(view.result.current.autoSaveGames).toBe(true);
      view.rerender(board.engine);
      board.finish();
      await act(async () => view.rerender(board.engine));
      expect(mockUpload).not.toHaveBeenCalled();
      expect(storeGameLocally).not.toHaveBeenCalled();
      expect(view.result.current.autoSaveGames).toBe(false);

      await act(async () => view.result.current.setAutoSaveGames(true));
      expect(sync ? mockUpload : storeGameLocally).toHaveBeenCalledTimes(1);
      expect(view.result.current.gameSaveStatus).toBe(sync ? 'saved' : 'saved-local');
    }
  );

  it('does not upload a retained account game that finished while the page was closed', async () => {
    const board = fixture();
    const useRecording = (engine: ClientSandboxEngine | null) =>
      useSandboxPersistence({
        engine,
        accountId: 'owner',
        numPlayers: 2,
        playerTypes: ['human', 'human'],
      });
    const first = renderHook(useRecording, { initialProps: board.engine });
    board.advance();
    act(() => first.result.current.setAutoSaveGames(false));
    first.unmount();
    board.finish();

    const view = renderHook(useRecording, { initialProps: null as ClientSandboxEngine | null });
    await act(async () => view.rerender(board.engine));
    expect(view.result.current.autoSaveGames).toBe(false);
    expect(mockUpload).not.toHaveBeenCalled();
    expect(storeGameLocally).not.toHaveBeenCalled();
    await act(async () => view.result.current.setAutoSaveGames(true));
    expect(mockUpload).toHaveBeenCalledTimes(1);
    expect(view.result.current.gameSaveStatus).toBe('saved');
  });

  it('keeps OFF when leaving the board in the same update', async () => {
    const board = fixture();
    const first = board.mount(false);
    act(() => {
      first.result.current.setAutoSaveGames(false);
      first.unmount();
    });

    const returned = board.mount(false);
    board.finish();
    await act(async () => returned.rerender());
    expect(storeGameLocally).not.toHaveBeenCalled();
    expect(returned.result.current.autoSaveGames).toBe(false);
  });

  it.each([true, false])('respects OFF on route return before move one (sync %s)', async (sync) => {
    const board = fixture();
    const first = board.mount(sync);
    act(() => first.result.current.setAutoSaveGames(false));
    expect(first.result.current.autoSaveGames).toBe(false);
    first.unmount();

    const returned = board.mount(sync);
    board.finish();
    await act(async () => returned.rerender());
    expect(mockUpload).not.toHaveBeenCalled();
    expect(storeGameLocally).not.toHaveBeenCalled();
    expect(returned.result.current.autoSaveGames).toBe(false);
    expect(returned.result.current.gameSaveStatus).toBe('idle');
  });

  it('keeps opt-outs isolated even when two engines have the same opening ID', () => {
    const first = fixture().mount(true);
    act(() => first.result.current.setAutoSaveGames(false));
    first.unmount();
    expect(fixture().mount(true).result.current.autoSaveGames).toBe(true);
    expect(fixture().mount(true, false).result.current.autoSaveGames).toBe(false);
  });

  it('honors re-enabling and keeps explicit retry after a failed recording', async () => {
    const board = fixture();
    const first = board.mount(false);
    act(() => first.result.current.setAutoSaveGames(false));
    act(() => first.result.current.setAutoSaveGames(true));
    first.unmount();
    const returned = board.mount(false);
    expect(returned.result.current.autoSaveGames).toBe(true);
    jest.mocked(storeGameLocally).mockResolvedValueOnce({ success: false, id: '' });
    board.finish();
    await act(async () => returned.rerender());
    expect(returned.result.current.gameSaveStatus).toBe('error');
    act(() => returned.result.current.setAutoSaveGames(false));
    await act(async () => returned.result.current.setAutoSaveGames(true));
    expect(returned.result.current.gameSaveStatus).toBe('saved-local');
    expect(storeGameLocally).toHaveBeenCalledTimes(2);
    expect(mockUpload).not.toHaveBeenCalled();
  });
});
