import { act, renderHook } from '@testing-library/react';
import { useSandboxPersistence } from '../../../src/client/hooks/useSandboxPersistence';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { storeGameLocally } from '../../../src/client/services/LocalGameStorage';
import { createTestGameState } from '../../utils/fixtures';

const mockUpload = jest.fn();
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({ storeGame: mockUpload }),
}));
jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  storeGameLocally: jest.fn(),
  getPendingCount: jest.fn(async () => 0),
}));
jest.mock('../../../src/client/services/GameSyncService', () => ({
  GameSyncService: { start: jest.fn(), stop: jest.fn(), subscribe: () => jest.fn() },
}));
jest.mock('react-hot-toast', () => ({ success: jest.fn(), error: jest.fn() }));

function fixture() {
  const opening = createTestGameState();
  let finished = false;
  const engine = {
    getGameState: () => (finished ? { ...opening, gameStatus: 'completed', winner: 1 } : opening),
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
    mount,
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
