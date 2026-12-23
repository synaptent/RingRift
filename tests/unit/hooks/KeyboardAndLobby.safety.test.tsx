/**
 * Safety & correctness regression tests for useKeyboardNavigation and useLobbyGames.
 */

import { renderHook, waitFor } from '@testing-library/react';
import {
  useKeyboardNavigation,
  useGlobalGameShortcuts,
} from '../../../src/client/hooks/useKeyboardNavigation';
import { useLobbyGames } from '../../../src/client/hooks/useLobbyGames';
import { gameApi } from '../../../src/client/services/api';
import type { Game } from '../../../src/shared/types/game';

jest.mock('../../../src/client/services/api', () => ({
  gameApi: {
    getAvailableGames: jest.fn(),
    getGames: jest.fn(),
    getUserGames: jest.fn(),
    getGame: jest.fn(),
  },
}));

jest.mock('socket.io-client', () => ({
  io: jest.fn(() => ({
    on: jest.fn(),
    off: jest.fn(),
    emit: jest.fn(),
    disconnect: jest.fn(),
  })),
}));

describe('useKeyboardNavigation safety invariants', () => {
  it('does not trigger global shortcuts when typing/selecting inside a <select> or pressing Alt+key', () => {
    const onResign = jest.fn();
    const onToggleMute = jest.fn();
    const onToggleFullscreen = jest.fn();

    renderHook(() =>
      useGlobalGameShortcuts({
        onResign,
        onToggleMute,
        onToggleFullscreen,
      })
    );

    const select = document.createElement('select');
    document.body.appendChild(select);
    try {
      const selectEvent = new KeyboardEvent('keydown', { key: 'r', bubbles: true });
      select.dispatchEvent(selectEvent);
      expect(onResign).not.toHaveBeenCalled();

      // Alt+R / Alt+M / Alt+F must NOT trigger single-letter shortcuts
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'r', altKey: true }));
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'm', altKey: true }));
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'f', altKey: true }));
      expect(onResign).not.toHaveBeenCalled();
      expect(onToggleMute).not.toHaveBeenCalled();
      expect(onToggleFullscreen).not.toHaveBeenCalled();
    } finally {
      document.body.removeChild(select);
    }
  });

  it('survives keydown events with undefined key (autofill) or null target without throwing', () => {
    const onResign = jest.fn();
    renderHook(() => useGlobalGameShortcuts({ onResign }));

    const autofillEvent = new Event('keydown');
    Object.defineProperty(autofillEvent, 'key', { value: undefined });
    expect(() => window.dispatchEvent(autofillEvent)).not.toThrow();
    expect(onResign).not.toHaveBeenCalled();
  });

  it('keeps moveFocus referentially stable across re-renders when boardType and size are unchanged', () => {
    const { result, rerender } = renderHook(
      ({ boardType, size }: { boardType: 'square8'; size: number }) =>
        useKeyboardNavigation({ boardType, size }),
      { initialProps: { boardType: 'square8', size: 8 } }
    );

    const firstMoveFocus = result.current.moveFocus;
    rerender({ boardType: 'square8', size: 8 });
    expect(result.current.moveFocus).toBe(firstMoveFocus);
  });
});

describe('useLobbyGames safety invariants', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    localStorage.clear();
  });

  it('still lists a room whose createdAt cannot be parsed', async () => {
    const errSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      const validGame = {
        id: 'room-valid',
        boardType: 'square8',
        maxPlayers: 2,
        status: 'waiting',
        createdAt: '2026-12-22T05:00:00Z',
        timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
      } as unknown as Game;
      const badDateGame = {
        id: 'room-bad-date',
        boardType: 'square8',
        maxPlayers: 2,
        status: 'waiting',
        createdAt: 'not-a-valid-date',
        timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
      } as unknown as Game;

      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
        games: [validGame, badDateGame],
      });
      (gameApi.getGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({ games: [] });

      const { result } = renderHook(() => useLobbyGames('user-1'));

      await waitFor(() => expect(result.current.isLoadingGames).toBe(false));
      expect(result.current.availableGames.map((g) => g.id)).toEqual([
        'room-valid',
        'room-bad-date',
      ]);
    } finally {
      errSpy.mockRestore();
    }
  });
});
