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
  gameViewerSession: () => 1,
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

  it('ignores OS key-repeat for toggle/resign shortcuts while allowing repeat for Ctrl+Z undo/redo', () => {
    const onShowHelp = jest.fn();
    const onResign = jest.fn();
    const onToggleMute = jest.fn();
    const onToggleFullscreen = jest.fn();
    const onUndo = jest.fn();
    const onRedo = jest.fn();

    renderHook(() =>
      useGlobalGameShortcuts({
        onShowHelp,
        onResign,
        onToggleMute,
        onToggleFullscreen,
        onUndo,
        onRedo,
      })
    );

    for (const key of ['?', 'r', 'm', 'f']) {
      const initial = new KeyboardEvent('keydown', { key, repeat: false, cancelable: true });
      const repeated = new KeyboardEvent('keydown', { key, repeat: true, cancelable: true });
      window.dispatchEvent(initial);
      window.dispatchEvent(repeated);
      expect(initial.defaultPrevented).toBe(true);
      expect(repeated.defaultPrevented).toBe(true);
    }

    expect(onShowHelp).toHaveBeenCalledTimes(1);
    expect(onResign).toHaveBeenCalledTimes(1);
    expect(onToggleMute).toHaveBeenCalledTimes(1);
    expect(onToggleFullscreen).toHaveBeenCalledTimes(1);

    // Negative control: holding Ctrl+Z / Ctrl+Shift+Z still repeats undo/redo
    window.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, repeat: false, cancelable: true })
    );
    window.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, repeat: true, cancelable: true })
    );
    window.dispatchEvent(
      new KeyboardEvent('keydown', {
        key: 'z',
        ctrlKey: true,
        shiftKey: true,
        repeat: false,
        cancelable: true,
      })
    );
    window.dispatchEvent(
      new KeyboardEvent('keydown', {
        key: 'z',
        ctrlKey: true,
        shiftKey: true,
        repeat: true,
        cancelable: true,
      })
    );

    expect(onUndo).toHaveBeenCalledTimes(2);
    expect(onRedo).toHaveBeenCalledTimes(2);
  });

  it('does not call preventDefault for shortcuts without a registered handler', () => {
    const onShowHelp = jest.fn();
    renderHook(() => useGlobalGameShortcuts({ onShowHelp }));

    const unhandledEvents = [
      new KeyboardEvent('keydown', { key: 'r', cancelable: true }),
      new KeyboardEvent('keydown', { key: 'm', cancelable: true }),
      new KeyboardEvent('keydown', { key: 'f', cancelable: true }),
      new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, cancelable: true }),
      new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, shiftKey: true, cancelable: true }),
    ];

    for (const event of unhandledEvents) {
      window.dispatchEvent(event);
      expect(event.defaultPrevented).toBe(false);
    }

    // Negative control: registered shortcut still calls preventDefault and invokes handler
    const helpEvent = new KeyboardEvent('keydown', { key: '?', cancelable: true });
    window.dispatchEvent(helpEvent);
    expect(helpEvent.defaultPrevented).toBe(true);
    expect(onShowHelp).toHaveBeenCalledTimes(1);
  });

  it('ignores Ctrl+Alt+Z / Cmd+Alt+Z, IME composition, and contenteditable descendants', () => {
    const onResign = jest.fn();
    const onToggleMute = jest.fn();
    const onUndo = jest.fn();
    const onRedo = jest.fn();

    renderHook(() =>
      useGlobalGameShortcuts({
        onResign,
        onToggleMute,
        onUndo,
        onRedo,
      })
    );

    const altUndoEvents = [
      new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, altKey: true, cancelable: true }),
      new KeyboardEvent('keydown', { key: 'z', metaKey: true, altKey: true, cancelable: true }),
      new KeyboardEvent('keydown', {
        key: 'z',
        ctrlKey: true,
        altKey: true,
        shiftKey: true,
        cancelable: true,
      }),
    ];
    for (const event of altUndoEvents) {
      window.dispatchEvent(event);
      expect(event.defaultPrevented).toBe(false);
    }

    const composingEvent = new KeyboardEvent('keydown', {
      key: 'r',
      isComposing: true,
      cancelable: true,
    });
    window.dispatchEvent(composingEvent);
    expect(composingEvent.defaultPrevented).toBe(false);

    const editableHost = document.createElement('div');
    editableHost.setAttribute('contenteditable', 'true');
    const nestedSpan = document.createElement('span');
    editableHost.appendChild(nestedSpan);
    document.body.appendChild(editableHost);
    try {
      const editableEvent = new KeyboardEvent('keydown', {
        key: 'm',
        bubbles: true,
        cancelable: true,
      });
      nestedSpan.dispatchEvent(editableEvent);
      expect(editableEvent.defaultPrevented).toBe(false);
    } finally {
      document.body.removeChild(editableHost);
    }

    expect(onResign).not.toHaveBeenCalled();
    expect(onToggleMute).not.toHaveBeenCalled();
    expect(onUndo).not.toHaveBeenCalled();
    expect(onRedo).not.toHaveBeenCalled();
  });

  it('keeps a single window keydown listener across re-renders with inline shortcut objects and invokes the latest callback', () => {
    const addSpy = jest.spyOn(window, 'addEventListener');
    const removeSpy = jest.spyOn(window, 'removeEventListener');
    const firstMute = jest.fn();
    const latestMute = jest.fn();

    try {
      const { rerender, unmount } = renderHook(
        ({ onToggleMute }: { onToggleMute: () => void }) =>
          useGlobalGameShortcuts({ onToggleMute }),
        { initialProps: { onToggleMute: firstMute } }
      );

      rerender({ onToggleMute: latestMute });
      rerender({ onToggleMute: latestMute });

      const keydownAdds = addSpy.mock.calls.filter(([type]) => type === 'keydown').length;
      const keydownRemoves = removeSpy.mock.calls.filter(([type]) => type === 'keydown').length;
      expect(keydownAdds).toBe(1);
      expect(keydownRemoves).toBe(0);

      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'm', cancelable: true }));
      expect(firstMute).not.toHaveBeenCalled();
      expect(latestMute).toHaveBeenCalledTimes(1);

      unmount();
      const finalRemoves = removeSpy.mock.calls.filter(([type]) => type === 'keydown').length;
      expect(finalRemoves).toBe(1);
    } finally {
      addSpy.mockRestore();
      removeSpy.mockRestore();
    }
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
