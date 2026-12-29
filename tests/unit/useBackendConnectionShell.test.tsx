/**
 * Unit tests for useBackendConnectionShell.
 *
 * Only useGameConnection is mocked (it returns a literal object the test
 * controls, so no socket is ever opened). The shell hook itself is real.
 *
 * NOTE(owner): useGameConnection wraps the context's connectToGame and
 * disconnect in useCallback keyed on the context functions
 * (src/client/hooks/useGameConnection.ts:173-182). In the context,
 * disconnect is a useCallback with an empty dependency array
 * (src/client/contexts/GameContext.tsx:478-503), and connectToGame depends on
 * [disconnect, getConnection] (GameContext.tsx:533). The tests below show that
 * a new function identity from useGameConnection makes the shell hook
 * disconnect and reconnect; whether getConnection is stable was not read, so
 * whether that happens in the running app is not established here.
 *
 * NOTE(owner): the hook calls `void connectToGame(routeGameId)` in the effect
 * (src/client/hooks/useBackendConnectionShell.ts:71) and in reconnect (:89)
 * and attaches no catch handler. A rejection is therefore not handled by the
 * hook; the test below attaches its own handler to the promise it hands in.
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import type { ConnectionStatus } from '../../src/client/contexts/GameContext';
import { useBackendConnectionShell } from '../../src/client/hooks/useBackendConnectionShell';

interface MockConnection {
  gameId: string | null;
  status: ConnectionStatus;
  isConnecting: boolean;
  error: string | null;
  lastHeartbeatAt: number | null;
  connectToGame: (id: string) => Promise<void>;
  disconnect: () => void;
}

let mockConnection: MockConnection;

jest.mock('../../src/client/hooks/useGameConnection', () => ({
  useGameConnection: () => mockConnection,
}));

let log: string[];
let connectToGame: jest.Mock<Promise<void>, [string]>;
let disconnect: jest.Mock<void, []>;

function makeFns() {
  const connect = jest.fn<Promise<void>, [string]>((id) => {
    log.push(`connect:${id}`);
    return Promise.resolve();
  });
  const disc = jest.fn<void, []>(() => {
    log.push('disconnect');
  });
  return { connect, disc };
}

beforeEach(() => {
  log = [];
  const { connect, disc } = makeFns();
  connectToGame = connect;
  disconnect = disc;
  mockConnection = {
    gameId: 'conn-game',
    status: 'reconnecting',
    isConnecting: true,
    error: 'boom',
    lastHeartbeatAt: 1234,
    connectToGame,
    disconnect,
  };
});

function mount(initial: string) {
  return renderHook(({ id }: { id: string }) => useBackendConnectionShell(id), {
    initialProps: { id: initial },
  });
}

describe('useBackendConnectionShell', () => {
  describe('mount with a game id', () => {
    it('connects once with exactly that id and does not disconnect', () => {
      mount('game-A');
      expect(connectToGame).toHaveBeenCalledTimes(1);
      expect(connectToGame).toHaveBeenCalledWith('game-A');
      expect(disconnect).not.toHaveBeenCalled();
    });

    it('passes connection fields through under the renamed keys', () => {
      const { result } = mount('game-A');
      expect(result.current).toEqual({
        routeGameId: 'game-A',
        gameId: 'conn-game',
        connectionStatus: 'reconnecting',
        isConnecting: true,
        error: 'boom',
        lastHeartbeatAt: 1234,
        reconnect: expect.any(Function),
      });
    });

    it('first board status distinguishes a connected transport from an established room', () => {
      mockConnection = {
        ...mockConnection,
        gameId: null,
        status: 'connected',
        isConnecting: false,
        error: null,
        lastHeartbeatAt: null,
      };
      const { result } = mount('game-A');
      expect(result.current.gameId).toBeNull();
      expect(result.current.connectionStatus).toBe('connected');
      expect(result.current.isConnecting).toBe(true);
      expect(result.current.error).toBeNull();
      expect(result.current.lastHeartbeatAt).toBeNull();
    });
  });

  describe('first board status', () => {
    beforeEach(() => {
      jest.useFakeTimers();
      mockConnection = {
        ...mockConnection,
        status: 'connected',
        gameId: null,
        error: null,
        isConnecting: false,
      };
    });
    afterEach(() => {
      jest.useRealTimers();
    });
    const tick = (ms: number) =>
      act(() => {
        jest.advanceTimersByTime(ms);
      });

    it('rearms each manual Retry even if the observed room and transport stay the same', () => {
      const { result } = mount('a');
      tick(10_000);
      for (let retry = 1; retry <= 2; retry++) {
        expect(result.current.isConnecting).toBe(false);
        act(() => result.current.reconnect());
        tick(9_999);
        expect(result.current.isConnecting).toBe(true);
        tick(1);
        expect(result.current.isConnecting).toBe(false);
        expect(connectToGame).toHaveBeenCalledTimes(1 + retry);
        expect(jest.getTimerCount()).toBe(0);
      }
    });

    it('cancels the wait on the first board and never auto-retries', () => {
      const { result, rerender } = mount('a');
      expect(result.current.isConnecting).toBe(true);
      tick(9000);
      mockConnection.gameId = 'a';
      rerender({ id: 'a' });
      expect(result.current.isConnecting).toBe(false);
      expect(jest.getTimerCount()).toBe(0);
      tick(10_000);
      expect(log).toEqual(['connect:a']);
    });

    it('gives the replacement room its own wait and clears on exit', () => {
      const { result, rerender, unmount } = mount('a');
      tick(9000);
      rerender({ id: 'b' });
      tick(1001);
      expect(result.current.isConnecting).toBe(true);
      expect(jest.getTimerCount()).toBe(1);
      unmount();
      expect(jest.getTimerCount()).toBe(0);
    });

    it('shows server failure immediately even on a connected socket', () => {
      const { result, rerender } = mount('a');
      mockConnection.error = 'Join rejected';
      rerender({ id: 'a' });
      expect(result.current.error).toBe('Join rejected');
      expect(result.current.isConnecting).toBe(false);
      expect(jest.getTimerCount()).toBe(0);
    });
  });

  describe('empty route id', () => {
    it('mount disconnects once and never connects', () => {
      mount('');
      expect(disconnect).toHaveBeenCalledTimes(1);
      expect(connectToGame).not.toHaveBeenCalled();
    });

    it('unmount does not disconnect a second time', () => {
      const { unmount } = mount('');
      unmount();
      expect(disconnect).toHaveBeenCalledTimes(1);
      expect(log).toEqual(['disconnect']);
    });

    it('echoes the empty id as routeGameId', () => {
      const { result } = mount('');
      expect(result.current.routeGameId).toBe('');
    });
  });

  describe('route id changes', () => {
    it('A to B disconnects (cleanup) and then connects B', () => {
      const { rerender } = mount('game-A');
      rerender({ id: 'game-B' });
      expect(log).toEqual(['connect:game-A', 'disconnect', 'connect:game-B']);
    });

    it('A to empty cleans up, then disconnects again, and connects nothing', () => {
      const { rerender } = mount('game-A');
      rerender({ id: '' });
      expect(log).toEqual(['connect:game-A', 'disconnect', 'disconnect']);
    });

    it('empty to A connects A without a cleanup disconnect', () => {
      const { rerender } = mount('');
      rerender({ id: 'game-A' });
      expect(log).toEqual(['disconnect', 'connect:game-A']);
    });

    it('routeGameId follows the argument after a change', () => {
      const { result, rerender } = mount('game-A');
      rerender({ id: 'game-B' });
      expect(result.current.routeGameId).toBe('game-B');
    });
  });

  describe('unmount', () => {
    it('with a game id disconnects once', () => {
      const { unmount } = mount('game-A');
      unmount();
      expect(disconnect).toHaveBeenCalledTimes(1);
      expect(log).toEqual(['connect:game-A', 'disconnect']);
    });
  });

  describe('re-render', () => {
    it('with the same id and function identities makes no further calls', () => {
      const { rerender } = mount('game-A');
      rerender({ id: 'game-A' });
      rerender({ id: 'game-A' });
      expect(log).toEqual(['connect:game-A']);
    });

    it('with a new connectToGame identity disconnects and connects again', () => {
      const { rerender } = mount('game-A');
      const next = jest.fn<Promise<void>, [string]>((id) => {
        log.push(`connect2:${id}`);
        return Promise.resolve();
      });
      mockConnection = { ...mockConnection, connectToGame: next };
      rerender({ id: 'game-A' });
      expect(log).toEqual(['connect:game-A', 'disconnect', 'connect2:game-A']);
    });

    it('with a new disconnect identity runs the old cleanup then connects again', () => {
      const { rerender, unmount } = mount('game-A');
      const next = jest.fn<void, []>(() => {
        log.push('disconnect2');
      });
      mockConnection = { ...mockConnection, disconnect: next };
      rerender({ id: 'game-A' });
      expect(log).toEqual(['connect:game-A', 'disconnect', 'connect:game-A']);
      unmount();
      expect(log).toEqual(['connect:game-A', 'disconnect', 'connect:game-A', 'disconnect2']);
    });
  });

  describe('join recovery', () => {
    it('releases the connected transport before retrying a room with no board', () => {
      mockConnection = {
        ...mockConnection,
        gameId: null,
        status: 'connected',
        isConnecting: false,
      };
      const { result } = mount('game-A');
      log.length = 0;
      result.current.reconnect();
      expect(log).toEqual(['disconnect', 'connect:game-A']);
    });
  });

  describe('reconnect', () => {
    it('connects again with the current id and does not disconnect', () => {
      const { result } = mount('game-A');
      log.length = 0;
      result.current.reconnect();
      expect(log).toEqual(['connect:game-A']);
      expect(connectToGame).toHaveBeenCalledTimes(2);
      expect(disconnect).not.toHaveBeenCalled();
    });

    it('uses the new id after a route change', () => {
      const { result, rerender } = mount('game-A');
      rerender({ id: 'game-B' });
      log.length = 0;
      result.current.reconnect();
      expect(log).toEqual(['connect:game-B']);
    });

    it('does nothing with an empty id', () => {
      const { result } = mount('');
      log.length = 0;
      result.current.reconnect();
      expect(log).toEqual([]);
    });

    it('is a new function on every render', () => {
      const { result, rerender } = mount('game-A');
      const first = result.current.reconnect;
      rerender({ id: 'game-A' });
      expect(result.current.reconnect).not.toBe(first);
    });
  });

  describe('rejected connectToGame', () => {
    it('does not throw, does not disconnect, and leaves the promise to the caller', async () => {
      const failure = new Error('connect failed');
      const rejected = Promise.reject(failure);
      // The hook attaches no handler (see NOTE above); attach ours so the
      // test process sees no unhandled rejection.
      const handled = rejected.catch((e: unknown) => e);
      connectToGame.mockImplementation((id) => {
        log.push(`connect:${id}`);
        return rejected;
      });
      const { result } = mount('game-A');
      expect(result.current.routeGameId).toBe('game-A');
      expect(log).toEqual(['connect:game-A']);
      await expect(handled).resolves.toBe(failure);
      expect(disconnect).not.toHaveBeenCalled();
    });

    it('reconnect with a rejected promise does not throw either', async () => {
      const { result } = mount('game-A');
      const failure = new Error('retry failed');
      const rejected = Promise.reject(failure);
      const handled = rejected.catch((e: unknown) => e);
      connectToGame.mockImplementation(() => rejected);
      expect(() => result.current.reconnect()).not.toThrow();
      await expect(handled).resolves.toBe(failure);
    });
  });
});
