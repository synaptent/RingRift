/**
 * Unit tests for useMatchmaking hook
 *
 * Tests matchmaking queue state management including:
 * - Joining and leaving the queue
 * - State management
 * - Clear error functionality
 */

import { renderHook, act } from '@testing-library/react';
import { useMatchmaking } from '@/client/hooks/useMatchmaking';
import type { MatchmakingPreferences } from '@/shared/types/websocket';

let mockViewer: string | null;
jest.mock('@/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: mockViewer ? { id: mockViewer } : null }),
}));

// Mock react-router-dom
const currentGame = 'cm12345678901234567890123';
const previousGame = 'c987654321098765432109876';
const legacyGame = 'ee4e15f1-8209-47ec-8484-5ccc33db7150';
const mockNavigate = jest.fn();
jest.mock('react-router-dom', () => ({
  useNavigate: () => mockNavigate,
}));

// Track registered event handlers
const eventHandlers: Record<string, Function> = {};

// Mock socket.io-client
const mockSocket = {
  connected: true,
  on: jest.fn((event: string, handler: Function) => {
    eventHandlers[event] = handler;
    return mockSocket;
  }),
  off: jest.fn(),
  emit: jest.fn(),
  disconnect: jest.fn(),
};

jest.mock('socket.io-client', () => ({
  io: jest.fn(() => mockSocket),
}));

// Mock envFlags
jest.mock('@/shared/utils/envFlags', () => ({
  readEnv: jest.fn(() => null),
}));

describe('useMatchmaking', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockViewer = 'first';
    mockSocket.connected = true;
    Object.keys(eventHandlers).forEach((key) => delete eventHandlers[key]);
    localStorage.clear();
  });

  const createPreferences = (
    overrides?: Partial<MatchmakingPreferences>
  ): MatchmakingPreferences => ({
    boardType: 'square8',
    timeControl: { min: 300, max: 600 },
    ratingRange: { min: 1000, max: 1200 },
    ...overrides,
  });

  describe('initial state', () => {
    it('should start with default state', () => {
      const { result } = renderHook(() => useMatchmaking());

      expect(result.current.inQueue).toBe(false);
      expect(result.current.estimatedWaitTime).toBeNull();
      expect(result.current.queuePosition).toBeNull();
      expect(result.current.searchCriteria).toBeNull();
      expect(result.current.matchFound).toBe(false);
      expect(result.current.matchedGameId).toBeNull();
      expect(result.current.error).toBeNull();
    });
  });

  describe('joinQueue', () => {
    it('should emit matchmaking:join event when joining queue', () => {
      const { result } = renderHook(() => useMatchmaking());
      const preferences = createPreferences();

      act(() => {
        result.current.joinQueue(preferences);
      });

      expect(mockSocket.emit).toHaveBeenCalledWith('matchmaking:join', { preferences });
    });

    it('should set isConnecting to true when joining', () => {
      const { result } = renderHook(() => useMatchmaking());

      act(() => {
        result.current.joinQueue(createPreferences());
      });

      expect(result.current.isConnecting).toBe(true);
    });

    it('should clear previous match state when joining', () => {
      const { result } = renderHook(() => useMatchmaking());

      act(() => {
        result.current.joinQueue(createPreferences());
      });

      expect(result.current.matchFound).toBe(false);
      expect(result.current.matchedGameId).toBeNull();
    });
  });

  describe('leaveQueue', () => {
    it('should emit matchmaking:leave event when leaving queue after joining', () => {
      const { result } = renderHook(() => useMatchmaking());

      // First join to create socket
      act(() => {
        result.current.joinQueue(createPreferences());
      });

      // Then leave
      act(() => {
        result.current.leaveQueue();
      });

      expect(mockSocket.emit).toHaveBeenCalledWith('matchmaking:leave');
    });

    it('should reset queue state when leaving', () => {
      const { result } = renderHook(() => useMatchmaking());

      act(() => {
        result.current.leaveQueue();
      });

      expect(result.current.inQueue).toBe(false);
      expect(result.current.estimatedWaitTime).toBeNull();
      expect(result.current.queuePosition).toBeNull();
      expect(result.current.searchCriteria).toBeNull();
    });
  });

  describe('clearError', () => {
    it('should clear error state', () => {
      const { result } = renderHook(() => useMatchmaking());

      // Join to trigger socket creation and register handlers
      act(() => {
        result.current.joinQueue(createPreferences());
      });

      // Simulate an error via the registered handler
      act(() => {
        eventHandlers['error']?.({ event: 'matchmaking:join', message: 'Test error' });
      });

      expect(result.current.error).toBe('Test error');

      // Clear the error
      act(() => {
        result.current.clearError();
      });

      expect(result.current.error).toBeNull();
    });
  });

  describe('startup failure', () => {
    it.each(['storage', 'connection', 'subscription', 'send'])(
      'recovers from a failed %s and waits for an explicit retry',
      (step) => {
        const io = jest.requireMock<{ io: jest.Mock }>('socket.io-client').io;
        const { result } = renderHook(() => useMatchmaking());
        const fail = () => {
          throw new Error('private error details');
        };
        const storage = jest.spyOn(Storage.prototype, 'getItem');
        try {
          if (step === 'storage') storage.mockImplementationOnce(fail);
          if (step === 'connection') io.mockImplementationOnce(fail);
          if (step === 'subscription') mockSocket.on.mockImplementationOnce(fail);
          if (step === 'send') mockSocket.emit.mockImplementationOnce(fail);
          act(() => {
            expect(() => result.current.joinQueue(createPreferences())).not.toThrow();
          });
        } finally {
          storage.mockRestore();
        }
        expect(result.current).toMatchObject({
          isConnecting: false,
          inQueue: false,
          matchFound: false,
          matchedGameId: null,
          searchCriteria: null,
          queuePosition: null,
          estimatedWaitTime: null,
        });
        expect(result.current.error).toMatch(/try again/i);
        expect(result.current.error).not.toMatch(/private error details/);
        expect(io).toHaveBeenCalledTimes(step === 'storage' ? 0 : 1);
        expect(mockSocket.disconnect).toHaveBeenCalledTimes(
          step === 'send' || step === 'subscription' ? 1 : 0
        );
        if (step === 'send') {
          act(() => eventHandlers['match-found']({ gameId: previousGame }));
          expect(mockNavigate).not.toHaveBeenCalled();
        }
        mockSocket.emit.mockClear();
        const retry = createPreferences({ boardType: 'hex8' });
        act(() => result.current.joinQueue(retry));
        expect(result.current.isConnecting).toBe(true);
        expect(result.current.error).toBeNull();
        expect(mockSocket.emit).toHaveBeenCalledTimes(1);
        expect(mockSocket.emit).toHaveBeenCalledWith('matchmaking:join', { preferences: retry });
        act(() => eventHandlers['match-found']({ gameId: currentGame }));
        expect(mockNavigate).toHaveBeenCalledWith(`/game/${currentGame}`);
      }
    );
  });

  describe('viewer changes', () => {
    it.each(['second', null])('retires an active search before showing it to %s', (viewer) => {
      localStorage.setItem('token', 'first-session');
      const renders: Array<boolean> = [];
      const { result, rerender } = renderHook(() => {
        const queue = useMatchmaking();
        renders.push(queue.inQueue);
        return queue;
      });
      act(() => result.current.joinQueue(createPreferences()));
      act(() =>
        eventHandlers['matchmaking-status']({
          inQueue: true,
          queuePosition: 4,
          estimatedWaitTime: 100,
          searchCriteria: createPreferences(),
        })
      );
      expect(result.current.inQueue).toBe(true);
      renders.length = 0;
      mockViewer = viewer;
      if (viewer) localStorage.setItem('token', 'other-session');
      else localStorage.removeItem('token');
      rerender();
      act(() => {
        eventHandlers['matchmaking-status']({ inQueue: true, queuePosition: 1 });
        eventHandlers['match-found']({ gameId: previousGame });
      });
      expect(mockNavigate).not.toHaveBeenCalled();
      expect(renders).not.toContain(true);
      expect(result.current).toMatchObject({
        matchFound: false,
        matchedGameId: null,
        inQueue: false,
        isConnecting: false,
        queuePosition: null,
        estimatedWaitTime: null,
        searchCriteria: null,
        error: null,
      });
      expect(mockSocket.emit).toHaveBeenCalledWith('matchmaking:leave');
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
    });

    it('prevents old actions and handshake callbacks from controlling a new session for the same account', () => {
      mockSocket.connected = false;
      const { result, rerender } = renderHook(() => useMatchmaking());
      const old = result.current;
      act(() => old.joinQueue(createPreferences()));
      const late = { ...eventHandlers };
      mockViewer = 'second';
      rerender();
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
      expect(mockSocket.emit).not.toHaveBeenCalledWith('matchmaking:leave');
      mockViewer = 'first';
      rerender();
      act(() => old.joinQueue(createPreferences()));
      expect(result.current.isConnecting).toBe(false);
      act(() => result.current.joinQueue(createPreferences()));
      act(() => {
        old.leaveQueue();
        late['match-found']({ gameId: previousGame });
        late.connect_error(new Error('stale'));
      });
      expect(result.current.isConnecting).toBe(true);
      expect(mockNavigate).not.toHaveBeenCalled();
      act(() => eventHandlers.connect_error(new Error('new')));
      act(() => old.clearError());
      expect(result.current.error).toContain('new');
    });

    it('keeps a refreshed viewer, clears a finished match on switch and ignores callbacks after unmount', () => {
      localStorage.setItem('token', 'initial');
      const { result, rerender, unmount } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      localStorage.setItem('token', 'refreshed');
      rerender();
      expect(mockSocket.disconnect).not.toHaveBeenCalled();
      act(() => eventHandlers['match-found']({ gameId: currentGame }));
      expect(mockNavigate).toHaveBeenCalledWith(`/game/${currentGame}`);
      mockViewer = 'second';
      rerender();
      expect(result.current.matchFound).toBe(false);
      expect(result.current.matchedGameId).toBeNull();
      const stale = result.current;
      unmount();
      act(() => stale.joinQueue(createPreferences()));
      expect(jest.requireMock('socket.io-client').io).toHaveBeenCalledTimes(1);
    });
  });

  describe('socket event handling', () => {
    it('authenticates with the signed-in session and stays connected on a queue update until unmount', () => {
      localStorage.setItem('token', 'signed-in-session');
      const { result, unmount } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      expect(jest.requireMock('socket.io-client').io).toHaveBeenCalledWith(
        expect.any(String),
        expect.objectContaining({ auth: { token: 'signed-in-session' } })
      );
      act(() =>
        eventHandlers['matchmaking-status']({
          inQueue: true,
          queuePosition: 1,
          estimatedWaitTime: 20000,
          searchCriteria: createPreferences(),
        })
      );
      expect(mockSocket.disconnect).not.toHaveBeenCalled();
      expect(result.current.isConnecting).toBe(false);
      unmount();
      expect(mockSocket.emit).toHaveBeenCalledWith('matchmaking:leave');
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
    });
    it('keeps a connected search through repeated status and tears it down once after match', () => {
      const { result, unmount } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      act(() => eventHandlers['matchmaking-status']({ inQueue: true, queuePosition: 2 }));
      act(() => eventHandlers['matchmaking-status']({ inQueue: true, queuePosition: 1 }));
      expect(mockSocket.disconnect).not.toHaveBeenCalled();
      act(() => eventHandlers['match-found']({ gameId: currentGame }));
      unmount();
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
      expect(mockSocket.emit).not.toHaveBeenCalledWith('matchmaking:leave');
    });
    it('drops stale status and late match notices after leaving before connection', () => {
      mockSocket.connected = false;
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      const staleStatus = eventHandlers['matchmaking-status'];
      const staleFound = eventHandlers['match-found'];
      act(() => result.current.leaveQueue());
      act(() => {
        staleStatus({ inQueue: true });
        staleFound({ gameId: previousGame });
      });
      expect(result.current.isConnecting).toBe(false);
      expect(result.current.inQueue).toBe(false);
      expect(result.current.matchFound).toBe(false);
      expect(mockNavigate).not.toHaveBeenCalled();
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
    });
    it('does not submit duplicate requests while joining or navigate twice for one match', () => {
      const { result } = renderHook(() => useMatchmaking());
      act(() => {
        result.current.joinQueue(createPreferences());
        result.current.joinQueue(createPreferences());
      });
      expect(mockSocket.emit).toHaveBeenCalledTimes(1);
      act(() => {
        eventHandlers['match-found']({ gameId: currentGame });
        eventHandlers['match-found']({ gameId: currentGame });
      });
      expect(mockNavigate).toHaveBeenCalledTimes(1);
    });

    it('should update state when matchmaking-status event is received', () => {
      const { result } = renderHook(() => useMatchmaking());

      // Join to trigger socket creation
      act(() => {
        result.current.joinQueue(createPreferences());
      });

      // Simulate status update
      act(() => {
        eventHandlers['matchmaking-status']?.({
          inQueue: true,
          estimatedWaitTime: 30000,
          queuePosition: 5,
          searchCriteria: createPreferences(),
        });
      });

      expect(result.current.inQueue).toBe(true);
      expect(result.current.estimatedWaitTime).toBe(30000);
      expect(result.current.queuePosition).toBe(5);
    });

    it.each([
      undefined,
      null,
      {},
      { gameId: 42 },
      { gameId: '' },
      { gameId: 'not-a-game' },
      { gameId: '../profile' },
    ])('recovers from a match with an unusable destination %j', (payload) => {
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      act(() =>
        eventHandlers['matchmaking-status']({
          inQueue: true,
          estimatedWaitTime: 500,
          queuePosition: 2,
          searchCriteria: createPreferences(),
        })
      );
      const found = eventHandlers['match-found'];
      act(() => found(payload));
      expect(mockNavigate).not.toHaveBeenCalled();
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
      expect(result.current).toMatchObject({
        error: expect.stringMatching(/check your games/i),
        inQueue: false,
        isConnecting: false,
        matchFound: false,
        queuePosition: null,
        estimatedWaitTime: null,
        searchCriteria: null,
        matchedGameId: null,
      });

      act(() => result.current.joinQueue(createPreferences()));
      act(() => found({ gameId: previousGame }));
      expect(mockNavigate).not.toHaveBeenCalled();
      act(() => eventHandlers['match-found']({ gameId: currentGame }));
      expect(mockNavigate).toHaveBeenCalledWith(`/game/${currentGame}`);
    });

    it('should set matchFound and navigate on match-found event', () => {
      const { result } = renderHook(() => useMatchmaking(true));

      // Join to trigger socket creation
      act(() => {
        result.current.joinQueue(createPreferences());
      });

      // Simulate match found
      act(() => {
        eventHandlers['match-found']?.({ gameId: legacyGame });
      });

      expect(result.current.matchFound).toBe(true);
      expect(result.current.matchedGameId).toBe(legacyGame);
      expect(result.current.inQueue).toBe(false);
      expect(mockNavigate).toHaveBeenCalledWith(`/game/${legacyGame}`);
    });

    it('should not navigate when autoNavigate is false', () => {
      const { result } = renderHook(() => useMatchmaking(false));

      // Join to trigger socket creation
      act(() => {
        result.current.joinQueue(createPreferences());
      });

      // Simulate match found
      act(() => {
        eventHandlers['match-found']?.({ gameId: legacyGame });
      });

      expect(result.current.matchFound).toBe(true);
      expect(result.current.matchedGameId).toBe(legacyGame);
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it('stays busy between transport connection and the first queue status', () => {
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      expect(result.current.isConnecting).toBe(true);
      act(() => eventHandlers.connect?.());
      expect(result.current).toMatchObject({
        isConnecting: true,
        inQueue: false,
        matchFound: false,
      });
      act(() => result.current.joinQueue(createPreferences()));
      expect(mockSocket.emit).toHaveBeenCalledTimes(1);
      act(() => eventHandlers['matchmaking-status']({ inQueue: true, queuePosition: 2 }));
      expect(result.current).toMatchObject({ isConnecting: false, inQueue: true });
    });

    describe('search confirmation deadline', () => {
      beforeEach(() => {
        jest.useFakeTimers();
      });
      afterEach(() => {
        jest.useRealTimers();
      });

      it.each([true, false])(
        'releases a stalled request without rejoining (connected=%s)',
        (connected) => {
          mockSocket.connected = connected;
          const { result } = renderHook(() => useMatchmaking());
          act(() => result.current.joinQueue(createPreferences()));
          if (connected) act(() => eventHandlers.connect?.());
          const late = { ...eventHandlers };
          act(() => jest.advanceTimersByTime(29_999));
          expect(mockSocket.disconnect).not.toHaveBeenCalled();
          act(() => jest.advanceTimersByTime(1));
          expect(result.current).toMatchObject({
            isConnecting: false,
            inQueue: false,
            matchFound: false,
          });
          expect(result.current.error).toMatch(/confirm/i);
          expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
          expect(mockSocket.emit).toHaveBeenCalledTimes(connected ? 2 : 1);
          expect(mockSocket.emit).toHaveBeenNthCalledWith(1, 'matchmaking:join', {
            preferences: createPreferences(),
          });
          if (connected) expect(mockSocket.emit).toHaveBeenLastCalledWith('matchmaking:leave');
          act(() => result.current.joinQueue(createPreferences()));
          act(() => {
            late['matchmaking-status']({ inQueue: true });
            late['match-found']({ gameId: previousGame });
          });
          expect(result.current.isConnecting).toBe(true);
          expect(mockNavigate).not.toHaveBeenCalled();
          act(() => eventHandlers['match-found']({ gameId: currentGame }));
          expect(mockNavigate).toHaveBeenCalledWith(`/game/${currentGame}`);
          expect(jest.getTimerCount()).toBe(0);
        }
      );

      it('ignores a retired search after cancellation and an immediate fresh request', () => {
        const { result } = renderHook(() => useMatchmaking());
        act(() => result.current.joinQueue(createPreferences()));
        act(() => eventHandlers.connect?.());
        const late = { ...eventHandlers };
        act(() => result.current.leaveQueue());
        expect(mockSocket.emit).toHaveBeenCalledWith('matchmaking:leave');
        expect(jest.getTimerCount()).toBe(0);
        act(() => result.current.joinQueue(createPreferences()));
        act(() => late['match-found']({ gameId: previousGame }));
        expect(mockNavigate).not.toHaveBeenCalled();
        expect(result.current.isConnecting).toBe(true);
      });

      it('never times out a confirmed ticket awaiting an opponent', () => {
        const { result } = renderHook(() => useMatchmaking());
        act(() => result.current.joinQueue(createPreferences()));
        act(() => eventHandlers['matchmaking-status']({ inQueue: true, queuePosition: 1 }));
        expect(jest.getTimerCount()).toBe(0);
        act(() => jest.advanceTimersByTime(60_000));
        expect(result.current.inQueue).toBe(true);
        expect(mockSocket.disconnect).not.toHaveBeenCalled();
      });
    });

    it('should set error on connect_error event', () => {
      const { result } = renderHook(() => useMatchmaking());

      // Join to trigger socket creation
      act(() => {
        result.current.joinQueue(createPreferences());
      });

      // Simulate connect error
      act(() => {
        eventHandlers['connect_error']?.({ message: 'Connection failed' });
      });

      expect(result.current.error).toBe('Connection error: Connection failed');
      expect(result.current.isConnecting).toBe(false);
    });
  });
});
