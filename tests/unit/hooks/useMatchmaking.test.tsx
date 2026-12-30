/**
 * Unit tests for useMatchmaking hook
 *
 * Tests matchmaking queue state management including:
 * - Joining and leaving the queue
 * - State management
 * - Clear error functionality
 */

import { renderHook, act, render, screen, fireEvent } from '@testing-library/react';
import { InlineAlert } from '@/client/components/ui/InlineAlert';
import { QueueStatus } from '@/client/components/QueueStatus';
import { useMatchmaking } from '@/client/hooks/useMatchmaking';
import type { MatchmakingPreferences } from '@/shared/types/websocket';

const accessToken = (userId: string, sequence = 1) =>
  'test.' + btoa(JSON.stringify({ userId, sequence })) + '.signature';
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
type Handler = (payload?: unknown) => void;
const eventHandlers: Record<string, Handler> = {};

// Mock socket.io-client
const mockSocket = {
  connected: true,
  on: jest.fn(function (this: unknown, event: string, handler: Handler) {
    eventHandlers[event] = handler;
    return this;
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
    localStorage.setItem('token', accessToken('first'));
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

    it.each(['leave', 'disconnect'])(
      'reports failed cleanup during %s and allows an explicit fresh search',
      (step) => {
        const { result } = renderHook(() => useMatchmaking());
        act(() => result.current.joinQueue(createPreferences()));
        act(() => eventHandlers['matchmaking-status']({ inQueue: true, queuePosition: 2 }));
        const late = eventHandlers['match-found'];
        const fail = step === 'leave' ? mockSocket.emit : mockSocket.disconnect;
        fail.mockImplementationOnce(() => {
          throw new Error('transport');
        });

        act(() => result.current.leaveQueue());
        expect(mockSocket.emit).toHaveBeenLastCalledWith('matchmaking:leave');
        expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
        expect(result.current).toMatchObject({
          inQueue: false,
          isConnecting: false,
          queuePosition: null,
          error: expect.stringMatching(/check your games/i),
        });
        expect(mockSocket.emit).toHaveBeenCalledTimes(2);

        act(() => result.current.joinQueue(createPreferences()));
        act(() => late({ gameId: previousGame }));
        expect(mockNavigate).not.toHaveBeenCalled();
        expect(result.current).toMatchObject({ isConnecting: true, error: null });
        expect(mockSocket.emit).toHaveBeenCalledTimes(3);
      }
    );

    it('still disconnects on unmount when the transport cannot send leave', () => {
      const { result, unmount } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      mockSocket.emit.mockImplementationOnce(() => {
        throw new Error('transport');
      });
      unmount();
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
    });

    it('opens a confirmed match even when disconnect throws', () => {
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      mockSocket.disconnect.mockImplementationOnce(() => {
        throw new Error('transport');
      });
      act(() => eventHandlers['match-found']({ gameId: previousGame }));
      expect(mockNavigate).toHaveBeenCalledWith('/game/' + previousGame);
      expect(result.current).toMatchObject({ matchFound: true, isConnecting: false, error: null });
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

  describe('shared sign-in before the storage event reaches React', () => {
    it.each([accessToken('second'), 'invalid', null])(
      'does not open a socket with a different or absent sign-in (%#)',
      (token) => {
        const { result } = renderHook(() => useMatchmaking());
        if (token) localStorage.setItem('token', token);
        else localStorage.removeItem('token');
        act(() => result.current.joinQueue(createPreferences()));
        expect(jest.requireMock('socket.io-client').io).not.toHaveBeenCalled();
        expect(result.current.isConnecting).toBe(false);
        expect(result.current.error).toMatch(/sign-in/i);
        localStorage.setItem('token', accessToken('first', 2));
        act(() => result.current.joinQueue(createPreferences()));
        expect(mockSocket.emit).toHaveBeenCalledTimes(1);
      }
    );

    it('does not buffer a rated join while another tab changes the handshake owner', () => {
      mockSocket.connected = false;
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      expect(mockSocket.emit).not.toHaveBeenCalled();
      localStorage.setItem('token', accessToken('second'));
      mockSocket.connected = true;
      act(() => eventHandlers.connect?.());
      expect(mockSocket.emit).not.toHaveBeenCalled();
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
      expect(result.current.isConnecting).toBe(false);
      expect(result.current.error).toMatch(/sign-in/i);
    });

    it('ignores unsolicited notices before the search has been submitted', () => {
      mockSocket.connected = false;
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      act(() => {
        eventHandlers['matchmaking-status']({ inQueue: true });
        eventHandlers['match-found']({ gameId: previousGame });
      });
      expect(result.current).toMatchObject({
        inQueue: false,
        isConnecting: true,
        matchedGameId: null,
      });
      expect(mockNavigate).not.toHaveBeenCalled();
      mockSocket.connected = true;
      act(() => eventHandlers.connect?.());
      expect(mockSocket.emit).toHaveBeenCalledTimes(1);
    });

    it('allows one send on connection after a same-account token rotation', () => {
      mockSocket.connected = false;
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      expect(mockSocket.emit).not.toHaveBeenCalled();
      localStorage.setItem('token', accessToken('first', 2));
      mockSocket.connected = true;
      act(() => {
        eventHandlers.connect?.();
        eventHandlers.connect?.();
      });
      expect(mockSocket.emit).toHaveBeenCalledTimes(1);
      expect(mockSocket.emit).toHaveBeenCalledWith('matchmaking:join', {
        preferences: createPreferences(),
      });
      act(() => eventHandlers['match-found']({ gameId: currentGame }));
      expect(mockNavigate).toHaveBeenCalledWith('/game/' + currentGame);
    });

    it('recovers if sending fails on the delayed connect callback', () => {
      mockSocket.connected = false;
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      expect(mockSocket.emit).not.toHaveBeenCalled();
      mockSocket.connected = true;
      mockSocket.emit.mockImplementationOnce(() => {
        throw new Error('transport');
      });
      act(() => eventHandlers.connect?.());
      expect(result.current.isConnecting).toBe(false);
      expect(result.current.error).toMatch(/try again/i);
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
    });

    it('cannot send a late join after a cancellation', () => {
      mockSocket.connected = false;
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      act(() => result.current.leaveQueue());
      mockSocket.connected = true;
      act(() => eventHandlers.connect?.());
      expect(mockSocket.emit).not.toHaveBeenCalled();
    });

    it('cancels only the submitted ticket after an account switch and ignores its late match', () => {
      const { result } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      act(() => eventHandlers['matchmaking-status']({ inQueue: true, queuePosition: 1 }));
      localStorage.setItem('token', accessToken('second'));
      act(() => result.current.leaveQueue());
      act(() => {
        eventHandlers['matchmaking-status']({ inQueue: true });
        eventHandlers['match-found']({ gameId: previousGame });
      });
      expect(mockSocket.emit).toHaveBeenCalledTimes(2);
      expect(mockSocket.emit).toHaveBeenLastCalledWith('matchmaking:leave');
      expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
      expect(result.current.inQueue).toBe(false);
      expect(result.current.matchedGameId).toBeNull();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it.each(['matchmaking-status', 'match-found', 'error', 'connect_error'])(
      'discards %s before exposing the former account’s queue or game',
      (event) => {
        const { result } = renderHook(() => useMatchmaking());
        act(() => result.current.joinQueue(createPreferences()));
        localStorage.removeItem('token');
        act(() =>
          eventHandlers[event]({
            inQueue: true,
            queuePosition: 1,
            gameId: previousGame,
            event: 'matchmaking:join',
            message: 'Former viewer',
          })
        );
        expect(result.current).toMatchObject({
          isConnecting: false,
          inQueue: false,
          queuePosition: null,
          matchFound: false,
          matchedGameId: null,
        });
        expect(result.current.error).toMatch(/sign-in/i);
        expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
        localStorage.setItem('token', accessToken('first', 2));
        act(() => eventHandlers['match-found']({ gameId: previousGame }));
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );
  });

  describe('viewer changes', () => {
    it.each(['second', null])('retires an active search before showing it to %s', (viewer) => {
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
      if (viewer) localStorage.setItem('token', accessToken('second'));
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
      localStorage.setItem('token', accessToken('first', 1));
      const { result, rerender, unmount } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      localStorage.setItem('token', accessToken('first', 2));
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
      localStorage.setItem('token', accessToken('first', 3));
      const { result, unmount } = renderHook(() => useMatchmaking());
      act(() => result.current.joinQueue(createPreferences()));
      expect(jest.requireMock('socket.io-client').io).toHaveBeenCalledWith(
        expect.any(String),
        expect.objectContaining({ auth: { token: accessToken('first', 3) } })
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

      function Search() {
        const { error, joinQueue, isConnecting, inQueue } = useMatchmaking();
        return (
          <>
            {error && <InlineAlert variant="error">{error}</InlineAlert>}
            <button
              disabled={isConnecting || inQueue}
              onClick={() => joinQueue(createPreferences())}
            >
              Find Match
            </button>
          </>
        );
      }

      it.each([
        ['error', { event: 'matchmaking:join', message: 'Please wait.' }, 'Please wait.'],
        [
          'error',
          { event: 'matchmaking:leave', message: 'Check your queue.' },
          'Check your queue.',
        ],
        ['connect_error', new Error('Offline'), 'Connection error: Offline'],
      ] as const)('keeps the message from %s %j', (event, payload, text) => {
        render(<Search />);
        fireEvent.click(screen.getByRole('button'));
        act(() => eventHandlers[event](payload));
        expect(screen.getByRole('alert').textContent).toBe(text);
      });

      const invalid = [undefined, null, '', '   ', 7, { internal: 'details' }, ['details']];
      it.each(invalid.map((message) => ({ message })))(
        'offers an explicit retry after a queue failure with message $message',
        ({ message }) => {
          const io = jest.requireMock<{ io: jest.Mock }>('socket.io-client').io;
          const { unmount } = render(<Search />);
          const button = screen.getByRole('button', { name: 'Find Match' });
          fireEvent.click(button);
          const old = { ...eventHandlers };
          act(() => old.error({ event: 'matchmaking:join', message }));
          expect(screen.getByRole('alert').textContent).toBe(
            'Could not confirm matchmaking. Check your games before searching again.'
          );
          expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
          expect(jest.getTimerCount()).toBe(0);
          expect(io).toHaveBeenCalledTimes(1);
          expect(mockSocket.emit).toHaveBeenCalledTimes(1);
          fireEvent.click(button);
          act(() => {
            old.error({ event: 'matchmaking:leave', message: 'Old search' });
            old.connect_error(new Error('Old connection'));
            old.error(null);
            old.connect_error();
          });
          expect(button.hasAttribute('disabled')).toBe(true);
          expect(screen.queryByRole('alert')).toBeNull();
          expect(io).toHaveBeenCalledTimes(2);
          expect(mockSocket.emit).toHaveBeenCalledTimes(2);
          expect(mockSocket.emit).toHaveBeenLastCalledWith('matchmaking:join', {
            preferences: createPreferences(),
          });
          unmount();
          eventHandlers.error();
          eventHandlers.connect_error(null);
        }
      );

      it.each([null, undefined, ...invalid.map((message) => ({ message }))])(
        'ends a failed handshake safely on %j',
        (payload) => {
          render(<Search />);
          fireEvent.click(screen.getByRole('button'));
          act(() => eventHandlers.connect_error(payload));
          expect(screen.getByRole('alert').textContent).toBe(
            'Connection failed. Check your games before searching again.'
          );
          expect(screen.getByRole('button').hasAttribute('disabled')).toBe(false);
          expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
          expect(jest.getTimerCount()).toBe(0);
        }
      );

      it('ignores unrelated failures while joining and after confirmation', () => {
        const { result } = renderHook(() => useMatchmaking());
        const unrelated = () => {
          for (const payload of [null, undefined, 3, {}, { event: 1 }, { event: 'join_game' }]) {
            eventHandlers.error(payload);
          }
        };
        act(() => result.current.joinQueue(createPreferences()));
        act(() => jest.advanceTimersByTime(29_999));
        act(unrelated);
        expect(result.current).toMatchObject({ isConnecting: true, error: null });
        act(() => jest.advanceTimersByTime(1));
        expect(result.current.error).toMatch(/confirm matchmaking/i);
        act(() => result.current.joinQueue(createPreferences()));
        act(() => eventHandlers['matchmaking-status']({ inQueue: true, queuePosition: 2 }));
        act(unrelated);
        expect(result.current).toMatchObject({ inQueue: true, queuePosition: 2, error: null });
        act(() => eventHandlers.error({ event: 'matchmaking:leave', message: {} }));
        expect(result.current.error).toMatch(/check your games/i);
        expect(result.current.inQueue).toBe(false);
      });

      it.each([null, undefined, 'joined', {}, { inQueue: 'false' }, { inQueue: 1 }])(
        'keeps the original confirmation deadline after invalid status %j',
        (status) => {
          const { result } = renderHook(() => useMatchmaking());
          act(() => result.current.joinQueue(createPreferences()));
          act(() => jest.advanceTimersByTime(15_000));
          act(() => eventHandlers['matchmaking-status'](status));
          act(() => jest.advanceTimersByTime(14_999));
          expect(result.current).toMatchObject({ isConnecting: true, inQueue: false, error: null });
          act(() => jest.advanceTimersByTime(1));
          expect(result.current.error).toMatch(/could not confirm matchmaking/i);
          expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
          expect(mockSocket.emit).toHaveBeenCalledTimes(2);
          expect(mockSocket.emit).toHaveBeenNthCalledWith(1, 'matchmaking:join', {
            preferences: createPreferences(),
          });
          expect(mockSocket.emit).toHaveBeenLastCalledWith('matchmaking:leave');
        }
      );

      it('keeps a confirmed search and later destination after an unusable notice', () => {
        const { result } = renderHook(() => useMatchmaking());
        act(() => result.current.joinQueue(createPreferences()));
        const status = eventHandlers['matchmaking-status'];
        const valid = {
          inQueue: true,
          queuePosition: 3,
          estimatedWaitTime: 12_000,
          searchCriteria: createPreferences(),
        };
        act(() => status(valid));
        act(() => status({ queuePosition: 1 }));
        expect(result.current).toMatchObject(valid);
        expect(mockSocket.disconnect).not.toHaveBeenCalled();
        act(() => status({ ...valid, queuePosition: 2 }));
        expect(result.current.queuePosition).toBe(2);
        act(() => eventHandlers['match-found']({ gameId: currentGame }));
        expect(mockNavigate).toHaveBeenCalledWith(`/game/${currentGame}`);
        expect(mockSocket.emit).toHaveBeenCalledTimes(1);
      });

      it.each([undefined, {}, { ratingRange: null }, { ratingRange: { min: '1000', max: {} } }])(
        'keeps Cancel usable without a position or usable criteria (%j)',
        (criteria) => {
          const { result } = renderHook(() => useMatchmaking());
          act(() => result.current.joinQueue(createPreferences()));
          act(() =>
            eventHandlers['matchmaking-status']({
              inQueue: true,
              estimatedWaitTime: 10_000,
              ...(criteria === undefined ? {} : { searchCriteria: criteria }),
            })
          );
          render(<QueueStatus {...result.current} onLeaveQueue={result.current.leaveQueue} />);
          expect(screen.queryByText('#undefined')).toBeNull();
          expect(screen.getByText('~10s')).toBeTruthy();
          expect(result.current).toMatchObject({
            isConnecting: false,
            inQueue: true,
            queuePosition: null,
            searchCriteria: null,
          });
          fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
          expect(mockSocket.emit).toHaveBeenLastCalledWith('matchmaking:leave');
          expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
        }
      );

      it.each([
        [0, Infinity],
        [-1, -1],
        [1.5, NaN],
        [{}, '5000'],
      ])(
        'clears invalid position %j and wait %j independently of criteria',
        (queuePosition, estimatedWaitTime) => {
          const { result } = renderHook(() => useMatchmaking());
          const searchCriteria = createPreferences({ ratingRange: { min: 0, max: 400 } });
          act(() => result.current.joinQueue(searchCriteria));
          act(() =>
            eventHandlers['matchmaking-status']({
              inQueue: true,
              queuePosition,
              estimatedWaitTime,
              searchCriteria,
            })
          );
          act(() => jest.advanceTimersByTime(30_000));
          expect(result.current).toMatchObject({
            inQueue: true,
            searchCriteria,
            queuePosition: null,
            estimatedWaitTime: null,
          });
        }
      );

      it('accepts a bare confirmation and a negative status with junk details', () => {
        const { result } = renderHook(() => useMatchmaking());
        act(() => result.current.joinQueue(createPreferences()));
        act(() => eventHandlers['matchmaking-status']({ inQueue: true }));
        expect(result.current).toMatchObject({
          inQueue: true,
          queuePosition: null,
          estimatedWaitTime: null,
          searchCriteria: null,
        });
        act(() => eventHandlers['matchmaking-status']({ inQueue: false, searchCriteria: {} }));
        expect(result.current).toMatchObject({ inQueue: false, isConnecting: false });
        expect(result.current.error).toMatch(/search ended/i);
        expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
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
          expect(mockSocket.emit).toHaveBeenCalledTimes(connected ? 2 : 0);
          if (connected) {
            expect(mockSocket.emit).toHaveBeenNthCalledWith(1, 'matchmaking:join', {
              preferences: createPreferences(),
            });
            expect(mockSocket.emit).toHaveBeenLastCalledWith('matchmaking:leave');
          }
          mockSocket.connected = true;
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

      it('keeps the timeout warning when the transport cannot send leave', () => {
        const { result } = renderHook(() => useMatchmaking());
        act(() => result.current.joinQueue(createPreferences()));
        mockSocket.emit.mockImplementationOnce(() => {
          throw new Error('transport');
        });
        act(() => jest.advanceTimersByTime(30_000));
        expect(mockSocket.disconnect).toHaveBeenCalledTimes(1);
        expect(result.current.isConnecting).toBe(false);
        expect(result.current.error).toMatch(/could not confirm matchmaking/i);
        expect(jest.getTimerCount()).toBe(0);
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
