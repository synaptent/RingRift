/**
 * useMatchmaking Hook
 *
 * Manages matchmaking queue state and provides actions to join/leave the queue.
 * This hook uses socket.io to communicate with the server's MatchmakingService.
 *
 * Features:
 * - Join matchmaking queue with preferences
 * - Leave matchmaking queue
 * - Track queue position and estimated wait time
 * - Auto-navigate to game when match is found
 */

import { useState, useCallback, useLayoutEffect, useMemo, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { io, Socket } from 'socket.io-client';
import { z } from 'zod';
import type {
  MatchmakingPreferences,
  MatchFoundPayload,
  ClientToServerEvents,
  ServerToClientEvents,
} from '../../shared/types/websocket';
import { GameIdParamSchema } from '../../shared/validation/schemas';
import { MatchmakingJoinPayloadSchema } from '../../shared/validation/websocketSchemas';
import { useAuth } from '../contexts/AuthContext';
import { getSocketBaseUrl } from '../utils/socketBaseUrl';
import { storedAccount, tokenAccount } from '../utils/tokenAccount';

/**
 * Current state of the matchmaking queue
 */
export interface MatchmakingState {
  /** Whether the user is currently in the matchmaking queue */
  inQueue: boolean;
  /** Estimated wait time in milliseconds */
  estimatedWaitTime: number | null;
  /** Current position in the queue */
  queuePosition: number | null;
  /** Search criteria used when joining the queue */
  searchCriteria: MatchmakingPreferences | null;
  /** Whether a match has been found (transitioning to game) */
  matchFound: boolean;
  /** ID of the game that was matched (if match found) */
  matchedGameId: string | null;
  /** Error message from matchmaking attempt */
  error: string | null;
  /** Waiting for the server to confirm the search, including socket setup. */
  isConnecting: boolean;
}

/**
 * Actions for matchmaking
 */
export interface MatchmakingActions {
  /** Join the matchmaking queue with the given preferences */
  joinQueue: (preferences: MatchmakingPreferences) => void;
  /** Leave the matchmaking queue */
  leaveQueue: () => void;
  /** Clear any matchmaking error */
  clearError: () => void;
}

/**
 * Full matchmaking state and actions
 */
export type UseMatchmakingResult = MatchmakingState & MatchmakingActions;

const JOIN_TIMEOUT_MS = 30_000;
const SIGN_IN_CHANGED = 'Your sign-in changed. Check your games before searching again.';
const START_FAILED = 'Could not start matchmaking. Please try again.';
const UNCONFIRMED_SEARCH =
  'Could not confirm matchmaking. Check your games before searching again.';

function hasMessage(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

// Only explicit membership can confirm or end a search. Display details
// are independent and may be absent even when the ticket is valid.
const queueStatusSchema = z.object({
  inQueue: z.boolean(),
  queuePosition: z.number().int().positive().nullable().catch(null),
  estimatedWaitTime: z.number().finite().nonnegative().nullable().catch(null),
  searchCriteria: MatchmakingJoinPayloadSchema.shape.preferences.nullable().catch(null),
});

interface Search {
  socket: Socket<ServerToClientEvents, ClientToServerEvents>;
  sent: boolean;
  deadline?: ReturnType<typeof setTimeout>;
}

const IDLE: MatchmakingState = {
  inQueue: false,
  estimatedWaitTime: null,
  queuePosition: null,
  searchCriteria: null,
  matchFound: false,
  matchedGameId: null,
  error: null,
  isConnecting: false,
};

/**
 * Hook for managing matchmaking queue state
 *
 * @param autoNavigate - Whether to automatically navigate to the game when a match is found (default: true)
 * @param onUnconfirmed - Check for an existing game if a submitted search loses its result.
 */
export function useMatchmaking(
  autoNavigate = true,
  onUnconfirmed?: () => void
): UseMatchmakingResult {
  const navigate = useNavigate();
  const searchRef = useRef<Search | null>(null);

  // Refreshing a token keeps the search. Returning to an earlier account
  // starts a new session, even if the same socket instance is reused.
  const userId = useAuth().user?.id;
  const owner = useMemo(() => Symbol(userId), [userId]);
  const activeOwner = useRef<symbol | null>(null);
  const [{ owner: stateOwner, ...state }, setState] = useState({ ...IDLE, owner });

  // A socket owns one search. Keep it across status updates and invalidate
  // callbacks before disconnect, including during an unfinished handshake.
  const closeSearch = useCallback((leave: boolean) => {
    const search = searchRef.current;
    searchRef.current = null;
    if (!search) return true;
    const { socket, deadline } = search;
    clearTimeout(deadline);
    // The server also retires this socket's ticket on disconnect. A failed
    // leave must not skip that fallback or strand the lobby in a busy state.
    let clean = true;
    try {
      if (leave && search.sent && socket.connected) socket.emit('matchmaking:leave');
    } catch {
      clean = false;
    }
    try {
      socket.disconnect();
    } catch {
      clean = false;
    }
    return clean;
  }, []);
  useLayoutEffect(() => {
    activeOwner.current = owner;
    setState((previous) => (previous.owner === owner ? previous : { ...IDLE, owner }));
    return () => {
      activeOwner.current = null;
      closeSearch(true);
    };
  }, [owner, closeSearch]);

  const joinQueue = useCallback(
    (preferences: MatchmakingPreferences) => {
      if (!userId || activeOwner.current !== owner || searchRef.current) return;
      setState((prev) => ({
        ...prev,
        isConnecting: true,
        error: null,
        matchFound: false,
        matchedGameId: null,
      }));
      try {
        // The shared token can change before React receives the storage event.
        // Check the very token we give the socket. The server authenticates it.
        const token = localStorage.getItem('token');
        if (!token || tokenAccount(token) !== userId) {
          setState({ ...IDLE, owner, error: SIGN_IN_CHANGED });
          return;
        }
        const socket = io(getSocketBaseUrl(), {
          path: '/socket.io',
          transports: ['websocket', 'polling'],
          auth: { token },
          // A disconnect cancels the server ticket. Rejoining rated play
          // requires a new explicit request.
          reconnection: false,
        }) as Socket<ServerToClientEvents, ClientToServerEvents>;
        const search: Search = { socket, sent: false };
        searchRef.current = search;
        const active = () => activeOwner.current === owner && searchRef.current === search;
        const ended = (error: string | null, leave = false) => {
          if (!active()) return;
          closeSearch(leave);
          setState((prev) => ({
            ...prev,
            inQueue: false,
            isConnecting: false,
            estimatedWaitTime: null,
            queuePosition: null,
            searchCriteria: null,
            error,
          }));
        };
        const currentViewer = () => {
          if (!active()) return false;
          if (storedAccount() === userId) return true;
          ended(SIGN_IN_CHANGED, true);
          return false;
        };
        // A rated match can commit before its notice reaches this socket.
        // Retire the search before checking the player's games, never resubmit it.
        const interrupted = (error: string, leave = false) => {
          if (!currentViewer()) return;
          ended(error, leave);
          if (search.sent) onUnconfirmed?.();
        };
        // Transport connection precedes server-side queue admission. Keep
        // other launches disabled until confirmation, then wait without a cap.
        search.deadline = setTimeout(() => interrupted(UNCONFIRMED_SEARCH, true), JOIN_TIMEOUT_MS);
        socket.on('connect_error', (err) => {
          interrupted(
            hasMessage(err?.message)
              ? `Connection error: ${err.message}`
              : 'Connection failed. Check your games before searching again.'
          );
        });
        socket.on('disconnect', () =>
          interrupted(
            search.sent
              ? 'Disconnected. Check your games before searching again.'
              : 'Disconnected. Start a new search to rejoin the queue.'
          )
        );
        socket.on('matchmaking-status', (payload: unknown) => {
          if (!search.sent || !currentViewer()) return;
          const parsed = queueStatusSchema.safeParse(payload);
          if (!parsed.success) return;
          const status = parsed.data;
          clearTimeout(search.deadline);
          if (!status.inQueue) return ended('Search ended. You can start a new search.');
          setState((prev) => ({
            ...prev,
            inQueue: true,
            isConnecting: false,
            estimatedWaitTime: status.estimatedWaitTime,
            queuePosition: status.queuePosition,
            searchCriteria: status.searchCriteria,
            error: null,
          }));
        });
        socket.on('match-found', (payload: MatchFoundPayload) => {
          if (!search.sent || !currentViewer()) return;
          const match = GameIdParamSchema.safeParse(payload);
          if (!match.success) {
            // A rated game may already exist. Never join another queue automatically.
            return interrupted(
              'Could not open the match. Check your games before searching again.'
            );
          }
          const { gameId } = match.data;
          closeSearch(false);
          setState((prev) => ({
            ...prev,
            matchFound: true,
            matchedGameId: gameId,
            inQueue: false,
            isConnecting: false,
            estimatedWaitTime: null,
            queuePosition: null,
            searchCriteria: null,
            error: null,
          }));
          if (autoNavigate) navigate(`/game/${gameId}`);
        });
        socket.on('error', (payload) => {
          if (!currentViewer()) return;
          if (payload?.event === 'matchmaking:join' || payload?.event === 'matchmaking:leave') {
            if (hasMessage(payload.message)) ended(payload.message);
            else interrupted(UNCONFIRMED_SEARCH);
          }
        });
        // Socket.IO flushes buffered writes before notifying connect listeners.
        // Wait for authentication so a cancelled or replaced viewer cannot join.
        const submit = () => {
          if (search.sent || !currentViewer()) return;
          search.sent = true;
          try {
            socket.emit('matchmaking:join', { preferences });
          } catch {
            ended(START_FAILED);
          }
        };
        if (socket.connected) submit();
        else socket.on('connect', submit);
      } catch {
        // Storage and socket setup can fail before connect_error is registered.
        // Discard any partial connection without retrying a rated search.
        closeSearch(false);
        setState({ ...IDLE, owner, error: START_FAILED });
      }
    },
    [autoNavigate, navigate, closeSearch, userId, owner, onUnconfirmed]
  );

  const leaveQueue = useCallback(() => {
    if (activeOwner.current !== owner) return;
    const closed = closeSearch(true);
    setState((prev) => ({
      ...prev,
      error: closed
        ? prev.error
        : 'Could not confirm cancellation. Check your games before searching again.',
      inQueue: false,
      isConnecting: false,
      estimatedWaitTime: null,
      queuePosition: null,
      searchCriteria: null,
    }));
  }, [closeSearch, owner]);

  const clearError = useCallback(() => {
    if (activeOwner.current !== owner) return;
    setState((prev) => ({ ...prev, error: null }));
  }, [owner]);

  return {
    ...(stateOwner === owner ? state : IDLE),
    joinQueue,
    leaveQueue,
    clearError,
  };
}

export default useMatchmaking;
