/**
 * useReplayPlayback - React hook for managing game replay playback.
 *
 * Handles:
 * - Loading a game for replay
 * - Stepping forward/backward through moves
 * - Auto-play (movie mode) at configurable speed
 * - State caching and prefetching
 *
 * Usage:
 *   const playback = useReplayPlayback();
 *   await playback.loadGame(gameId);
 *   playback.stepForward();
 *   playback.play();
 */

import { useState, useCallback, useRef, useEffect } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { getReplayService } from '../services/ReplayService';
import { fetchAllReplayMoves } from './replayMovesPaging';
import type {
  ReplayMoveRecord,
  ReplayPlaybackState,
  PlaybackSpeed,
  ReplayStateResponse,
} from '../types/replay';
import type { GameState } from '../../shared/types/game';

// A seek can be superseded by another drag update. Keep its requested
// position separate from the last confirmed move and board.
interface PlaybackState extends ReplayPlaybackState {
  pendingMoveNumber: number | null;
}

const INITIAL_STATE: PlaybackState = {
  pendingMoveNumber: null,
  gameId: null,
  metadata: null,
  currentMoveNumber: 0,
  totalMoves: 0,
  currentState: null,
  isPlaying: false,
  playbackSpeed: 1,
  isLoading: false,
  error: null,
  moves: [],
};

/**
 * Calculate delay between moves based on speed.
 * Base delay is 1000ms (1 second per move at 1x speed).
 */
function getDelayMs(speed: PlaybackSpeed): number {
  return 1000 / speed;
}

/**
 * Minimum delay to allow animations to complete.
 * Even at 4x speed, we want at least 200ms for visual feedback.
 */
const MIN_DELAY_MS = 200;

export interface UseReplayPlaybackReturn extends PlaybackState {
  /** Load a game for replay */
  loadGame: (gameId: string) => Promise<void>;
  /** Unload current game */
  unloadGame: () => void;
  /** Step forward one move */
  stepForward: () => Promise<void>;
  /** Step backward one move */
  stepBackward: () => Promise<void>;
  /** Jump to specific move */
  jumpToMove: (moveNumber: number) => Promise<void>;
  /** Jump to start (move 0) */
  jumpToStart: () => Promise<void>;
  /** Jump to end (last move) */
  jumpToEnd: () => Promise<void>;
  /** Start auto-play */
  play: () => void;
  /** Pause auto-play */
  pause: () => void;
  /** Toggle play/pause */
  togglePlay: () => void;
  /** Set playback speed */
  setSpeed: (speed: PlaybackSpeed) => void;
  /** Get move record at current position */
  getCurrentMove: () => ReplayMoveRecord | null;
  /** Check if can step forward */
  canStepForward: boolean;
  /** Check if can step backward */
  canStepBackward: boolean;
}

export function useReplayPlayback(): UseReplayPlaybackReturn {
  const [state, setState] = useState<PlaybackState>(INITIAL_STATE);
  const queryClient = useQueryClient();
  const service = getReplayService();
  const mountedRef = useRef(true);
  // Only the most recent navigation can publish state, even for the same game or move.
  const requestRef = useRef<{ kind: 'load' | 'seek' } | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  /**
   * Keep a single replay length across the opening, seeks and speculative reads.
   */
  const fetchState = useCallback(
    async (
      gameId: string,
      moveNumber: number,
      totalMoves: number
    ): Promise<ReplayStateResponse> => {
      const response = await service.getStateAtMove(gameId, moveNumber);
      if (response.totalMoves !== totalMoves) {
        throw new Error('Replay length changed. Reload the game.');
      }
      return response;
    },
    [service]
  );

  /**
   * Get a cached state if available (no fetch).
   */
  const getCachedState = useCallback(
    (gameId: string, moveNumber: number, totalMoves: number): GameState | undefined => {
      const data = queryClient.getQueryData<ReplayStateResponse>([
        'replay',
        'games',
        gameId,
        'state',
        moveNumber,
      ]);
      return data?.totalMoves === totalMoves ? data.gameState : undefined;
    },
    [queryClient]
  );

  /**
   * Prefetch adjacent states for smooth navigation.
   * Adapts prefetch depth based on whether we're playing or manually navigating.
   */
  const prefetchAdjacent = useCallback(
    async (
      gameId: string,
      currentMove: number,
      totalMoves: number,
      options?: { isPlaying?: boolean; speed?: PlaybackSpeed }
    ) => {
      const toPrefetch: number[] = [];
      const isPlaying = options?.isPlaying ?? false;
      const speed = options?.speed ?? 1;

      // Determine how many moves ahead to prefetch based on playback state
      // At higher speeds, prefetch more aggressively
      const lookAhead = isPlaying ? Math.max(3, Math.ceil(4 / speed)) : 2;
      const lookBehind = 1;

      // Prefetch forward (more important during playback)
      for (let i = 1; i <= lookAhead; i++) {
        if (currentMove + i <= totalMoves) {
          toPrefetch.push(currentMove + i);
        }
      }

      // Prefetch backward (for stepping back)
      for (let i = 1; i <= lookBehind; i++) {
        if (currentMove - i >= 0) {
          toPrefetch.push(currentMove - i);
        }
      }

      // Also prefetch key positions: start, end, and some intermediate points
      // for quick scrubber jumps (only if game is long enough)
      if (totalMoves > 20) {
        const keyPositions = [
          0, // Start
          totalMoves, // End
          Math.floor(totalMoves / 4), // 25%
          Math.floor(totalMoves / 2), // 50%
          Math.floor((totalMoves * 3) / 4), // 75%
        ];
        keyPositions.forEach((pos) => {
          if (!toPrefetch.includes(pos)) {
            toPrefetch.push(pos);
          }
        });
      }

      // Fire off prefetches in background (don't await)
      toPrefetch.forEach((move) => {
        // A cached position from another length must be refreshed even when
        // the query client normally treats completed recordings as immutable.
        if (getCachedState(gameId, move, totalMoves)) return;

        queryClient.prefetchQuery({
          queryKey: ['replay', 'games', gameId, 'state', move],
          queryFn: () => fetchState(gameId, move, totalMoves),
          staleTime: 0,
        });
      });
    },
    [queryClient, fetchState, getCachedState]
  );

  /**
   * Load a game for replay.
   */
  const loadGame = useCallback(
    async (gameId: string) => {
      const request = { kind: 'load' } as const;
      requestRef.current = request;
      const isCurrent = () => mountedRef.current && requestRef.current === request;
      setState((s) => ({
        ...s,
        isLoading: true,
        pendingMoveNumber: null,
        error: null,
        isPlaying: false,
      }));

      try {
        // Fetch game metadata
        const metadata = await service.getGame(gameId);
        if (!isCurrent()) return;

        // Fetch initial state (move 0)
        const initialStateResponse = await fetchState(gameId, 0, metadata.totalMoves);
        if (!isCurrent()) return;

        // Fetch all moves
        const movesResponse = await fetchAllReplayMoves(service, gameId, metadata.totalMoves);
        if (!isCurrent()) return;

        setState({
          gameId,
          pendingMoveNumber: null,
          metadata,
          currentMoveNumber: 0,
          totalMoves: metadata.totalMoves,
          currentState: initialStateResponse.gameState,
          isPlaying: false,
          playbackSpeed: 1,
          isLoading: false,
          error: null,
          moves: movesResponse.moves,
        });

        // Prefetch adjacent states
        prefetchAdjacent(gameId, 0, metadata.totalMoves);
      } catch (err) {
        if (!isCurrent()) return;
        setState((s) => ({
          ...s,
          isLoading: false,
          error: err instanceof Error ? err.message : 'Failed to load game',
        }));
      } finally {
        if (requestRef.current === request) requestRef.current = null;
      }
    },
    [service, fetchState, prefetchAdjacent]
  );

  /**
   * Unload the current game.
   */
  const unloadGame = useCallback(() => {
    requestRef.current = null;
    setState(INITIAL_STATE);
  }, []);

  /**
   * Jump to a specific move number.
   * Uses cached state if available for instant navigation.
   */
  const jumpToMove = useCallback(
    async (moveNumber: number) => {
      const { gameId, totalMoves, isPlaying, playbackSpeed } = state;
      // The previous game's controls can remain visible while its replacement loads.
      if (!gameId || requestRef.current?.kind === 'load') return;
      const request = { kind: 'seek' } as const;
      requestRef.current = request;
      const isCurrent = () => mountedRef.current && requestRef.current === request;

      // Clamp to valid range
      const targetMove = Math.max(0, Math.min(moveNumber, totalMoves));

      // Check if we have a cached state for instant navigation
      const cachedState = getCachedState(gameId, targetMove, totalMoves);

      if (cachedState) {
        // Instant update from cache - no loading state needed
        setState((s) => ({
          ...s,
          currentMoveNumber: targetMove,
          pendingMoveNumber: null,
          currentState: cachedState,
          error: null,
          isLoading: false,
        }));

        // Prefetch adjacent states in background
        prefetchAdjacent(gameId, targetMove, totalMoves, {
          isPlaying,
          speed: playbackSpeed,
        });
        return;
      }

      // No cache - need to fetch
      setState((s) => ({ ...s, isLoading: true, pendingMoveNumber: targetMove }));

      try {
        const { gameState: newState } = await fetchState(gameId, targetMove, totalMoves);
        if (!isCurrent()) return;
        setState((s) => ({
          ...s,
          currentMoveNumber: targetMove,
          pendingMoveNumber: null,
          currentState: newState,
          error: null,
          isLoading: false,
        }));

        // Prefetch adjacent
        prefetchAdjacent(gameId, targetMove, totalMoves, {
          isPlaying,
          speed: playbackSpeed,
        });
      } catch (err) {
        if (!isCurrent()) return;
        setState((s) => ({
          ...s,
          isLoading: false,
          pendingMoveNumber: null,
          isPlaying: false,
          error: err instanceof Error ? err.message : 'Failed to load state',
        }));
      }
    },
    [state, fetchState, prefetchAdjacent, getCachedState]
  );

  /**
   * Step forward one move.
   */
  const stepForward = useCallback(async () => {
    if (state.currentMoveNumber < state.totalMoves) {
      await jumpToMove(state.currentMoveNumber + 1);
    }
  }, [state.currentMoveNumber, state.totalMoves, jumpToMove]);

  /**
   * Step backward one move.
   */
  const stepBackward = useCallback(async () => {
    if (state.currentMoveNumber > 0) {
      await jumpToMove(state.currentMoveNumber - 1);
    }
  }, [state.currentMoveNumber, jumpToMove]);

  /**
   * Jump to start.
   */
  const jumpToStart = useCallback(async () => {
    await jumpToMove(0);
  }, [jumpToMove]);

  /**
   * Jump to end.
   */
  const jumpToEnd = useCallback(async () => {
    await jumpToMove(state.totalMoves);
  }, [state.totalMoves, jumpToMove]);

  const lastTickRef = useRef(0);

  const play = useCallback(() => {
    if (state.currentMoveNumber >= state.totalMoves || requestRef.current?.kind === 'load') {
      return;
    }
    lastTickRef.current = performance.now();
    setState((s) => ({ ...s, isPlaying: true }));
  }, [state.currentMoveNumber, state.totalMoves]);

  const pause = useCallback(() => {
    setState((s) => ({ ...s, isPlaying: false }));
  }, []);

  // Only the current position owns a timer. Pending moves never rearm it
  // themselves, even if playback pauses and resumes during the request.
  useEffect(() => {
    if (!state.isPlaying) return;
    if (state.currentMoveNumber >= state.totalMoves) {
      pause();
      return;
    }
    if (state.isLoading) return;

    // Include the time spent fetching the move in the playback interval.
    const elapsed = performance.now() - lastTickRef.current;
    const delay = Math.max(MIN_DELAY_MS, getDelayMs(state.playbackSpeed));
    const timer = setTimeout(
      () => {
        lastTickRef.current = performance.now();
        void stepForward();
      },
      Math.max(0, delay - elapsed)
    );
    return () => clearTimeout(timer);
  }, [
    state.isPlaying,
    state.isLoading,
    state.currentMoveNumber,
    state.totalMoves,
    state.playbackSpeed,
    stepForward,
    pause,
  ]);

  /**
   * Toggle play/pause.
   */
  const togglePlay = useCallback(() => {
    if (state.isPlaying) {
      pause();
    } else {
      play();
    }
  }, [state.isPlaying, play, pause]);

  /**
   * Set playback speed.
   */
  const setSpeed = useCallback((speed: PlaybackSpeed) => {
    setState((s) => ({ ...s, playbackSpeed: speed }));
  }, []);

  /**
   * Get the move record at current position.
   */
  const getCurrentMove = useCallback((): ReplayMoveRecord | null => {
    if (state.currentMoveNumber === 0 || state.moves.length === 0) {
      return null;
    }
    return state.moves[state.currentMoveNumber - 1] ?? null;
  }, [state.currentMoveNumber, state.moves]);

  return {
    ...state,
    loadGame,
    unloadGame,
    stepForward,
    stepBackward,
    jumpToMove,
    jumpToStart,
    jumpToEnd,
    play,
    pause,
    togglePlay,
    setSpeed,
    getCurrentMove,
    canStepForward: state.currentMoveNumber < state.totalMoves,
    canStepBackward: state.currentMoveNumber > 0,
  };
}
