/**
 * @fileoverview useBackendConnectionShell Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for backend game connection lifecycle.
 * It manages WebSocket connection state, not rules logic.
 *
 * Canonical SSoT:
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 * - Connection: `src/client/hooks/useGameConnection.ts`
 *
 * This adapter:
 * - Wraps useGameConnection and owns connect/disconnect lifecycle
 * - Manages early spectator detection before gameState is available
 * - Tracks connection status, errors, and heartbeat
 * - Provides reconnect functionality
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/BACKEND_GAME_HOST_DECOMPOSITION_PLAN.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useEffect, useState } from 'react';
import { useGameConnection } from './useGameConnection';
import type { ConnectionStatus } from '../contexts/GameContext';

const FIRST_BOARD_WAIT_MS = 10_000;

/**
 * State returned by the useBackendConnectionShell hook.
 */
export interface BackendConnectionShellState {
  /** The route game ID that was passed to the hook */
  routeGameId: string;
  /** The actual game ID from the connection (may differ from route) */
  gameId: string | null;
  /** Current connection status */
  connectionStatus: ConnectionStatus;
  /** Whether a connection attempt is in progress */
  isConnecting: boolean;
  /** Any error message from the connection */
  error: string | null;
  /** Timestamp of the last successful heartbeat */
  lastHeartbeatAt: number | null;
  /** Function to trigger a reconnection attempt */
  reconnect: () => void;
}

/**
 * Custom hook for managing backend game connection lifecycle.
 *
 * Wraps useGameConnection and owns the connect/disconnect lifecycle for a
 * specific :gameId route. Handles:
 * - Auto-connect when routeGameId changes
 * - Auto-disconnect on unmount or routeGameId change
 * - Reconnection functionality
 *
 * Extracted from BackendGameHost to reduce component complexity.
 *
 * @param routeGameId - The game ID from the route (e.g. /game/:gameId)
 * @returns Object with connection state and reconnect action
 */
export function useBackendConnectionShell(routeGameId: string): BackendConnectionShellState {
  const { gameId, status, isConnecting, error, lastHeartbeatAt, connectToGame, disconnect } =
    useGameConnection();

  useEffect(() => {
    if (!routeGameId) {
      disconnect();
      return;
    }

    void connectToGame(routeGameId);

    return () => {
      disconnect();
    };
  }, [routeGameId, connectToGame, disconnect]);

  // The socket connects before it joins the room. Allow the first
  // snapshot to arrive before offering Retry. Never retry automatically.
  const waitingRoom = status === 'connected' && !gameId && !error ? routeGameId : null;
  const [expiredRoom, setExpiredRoom] = useState<string | null>(null);
  useEffect(() => {
    if (expiredRoom !== null) {
      if (waitingRoom !== expiredRoom) setExpiredRoom(null);
      return;
    }
    if (!waitingRoom) return;
    const timer = window.setTimeout(() => setExpiredRoom(waitingRoom), FIRST_BOARD_WAIT_MS);
    return () => window.clearTimeout(timer);
  }, [waitingRoom, expiredRoom]);

  return {
    routeGameId,
    gameId,
    connectionStatus: status,
    isConnecting: isConnecting || (!!waitingRoom && waitingRoom !== expiredRoom),
    error,
    lastHeartbeatAt,
    reconnect: () => {
      if (!routeGameId) {
        return;
      }
      // A connected socket can still be waiting for its first board.
      // Release that join before retrying or GameContext deduplicates it.
      if (status === 'connected' && !gameId) {
        setExpiredRoom(null);
        disconnect();
      }
      void connectToGame(routeGameId);
    },
  };
}

export default useBackendConnectionShell;
