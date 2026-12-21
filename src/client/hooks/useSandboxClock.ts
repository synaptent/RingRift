/**
 * @fileoverview useSandboxClock Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for sandbox UI state.
 * It manages game clock state, not rules logic.
 *
 * Canonical SSoT:
 * - Turn logic: `src/shared/engine/orchestration/turnOrchestrator.ts`
 *
 * This adapter:
 * - Initializes player times when clock is enabled
 * - Applies time increment when turns change
 * - Decrements the active player's clock each second
 * - Reports the player to move once their clock reaches zero
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useState, useRef, useEffect, useCallback } from 'react';
import type { GameState } from '../../shared/types/game';

/**
 * Time control configuration for sandbox clock.
 */
export interface SandboxTimeControl {
  /** Initial time per player in milliseconds */
  initialTimeMs: number;
  /** Time increment added after each move in milliseconds */
  incrementMs: number;
}

/**
 * Default time control: 15 minutes + 10 second increment.
 */
export const DEFAULT_SANDBOX_TIME_CONTROL: SandboxTimeControl = {
  initialTimeMs: 15 * 60 * 1000, // 15 minutes
  incrementMs: 10 * 1000, // 10 seconds
};

/**
 * Return type for useSandboxClock hook.
 */
export interface UseSandboxClockReturn {
  /** Whether the clock is enabled for this game */
  clockEnabled: boolean;
  /** Enable or disable the clock */
  setClockEnabled: (enabled: boolean) => void;
  /** Current time control settings */
  timeControl: SandboxTimeControl;
  /** Set time control settings */
  setTimeControl: React.Dispatch<React.SetStateAction<SandboxTimeControl>>;
  /** Per-player time remaining in milliseconds (playerNumber → ms) */
  playerTimes: Record<number, number>;
  /** Reset all player times (e.g., when starting a new game) */
  resetPlayerTimes: () => void;
  /** The player to move whose clock has reached zero, or null. */
  flaggedPlayer: number | null;
}

/**
 * Custom hook for managing sandbox game clock state and timing.
 *
 * Handles:
 * - Initializing player times when clock is enabled
 * - Applying time increment when turns change
 * - Decrementing the active player's clock each second
 *
 * @param gameState - The current game state (or null if no game active)
 * @param initiallyEnabled - Restore the retained game's setting before the first tick
 * @returns Clock state and control functions
 */
export function useSandboxClock(
  gameState: GameState | null,
  initiallyEnabled = true
): UseSandboxClockReturn {
  // Clock enabled toggle - enabled by default so sandbox games show a timer
  const [clockEnabled, setClockEnabled] = useState(initiallyEnabled);

  // Time control settings
  const [timeControl, setTimeControl] = useState<SandboxTimeControl>(DEFAULT_SANDBOX_TIME_CONTROL);

  // Per-player time remaining (playerNumber → ms remaining)
  const [playerTimes, setPlayerTimes] = useState<Record<number, number>>({});

  // Track when the current player's turn started (for clock decrement)
  const turnStartTimeRef = useRef<number | null>(null);

  // Track the previous current player to detect turn changes
  const prevCurrentPlayerRef = useRef<number | null>(null);

  // Reset player times (e.g., when toggling clock or starting new game)
  const resetPlayerTimes = useCallback(() => {
    setPlayerTimes({});
    turnStartTimeRef.current = null;
    prevCurrentPlayerRef.current = null;
  }, []);

  // A new game (or a reset to an earlier position) starts the clocks again.
  // Times used to carry over from the previous sandbox game.
  const prevHistoryLenRef = useRef<number>(0);
  const prevGameIdRef = useRef<string | null>(null);
  // The host can forfeit on the first committed render, before an effect
  // clearing the old clocks can produce a second render.
  const historyLen = gameState?.moveHistory?.length ?? 0;
  const gameId = gameState?.id ?? null;
  const isNewGame =
    historyLen < prevHistoryLenRef.current ||
    (prevGameIdRef.current !== null && gameId !== prevGameIdRef.current);
  useEffect(() => {
    if (!gameState) {
      return;
    }
    prevHistoryLenRef.current = historyLen;
    prevGameIdRef.current = gameId;
    if (isNewGame) resetPlayerTimes();
  }, [gameState, gameId, historyLen, isNewGame, resetPlayerTimes]);

  const terminal =
    gameState?.gameStatus === 'completed' ||
    gameState?.gameStatus === 'finished' ||
    gameState?.gameStatus === 'abandoned';

  // Initialize player times when clock is enabled and game is active
  useEffect(() => {
    if (!clockEnabled || !gameState) {
      return;
    }

    // Initialize times for all players if not already set
    const needsInit = gameState.players.some((p) => playerTimes[p.playerNumber] === undefined);

    if (needsInit) {
      const initialTimes: Record<number, number> = {};
      gameState.players.forEach((p) => {
        initialTimes[p.playerNumber] = timeControl.initialTimeMs;
      });
      setPlayerTimes(initialTimes);
      turnStartTimeRef.current = terminal ? null : Date.now();
      prevCurrentPlayerRef.current = gameState.currentPlayer;
    }
  }, [clockEnabled, gameState, timeControl.initialTimeMs, playerTimes, terminal]);

  // Capture the final turn once, even if the engine already advanced the
  // current player. Show this same value on the first terminal render.
  const lastMover = prevCurrentPlayerRef.current;
  const finalTime =
    terminal &&
    !isNewGame &&
    clockEnabled &&
    lastMover !== null &&
    turnStartTimeRef.current !== null &&
    gameState.players.some((p) => p.playerNumber === lastMover && p.type !== 'ai')
      ? Math.max(
          0,
          (playerTimes[lastMover] ?? timeControl.initialTimeMs) -
            (Date.now() - turnStartTimeRef.current)
        )
      : null;

  useEffect(() => {
    if (terminal) turnStartTimeRef.current = null;
    if (finalTime !== null && lastMover !== null) {
      setPlayerTimes((prev) => ({ ...prev, [lastMover]: finalTime }));
    }
  }, [terminal, lastMover, finalTime]);

  // Handle turn changes: apply increment to the player who just moved
  useEffect(() => {
    if (!clockEnabled || !gameState) {
      return;
    }

    const currentPlayer = gameState.currentPlayer;
    const prevPlayer = prevCurrentPlayerRef.current;

    // Detect turn change
    if (prevPlayer !== null && prevPlayer !== currentPlayer && gameState.gameStatus === 'active') {
      // Capture elapsed time before resetting the reference. React may
      // invoke the state updater later. AI seats receive no increment.
      const elapsed = turnStartTimeRef.current === null ? 0 : Date.now() - turnStartTimeRef.current;
      if (!gameState.players.some((p) => p.playerNumber === prevPlayer && p.type === 'ai'))
        setPlayerTimes((prev) => {
          const prevTime = prev[prevPlayer] ?? timeControl.initialTimeMs;
          // Deduct time spent on this turn before adding increment
          const timeAfterMove = Math.max(0, prevTime - elapsed);
          const timeWithIncrement = timeAfterMove + timeControl.incrementMs;
          return { ...prev, [prevPlayer]: timeWithIncrement };
        });

      // Reset turn start time for the new player
      turnStartTimeRef.current = Date.now();
    }

    prevCurrentPlayerRef.current = currentPlayer;
  }, [clockEnabled, gameState, timeControl.incrementMs, timeControl.initialTimeMs]);

  // Force re-render every second to update display (without modifying playerTimes)
  const [, setTick] = useState(0);

  useEffect(() => {
    if (!clockEnabled || !gameState || gameState.gameStatus !== 'active') {
      return;
    }

    const interval = setInterval(() => {
      setTick((t) => t + 1);
    }, 1000);

    return () => clearInterval(interval);
  }, [clockEnabled, gameState?.gameStatus]);

  // Compute display times on-the-fly (don't mutate playerTimes during turn)
  // Start with initial times for all players, then overlay stored times
  let flaggedPlayer: number | null = null;
  const displayPlayerTimes: Record<number, number> = {};
  if (clockEnabled && gameState) {
    // Initialize all players with initial time
    for (const player of gameState.players) {
      displayPlayerTimes[player.playerNumber] = isNewGame
        ? timeControl.initialTimeMs
        : (playerTimes[player.playerNumber] ?? timeControl.initialTimeMs);
    }

    if (lastMover !== null && finalTime !== null) displayPlayerTimes[lastMover] = finalTime;

    // For the current player during active game, compute elapsed time.
    // playerTimes holds each player's time at the start of their current
    // turn (it is only written when the turn passes), so the display is that
    // value minus the time since the turn started. A separate cached "turn
    // base" was never cleared (its reset effect ran after the turn-change
    // effect had already updated the previous-player ref) and made the
    // display jump between moves.
    if (
      !isNewGame &&
      gameState.gameStatus === 'active' &&
      turnStartTimeRef.current !== null &&
      prevCurrentPlayerRef.current === gameState.currentPlayer &&
      !gameState.players.some((p) => p.playerNumber === gameState.currentPlayer && p.type === 'ai')
    ) {
      const currentPlayer = gameState.currentPlayer;
      const baseTime = playerTimes[currentPlayer] ?? timeControl.initialTimeMs;
      const elapsed = Date.now() - turnStartTimeRef.current;
      displayPlayerTimes[currentPlayer] = Math.max(0, baseTime - elapsed);
      if (displayPlayerTimes[currentPlayer] === 0) flaggedPlayer = currentPlayer;
    }
  }

  return {
    clockEnabled,
    setClockEnabled,
    timeControl,
    setTimeControl,
    playerTimes: displayPlayerTimes,
    resetPlayerTimes,
    flaggedPlayer,
  };
}

export default useSandboxClock;
