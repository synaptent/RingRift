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
 * - Starts a turn's clock once the computer's move before it has been shown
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

// The local board outlives its page. Key by the engine, since rematches and
// freshly loaded positions can reuse a game ID. Only restoreClock outlasts a reload.
interface PausedClock {
  gameId: string;
  historyLen: number;
  timeControl: SandboxTimeControl;
  times: Record<number, number>;
  timesByMove: Map<number, Record<number, number>>;
  runningHuman: number | null;
}

const pausedClocks = new WeakMap<object, PausedClock>();

// The board a taken-back game came from. The clock reads it once.
const takenBackFrom = new WeakMap<object, object>();

/** The game goes on from an earlier move, so its clocks go back with it. */
export function continueClock(from: object, to: object) {
  takenBackFrom.set(to, from);
}

// The clocks of a game that was kept on the device while its page was gone.
const keptClocks = new WeakMap<
  object,
  { timeControl: SandboxTimeControl; times: Record<number, number> }
>();

/** Go on with these times on this board. The time away costs nobody anything. */
export function restoreClock(
  engine: object,
  timeControl: SandboxTimeControl,
  times: Record<number, number>
) {
  keptClocks.set(engine, { timeControl, times });
}

function resumeClock(key: object, game: GameState) {
  const saved = pausedClocks.get(key);
  if (!saved || saved.gameId !== game.id || saved.historyLen > (game.moveHistory?.length ?? 0))
    return;
  const { runningHuman, timeControl } = saved;
  const times = { ...saved.times };
  // A pending choice may have completed after the page closed. Credit a
  // completed turn once, without charging the next seat for time away.
  if (
    runningHuman !== null &&
    runningHuman !== game.currentPlayer &&
    game.gameStatus === 'active'
  ) {
    times[runningHuman] += timeControl.incrementMs;
  }
  return { times, timeControl, timesByMove: saved.timesByMove };
}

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
  /** Read the balances when leaving, even if the browser delayed a display tick. */
  readClock: (() => SandboxTimeControl & { times: Record<number, number> }) | undefined;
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
 * @param engine - Stable identity of the board retained across local navigation
 * @param showingComputer - The board is still playing a computer's move. A turn that
 *   starts meanwhile costs no time until that is over
 * @returns Clock state and control functions
 */
export function useSandboxClock(
  gameState: GameState | null,
  initiallyEnabled = true,
  engine?: object | null,
  showingComputer = false
): UseSandboxClockReturn {
  // Clock enabled toggle - enabled by default so sandbox games show a timer
  const [clockEnabled, setClockEnabled] = useState(initiallyEnabled);

  const [restored] = useState(() =>
    initiallyEnabled && engine && gameState ? resumeClock(engine, gameState) : undefined
  );

  // Time control settings
  const [timeControl, setTimeControl] = useState<SandboxTimeControl>(
    restored?.timeControl ?? DEFAULT_SANDBOX_TIME_CONTROL
  );

  // Per-player time remaining (playerNumber → ms remaining)
  const [playerTimes, setPlayerTimes] = useState<Record<number, number>>(restored?.times ?? {});

  // Track when the current player's turn started (for clock decrement)
  const turnStartTimeRef = useRef<number | null>(
    restored && gameState?.gameStatus === 'active' ? Date.now() : null
  );

  // Track the previous current player to detect turn changes
  const prevCurrentPlayerRef = useRef<number | null>(
    restored && gameState ? gameState.currentPlayer : null
  );

  // The turn has passed, but the board still shows how the computer moved.
  const waitingForBoardRef = useRef(false);

  // Reset player times (e.g., when toggling clock or starting new game)
  const resetPlayerTimes = useCallback(() => {
    setPlayerTimes({});
    waitingForBoardRef.current = false;
    turnStartTimeRef.current = null;
    prevCurrentPlayerRef.current = null;
  }, []);

  // A new game (or a reset to an earlier position) starts the clocks again.
  // Times used to carry over from the previous sandbox game.
  const prevHistoryLenRef = useRef<number>(0);
  const prevEngineRef = useRef(engine);
  const prevGameIdRef = useRef<string | null>(null);
  // The host can forfeit on the first committed render, before an effect
  // clearing the old clocks can produce a second render.
  const historyLen = gameState?.moveHistory?.length ?? 0;
  const gameId = gameState?.id ?? null;
  const kept = engine ? keptClocks.get(engine) : undefined;
  const isTakenBack =
    !!engine &&
    (!!kept || (!!prevEngineRef.current && takenBackFrom.get(engine) === prevEngineRef.current));
  const isNewGame =
    !isTakenBack &&
    ((!!prevEngineRef.current && prevEngineRef.current !== engine) ||
      historyLen < prevHistoryLenRef.current ||
      (prevGameIdRef.current !== null && gameId !== prevGameIdRef.current));

  // What the clocks showed at the start of each turn, by number of moves played.
  // Undo needs the earlier balances even after the player leaves and returns.
  // Keep them with the engine, including when its final balance is zero.
  const timesByMoveRef = useRef(restored?.timesByMove ?? new Map<number, Record<number, number>>());
  let earlierTimes = playerTimes;
  if (kept) {
    earlierTimes = kept.times;
  } else if (isTakenBack) {
    // A reopened save has no times from before it was opened. Going back past
    // that point gives back the times it opened with, the earliest recorded.
    const latestFirst = [...timesByMoveRef.current].sort(([a], [b]) => b - a);
    const checkpoint =
      latestFirst.find(([move]) => move <= historyLen) ?? latestFirst[latestFirst.length - 1];
    if (checkpoint) earlierTimes = checkpoint[1];
  }
  useEffect(() => {
    if (!gameState) {
      return;
    }
    if (isTakenBack && engine) {
      takenBackFrom.delete(engine);
      keptClocks.delete(engine);
      if (kept) setTimeControl(kept.timeControl);
      // Fork the timeline without changing the board we just left.
      timesByMoveRef.current = new Map(
        kept
          ? [[historyLen, kept.times]]
          : [...timesByMoveRef.current].filter(([move]) => move <= historyLen)
      );
      setPlayerTimes(earlierTimes);
      waitingForBoardRef.current = false;
      turnStartTimeRef.current = Date.now();
      prevCurrentPlayerRef.current = gameState.currentPlayer;
    }
    if (isNewGame) timesByMoveRef.current = new Map();
    prevEngineRef.current = engine;
    prevHistoryLenRef.current = historyLen;
    prevGameIdRef.current = gameId;
    if (isNewGame) resetPlayerTimes();
  }, [
    engine,
    gameState,
    gameId,
    historyLen,
    isNewGame,
    isTakenBack,
    kept,
    earlierTimes,
    resetPlayerTimes,
  ]);

  const terminal =
    gameState?.gameStatus === 'completed' ||
    gameState?.gameStatus === 'finished' ||
    gameState?.gameStatus === 'abandoned';

  useEffect(() => {
    // A restored live balance includes time spent before leaving the page.
    // Keep the earlier Undo checkpoint if this position already has one.
    if (playerTimes === restored?.times && timesByMoveRef.current.has(historyLen)) return;
    if (clockEnabled && gameId && !terminal && !isNewGame && !isTakenBack)
      timesByMoveRef.current.set(historyLen, playerTimes);
  }, [clockEnabled, gameId, terminal, isNewGame, isTakenBack, historyLen, playerTimes, restored]);

  // Initialize player times when clock is enabled and game is active
  useEffect(() => {
    // A kept game brings its own times, set in this same commit.
    if (!clockEnabled || !gameState || kept) {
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
      waitingForBoardRef.current = false;
      turnStartTimeRef.current = terminal ? null : Date.now();
      prevCurrentPlayerRef.current = gameState.currentPlayer;
    }
  }, [clockEnabled, gameState, timeControl.initialTimeMs, playerTimes, terminal, kept]);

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
    if (terminal) {
      waitingForBoardRef.current = false;
      turnStartTimeRef.current = null;
    }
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
          // Running out of time ends that clock, without an increment.
          const last = gameState.moveHistory[gameState.moveHistory.length - 1];
          if (last?.type === 'timeout' && last.player === prevPlayer)
            return { ...prev, [prevPlayer]: 0 };
          const timeWithIncrement = timeAfterMove + timeControl.incrementMs;
          return { ...prev, [prevPlayer]: timeWithIncrement };
        });

      // Reset turn start time for the new player
      waitingForBoardRef.current = showingComputer;
      turnStartTimeRef.current = showingComputer ? null : Date.now();
    }

    prevCurrentPlayerRef.current = currentPlayer;
  }, [
    clockEnabled,
    gameState,
    timeControl.incrementMs,
    timeControl.initialTimeMs,
    showingComputer,
  ]);

  // The board always finishes: by itself, when it is pressed, and at once when the
  // page is hidden or shows something else. From then on the turn costs time.
  useEffect(() => {
    if (showingComputer || !waitingForBoardRef.current) return;
    waitingForBoardRef.current = false;
    turnStartTimeRef.current = Date.now();
  }, [showingComputer]);

  // Capture the exact departure time between display ticks. No timer runs
  // while the page is away. Use the values from this committed turn rather
  // than the next turn's refs when React cleans up the effect.
  useEffect(() => {
    if (!engine || !gameState) return;
    if (!clockEnabled || isNewGame) {
      pausedClocks.delete(engine);
      return;
    }
    const timesByMove = timesByMoveRef.current;
    const started = turnStartTimeRef.current;
    const mover = gameState.currentPlayer;
    const runningHuman =
      gameState.gameStatus === 'active' &&
      gameState.players.some((p) => p.playerNumber === mover && p.type !== 'ai')
        ? mover
        : null;
    const id = gameState.id;
    return () => {
      const times = { ...playerTimes };
      if (runningHuman !== null && started !== null) {
        const base = times[runningHuman] ?? timeControl.initialTimeMs;
        times[runningHuman] = Math.max(0, base - (Date.now() - started));
      }
      pausedClocks.set(engine, {
        gameId: id,
        historyLen,
        timeControl,
        times,
        timesByMove,
        runningHuman,
      });
    };
  }, [
    engine,
    gameState,
    historyLen,
    timeControl,
    clockEnabled,
    playerTimes,
    isNewGame,
    showingComputer,
  ]);

  const runningPlayer =
    clockEnabled &&
    gameState?.gameStatus === 'active' &&
    !gameState.players.some((p) => p.playerNumber === gameState.currentPlayer && p.type === 'ai')
      ? gameState.currentPlayer
      : null;

  // The display and a saved position use the same calculation. On a phone
  // the last render can be much earlier than the visibility or pagehide event.
  const balances = () => {
    let flaggedPlayer: number | null = null;
    const times: Record<number, number> = {};
    if (clockEnabled && gameState) {
      // Initialize all players with initial time
      for (const player of gameState.players) {
        times[player.playerNumber] = isNewGame
          ? timeControl.initialTimeMs
          : (earlierTimes[player.playerNumber] ?? timeControl.initialTimeMs);
      }

      if (lastMover !== null && finalTime !== null) times[lastMover] = finalTime;

      // Always deduct from the turn's starting balance. Reading twice must
      // not charge the same time twice, or charge a move still being shown.
      if (
        !isNewGame &&
        !isTakenBack &&
        runningPlayer !== null &&
        turnStartTimeRef.current !== null &&
        prevCurrentPlayerRef.current === runningPlayer
      ) {
        const baseTime = playerTimes[runningPlayer] ?? timeControl.initialTimeMs;
        const elapsed = Date.now() - turnStartTimeRef.current;
        times[runningPlayer] = Math.max(0, baseTime - elapsed);
        if (times[runningPlayer] === 0) flaggedPlayer = runningPlayer;
      }
    }
    return { times, flaggedPlayer };
  };
  const { times: displayPlayerTimes, flaggedPlayer } = balances();

  // A new turn or a resumed clock can start between display ticks.
  // Read the start after the turn effects, then wake at most one second later
  // and shorten the final tick to the actual deadline.
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const started = turnStartTimeRef.current;
    if (runningPlayer === null || started === null || flaggedPlayer !== null) return;
    const deadline = started + (playerTimes[runningPlayer] ?? timeControl.initialTimeMs);
    const delay = Math.max(0, Math.min(1000, deadline - Date.now()));
    const timer = setTimeout(() => setTick(tick + 1), delay);
    return () => clearTimeout(timer);
  }, [runningPlayer, playerTimes, timeControl.initialTimeMs, flaggedPlayer, tick, showingComputer]);

  return {
    clockEnabled,
    setClockEnabled,
    timeControl,
    setTimeControl,
    playerTimes: displayPlayerTimes,
    readClock: clockEnabled ? () => ({ ...timeControl, times: balances().times }) : undefined,
    resetPlayerTimes,
    flaggedPlayer,
  };
}

export default useSandboxClock;
