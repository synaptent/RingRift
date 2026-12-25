/**
 * @fileoverview useSandboxAILoop Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** over the sandbox engine.
 * It manages UI state for AI turn execution, not rules logic.
 *
 * Canonical SSoT:
 * - AI turn logic: `src/client/sandbox/sandboxAI.ts`
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 *
 * This adapter:
 * - Runs AI turns in an async loop (with safety bounds)
 * - Triggers AI turn checks when human actions complete
 * - Schedules continuation batches for AI-vs-AI games
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useCallback, useEffect, useRef } from 'react';
import type { Position } from '../../shared/types/game';
import { useSandbox } from '../contexts/SandboxContext';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { FreezeDebugger } from '../utils/freezeDebugger';

export interface UseSandboxAILoopOptions {
  setSelected: (pos: Position | undefined) => void;
  setValidTargets: (cells: Position[]) => void;
  /** Hold the computers after the move on the board until play resumes. */
  paused?: boolean;
  /** Show each computer move for at least this long before the next one. */
  minMoveMs?: number;
  /** Resolves once the board has shown that many moves. The next one waits for it. */
  whenShown?: ((moves: number) => Promise<void>) | undefined;
}

export interface UseSandboxAILoopReturn {
  /** Trigger a re-render for AI-vs-AI games */
  bumpSandboxTurn: () => void;
  /** Check if AI should run and start the loop if needed */
  maybeRunSandboxAiIfNeeded: (engineOverride?: ClientSandboxEngine) => void;
  /** Run the AI turn loop (internal, exposed for testing) */
  runSandboxAiTurnLoop: (engineOverride?: ClientSandboxEngine, moves?: number) => Promise<void>;
}

/**
 * Hook for managing AI turn execution in sandbox mode.
 *
 * Drives AI-vs-AI game progression with bounded batches and
 * inter-move delays for visual continuity.
 */
export function useSandboxAILoop({
  setSelected,
  setValidTargets,
  paused = false,
  minMoveMs = 0,
  whenShown,
}: UseSandboxAILoopOptions): UseSandboxAILoopReturn {
  const {
    sandboxEngine,
    setSandboxLastProgressAt,
    setSandboxStallWarning,
    setSandboxStateVersion,
  } = useSandbox();

  // The loop outlives the render that started it.
  const pace = useRef({ paused, minMoveMs, whenShown });
  pace.current = { paused, minMoveMs, whenShown };

  // Ownership follows the actual board. A previous turn may resolve after a
  // replacement game has already started, including during inter-move delays.
  type Loop = {
    engine: ClientSandboxEngine;
    continuation?: number | undefined;
    pendingCancel?: (() => void) | undefined;
  };
  const active = useRef<Loop | null>(null);
  const stop = useCallback((engine: ClientSandboxEngine) => {
    const loop = active.current;
    if (loop?.engine === engine) {
      active.current = null;
      if (loop.continuation !== undefined) window.clearTimeout(loop.continuation);
      loop.pendingCancel?.();
      loop.pendingCancel = undefined;
    }
    engine.cancelPendingAI?.();
  }, []);

  useEffect(
    () => () => {
      if (sandboxEngine) stop(sandboxEngine);
    },
    [sandboxEngine, stop]
  );

  // An override may start before its engine has committed to React state.
  useEffect(
    () => () => {
      if (active.current) stop(active.current.engine);
    },
    [stop]
  );

  const bumpSandboxTurn = useCallback(() => {
    setSandboxStateVersion((t) => t + 1);
  }, [setSandboxStateVersion]);

  const runSandboxAiTurnLoop = useCallback(
    async (engineOverride?: ClientSandboxEngine, moves = Infinity) => {
      const engine = engineOverride ?? sandboxEngine;
      if (!engine) return;

      if (active.current?.engine === engine) return;
      if (active.current) stop(active.current.engine);
      const loop: Loop = { engine };
      active.current = loop;

      try {
        let safetyCounter = 0;

        // RR-FIX-2026-01-12: Determine batch size based on board complexity.
        // Large boards with many pieces need smaller batches to prevent freezes.
        const initialState = engine.getGameState();
        const stackCount = initialState.board.stacks.size;
        const isLargeBoard =
          initialState.boardType === 'square19' || initialState.boardType === 'hexagonal';
        const isVeryComplex = stackCount > 60 || (isLargeBoard && stackCount > 30);
        const isModeratelyComplex = stackCount > 30 || isLargeBoard;

        // Reduce batch size on complex boards to give browser more breathing room
        const batchSize = Math.min(moves, isVeryComplex ? 4 : isModeratelyComplex ? 8 : 32);

        // Allow a bounded number of consecutive AI turns per batch to avoid
        // accidental infinite loops, but drive progression one visible move at a
        // time so AI-vs-AI games feel continuous rather than "bursty".
        while (safetyCounter < batchSize) {
          if (active.current !== loop) return;
          const state = engine.getGameState();
          if (state.gameStatus !== 'active') break;
          const current = state.players.find((p) => p.playerNumber === state.currentPlayer);
          if (!current || current.type !== 'ai') break;

          // RR-FIX-2026-01-12: Use requestIdleCallback when available for smoother
          // scheduling. This allows the browser to prioritize user interactions
          // and layout work before running the next AI turn.
          const yieldToBrowser = (): Promise<void> => {
            return new Promise((resolve) => {
              let settled = false;
              const finish = () => {
                if (settled) return;
                settled = true;
                loop.pendingCancel = undefined;
                resolve();
              };
              if (typeof requestIdleCallback !== 'undefined') {
                const idleId = requestIdleCallback(finish, { timeout: 100 });
                loop.pendingCancel = () => {
                  if (typeof cancelIdleCallback !== 'undefined') {
                    cancelIdleCallback(idleId);
                  }
                  finish();
                };
              } else {
                const timerId = window.setTimeout(finish, 0);
                loop.pendingCancel = () => {
                  window.clearTimeout(timerId);
                  finish();
                };
              }
            });
          };

          // Yield to browser BEFORE heavy AI computation to prevent
          // browser freeze on large boards.
          await yieldToBrowser();
          if (active.current !== loop) return;

          // RR-FIX-2026-01-12: Capture state BEFORE AI turn for freeze debugging.
          // If the browser freezes, the last saved state is the problematic one.
          // Enable via: window.__FREEZE_DEBUGGER__.enable() in browser console.
          FreezeDebugger.beforeAITurn(state, safetyCounter);

          try {
            await engine.maybeRunAITurn();
          } finally {
            FreezeDebugger.afterAITurn();
          }
          if (active.current !== loop) return;

          setSelected(undefined);
          setValidTargets([]);
          bumpSandboxTurn();
          setSandboxLastProgressAt(pace.current.paused ? null : Date.now());
          setSandboxStallWarning(null);

          safetyCounter += 1;
          if (safetyCounter >= moves) return;

          // The checks that end a turn show nothing new, and only after them is it
          // known whether the turn won the game.
          const played = engine.getGameState();
          if (
            played.gameStatus === 'active' &&
            played.currentPlayer === current.playerNumber &&
            (played.currentPhase === 'line_processing' ||
              played.currentPhase === 'territory_processing')
          ) {
            continue;
          }

          // RR-FIX-2026-01-12: Adaptive delay based on board complexity to prevent
          // browser freeze. The key insight is that move enumeration complexity is
          // O(stacks × directions × cells), which grows quadratically on large boards.
          // With 90+ stacks and 30+ capture options (as seen in the freeze logs),
          // each AI turn can take 500ms-2s+ of pure computation.
          const currentStackCount = state.board.stacks.size;
          const markerCount = state.board.markers.size;
          const currentIsLarge = state.boardType === 'square19' || state.boardType === 'hexagonal';

          let baseDelay: number;
          if (currentStackCount > 80 || (currentIsLarge && currentStackCount > 50)) {
            // Very complex state: 500ms delay to let browser recover
            baseDelay = 500;
          } else if (currentStackCount > 50 || (currentIsLarge && currentStackCount > 30)) {
            // Complex state: 350ms delay
            baseDelay = 350;
          } else if (currentIsLarge || currentStackCount > 30 || markerCount > 30) {
            // Moderately complex: 250ms delay
            baseDelay = 250;
          } else {
            // Simple state: 120ms delay
            baseDelay = 120;
          }

          // Small delay between moves so AI-only games progress in a smooth
          // sequence rather than a single visual burst of many moves.
          await new Promise<void>((resolve) => {
            let settled = false;
            const finish = () => {
              if (settled) return;
              settled = true;
              loop.pendingCancel = undefined;
              resolve();
            };
            const timerId = window.setTimeout(
              () => {
                const shown = pace.current.whenShown?.(played.moveHistory.length);
                if (!shown) return finish();
                // The next computer cannot start until the board has caught up,
                // so the stall watchdog does not count that time against it.
                setSandboxLastProgressAt(null);
                void shown.then(() => {
                  if (settled) return;
                  setSandboxLastProgressAt(Date.now());
                  finish();
                });
              },
              Math.max(baseDelay, pace.current.minMoveMs)
            );
            loop.pendingCancel = () => {
              window.clearTimeout(timerId);
              finish();
            };
          });
        }

        // If the game is still active and the next player is an AI, schedule
        // another batch so AI-vs-AI games continue advancing without manual
        // clicks. The safety counter above still bounds each batch.
        if (active.current !== loop || pace.current.paused) return;
        const finalState = engine.getGameState();
        const next = finalState.players.find((p) => p.playerNumber === finalState.currentPlayer);
        if (finalState.gameStatus === 'active' && next && next.type === 'ai') {
          // Release the lock before scheduling next batch to allow re-entry
          loop.continuation = window.setTimeout(() => {
            if (active.current !== loop) return;
            active.current = null;
            void runSandboxAiTurnLoop(engine);
          }, 200);
        }
      } finally {
        if (active.current === loop && loop.continuation === undefined) active.current = null;
      }
    },
    [
      stop,
      sandboxEngine,
      setSelected,
      setValidTargets,
      setSandboxLastProgressAt,
      setSandboxStallWarning,
      bumpSandboxTurn,
    ]
  );

  const maybeRunSandboxAiIfNeeded = useCallback(
    (engineOverride?: ClientSandboxEngine) => {
      const engine = engineOverride ?? sandboxEngine;
      if (!engine || pace.current.paused) return;

      const state = engine.getGameState();
      const current = state.players.find((p) => p.playerNumber === state.currentPlayer);
      if (state.gameStatus === 'active' && current && current.type === 'ai') {
        void runSandboxAiTurnLoop(engine);
      }
    },
    [sandboxEngine, runSandboxAiTurnLoop]
  );

  // Pausing drops a move in progress, and playing on asks for it again.
  const wasPaused = useRef(paused);
  useEffect(() => {
    if (wasPaused.current === paused) return;
    wasPaused.current = paused;
    if (paused) {
      if (sandboxEngine) stop(sandboxEngine);
      setSandboxLastProgressAt(null);
      setSandboxStallWarning(null);
    } else {
      maybeRunSandboxAiIfNeeded();
    }
  }, [
    paused,
    sandboxEngine,
    stop,
    maybeRunSandboxAiIfNeeded,
    setSandboxLastProgressAt,
    setSandboxStallWarning,
  ]);

  return {
    bumpSandboxTurn,
    maybeRunSandboxAiIfNeeded,
    runSandboxAiTurnLoop,
  };
}

export default useSandboxAILoop;
