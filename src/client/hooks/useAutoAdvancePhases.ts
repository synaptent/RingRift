/**
 * @fileoverview useAutoAdvancePhases Hook
 *
 * Automatically advances through game phases when there's only one valid move
 * and it's a "no-action" move type. This prevents the game from getting stuck
 * when a player has no meaningful choices to make.
 *
 * This matches the sandbox behavior where no-action moves are auto-applied
 * without requiring explicit user interaction.
 *
 * @see src/client/hooks/useSandboxInteractions.ts - Source of this pattern
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { isMoveValidInPhase } from '../../shared/engine/phaseValidation';
import type { GameState, Move } from '../../shared/types/game';
import type { SubmitMove } from './useGameActions';

/**
 * Move types that should be auto-submitted when they're the only valid option.
 * These represent situations where the player has no meaningful choice.
 */
export const NO_ACTION_MOVE_TYPES = [
  'no_placement_action',
  'no_movement_action',
  'no_line_action',
  'no_territory_action',
  'skip_capture',
  'skip_recovery',
] as const;

// Keep the confirmation timeout and the automatic send on the same decision.
export function automaticPass(gameState: GameState | null, validMoves: Move[] | null) {
  const only = validMoves?.length === 1 ? validMoves[0] : undefined;
  const pass =
    gameState?.gameStatus === 'active' &&
    only &&
    only.player === gameState.currentPlayer &&
    NO_ACTION_MOVE_TYPES.includes(only.type as (typeof NO_ACTION_MOVE_TYPES)[number])
      ? only
      : null;
  // A refresh can replace move IDs. Never replay a pass just because the
  // server sent the same position again, or a choice temporarily hid it.
  const key =
    gameState && pass && isMoveValidInPhase(pass.type, gameState.currentPhase)
      ? JSON.stringify([
          gameState.id,
          gameState.currentPlayer,
          gameState.currentPhase,
          gameState.moveHistory.length,
          pass.type,
        ])
      : null;
  return { pass, key };
}

/**
 * Hook that automatically submits no-action moves when they're the only option.
 *
 * This prevents the game from getting stuck in phases where the player has
 * no valid moves except a pass/skip action. The move is submitted after a
 * brief delay to allow the UI to update and give visual feedback.
 *
 * @param gameState - Current game state from backend
 * @param validMoves - Array of valid moves from backend (can be null during loading)
 * @param isMyTurn - Whether it's currently this player's turn
 * @returns An explicit retry only for a failed pass that is still the sole legal move.
 * @param submitMove - Function to submit a move to the server
 * @param blocked - A server decision or an outstanding submission owns the turn
 */
export function useAutoAdvancePhases(
  gameState: GameState | null,
  validMoves: Move[] | null,
  isMyTurn: boolean,
  submitMove: SubmitMove,
  blocked = false
): (() => void) | null {
  return usePassControls(gameState, validMoves, isMyTurn, submitMove, blocked).retryPass;
}

/** The board and the automatic timer can both start the same empty-hand pass. */
export function usePassControls(
  gameState: GameState | null,
  validMoves: Move[] | null,
  isMyTurn: boolean,
  submitMove: SubmitMove,
  blocked = false
) {
  const submitted = useRef<{ key: string } | null>(null);
  const [failed, setFailed] = useState<{ key: string } | null>(null);
  const active = gameState?.gameStatus === 'active' && isMyTurn;
  const { pass, key } = automaticPass(isMyTurn ? gameState : null, validMoves);

  const submitBoardMove = useCallback<SubmitMove>(
    (...args) => {
      const [move, onDiscard] = args;
      if (!key || move.type !== pass?.type) return submitMove(...args);

      // A landing may beat the 150 ms timer. Only a deliberate new action
      // after a refusal can replace that attempt or its destination.
      if (blocked || (submitted.current?.key === key && submitted.current !== failed)) {
        onDiscard?.('superseded');
        return;
      }
      const attempt = { key };
      submitted.current = attempt;
      setFailed(null);
      submitMove(move, (reason) => {
        onDiscard?.(reason);
        if (submitted.current === attempt) setFailed(attempt);
      });
    },
    [blocked, failed, key, pass, submitMove]
  );

  const send = useCallback(() => {
    if (!key || !pass || blocked) return;
    submitBoardMove({ type: pass.type, player: pass.player, to: pass.to, from: pass.from });
  }, [blocked, key, pass, submitBoardMove]);

  useEffect(() => {
    if (!active || (!blocked && !pass)) {
      submitted.current = null;
      setFailed(null);
      return;
    }
    if (blocked || !key || submitted.current?.key === key) return;
    setFailed(null);
    const timer = setTimeout(send, 150);
    return () => clearTimeout(timer);
  }, [active, blocked, key, pass, send]);

  // A refusal never schedules another pass. Require a fresh press, still
  // on this player's sole legal move, and consume that press only once.
  const retryPass =
    !blocked && failed && failed.key === key
      ? () => {
          if (submitted.current === failed) send();
        }
      : null;
  return { retryPass, submitBoardMove };
}

export default useAutoAdvancePhases;
