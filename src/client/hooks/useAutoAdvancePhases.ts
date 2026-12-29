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
  const submitted = useRef<{ key: string } | null>(null);
  const [failed, setFailed] = useState<{ key: string } | null>(null);
  const active = gameState?.gameStatus === 'active' && isMyTurn;
  const { pass, key } = automaticPass(isMyTurn ? gameState : null, validMoves);

  const send = useCallback(() => {
    if (!key || !pass || blocked) return;
    const attempt = { key };
    submitted.current = attempt;
    submitMove({ type: pass.type, player: pass.player, to: pass.to, from: pass.from }, () => {
      // A snapshot or question can supersede this send before React paints.
      // Offer a retry only if this exact decision is still ours below.
      if (submitted.current === attempt) setFailed(attempt);
    });
  }, [blocked, key, pass, submitMove]);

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
  if (blocked || !failed || failed.key !== key) return null;
  return () => {
    if (submitted.current !== failed) return;
    setFailed(null);
    send();
  };
}

export default useAutoAdvancePhases;
