/**
 * @fileoverview useAutoAdvancePhases Hook
 *
 * Submit forced passes and verified single landings through the normal
 * board path. Never infer a forced movement from the selected stack alone.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { getValidMoves } from '../../shared/engine/orchestration/turnOrchestrator';
import { isMoveValidInPhase } from '../../shared/engine/phaseValidation';
import { moveMatchKey } from '../../shared/engine/serviceMove';
import { hasJoinedEdges } from '../../shared/engine/standardRules';
import { isCaptureMove, type GameState, type Move } from '../../shared/types/game';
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

// A stale or filtered offer is not proof of a forced move. Check the whole
// position, including captures, against the same enumerator used by the host.
function soleBoardMove(state: GameState, move: Move): boolean {
  if (
    !isMoveValidInPhase(move.type, state.currentPhase) ||
    // A jump after a normal move is optional, even if the offer omits the skip.
    (move.type === 'overtaking_capture' && state.currentPhase !== 'movement') ||
    (isCaptureMove(move) && !move.captureTarget) ||
    !move.from ||
    !move.to ||
    move.direction ||
    !state.board?.stacks ||
    state.board.edges ||
    hasJoinedEdges(state.rulesOptions) ||
    move.moveNumber !== state.moveHistory.length + 1 ||
    !state.players?.some((p) => p.playerNumber === state.currentPlayer && p.type === 'human')
  ) {
    return false;
  }
  // The enumerator reads the origin from each stack, not its map key.
  // A partial board cannot establish that this is the only legal landing.
  for (const stack of state.board.stacks.values()) {
    if (!stack.position) return false;
  }
  const legal = getValidMoves(state);
  return (
    legal.length === 1 &&
    legal[0].type === move.type &&
    moveMatchKey(legal[0]) === moveMatchKey(move)
  );
}

const isBoardMove = (move: Move) => move.type === 'move_stack' || isCaptureMove(move);

// Keep the confirmation timeout and the automatic send on the same decision.
export function automaticStep(gameState: GameState | null, validMoves: Move[] | null) {
  const only = validMoves?.length === 1 ? validMoves[0] : undefined;
  const pass =
    gameState?.gameStatus === 'active' &&
    only &&
    only.player === gameState.currentPlayer &&
    (isBoardMove(only)
      ? soleBoardMove(gameState, only)
      : NO_ACTION_MOVE_TYPES.includes(only.type as (typeof NO_ACTION_MOVE_TYPES)[number]))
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
          isBoardMove(pass) ? moveMatchKey(pass) : pass.type,
        ])
      : null;
  return { pass, key };
}

/** Pass-only callers must never mistake a movement for a pass. */
export function automaticPass(gameState: GameState | null, validMoves: Move[] | null) {
  if (validMoves?.[0] && isBoardMove(validMoves[0])) return { pass: null, key: null };
  return automaticStep(gameState, validMoves);
}

/**
 * Automatically submit a forced step after a short delay for visual feedback.
 *
 * @param gameState - Current game state from backend
 * @param validMoves - Array of valid moves from backend (can be null during loading)
 * @param isMyTurn - Whether it's currently this player's turn
 * @returns An explicit retry only for a failed step that is still the sole legal move.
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

/** A press, a queued landing and the automatic timer share one submission. */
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
  const { pass, key } = useMemo(
    () => automaticStep(isMyTurn ? gameState : null, validMoves),
    [gameState, isMyTurn, validMoves]
  );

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
    submitBoardMove({
      type: pass.type,
      player: pass.player,
      to: pass.to,
      from: pass.from,
      ...(isCaptureMove(pass) && { captureTarget: pass.captureTarget }),
    });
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
  return {
    retryPass,
    submitBoardMove,
    movingAutomatically: !!pass && isBoardMove(pass) && !blocked,
  };
}

export default useAutoAdvancePhases;
