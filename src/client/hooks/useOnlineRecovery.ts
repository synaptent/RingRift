import { useCallback, useLayoutEffect, useRef } from 'react';
import { toast } from 'react-hot-toast';
import type { Move, GameState } from '../../shared/types/game';
import { fingerprintGameState } from '../../shared/engine/core';
import { moveMatchKey } from '../../shared/engine/serviceMove';
import type { UseBackendBoardHandlersDeps } from './useBackendBoardHandlers';

function sameDecision(before: GameState, now: GameState) {
  if (before === now) return true;
  return (
    before.id === now.id &&
    before.moveHistory.length === now.moveHistory.length &&
    before.players.every((seat) =>
      now.players.some((other) => other.playerNumber === seat.playerNumber && other.id === seat.id)
    ) &&
    fingerprintGameState(before) === fingerprintGameState(now)
  );
}

/** Keep a recovery open across a refresh of the same board. A successful
 * choice must use the current board's sender and its authoritative move ID. */
export function useOnlineRecovery(deps: UseBackendBoardHandlersDeps) {
  const live = useRef<UseBackendBoardHandlersDeps | null>(null);
  const pending = useRef<Move[] | null>(null);
  useLayoutEffect(() => {
    const previous = live.current?.gameState;
    const { gameState, isPlayer, isMyTurn, isConnectionActive, pendingChoice } = deps;
    const canPlay =
      gameState?.gameStatus === 'active' &&
      gameState.currentPhase === 'movement' &&
      isPlayer &&
      isMyTurn &&
      isConnectionActive &&
      !pendingChoice;
    const sameDialog = live.current?.requestRecoveryChoice === deps.requestRecoveryChoice;
    if (
      pending.current &&
      (!canPlay || !previous || !sameDialog || !sameDecision(previous, gameState))
    ) {
      pending.current = null;
      // useRecoveryChoice retires a replaced session itself. An empty list
      // dismisses a request that still belongs to us without picking a payer.
      if (sameDialog) void deps.requestRecoveryChoice?.([]);
    }
    live.current = canPlay ? deps : null;
  });
  useLayoutEffect(
    () => () => {
      live.current = null;
      pending.current = null;
    },
    []
  );

  return useCallback((moves: Move[]) => {
    const board = live.current;
    if (!board || !moves.length || !board.validMoves?.includes(moves[0])) return;
    const request = board.requestRecoveryChoice;
    if (moves.length > 1 && !request) return;
    pending.current = moves;
    const apply = (choice: Move | null) => {
      const current = live.current;
      if (!current || pending.current !== moves) return;
      pending.current = null;
      if (!choice || !moves.includes(choice) || choice.player !== current.gameState?.currentPlayer)
        return;
      const options = current.validMoves ?? [];
      // The same landing can have several payments or line segments.
      const key = moveMatchKey(choice);
      const matchesNow = options.filter(
        (move) => move.type === 'recovery_slide' && moveMatchKey(move) === key
      );
      const [move] = matchesNow;
      if (
        matchesNow.length !== 1 ||
        !move.id ||
        options.some((other) => other !== move && other.id === move.id)
      ) {
        toast.error('Recovery choices changed. Select the marker again.');
        return;
      }
      current.submitMove(move);
      current.setSelected(undefined);
      current.setValidTargets([]);
    };
    if (moves.length === 1) apply(moves[0]);
    else if (request) void request(moves).then(apply, () => apply(null));
  }, []);
}
