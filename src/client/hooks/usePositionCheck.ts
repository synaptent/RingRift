import { useCallback, useLayoutEffect, useRef } from 'react';
import { toast } from 'react-hot-toast';
import type { GameState } from '../../shared/types/game';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { checkOpponents } from '../utils/aiOpponent';

/** An opponent can finish its turn while a person is waiting to load a position. */
function playedSince(before: GameState, now: GameState): boolean {
  if (now.gameStatus !== before.gameStatus) return true;
  const start = before.moveHistory.length;
  const last = before.moveHistory[start - 1];
  // Adding another ring edits the placement instead of appending a move.
  if (
    last?.type === 'place_ring' &&
    (last.placementCount ?? 1) !== (now.moveHistory[start - 1]?.placementCount ?? 1)
  )
    return true;

  let people = before.players.filter((p) => p.type === 'human').map((p) => p.playerNumber);
  for (const move of now.moveHistory.slice(start)) {
    if (people.includes(move.player) && !move.type.startsWith('no_')) return true;
    if (move.type === 'swap_sides') people = people.map((seat) => 3 - seat);
  }
  return false;
}

/** A load must not replace play that continued after the picker closed. */
export function usePositionCheck(
  engine: ClientSandboxEngine | null,
  state: GameState | null,
  cancel: () => void
) {
  const pending = useRef<{ signal: AbortSignal; before: GameState | null } | null>(null);

  const cancelIfPlayed = useCallback(
    (now: GameState | null) => {
      const request = pending.current;
      if (!request?.before || request.signal.aborted || !now || !playedSince(request.before, now))
        return;
      cancel();
      toast('The game changed, so the position wasn’t loaded.');
    },
    [cancel]
  );

  useLayoutEffect(() => cancelIfPlayed(state), [cancelIfPlayed, state]);

  const checkLoad = useCallback(
    async (board: GameState['boardType'], count: number, levels: number[], signal: AbortSignal) => {
      // Even a watched game with no human moves can have a pending load.
      const game = levels.length ? engine?.getGameState() : null;
      const before =
        game?.gameStatus === 'active' && game.players.some((p) => p.type === 'human') ? game : null;
      pending.current = { signal, before };
      try {
        const mode = await checkOpponents(board, count, levels, false, signal);
        // A move may already be on the board before React renders it.
        if (mode && before && engine && !signal.aborted) cancelIfPlayed(engine.getGameState());
        return signal.aborted ? null : mode;
      } catch (error) {
        if (signal.aborted) return null;
        throw error;
      } finally {
        if (pending.current?.signal === signal) pending.current = null;
      }
    },
    [cancelIfPlayed, engine]
  );

  // A cancelled check may still be settling behind a fork or a rematch.
  const stopLoad = () => {
    if (pending.current && !pending.current.signal.aborted) cancel();
  };
  return { checkLoad, stopLoad };
}
