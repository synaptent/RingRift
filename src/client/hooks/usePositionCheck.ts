import { useCallback, useLayoutEffect, useRef } from 'react';
import { toast } from 'react-hot-toast';
import type { GameState } from '../../shared/types/game';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { checkOpponents } from '../utils/aiOpponent';
import { activeHumanGame, playedSince } from '../utils/playedSince';

export interface PositionCheckOptions {
  playback?: boolean;
  fork?: GameState;
  keepSeats?: boolean;
  /** Nothing to check: these computers play on this device. */
  onDevice?: boolean;
  owner?: AbortSignal | undefined;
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
      if (!request?.before || request.signal.aborted || !now) return;
      if (!playedSince(request.before, now)) return;
      cancel();
      toast('The game changed, so the position wasn’t loaded.');
    },
    [cancel]
  );

  useLayoutEffect(() => cancelIfPlayed(state), [cancelIfPlayed, state]);

  const checkLoad = useCallback(
    async (
      board: GameState['boardType'],
      count: number,
      levels: number[],
      signal: AbortSignal,
      owner?: AbortSignal
    ) => {
      if (owner?.aborted) return null;
      // Even a watched game with no human moves can have a pending load.
      const before = levels.length ? activeHumanGame(engine?.getGameState()) : null;
      pending.current = { signal, before };
      // Free this launch immediately so a newer choice can start even if
      // the original check ignores cancellation and answers much later.
      const stop = () => {
        if (pending.current?.signal === signal && !signal.aborted) cancel();
      };
      owner?.addEventListener('abort', stop, { once: true });
      try {
        const mode = await checkOpponents(
          board,
          count,
          levels,
          false,
          signal,
          engine ? 'load' : 'setup'
        );
        // A move may already be on the board before React renders it.
        if (mode && before && engine && !signal.aborted) cancelIfPlayed(engine.getGameState());
        return signal.aborted ? null : mode;
      } catch (error) {
        if (signal.aborted) return null;
        throw error;
      } finally {
        owner?.removeEventListener('abort', stop);
        if (pending.current?.signal === signal) pending.current = null;
      }
    },
    [cancel, cancelIfPlayed, engine]
  );

  // A cancelled check may still be settling behind a fork or a rematch.
  const stopLoad = () => {
    if (pending.current && !pending.current.signal.aborted) cancel();
  };
  return { checkLoad, stopLoad };
}
