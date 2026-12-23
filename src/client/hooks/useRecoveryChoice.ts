import { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { Move } from '../../shared/types/game';

/** A prompt belongs to one game and one decision. Invalidate pending clicks on
 * reconnection, replacement or turn change without submitting a default. */
export function useRecoveryChoice(game: unknown, decision: string | number | undefined) {
  const owner = useMemo(() => ({ game, decision }), [game, decision]);
  const activeOwner = useRef<typeof owner | null>(null);
  const [recoveryChoices, setChoices] = useState<Move[]>([]);
  const pending = useRef<{
    choices: Move[];
    resolve: (choice: Move | null) => void;
  } | null>(null);

  useLayoutEffect(() => {
    activeOwner.current = owner;
    setChoices((current) => (current.length ? [] : current));
    return () => {
      activeOwner.current = null;
      pending.current?.resolve(null);
      pending.current = null;
    };
  }, [owner]);

  const requestRecoveryChoice = useCallback(
    (moves: Move[]) => {
      if (activeOwner.current !== owner) return Promise.resolve(null);
      pending.current?.resolve(null);
      // The caller may reuse both the array and its moves. Give each dialog
      // its own list so an older button cannot answer or cancel this request.
      const choices = moves.slice();
      pending.current = null;
      setChoices(choices);
      if (!choices.length) return Promise.resolve(null);
      return new Promise<Move | null>((resolve) => {
        pending.current = { choices, resolve };
      });
    },
    [owner]
  );

  const resolveRecoveryChoice = useCallback(
    (move: Move | null) => {
      const request = pending.current;
      if (
        !request ||
        request.choices !== recoveryChoices ||
        (move && !request.choices.includes(move))
      )
        return;
      pending.current = null;
      setChoices([]);
      request.resolve(move);
    },
    [recoveryChoices]
  );

  return {
    recoveryChoices,
    recoveryChoicePromptOpen: recoveryChoices.length > 0,
    requestRecoveryChoice,
    resolveRecoveryChoice,
  };
}
