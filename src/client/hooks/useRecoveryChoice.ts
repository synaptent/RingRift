import { useCallback, useLayoutEffect, useRef, useState } from 'react';
import type { Move } from '../../shared/types/game';

/** A prompt belongs to one game and one decision. Invalidate pending clicks on
 * reconnection, replacement or turn change without submitting a default. */
export function useRecoveryChoice(game: unknown, decision: string | number | undefined) {
  const [recoveryChoices, setChoices] = useState<Move[]>([]);
  const pending = useRef<{
    choices: Move[];
    resolve: (choice: Move | null) => void;
  } | null>(null);

  useLayoutEffect(() => {
    setChoices((current) => (current.length ? [] : current));
    return () => {
      pending.current?.resolve(null);
      pending.current = null;
    };
  }, [game, decision]);

  const requestRecoveryChoice = useCallback((choices: Move[]) => {
    pending.current?.resolve(null);
    pending.current = null;
    setChoices(choices);
    if (!choices.length) return Promise.resolve(null);
    return new Promise<Move | null>((resolve) => {
      pending.current = { choices, resolve };
    });
  }, []);

  const resolveRecoveryChoice = useCallback((move: Move | null) => {
    const request = pending.current;
    if (!request || (move && !request.choices.includes(move))) return;
    pending.current = null;
    setChoices([]);
    request.resolve(move);
  }, []);

  return {
    recoveryChoices,
    recoveryChoicePromptOpen: recoveryChoices.length > 0,
    requestRecoveryChoice,
    resolveRecoveryChoice,
  };
}
