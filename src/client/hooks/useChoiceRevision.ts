import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import type { PlayerChoice } from '../../shared/types/game';

/**
 * Key the controls to the offer that the player pressed. A new choice can
 * reuse every ID. Replacing its controls prevents a release on the old
 * choice from clicking the new one. Countdown ticks keep the same object.
 */
export function useChoiceRevision(choice: PlayerChoice | readonly object[] | null): number {
  const [prompt, setPrompt] = useState({ choice, revision: 0 });
  if (prompt.choice !== choice) {
    setPrompt({ choice, revision: prompt.revision + 1 });
  }
  return prompt.revision;
}

// A held activation key can still be down when the next move gets focus.
export function preventRepeatedChoice(event: KeyboardEvent) {
  if (event.repeat && (event.key === 'Enter' || event.key === ' ')) event.preventDefault();
}

export function useMoveChoiceControls(choices: readonly object[] | null) {
  const revision = useChoiceRevision(choices);
  const firstRef = useRef<HTMLButtonElement>(null);
  // Replace the buttons, not the dialog layer. Restore focus only if the
  // old button was removed and no other dialog (such as Help) owns focus.
  useEffect(() => {
    if (document.activeElement === document.body) firstRef.current?.focus();
  }, [revision]);
  return { revision, firstRef };
}
