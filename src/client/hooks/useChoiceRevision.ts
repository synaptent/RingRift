import { useState } from 'react';
import type { PlayerChoice } from '../../shared/types/game';

/**
 * Key the controls to the offer that the player pressed. A new choice can
 * reuse every ID. Replacing its controls prevents a release on the old
 * choice from clicking the new one. Countdown ticks keep the same object.
 */
export function useChoiceRevision(choice: PlayerChoice | null): number {
  const [prompt, setPrompt] = useState({ choice, revision: 0 });
  if (prompt.choice !== choice) {
    setPrompt({ choice, revision: prompt.revision + 1 });
  }
  return prompt.revision;
}
