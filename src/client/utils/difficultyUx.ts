export interface DifficultyDescriptor {
  /** Numeric ladder level (1–10). Matches the difficulty field on AI profiles. */
  id: number;
  /** Short, player-facing label, e.g. "Challenging" or "Expert". */
  name: string;
  /** One-line summary used in dropdowns and compact selectors. */
  shortDescription: string;
  /** Richer text used in "About difficulty levels" help surfaces. */
  detailedDescription: string;
  /** Who this level is primarily for, phrased in human skill terms. */
  recommendedAudience: string;
  /** Optional implementation or calibration notes (not usually shown directly to players). */
  notes?: string;
}

/**
 * Ordered metadata for AI difficulty levels D1–D10 as exposed in the client.
 *
 * This table is intentionally small and stable so that:
 * - Client UX can show meaningful labels instead of bare numbers.
 * - Calibration UX can reference the same wording as
 *   docs/ai/AI_HUMAN_CALIBRATION_GUIDE.md.
 *
 * Engine behaviour is still defined by the canonical ladder:
 * - Python: ai-service/app/config/ladder_config.py
 * - TypeScript: server/game/ai/AIEngine.ts + AI_DIFFICULTY_PRESETS.
 */
export const calibrationLevels = [2, 4, 6, 8];

export const DIFFICULTY_DESCRIPTORS: readonly DifficultyDescriptor[] = [
  {
    id: 1,
    name: 'Beginner',
    shortDescription: 'Chooses randomly from legal moves.',
    detailedDescription:
      'Use this level to practice placements, captures and scoring without a deliberate strategy from the opponent.',
    recommendedAudience: 'First game',
  },
  {
    id: 2,
    name: 'Learner',
    shortDescription: 'A casual opponent that scores moves using hand-written rules.',
    detailedDescription:
      'A quick opponent for trying a plan and learning what makes a move valuable.',
    recommendedAudience: 'Learning the rules',
  },
  {
    id: 3,
    name: 'Casual',
    shortDescription: 'The method depends on the board and number of players.',
    detailedDescription:
      'On small two-player boards D3 scores moves directly. Other setups can use a search and may need a model.',
    recommendedAudience: 'Short practice games',
  },
  {
    id: 4,
    name: 'Challenging',
    shortDescription: 'Tries possible replies before choosing a move.',
    detailedDescription:
      'Practice looking ahead before you leave a tall stack exposed. Some D4 configurations need a trained model.',
    recommendedAudience: 'Intermediate tactical practice',
  },
  {
    id: 5,
    name: 'Tough',
    shortDescription: 'Explores candidate moves and their replies.',
    detailedDescription:
      'Try the same opening at D4 and D5. The search method and model requirements depend on your board and player count.',
    recommendedAudience: 'Planning ahead',
  },
  {
    id: 6,
    name: 'Advanced',
    shortDescription: 'Practice finding strong replies against a model-guided search.',
    detailedDescription:
      'A model must be present and pass the startup check for your board and player count.',
    recommendedAudience: 'Practicing against neural search',
  },
  {
    id: 7,
    name: 'Expert',
    shortDescription: 'Uses Monte Carlo tree search to explore possible turns.',
    detailedDescription:
      'D7 tries out continuations before committing to a move. Some configurations also use a trained model. A turn can include several searches.',
    recommendedAudience: 'Longer practice games',
  },
  {
    id: 8,
    name: 'Strong Expert',
    shortDescription: 'Combines tree search with a trained model.',
    detailedDescription:
      'D8 uses a model to help choose which branches to explore. Compare it with D7 on the same board.',
    recommendedAudience: 'Comparing search styles',
  },
  {
    id: 9,
    name: 'Elite',
    shortDescription: 'An experimental level with a board-specific search.',
    detailedDescription:
      'This level uses neural guidance. The search method can change between two-player and multiplayer games.',
    recommendedAudience: 'Testing a different search',
    notes: 'Experimental and unrated. This level is outside the calibration study.',
  },
  {
    id: 10,
    name: 'Max Challenge',
    shortDescription: 'The highest numbered level. Allow extra thinking time.',
    detailedDescription:
      'A single turn can involve several slow decisions. The strength difference from D7 through D9 is still being tested.',
    recommendedAudience: 'Patient players',
    notes: 'Unrated. This level is outside the calibration study.',
  },
];

/**
 * Convenience helper for looking up a difficulty descriptor by its id.
 */
export function getDifficultyDescriptor(id: number): DifficultyDescriptor | undefined {
  return DIFFICULTY_DESCRIPTORS.find((descriptor) => descriptor.id === id);
}
