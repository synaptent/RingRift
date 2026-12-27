import type { BoardType, RulesOptions } from '../types/game';

/** Optional Square8 modes for two players. See docs/planning/SQUARE8_OPTIONAL_MODES.md. */
export type Square8ModeId = 'points' | 'wrap';

export interface Square8Mode {
  id: Square8ModeId;
  rulesOptions: RulesOptions & { pointsTarget: number; ringsPerPlayer: number };
}

const POINTS: Square8Mode['rulesOptions'] = {
  swapRuleEnabled: false,
  ringsPerPlayer: 24,
  scoring: 'multiplier',
  pointsTarget: 40,
  territoryClaim: 'keep-a-stack',
};

/** For `wrap`: what wins, and whether territory also connects over corners. */
const WRAP_POINTS_TARGET = 36;
const WRAP_TERRITORY_JOINS: RulesOptions['territoryJoins'] = 'corners';

export const SQUARE8_MODES: readonly Square8Mode[] = [
  { id: 'points', rulesOptions: POINTS },
  {
    id: 'wrap',
    rulesOptions: {
      ...POINTS,
      pointsTarget: WRAP_POINTS_TARGET,
      boardEdges: 'joined',
      territoryJoins: WRAP_TERRITORY_JOINS,
    },
  },
];

/**
 * Whether a game has rules that only the practice board knows. Saved games, the
 * text notation and the AI service would treat it as a normal game.
 */
export function hasTrialRules(rules: RulesOptions | undefined): boolean {
  return Boolean(
    rules?.scoring ||
    rules?.pointsTarget !== undefined ||
    rules?.territoryClaim ||
    rules?.boardEdges ||
    rules?.territoryJoins
  );
}

/** The rules of a chosen mode, or nothing for the normal rules and for every other board or player count. */
export function square8ModeRules(
  mode: Square8ModeId | undefined,
  boardType: BoardType,
  numPlayers: number
): RulesOptions | undefined {
  if (boardType !== 'square8' || numPlayers !== 2) return undefined;
  const rules = SQUARE8_MODES.find(({ id }) => id === mode)?.rulesOptions;
  return rules && { ...rules };
}
