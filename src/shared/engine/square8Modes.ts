import type { BoardType, RulesOptions } from '../types/game';

/** Optional Square8 modes for two players. See docs/planning/SQUARE8_OPTIONAL_MODES.md. */
export type Square8ModeId = 'points';

export interface Square8Mode {
  id: Square8ModeId;
  rulesOptions: RulesOptions & { pointsTarget: number; ringsPerPlayer: number };
}

export const SQUARE8_MODES: readonly Square8Mode[] = [
  {
    id: 'points',
    rulesOptions: {
      swapRuleEnabled: false,
      ringsPerPlayer: 24,
      scoring: 'multiplier',
      pointsTarget: 36,
      territoryClaim: 'keep-a-stack',
    },
  },
];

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
