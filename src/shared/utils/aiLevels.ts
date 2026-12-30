/**
 * The most levels a ladder of computer players can have. Most boards have ten; the AI
 * service reports how many a board has, and plays a higher number as the highest it has.
 */
export const MAX_AI_LEVEL = 20;

export const isAILevel = (level: unknown): level is number =>
  Number.isInteger(level) && (level as number) >= 1 && (level as number) <= MAX_AI_LEVEL;

export const clampAILevel = (level: number): number =>
  Math.max(1, Math.min(MAX_AI_LEVEL, Math.round(level)));
