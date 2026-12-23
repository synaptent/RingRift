/**
 * Wall-clock allowance for one AI move request, by difficulty.
 *
 * Python search at high levels is bounded by a simulation count, not by the
 * level's nominal think time (up to 42 s at level 10), and the first
 * request also pays for model loading. A flat 30 s request timeout made
 * strong levels time out and silently fall back to a weaker local engine.
 * Levels 7-10 therefore get longer allowances; the client shows a thinking
 * indicator while it waits. The configured timeout remains the floor.
 */
const HIGH_LEVEL_TIMEOUT_MS: Readonly<Record<number, number>> = {
  7: 45_000,
  8: 60_000,
  9: 75_000,
  10: 90_000,
};

export function aiMoveTimeoutMs(difficulty: number | undefined, baseTimeoutMs: number): number {
  const level = Math.max(1, Math.min(10, Math.round(difficulty ?? 5)));
  return Math.max(baseTimeoutMs, HIGH_LEVEL_TIMEOUT_MS[level] ?? 0);
}

/** Include the browser-to-host margin when diagnosing a slow sandbox turn. */
export function sandboxMoveTimeoutMs(difficulty: number | undefined): number {
  return aiMoveTimeoutMs(difficulty, 30_000) + 7_000;
}

/**
 * Typical wall-clock time for one AI move at each level, for the "thinking"
 * indicator. Strong levels search for many seconds (the Python ladder allows
 * 13-21 s at level 8, 17-28 s at level 9 and 26-42 s at level 10), so short estimates made a normal search look stuck.
 */
export function expectedAIThinkMs(difficulty: number): number {
  const level = Math.max(1, Math.min(10, Math.round(difficulty)));
  if (level <= 2) return 600;
  if (level <= 4) return 2_500;
  if (level <= 6) return 5_000;
  if (level === 7) return 10_000;
  if (level === 8) return 15_000;
  if (level === 9) return 20_000;
  return 30_000;
}
