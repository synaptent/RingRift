import type { TimeControl } from '../../shared/types/game';

// GameEngine converts these seconds to milliseconds when it initializes
// players and adds an increment. Stored player balances are already in ms.
export function hostedTimeControl(
  raw: unknown,
  source: 'session' | 'rematch',
  uncheckpointedClockMs = 0
): TimeControl {
  const value: unknown = typeof raw === 'string' ? JSON.parse(raw) : raw;
  const clock = value as Partial<TimeControl> | null | undefined;
  // Match just the old rematch writer's untyped default. Never guess the
  // units of a configured clock from the magnitude of its fields.
  const oldRematch =
    clock &&
    Object.keys(clock).length === 2 &&
    clock.initialTime === 300_000 &&
    clock.increment === 5_000;
  if (clock == null || oldRematch) {
    const fallback: TimeControl =
      source === 'rematch' || oldRematch
        ? { type: 'blitz', initialTime: 300, increment: 5 }
        : { type: 'rapid', initialTime: 600, increment: 0 };
    // Without a checkpoint, only the running balance was saved. If it
    // exceeds the corrected budget, retain the old starting allowance
    // for all seats. The session still validates the balance against it.
    if (uncheckpointedClockMs > fallback.initialTime * 1000) fallback.initialTime *= 1000;
    return fallback;
  }

  const { initialTime } = clock;
  const increment = clock.increment ?? 0;
  if (
    (clock.type != null && typeof clock.type !== 'string') ||
    typeof initialTime !== 'number' ||
    !Number.isFinite(initialTime * 1000) ||
    initialTime < 0 ||
    typeof increment !== 'number' ||
    !Number.isFinite(increment * 1000) ||
    increment < 0
  ) {
    throw new Error('Invalid saved time control');
  }

  return { ...clock, type: clock.type ?? 'rapid', initialTime, increment };
}
