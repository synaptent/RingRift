export type PuzzleDifficulty = 'easy' | 'medium' | 'hard';
export type PuzzleFilter = 'all' | PuzzleDifficulty | 'unsolved';

export const SOLVED_PUZZLES_STORAGE_KEY = 'ringrift_solved_puzzles_v1';

/**
 * Classify a chain-capture puzzle by its required capture chain length.
 * Natural split for the 60 validated 2-player Hex8 puzzles:
 * - easy: 3 rings (23 puzzles)
 * - medium: 4-5 rings (24 puzzles)
 * - hard: 6+ rings (13 puzzles, up to 10-ring chains)
 */
export function getPuzzleDifficulty(score: number): PuzzleDifficulty {
  if (!Number.isFinite(score) || score <= 3) return 'easy';
  if (score <= 5) return 'medium';
  return 'hard';
}

export function getDifficultyLabel(tier: PuzzleDifficulty): string {
  switch (tier) {
    case 'easy':
      return '3 rings';
    case 'medium':
      return '4–5 rings';
    case 'hard':
      return '6+ rings';
  }
}

/**
 * Deterministic UTC-date-seeded index for "Today's puzzle" so all players
 * playing on the same day get the same two-player Hex8 tactical challenge
 * with zero backend dependency.
 */
export function getDailyPuzzleIndex(count: number, now: Date = new Date()): number {
  if (!Number.isSafeInteger(count) || count <= 0) return 0;
  if (!(now instanceof Date) || !Number.isFinite(now.getTime())) return 0;
  const key = `${now.getUTCFullYear()}-${String(now.getUTCMonth() + 1).padStart(2, '0')}-${String(
    now.getUTCDate()
  ).padStart(2, '0')}`;
  // FNV-1a 32-bit hash for uniform day-to-day spread
  let hash = 0x811c9dc5;
  for (let i = 0; i < key.length; i++) {
    hash ^= key.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash % count;
}

export function loadSolvedPuzzleIds(storage?: Pick<Storage, 'getItem'>): Set<string> {
  try {
    const store = storage ?? (typeof localStorage !== 'undefined' ? localStorage : undefined);
    if (!store) return new Set();
    const raw = store.getItem(SOLVED_PUZZLES_STORAGE_KEY);
    if (!raw) return new Set();
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return new Set();
    return new Set(parsed.filter((v): v is string => typeof v === 'string' && v.trim().length > 0));
  } catch {
    return new Set();
  }
}

export function saveSolvedPuzzleIds(
  ids: Iterable<string>,
  storage?: Pick<Storage, 'setItem'>
): void {
  try {
    const store = storage ?? (typeof localStorage !== 'undefined' ? localStorage : undefined);
    if (!store) return;
    const clean = Array.from(new Set(ids)).filter(
      (v) => typeof v === 'string' && v.trim().length > 0
    );
    store.setItem(SOLVED_PUZZLES_STORAGE_KEY, JSON.stringify(clean));
  } catch {
    // Storage unavailable or quota exceeded — degrade silently without breaking gameplay
  }
}

export function buildPuzzleShareUrl(origin: string, pathname: string, puzzleId: string): string {
  const cleanOrigin = origin.replace(/\/+$/, '');
  const cleanPath = pathname.startsWith('/') ? pathname : `/${pathname}`;
  return `${cleanOrigin}${cleanPath}?id=${encodeURIComponent(puzzleId)}`;
}
