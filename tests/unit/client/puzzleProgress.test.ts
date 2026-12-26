import {
  buildPuzzleShareUrl,
  getDailyPuzzleIndex,
  getDifficultyLabel,
  getPuzzleDifficulty,
  loadSolvedPuzzleIds,
  saveSolvedPuzzleIds,
  SOLVED_PUZZLES_STORAGE_KEY,
} from '../../../src/client/utils/puzzleProgress';

describe('puzzleProgress utilities', () => {
  beforeEach(() => {
    localStorage.removeItem(SOLVED_PUZZLES_STORAGE_KEY);
  });

  it('classifies chain scores into easy (3), medium (4-5), and hard (6+)', () => {
    expect(getPuzzleDifficulty(3)).toBe('easy');
    expect(getDifficultyLabel('easy')).toBe('3 rings');
    expect(getPuzzleDifficulty(4)).toBe('medium');
    expect(getPuzzleDifficulty(5)).toBe('medium');
    expect(getDifficultyLabel('medium')).toBe('4–5 rings');
    expect(getPuzzleDifficulty(6)).toBe('hard');
    expect(getPuzzleDifficulty(10)).toBe('hard');
    expect(getDifficultyLabel('hard')).toBe('6+ rings');
  });

  it('computes a deterministic UTC-date daily puzzle index within bounds', () => {
    const day1 = new Date('2026-12-22T01:00:00Z');
    const day1Late = new Date('2026-12-22T23:59:59Z');
    const day2 = new Date('2026-12-23T00:00:00Z');
    const idx1 = getDailyPuzzleIndex(60, day1);
    expect(idx1).toBeGreaterThanOrEqual(0);
    expect(idx1).toBeLessThan(60);
    expect(getDailyPuzzleIndex(60, day1Late)).toBe(idx1);
    expect(getDailyPuzzleIndex(60, day2)).not.toBe(idx1);
    expect(getDailyPuzzleIndex(0, day1)).toBe(0);
  });

  it('persists and recovers solved puzzle IDs safely even with corrupt localStorage', () => {
    saveSolvedPuzzleIds(['p1', 'p2', 'p1', '  ']);
    expect(Array.from(loadSolvedPuzzleIds())).toEqual(['p1', 'p2']);

    localStorage.setItem(SOLVED_PUZZLES_STORAGE_KEY, '{not-json');
    expect(loadSolvedPuzzleIds().size).toBe(0);

    localStorage.setItem(SOLVED_PUZZLES_STORAGE_KEY, JSON.stringify({ bad: true }));
    expect(loadSolvedPuzzleIds().size).toBe(0);
  });

  it('never overwrites unknown progress after a storage read failure', () => {
    const storage = {
      getItem() {
        throw new Error('Storage unavailable');
      },
      setItem: jest.fn(),
    };
    saveSolvedPuzzleIds(['p1'], storage);
    expect(storage.setItem).not.toHaveBeenCalled();
  });

  it('builds a clean shareable puzzle URL with encoded id', () => {
    expect(buildPuzzleShareUrl('https://ringrift.gg/', '/puzzles', 'hex8_2p_abc_12')).toBe(
      'https://ringrift.gg/puzzles?id=hex8_2p_abc_12'
    );
  });
});
