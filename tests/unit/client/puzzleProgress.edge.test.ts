import { getDailyPuzzleIndex, getPuzzleDifficulty } from '../../../src/client/utils/puzzleProgress';

describe('puzzleProgress non-finite and invalid-Date regressions', () => {
  it('classifies NaN and non-finite scores as easy rather than hard', () => {
    expect(getPuzzleDifficulty(Number.NaN)).toBe('easy');
    expect(getPuzzleDifficulty(Number.POSITIVE_INFINITY)).toBe('easy');
    expect(getPuzzleDifficulty(Number.NEGATIVE_INFINITY)).toBe('easy');
  });

  it('returns 0 deterministically instead of hashing "NaN-NaN-NaN" on an invalid Date', () => {
    expect(getDailyPuzzleIndex(60, new Date('invalid-date'))).toBe(0);
  });
});
