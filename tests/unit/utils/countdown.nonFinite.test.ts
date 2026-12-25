import {
  formatDecisionCountdown,
  getCountdownSeverity,
  msToDisplaySeconds,
} from '../../../src/client/utils/countdown';

describe('getCountdownSeverity non-finite consistency regressions', () => {
  it('returns null for +Infinity and -Infinity consistently with msToDisplaySeconds', () => {
    for (const nonFinite of [Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN]) {
      expect(msToDisplaySeconds(nonFinite)).toBeNull();
      expect(formatDecisionCountdown(nonFinite)).toBeNull();
      expect(getCountdownSeverity(nonFinite)).toBeNull();
    }
  });
});
