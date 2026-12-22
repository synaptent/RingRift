import {
  initializeDecision,
  issueWarning,
  expireDecision,
  resolveDecision,
  getRemainingTime,
  getTimeoutForChoice,
  getWarningScheduleTime,
  type InitializeDecisionParams,
} from '../../src/shared/decisions/DecisionPhaseState';

describe('DecisionPhaseState edge cases', () => {
  const baseParams: InitializeDecisionParams = {
    phase: 'line_processing',
    player: 1,
    choiceType: 'line_reward',
    choiceKind: 'line_reward_choice',
    timeoutMs: 30000,
    nowMs: 1000000,
  };

  it('preserves startedAt across expireDecision so timeout resolution records full durationMs', () => {
    const pending = initializeDecision(baseParams);
    const expired = expireDecision(pending, 1030000);
    const resolved = resolveDecision(expired, 'timeout', undefined, 1030001);

    expect(expired.startedAt).toBe(1000000);
    expect(resolved.durationMs).toBe(30001);
  });

  it('clamps negative clock skew to 0 durationMs in resolveDecision', () => {
    const pending = initializeDecision(baseParams);
    const resolved = resolveDecision(pending, 'player_action', 'move-skew', 999500);

    expect(resolved.durationMs).toBe(0);
  });

  it('sanitizes negative and non-finite timeoutMs in initializeDecision and remainingMs in issueWarning', () => {
    const neg = initializeDecision({ ...baseParams, timeoutMs: -5000 });
    expect(neg.timeoutMs).toBe(0);
    expect(neg.deadlineMs).toBe(1000000);

    const nanState = initializeDecision({ ...baseParams, timeoutMs: Number.NaN });
    expect(nanState.timeoutMs).toBe(0);
    expect(nanState.deadlineMs).toBe(1000000);

    const warnNeg = issueWarning(neg, -250, 1000000);
    expect(warnNeg.remainingMsAtWarning).toBe(0);

    const warnNan = issueWarning(neg, Number.NaN, 1000000);
    expect(warnNan.remainingMsAtWarning).toBe(0);
  });

  it('guards non-finite nowMs in getRemainingTime and invalid config values in timeout helpers', () => {
    const pending = initializeDecision(baseParams);
    const remaining = getRemainingTime(pending, Number.NaN);
    expect(remaining).not.toBeNull();
    expect(Number.isFinite(remaining)).toBe(true);

    const badConfig = {
      baseTimeoutMs: Number.NaN,
      warningBeforeMs: Number.NaN,
      choiceTypeOverrides: {
        line_reward: -100,
      },
    };
    expect(getTimeoutForChoice('line_reward', badConfig)).toBe(0);
    expect(getTimeoutForChoice('region_order', badConfig)).toBe(0);
    expect(Number.isFinite(getWarningScheduleTime(pending, badConfig))).toBe(true);
  });
});
