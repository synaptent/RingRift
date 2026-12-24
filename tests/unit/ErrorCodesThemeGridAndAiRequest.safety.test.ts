/**
 * Safety & correctness regression tests for:
 * - src/server/errors/errorCodes.ts
 * - src/client/utils/playerTheme.ts
 * - src/shared/stateMachines/aiRequest.ts
 */

import { ErrorCodes, normalizeErrorCode } from '../../src/server/errors/errorCodes';
import {
  getPlayerColorClass,
  getPlayerColorHex,
  getPlayerTheme,
  type ColorVisionMode,
} from '../../src/client/utils/playerTheme';
import {
  isDeadlineExceeded,
  markCanceled,
  markCompleted,
  markFailed,
  markInFlight,
  markQueued,
  markTimedOut,
} from '../../src/shared/stateMachines/aiRequest';

describe('normalizeErrorCode safety regressions', () => {
  it('ignores Object.prototype keys instead of returning inherited functions', () => {
    for (const protoKey of ['toString', 'constructor', 'valueOf', 'hasOwnProperty', '__proto__']) {
      const normalized = normalizeErrorCode(protoKey);
      expect(typeof normalized).toBe('string');
      expect(normalized).toBe(ErrorCodes.SERVER_INTERNAL_ERROR);
    }
    expect(normalizeErrorCode(null as unknown as string)).toBe(ErrorCodes.SERVER_INTERNAL_ERROR);
  });
});

describe('playerTheme safety regressions', () => {
  it('falls back to normal palette instead of crashing on Object.prototype mode names', () => {
    for (const protoMode of ['constructor', 'toString', 'valueOf', '__proto__']) {
      const badMode = protoMode as unknown as ColorVisionMode;
      expect(getPlayerColorHex(0, badMode)).toBe('#f0603a');
      expect(getPlayerColorClass(1, badMode, 'bg')).toBe('bg-p2');
      expect(getPlayerTheme(1, badMode).hex).toBe('#f0603a');
    }
  });
});

describe('aiRequest state machine safety regressions', () => {
  it('clamps negative clock skew durations to 0 across terminal transitions', () => {
    const inflight = markInFlight(markQueued(2000), 2000, 5000);
    const completed = markCompleted(inflight, 1500);
    expect(completed.kind === 'completed' && completed.latencyMs).toBe(0);

    const timedOut = markTimedOut(inflight, 1500);
    expect(timedOut.kind === 'timed_out' && timedOut.durationMs).toBe(0);

    const failed = markFailed('AI_SERVICE_ERROR', undefined, inflight, 1500);
    expect(failed.kind === 'failed' && failed.durationMs).toBe(0);

    const canceled = markCanceled('manual', inflight, 1500);
    expect(canceled.kind === 'canceled' && canceled.durationMs).toBe(0);
  });

  it('ignores non-finite or negative timeoutMs instead of storing NaN/stale deadlineAt', () => {
    const queuedNan = markQueued(1000, Number.NaN);
    expect(queuedNan.kind === 'queued' && queuedNan.timeoutMs).toBeUndefined();

    const inflightNan = markInFlight(queuedNan, 1000, Number.NaN);
    expect(inflightNan.kind === 'in_flight' && inflightNan.deadlineAt).toBeUndefined();
    expect(isDeadlineExceeded(inflightNan, 999999)).toBe(false);

    const inflightNeg = markInFlight(markQueued(1000), 1000, -500);
    expect(inflightNeg.kind === 'in_flight' && inflightNeg.deadlineAt).toBeUndefined();
  });
});
