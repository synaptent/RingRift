import {
  createPendingRequestState,
  createPendingResponseState,
  createRematchAcceptedState,
  createRematchDeclinedState,
  createRematchExpiredState,
} from '../../src/client/state/RematchStateMachine';

describe('RematchStateMachine edge cases', () => {
  it('falls back to Date.now() instead of storing NaN/Infinity timestamps across all constructors', () => {
    const before = Date.now();
    const pendingReq = createPendingRequestState('game-1', Number.NaN);
    const pendingResp = createPendingResponseState(
      'req-1',
      'game-1',
      'alice',
      Number.POSITIVE_INFINITY
    );
    const accepted = createRematchAcceptedState('game-2', 'game-1', Number.NEGATIVE_INFINITY);
    const declined = createRematchDeclinedState('local', 'game-1', Number.NaN);
    const expired = createRematchExpiredState('game-1', Number.NaN);
    const after = Date.now();

    for (const ts of [
      pendingReq.requestedAt,
      pendingResp.receivedAt,
      accepted.acceptedAt,
      declined.declinedAt,
      expired.expiredAt,
    ]) {
      expect(Number.isFinite(ts)).toBe(true);
      expect(ts).toBeGreaterThanOrEqual(before);
      expect(ts).toBeLessThanOrEqual(after);
    }
  });
});
