import {
  createConnectedState,
  createReconnectingState,
  updateHeartbeat,
  getTimeSinceHeartbeat,
  isHeartbeatStale,
} from '../../src/client/state/ConnectionStateMachine';

describe('ConnectionStateMachine edge cases', () => {
  it('clamps negative clock skew in getTimeSinceHeartbeat to 0 and rejects non-finite timestamps', () => {
    const connected = createConnectedState('game-1', 10_000);
    expect(getTimeSinceHeartbeat(connected, 9_500)).toBe(0);
    expect(getTimeSinceHeartbeat(connected, Number.NaN)).toBeNull();
    expect(getTimeSinceHeartbeat(connected, Number.POSITIVE_INFINITY)).toBeNull();
  });

  it('returns false from isHeartbeatStale for negative or NaN thresholds', () => {
    const connected = createConnectedState('game-1', 10_000);
    expect(isHeartbeatStale(connected, -100, 10_000)).toBe(false);
    expect(isHeartbeatStale(connected, Number.NaN, 20_000)).toBe(false);
  });

  it('normalizes invalid or fractional attemptCount in createReconnectingState', () => {
    expect(createReconnectingState('game-1', null, 0, 10_000).attemptCount).toBe(1);
    expect(createReconnectingState('game-1', null, -3, 10_000).attemptCount).toBe(1);
    expect(createReconnectingState('game-1', null, Number.NaN, 10_000).attemptCount).toBe(1);
    expect(createReconnectingState('game-1', null, 2.9, 10_000).attemptCount).toBe(2);
  });

  it('ignores non-finite nowMs in updateHeartbeat instead of corrupting lastHeartbeatAt with NaN', () => {
    const connected = createConnectedState('game-1', 10_000);
    const updated = updateHeartbeat(connected, Number.NaN);
    expect(Number.isFinite(updated.lastHeartbeatAt)).toBe(true);
    expect(updated.lastHeartbeatAt).toBe(10_000);
  });
});
