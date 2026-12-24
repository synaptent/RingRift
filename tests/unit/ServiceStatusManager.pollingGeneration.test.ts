import {
  ServiceStatusManager,
  type HealthCheckResult,
} from '../../src/server/services/ServiceStatusManager';

describe('ServiceStatusManager per-poll identity guard across reset/stop/restart', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('prevents an in-flight pre-reset poll from clearing pollingInFlight for a newer poll', async () => {
    const manager = new ServiceStatusManager({
      enablePolling: true,
      pollingIntervalMs: 100,
      servicesToPoll: ['database'],
    });

    let resolvePoll1!: (v: HealthCheckResult) => void;
    let resolvePoll2!: (v: HealthCheckResult) => void;
    let poll2Calls = 0;

    manager.registerHealthCheck(
      'database',
      () =>
        new Promise<HealthCheckResult>((resolve) => {
          resolvePoll1 = resolve;
        })
    );
    manager.startPolling();

    // Tick 1 starts poll #1 (remains in flight).
    jest.advanceTimersByTime(100);
    expect(resolvePoll1).toBeDefined();

    // Reset + stop + restart polling with a new health check callback.
    manager.stopPolling();
    manager.reset();
    manager.registerHealthCheck('database', () => {
      poll2Calls += 1;
      return new Promise<HealthCheckResult>((resolve) => {
        if (poll2Calls === 1) {
          resolvePoll2 = resolve;
        } else {
          resolve({ status: 'healthy' });
        }
      });
    });
    manager.startPolling();

    // Tick 2 starts poll #2 (in flight).
    jest.advanceTimersByTime(100);
    expect(poll2Calls).toBe(1);

    // Now the stale poll #1 finishes while poll #2 is STILL in flight!
    resolvePoll1({ status: 'healthy' });
    for (let i = 0; i < 6; i++) await Promise.resolve();

    // Tick 3 fires while poll #2 is STILL in flight: MUST NOT start an overlapping poll #3!
    jest.advanceTimersByTime(100);
    expect(poll2Calls).toBe(1);

    // Once poll #2 completes, the next tick MUST resume normal polling.
    resolvePoll2({ status: 'healthy' });
    for (let i = 0; i < 6; i++) await Promise.resolve();

    jest.advanceTimersByTime(100);
    expect(poll2Calls).toBe(2);

    manager.destroy();
  });

  it('keeps scheduled polling alive across reset() without stopPolling()', async () => {
    const manager = new ServiceStatusManager({
      enablePolling: true,
      pollingIntervalMs: 100,
      servicesToPoll: ['database'],
    });

    let calls = 0;
    manager.startPolling();
    manager.reset();
    manager.registerHealthCheck('database', async () => {
      calls += 1;
      return { status: 'healthy' };
    });
    manager.startPolling();

    for (let tick = 0; tick < 5; tick++) {
      jest.advanceTimersByTime(100);
      for (let i = 0; i < 6; i++) await Promise.resolve();
    }

    expect(calls).toBe(5);
    manager.destroy();
  });
});
