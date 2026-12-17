import { ClockManager } from '../../../src/server/game/managers/ClockManager';

describe('ClockManager AI seats', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  it('never times out an AI player and charges it no time', () => {
    const onTimeout = jest.fn();
    const clock = new ClockManager({ onTimeout, disableTimers: false });

    clock.startTimer({ playerNumber: 2, timeRemaining: 1000, isAI: true });
    jest.advanceTimersByTime(5000);

    expect(onTimeout).not.toHaveBeenCalled();
    expect(clock.hasActiveTimer(2)).toBe(false);
    expect(clock.stopTimerAndGetElapsed(2)).toBe(0);
  });

  it('retries a missed lock only while the same clock is current', async () => {
    const onTimeout = jest.fn();
    const withLock = jest
      .fn(async (run: () => Promise<void>) => run())
      .mockRejectedValueOnce(new Error('busy'));
    const clock = new ClockManager({ onTimeout, disableTimers: false, withLock });
    clock.startTimer({ playerNumber: 1, timeRemaining: 5, isAI: false });
    await jest.advanceTimersByTimeAsync(5);
    expect(onTimeout).not.toHaveBeenCalled();
    await jest.advanceTimersByTimeAsync(1000);
    expect(withLock).toHaveBeenCalledTimes(2);
    expect(onTimeout).toHaveBeenCalledWith(1);
    expect(clock.activeTimerCount).toBe(0);
    withLock.mockRejectedValueOnce(new Error('busy'));
    clock.startTimer({ playerNumber: 1, timeRemaining: 5, isAI: false });
    await jest.advanceTimersByTimeAsync(5);
    clock.stopAllTimers();
    await jest.advanceTimersByTimeAsync(1000);
    expect(onTimeout).toHaveBeenCalledTimes(1);
  });
  it('still times out a human player', () => {
    const onTimeout = jest.fn();
    const clock = new ClockManager({ onTimeout, disableTimers: false });

    clock.startTimer({ playerNumber: 1, timeRemaining: 1000, isAI: false });
    jest.advanceTimersByTime(1001);

    expect(onTimeout).toHaveBeenCalledWith(1);
  });
});
