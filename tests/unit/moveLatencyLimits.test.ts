import {
  measureMoveLatency,
  moveLatencyBreaches,
  summarizeMoveLatency,
} from '../e2e/helpers/moveLatency';

const normal = Array.from({ length: 36 }, (_, i) => 15 + i);
const withSlow = (...slow: number[]) => [...normal.slice(slow.length), ...slow];

describe('move latency limits', () => {
  it('uses nearest-rank percentiles', () => {
    const samples = Array.from({ length: 100 }, (_, i) => 100 - i);
    expect(summarizeMoveLatency(samples)).toEqual({ p50: 50, p95: 95, p99: 99 });
  });

  it('passes normal moves and one slow move among 36', () => {
    expect(moveLatencyBreaches(normal)).toEqual([]);
    expect(moveLatencyBreaches(withSlow(319))).toEqual([]);
  });

  it('fails when every move is 100 ms slower', () => {
    expect(moveLatencyBreaches(normal.map((ms) => ms + 100))).toEqual(['p50 132.0 ms > 100 ms']);
  });

  it('fails on two slow moves among 36', () => {
    expect(moveLatencyBreaches(withSlow(319, 319))).toEqual(['p95 319.0 ms > 300 ms']);
  });

  it('fails on one move that takes far too long', () => {
    expect(moveLatencyBreaches(withSlow(601))).toEqual(['p99 601.0 ms > 600 ms']);
  });

  it('does not pass without usable samples', () => {
    expect(() => moveLatencyBreaches([])).toThrow('No move latency samples');
    expect(moveLatencyBreaches([NaN])).toHaveLength(3);
  });
});

describe('measuring move latency', () => {
  const stalled = withSlow(698);
  const slower = normal.map((ms) => ms + 100);
  const measuring = (...sets: number[][]) => jest.fn(async () => sets.shift()!);

  it('measures once when the first set passes', async () => {
    const measureSet = measuring(normal);
    expect(await measureMoveLatency(measureSet)).toEqual({ sets: [normal], breaches: [] });
    expect(measureSet).toHaveBeenCalledTimes(1);
  });

  it('passes when only the first set breaks a limit, and keeps both sets', async () => {
    expect(await measureMoveLatency(measuring(stalled, normal))).toEqual({
      sets: [stalled, normal],
      breaches: [],
    });
  });

  it('fails when the second set breaks a limit too, and does not try again', async () => {
    const measureSet = measuring(slower, slower, normal);
    expect((await measureMoveLatency(measureSet)).breaches).toEqual(['p50 132.0 ms > 100 ms']);
    expect(measureSet).toHaveBeenCalledTimes(2);
    expect((await measureMoveLatency(measuring(stalled, slower))).breaches).toHaveLength(1);
  });
});
