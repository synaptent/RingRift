/**
 * Pass or fail rule for browser-measured move latency.
 *
 * The median catches a delay on every move. The 95th percentile lets one slow
 * move in 36 pass, because a single pause on a shared CI machine says nothing
 * about the product. The 99th percentile (the slowest move, for fewer than 100
 * samples) still fails a move that takes far too long.
 *
 * p95 and p99 are the staging SLOs in STRATEGIC_ROADMAP.md §2.2. In 57 CI runs
 * on 24 Dec 2026 (2,052 moves), the median of a run was 16 to 36 ms.
 */
export const MOVE_LATENCY_LIMITS_MS = { p50: 100, p95: 300, p99: 600 } as const;

export type MoveLatency = Record<keyof typeof MOVE_LATENCY_LIMITS_MS, number>;

export function summarizeMoveLatency(samples: readonly number[]): MoveLatency {
  if (samples.length === 0) throw new Error('No move latency samples');
  const sorted = [...samples].sort((a, b) => a - b);
  // Nearest rank: the smallest sample that at least q of all samples do not exceed.
  const at = (q: number) => sorted[Math.ceil(q * sorted.length) - 1];
  return { p50: at(0.5), p95: at(0.95), p99: at(0.99) };
}

/** One line for each limit the samples break; empty when they pass. */
export function moveLatencyBreaches(samples: readonly number[]): string[] {
  const summary = summarizeMoveLatency(samples);
  return (Object.keys(MOVE_LATENCY_LIMITS_MS) as (keyof MoveLatency)[])
    .filter((name) => !(summary[name] <= MOVE_LATENCY_LIMITS_MS[name]))
    .map((name) => `${name} ${summary[name].toFixed(1)} ms > ${MOVE_LATENCY_LIMITS_MS[name]} ms`);
}
