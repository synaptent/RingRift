#!/usr/bin/env ts-node
/**
 * TS↔Python parity wrapper with Prometheus metrics.
 *
 * Runs the Python_vs_TS.traceParity Jest suite and records a single
 * ringrift_parity_checks_total sample via MetricsService to indicate
 * whether the batch passed or failed.
 *
 * Intended for CI/CLIs; unit tests remain focused on correctness and
 * do not emit metrics directly.
 */

import { resolve } from 'node:path';
import { runCLI } from 'jest';

export async function runTraceMetric(): Promise<boolean> {
  const root = resolve(__dirname, '..');
  let passed = false;
  try {
    const { results } = await runCLI(
      {
        $0: process.argv[1],
        _: [resolve(root, 'tests/unit/Python_vs_TS.traceParity.test.ts')],
        runTestsByPath: true,
        runInBand: true,
        silent: true,
        bail: 0,
        // Have Jest return the empty result to us instead of exiting before
        // we can emit the failed sample.
        passWithNoTests: true,
      },
      [root]
    );
    passed =
      results.success &&
      !results.wasInterrupted &&
      results.numPassedTests > 0 &&
      results.numPassedTests === results.numTotalTests;
    if (!results.numPassedTests) console.error('No trace comparisons passed.');
  } catch (error) {
    console.error('Could not run trace parity checks', error);
  }
  const { recordParityBatchResult } = await import('../src/server/utils/parityMetrics');
  recordParityBatchResult(passed);
  return passed;
}

if (require.main === module) {
  process.env.NODE_ENV ??= 'test';
  void runTraceMetric().then((passed) => {
    process.exitCode = passed ? 0 : 1;
  });
}
