import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runCLI } from 'jest';
import { runTraceMetric } from '../../../scripts/run-ts-python-parity-metric';
import { recordParityBatchResult } from '../../../src/server/utils/parityMetrics';
import { parseTrace, traceFilesIn } from '../../utils/pythonTraces';

jest.mock('jest', () => ({ runCLI: jest.fn() }));
jest.mock('../../../src/server/utils/parityMetrics', () => ({
  recordParityBatchResult: jest.fn(),
}));

describe('trace metric', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterEach(() => {
    jest.restoreAllMocks();
  });

  const ok = { success: true, wasInterrupted: false, numPassedTests: 2, numTotalTests: 2 };
  it.each([
    ['passed', ok, true],
    ['no matches', { ...ok, numPassedTests: 0, numTotalTests: 0 }, false],
    ['skipped suite', { ...ok, numPassedTests: 0 }, false],
    ['one skipped', { ...ok, numPassedTests: 1 }, false],
    ['interrupted', { ...ok, wasInterrupted: true }, false],
    ['suite failure', { ...ok, success: false }, false],
  ] as const)('records one result for %s', async (_, results, expected) => {
    (runCLI as jest.Mock).mockResolvedValueOnce({ results });
    await expect(runTraceMetric()).resolves.toBe(expected);
    expect(runCLI).toHaveBeenCalledWith(
      expect.objectContaining({
        _: [expect.stringMatching(/Python_vs_TS\.traceParity\.test\.ts$/)],
        runTestsByPath: true,
        passWithNoTests: true,
        bail: 0,
      }),
      expect.any(Array)
    );
    expect(recordParityBatchResult).toHaveBeenCalledTimes(1);
    expect(recordParityBatchResult).toHaveBeenCalledWith(expected);
  });

  it('records failure if Jest cannot start', async () => {
    (runCLI as jest.Mock).mockRejectedValueOnce(new Error('configuration error'));
    await expect(runTraceMetric()).resolves.toBe(false);
    expect(recordParityBatchResult).toHaveBeenCalledTimes(1);
    expect(recordParityBatchResult).toHaveBeenCalledWith(false);
  });
});

describe('Python trace inputs', () => {
  const state = { board: {} };
  const step = {
    stateBefore: state,
    move: { type: 'move_stack' },
    stateAfter: state,
    sInvariant: 0,
  };

  it('distinguishes a contract bundle from a trace, including old file names', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rr-traces-'));
    try {
      writeFileSync(join(dir, 'line.vectors.json'), JSON.stringify({ vectors: [{}] }));
      expect(traceFilesIn(dir)).toEqual([]);
      for (const file of ['trace.json', 'old.vectors.json'])
        writeFileSync(join(dir, file), JSON.stringify([step]));
      expect(traceFilesIn(dir)).toEqual(['old.vectors.json', 'trace.json']);
      expect(() => traceFilesIn(join(dir, 'trace.json'))).toThrow();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
  it('requires a real step even for legacy traces without a hash', () => {
    expect(parseTrace(JSON.stringify([step]))).toEqual([step]);
    for (const input of [
      [],
      {},
      null,
      [null],
      [step, {}],
      [{ ...step, sInvariant: null }],
      [{ ...step, move: { type: 'chain_capture' } }],
      [{ ...step, stateHash: '' }],
    ]) {
      expect(() => parseTrace(JSON.stringify(input))).toThrow();
    }
  });
});
