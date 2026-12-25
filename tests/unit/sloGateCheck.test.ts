import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {
  evaluateSLO,
  extractMetrics,
  generateReport,
  getSLODefinitions,
} from '../../scripts/slo-gate-check';

type Sample = [metric: string, value: number];

const points = (samples: Sample[]) =>
  samples.map(([metric, value]) => ({ type: 'Point', metric, data: { value } }));

const grade = (samples: Sample[]) => {
  const metrics = extractMetrics(points(samples));
  const slos = Object.fromEntries(
    Object.entries(getSLODefinitions('staging')).map(([key, definition]) => [
      key,
      evaluateSLO(key, definition, metrics),
    ])
  );
  const args = {
    env: 'staging',
    format: 'json' as const,
    failOnBreach: false,
    gateType: 'staging-promotion',
    help: false,
  };
  return generateReport(args, slos, metrics);
};

const signInOnly: Sample[] = [
  ['true_errors_total', 0],
  ['http_req_duration', 350],
  ['vus', 2],
];

const goodGame: Sample[] = [
  ...signInOnly,
  ['ws_move_stalled_total', 0],
  ['ws_connection_success_rate', 1],
  ['concurrent_active_games', 20],
  ['vus', 60],
  ['ws_moves_attempted_total', 1],
  ['ws_move_rtt_ms', 20],
  ['ai_move_latency_ms', 500],
  ['contract_failures_total', 0],
  ['id_lifecycle_mismatches_total', 0],
];

describe('SLO gate check', () => {
  it('approves when every SLO is measured and met', () => {
    const report = grade(goodGame);
    expect(report.decision.gateStatus).toBe('APPROVED');
    expect(report.overall).toMatchObject({ passed: true, passedCount: 13, notMeasuredCount: 0 });
  });

  it('reports missing data as not measured, neither passed nor breached', () => {
    const report = grade(goodGame.filter(([metric]) => metric !== 'ai_move_latency_ms'));
    expect(report.slos.latency_ai_response).toMatchObject({
      status: 'not_measured',
      passed: false,
      actual: null,
    });
    expect(report.overall).toMatchObject({ passedCount: 12, highBreaches: 0, notMeasuredCount: 1 });
    expect(report.decision.gateStatus).toBe('CONDITIONAL');
  });

  it('blocks a trial in which no game was played', () => {
    const report = grade(signInOnly);
    expect(report.overall).toMatchObject({ passed: false, gamePlayed: false });
    expect(report.decision.gateStatus).toBe('BLOCKED');
    for (const key of ['latency_move_e2e', 'move_stall_rate', 'concurrent_games']) {
      expect(report.slos[key].status).toBe('not_measured');
    }
  });

  it('counts a reported zero as a measurement', () => {
    const report = grade([...signInOnly, ['concurrent_active_games', 0]]);
    expect(report.slos.concurrent_games).toMatchObject({ status: 'breached', actual: 0 });
    expect(report.slos.true_error_rate).toMatchObject({ status: 'passed', actual: 0 });
  });

  it('counts how many games ran at the same time', () => {
    const starts = (n: number, value: number) =>
      Array.from({ length: n }, (): Sample => ['concurrent_active_games', value]);
    const oneByOne = grade([...signInOnly, ...starts(1, 1), ...starts(1, -1), ...starts(1, 1)]);
    expect(oneByOne.slos.concurrent_games).toMatchObject({ status: 'breached', actual: 1 });
    const together = grade([...signInOnly, ...starts(20, 1), ...starts(20, -1)]);
    expect(together.slos.concurrent_games).toMatchObject({ status: 'passed', actual: 20 });
  });

  it('adds up stalled moves and failed connections', () => {
    const report = grade([
      ...goodGame,
      ...Array.from({ length: 9 }, (): Sample => ['ws_moves_attempted_total', 1]),
      ['ws_move_stalled_total', 1],
      ['ws_move_stalled_total', 1],
      ['ws_connection_success_rate', 0],
    ]);
    expect(report.slos.move_stall_rate).toMatchObject({ status: 'breached', actual: 20 });
    expect(report.slos.websocket_connection_success).toMatchObject({
      status: 'breached',
      actual: 50,
    });
  });
});

describe('verify-slos.js', () => {
  let dir: string;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'verify-slos-'));
  });
  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  const verify = (samples: Sample[]) => {
    const file = path.join(dir, 'run.json');
    fs.writeFileSync(
      file,
      points(samples)
        .map((point) => JSON.stringify(point))
        .join('\n')
    );
    const script = path.resolve(__dirname, '../load/scripts/verify-slos.js');
    const { status } = spawnSync(process.execPath, [script, file, 'console', '--env', 'staging']);
    const report = JSON.parse(fs.readFileSync(path.join(dir, 'run_slo_report.json'), 'utf8'));
    return { status, report };
  };

  it('does not count missing data as passed', () => {
    const { status, report } = verify(goodGame.filter(([m]) => m !== 'ai_move_latency_ms'));
    expect(status).toBe(0);
    expect(report.all_passed).toBe(false);
    expect(report.slos.latency_ai_response).toMatchObject({
      status: 'not_measured',
      passed: false,
      actual: null,
    });
    expect(report.slos.latency_move_e2e.status).toBe('passed');
  });

  it('counts how many games ran at the same time', () => {
    const { report } = verify([
      ...goodGame.filter(([m]) => m !== 'concurrent_active_games'),
      ['concurrent_active_games', 1],
      ['concurrent_active_games', 1],
      ['concurrent_active_games', -1],
    ]);
    expect(report.slos.concurrent_games).toMatchObject({ status: 'breached', actual: 2 });
  });

  it('fails on a breach, and when nothing was measured', () => {
    expect(verify([...goodGame, ['contract_failures_total', 1]]).status).toBe(1);
    expect(verify([]).status).toBe(1);
  });
});
