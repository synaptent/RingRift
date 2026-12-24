import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const good = {
  db_path: 'example.db',
  marked_useless: false,
  total_games: 4,
  games_inspected: 1,
  structure_counts: { good: 1 },
};
const report = (row: unknown) => JSON.stringify({ total_databases: 1, databases: [row] });
const previous = report({ ...good, db_path: 'previous.db' });

describe.each([true, false])('replay DB healthcheck, strict = %s', (strict) => {
  const filename = 'db_health.replay_healthcheck.json';
  let root: string;
  let service: string;
  let summary: string;
  let output: string;

  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'replay-health-'));
    service = path.join(root, 'ai-service');
    fs.mkdirSync(service);
    summary = path.join(service, filename);
    output = '';
    for (const method of ['log', 'warn', 'error'] as const) {
      jest.spyOn(console, method).mockImplementation((...args: unknown[]) => {
        output += args.join(' ') + '\n';
      });
    }
  });

  afterEach(() => {
    jest.restoreAllMocks();
    fs.rmSync(root, { recursive: true, force: true });
  });

  function run(payload?: string, status: number | Error = 0) {
    const spawnSync = jest.fn((_command: string, args: string[], options: { cwd: string }) => {
      expect(options.cwd).toBe(service);
      expect(args).toEqual([
        'scripts/cleanup_useless_replay_dbs.py',
        '--summary-json',
        expect.any(String),
      ]);
      const destination = args[2];
      expect(path.relative(service, destination)).not.toMatch(/^\.\./);
      if (payload !== undefined) fs.writeFileSync(destination, payload);
      return status instanceof Error ? { error: status, status: null } : { status };
    });
    const { argv, exitCode } = process;
    try {
      process.argv = ['node', 'healthcheck', ...(strict ? ['--fail-on-useless'] : [])];
      process.exitCode = 0;
      jest.isolateModules(() => {
        jest.doMock('child_process', () => ({ spawnSync }));
        jest.doMock('path', () => ({ ...path, resolve: () => root }));
        jest.requireActual('../../../scripts/replay-db-healthcheck');
      });
      expect(spawnSync).toHaveBeenCalledTimes(1);
      expect(fs.readdirSync(service)).toEqual(fs.existsSync(summary) ? [filename] : []);
      expect(output).not.toContain('--delete');
      return process.exitCode;
    } finally {
      process.argv = argv;
      process.exitCode = exitCode;
    }
  }

  const failure = strict ? 1 : 0;
  it('does not accept a missing report', () => {
    expect(run()).toBe(failure);
    expect(output).toContain('No current');
    expect(fs.existsSync(summary)).toBe(false);
  });

  it.each([
    ['missing', undefined],
    ['truncated', '{'],
    ['null', 'null'],
    ['wrong collection', '{"total_databases":1,"databases":{}}'],
    ['missing total', JSON.stringify({ databases: [good] })],
    ['count mismatch', JSON.stringify({ total_databases: 2, databases: [good] })],
    ['empty', '{"total_databases":0,"databases":[]}'],
    ['null row', report(null)],
    ['unknown status', report({ ...good, marked_useless: 'false' })],
    ['no path', report({ ...good, db_path: '' })],
    ['duplicate', JSON.stringify({ total_databases: 2, databases: [good, good] })],
  ])('preserves but never reuses the prior report when %s', (_reason, payload) => {
    fs.writeFileSync(summary, previous);
    expect(run(payload)).toBe(failure);
    expect(output).toContain('No current');
    expect(output).not.toContain('previous.db');
    expect(fs.readFileSync(summary, 'utf8')).toBe(previous);
  });

  it.each([1, 4])('accepts positive evidence with games_inspected = %i', (games_inspected) => {
    const healthy = report({ ...good, games_inspected });
    fs.writeFileSync(summary, previous);
    expect(run(healthy)).toBe(0);
    expect(fs.readFileSync(summary, 'utf8')).toBe(healthy);
    expect(output).toMatch(/with good games:\s+1/i);
  });

  it.each([
    { ...good, marked_useless: true, structure_counts: {} },
    { ...good, retained_reason: 'incomplete scan' },
    { ...good, structure_counts: {} },
    { ...good, structure_counts: { good: 0 } },
    { ...good, structure_counts: { good: '1' } },
    { ...good, structure_counts: { good: 2 } },
    { ...good, games_inspected: 5 },
  ])('publishes flagged evidence and identifies the file for %j', (row) => {
    const flagged = report(row);
    expect(run(flagged)).toBe(failure);
    expect(output).toContain('example.db');
    if ('retained_reason' in row) expect(output).toContain('incomplete scan');
    expect(fs.readFileSync(summary, 'utf8')).toBe(flagged);
  });

  it('keeps inconclusive reports separate from useless and positive findings', () => {
    const mixed = JSON.stringify({
      total_databases: 3,
      databases: [
        good,
        { ...good, db_path: 'empty.db', marked_useless: true, structure_counts: {} },
        { ...good, db_path: 'locked.db', retained_reason: 'active journal' },
      ],
    });
    expect(run(mixed)).toBe(failure);
    expect(output).toContain('With good games: 1');
    expect(output).toContain('Marked useless: 1');
    expect(output).toContain('Unverified: 1');
    expect(output).toContain('locked.db active journal');
    expect(output).toContain('empty.db');
    expect(fs.readFileSync(summary, 'utf8')).toBe(mixed);
  });

  it.each([7, new Error('unavailable')])('preserves scanner failure for %s', (error) => {
    fs.writeFileSync(summary, previous);
    expect(run(report(good), error)).toBe(typeof error === 'number' ? error : 1);
    expect(fs.readFileSync(summary, 'utf8')).toBe(previous);
  });
});
