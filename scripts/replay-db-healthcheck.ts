#!/usr/bin/env ts-node
/**
 * Run the replay DB scanner in dry-run mode. By default, report findings
 * without failing on missing evidence. Scanner or execution failures always fail.
 * With --fail-on-useless, require a fresh, nonempty report with a structurally
 * good game in each listed DB. This cannot verify file discovery or every game.
 *
 * TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/replay-db-healthcheck.ts [--fail-on-useless]
 */

/* eslint-disable no-console */

import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

interface DatabaseReport {
  db_path: string;
  marked_useless: boolean;
  retained_reason?: unknown;
  structure_counts?: { good?: unknown };
  games_inspected?: unknown;
  total_games?: unknown;
}

function readReport(file: string): DatabaseReport[] {
  const summary: unknown = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (
    !summary ||
    typeof summary !== 'object' ||
    !('databases' in summary) ||
    !Array.isArray(summary.databases) ||
    !('total_databases' in summary) ||
    summary.total_databases !== summary.databases.length ||
    summary.total_databases === 0
  ) {
    throw new Error('Expected a nonempty list matching total_databases.');
  }

  const seen = new Set<string>();
  for (const row of summary.databases) {
    if (
      !row ||
      typeof row.db_path !== 'string' ||
      !row.db_path.trim() ||
      seen.has(row.db_path) ||
      typeof row.marked_useless !== 'boolean'
    ) {
      throw new Error('Invalid or duplicate database entry.');
    }
    seen.add(row.db_path);
  }
  return summary.databases;
}

function positiveCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0;
}

function hasGoodGame(db: DatabaseReport): boolean {
  const good = db.structure_counts?.good;
  return (
    db.retained_reason === undefined &&
    positiveCount(good) &&
    positiveCount(db.games_inspected) &&
    positiveCount(db.total_games) &&
    good <= db.games_inspected &&
    db.games_inspected <= db.total_games
  );
}

function main(): void {
  const strict = process.argv.includes('--fail-on-useless');
  const service = path.join(path.resolve(__dirname, '..'), 'ai-service');
  const summary = path.join(service, 'db_health.replay_healthcheck.json');
  // A successful scan with no databases may not write a report. Never read a
  // previous run's artifact. Publish a valid current report on the same volume.
  const scratch = fs.mkdtempSync(path.join(service, '.replay-health-'));
  const current = path.join(scratch, 'summary.json');
  try {
    const result = spawnSync(
      process.env.PYTHON || 'python',
      ['scripts/cleanup_useless_replay_dbs.py', '--summary-json', current],
      { cwd: service, stdio: 'inherit', env: { ...process.env, PYTHONPATH: '.' } }
    );
    if (result.error || result.status !== 0) {
      console.error(
        'Replay DB scan failed. No current report published.',
        result.error?.message ?? result.signal ?? result.status
      );
      process.exitCode = result.status || 1;
      return;
    }

    let databases: DatabaseReport[];
    try {
      databases = readReport(current);
    } catch (error) {
      console.warn(
        'No current replay DB report. Any previous summary is stale.',
        error instanceof Error ? error.message : String(error)
      );
      if (strict) process.exitCode = 1;
      return;
    }
    fs.renameSync(current, summary);

    const useless = databases.filter((db) => db.marked_useless);
    const unknown = databases.filter((db) => !db.marked_useless && !hasGoodGame(db));
    console.log('Databases listed:', databases.length);
    console.log('With good games:', databases.length - useless.length - unknown.length);
    console.log('Marked useless:', useless.length);
    console.log('Unverified:', unknown.length);
    console.log('Full summary:', summary);
    if (useless.length || unknown.length) {
      console.warn('Preserve and inspect the flagged replay databases:');
      for (const db of useless)
        console.warn('  Marked useless:', db.db_path, db.retained_reason ?? '');
      for (const db of unknown) console.warn('  Unverified:', db.db_path, db.retained_reason ?? '');
      if (strict) process.exitCode = 1;
    }
  } finally {
    fs.rmSync(scratch, { recursive: true, force: true });
  }
}

try {
  main();
} catch (error) {
  console.error(
    'Replay DB healthcheck failed:',
    error instanceof Error ? error.message : String(error)
  );
  process.exitCode = 1;
}
