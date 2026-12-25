#!/usr/bin/env ts-node
/**
 * Database Backup & Restore Drill Harness
 * -----------------------------------------------------------------------------
 *
 * Orchestrates the non-destructive backup/restore drill described in
 * docs/runbooks/DATABASE_BACKUP_AND_RESTORE_DRILL.md:
 *
 * - Take a logical backup of the primary DB (via docker compose + pg_dump).
 * - Restore that backup into a new scratch database.
 * - Compare the contents of both databases, table by table.
 * - Run a minimal Prisma-based smoke test against the restored DB.
 *
 * Produces a JSON report under results/ops/ describing all checks.
 *
 * This script does NOT change schema or production settings; it assumes you are
 * running it in a safe non-production environment (e.g. staging host) where
 * nothing is written to the primary DB during the drill.
 */

/* eslint-disable no-console */

import fs from 'fs';
import path from 'path';
import { execFile } from 'child_process';
import { PrismaClient } from '@prisma/client';
import { PrismaPg } from '@prisma/adapter-pg';

export interface ShellCheckResult {
  exitCode: number | null;
  stdout: string;
  stderr: string;
}

export interface DrillCheck {
  name: string;
  status: 'pass' | 'fail';
  details?: unknown;
}

export interface DbBackupRestoreDrillReport {
  drillType: 'db_backup_restore';
  environment: string;
  operator?: string;
  targetDatabase?: string;
  runTimestamp: string;
  checks: DrillCheck[];
  overallPass: boolean;
}

export interface DbBackupRestoreDrillOptions {
  env: string;
  operator?: string;
  outputPath?: string;
  // Name/URL/DSN of the *source* DB we are backing up.
  sourceDatabaseUrl?: string;
  // Optional name/URL/DSN for the scratch/restore target DB.
  restoreDatabaseUrl?: string;
}

interface ParsedCliArgs {
  env: string;
  operator?: string;
  output?: string;
  sourceDatabaseUrl?: string;
  restoreDatabaseUrl?: string;
}

/**
 * Format a UTC timestamp suitable for filenames, e.g. 20251205T101200Z.
 * Mirrors the helper used in run-secrets-rotation-drill.ts.
 */
function formatTimestampForFilename(date: Date): string {
  const iso = date.toISOString(); // e.g. 2025-12-05T10:13:20.035Z
  // Strip "-", ":" and fractional seconds for filesystem-safe timestamp
  return iso.replace(/[-:]/g, '').replace(/\.\d{3}Z$/, 'Z');
}

/**
 * Format a timestamp for backup file names, matching the runbook style
 * (YYYYMMDD_HHMMSS).
 */
function formatTimestampForBackup(date: Date): string {
  const year = date.getUTCFullYear();
  const month = String(date.getUTCMonth() + 1).padStart(2, '0');
  const day = String(date.getUTCDate()).padStart(2, '0');
  const hours = String(date.getUTCHours()).padStart(2, '0');
  const minutes = String(date.getUTCMinutes()).padStart(2, '0');
  const seconds = String(date.getUTCSeconds()).padStart(2, '0');
  return `${year}${month}${day}_${hours}${minutes}${seconds}`;
}

/**
 * Truncate potentially large stdout/stderr logs for inclusion in the JSON report.
 */
function truncateOutput(output: string, maxLength = 2000): string {
  if (output.length <= maxLength) {
    return output;
  }
  const truncatedBytes = output.length - maxLength;
  return `${output.slice(0, maxLength)}\n...[truncated ${truncatedBytes} bytes]`;
}

/** The primary database, which the drill backs up and must never restore into. */
const SOURCE_DB = 'ringrift';

/**
 * Read the database name from an address such as postgresql://host:5432/name.
 * Anything else gives undefined, so that no other part of it is ever shown.
 */
function databaseName(databaseUrl: string): string | undefined {
  return /^postgres(?:ql)?:\/\/[^/?#\s]*\/([\w-]+)(?:\?[^#@\s]*)?$/.exec(databaseUrl)?.[1];
}

/** Start of every shell script here: find docker-compose or docker compose. */
const COMPOSE_PREAMBLE = `
set -euo pipefail

if command -v docker-compose >/dev/null 2>&1; then
  COMPOSE_CMD="docker-compose"
elif command -v docker >/dev/null 2>&1; then
  COMPOSE_CMD="docker compose"
else
  echo "[db-backup-restore] ERROR: Neither docker-compose nor docker is available on PATH." >&2
  exit 1
fi
`;

/** Stop at the first error, and name it by its code: the message can quote a row. */
const PSQL = 'psql -X -v ON_ERROR_STOP=1 -v VERBOSITY=sqlstate -U ringrift';

/**
 * Run a shell script via bash -lc, capturing stdout/stderr and an exit code.
 */
async function runShellScript(script: string, env: NodeJS.ProcessEnv): Promise<ShellCheckResult> {
  return await new Promise<ShellCheckResult>((resolve) => {
    execFile(
      'bash',
      ['-lc', script],
      {
        env,
        maxBuffer: 10 * 1024 * 1024,
      },
      (error, stdout, stderr) => {
        let exitCode: number | null = 0;
        if (error) {
          const anyErr = error as any;
          if (typeof anyErr.code === 'number') {
            exitCode = anyErr.code;
          } else {
            exitCode = 1;
          }
        }

        resolve({
          exitCode,
          stdout: stdout ?? '',
          stderr: stderr ?? '',
        });
      }
    );
  });
}

/**
 * Run the backup command using docker-compose / docker compose and pg_dump,
 * following the runbook pattern.
 *
 * This assumes:
 * - A `postgres` service is defined in docker-compose.yml
 * - That service mounts `./backups` on the host to `/backups` in the container
 * - The primary DB is `ringrift` owned by `ringrift`
 */
async function runBackupCommand(
  envName: string
): Promise<ShellCheckResult & { backupPath?: string }> {
  const now = new Date();
  const backupTimestamp = formatTimestampForBackup(now);
  const backupFileName = `${envName}_drill_${backupTimestamp}.sql`;
  const backupHostPath = path.join('backups', backupFileName);

  const script = `${COMPOSE_PREAMBLE}
BACKUP_FILE_NAME="${backupFileName}"
BACKUP_CONTAINER_PATH="/backups/${backupFileName}"

echo "[db-backup-restore] Taking logical backup into \${BACKUP_CONTAINER_PATH}..."
\${COMPOSE_CMD} exec -T postgres \\
  pg_dump -U ringrift -d ${SOURCE_DB} \\
  -f "\${BACKUP_CONTAINER_PATH}"

# Emit the host-path of the backup so the harness can record it
echo "__BACKUP_FILE__=${backupHostPath}"
`;

  const result = await runShellScript(script, {
    ...process.env,
  });

  let backupPath: string | undefined;
  const match = result.stdout.match(/__BACKUP_FILE__=(.+)/);
  if (match) {
    backupPath = match[1].trim();
  }

  if (backupPath !== undefined) {
    return { ...result, backupPath };
  }

  return result;
}

/**
 * Restore the given backup file into a scratch database using docker-compose
 * / docker compose and psql, following the runbook pattern. The scratch
 * database must not exist yet.
 */
export async function runRestoreFromBackup(
  restoreDbName: string,
  backupHostPath: string
): Promise<ShellCheckResult> {
  const script = `${COMPOSE_PREAMBLE}
RESTORE_DB="${restoreDbName}"
BACKUP_HOST_PATH="${backupHostPath}"

echo "[db-backup-restore] Creating restore database \${RESTORE_DB}..."
\${COMPOSE_CMD} exec -T postgres \\
  createdb -U ringrift "\${RESTORE_DB}"

echo "[db-backup-restore] Restoring from \${BACKUP_HOST_PATH} into \${RESTORE_DB}..."
\${COMPOSE_CMD} exec -T postgres \\
  ${PSQL} -d "\${RESTORE_DB}" -f - < "\${BACKUP_HOST_PATH}"
`;

  return await runShellScript(script, {
    ...process.env,
  });
}

/**
 * Count the rows of every table and add up a checksum of each row.
 * Returns one line per table: name|rows|checksum.
 */
async function readContents(dbName: string): Promise<ShellCheckResult> {
  return await runShellScript(
    `${COMPOSE_PREAMBLE}
\${COMPOSE_CMD} exec -T postgres ${PSQL} -d "${dbName}" -At <<'SQL'
SELECT format(
  'SELECT %L, count(*), coalesce(sum(hashtextextended(whole_row::text, 0)), 0) FROM public.%I AS whole_row',
  tablename, tablename
) FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename \\gexec
SQL
`,
    { ...process.env }
  );
}

/**
 * Compare the contents of the primary and the restored database.
 */
export async function compareWithSource(restoreDbName: string): Promise<{
  ok: boolean;
  tables: number;
  differentTables: string[];
  exitCodes: (number | null)[];
}> {
  const results = [await readContents(SOURCE_DB), await readContents(restoreDbName)];
  const [source, restored] = results.map((result) => result.stdout.split('\n').filter(Boolean));
  const different = [
    ...source.filter((line) => !restored.includes(line)),
    ...restored.filter((line) => !source.includes(line)),
  ].map((line) => line.split('|')[0]);
  const exitCodes = results.map((result) => result.exitCode);

  return {
    ok: exitCodes.every((code) => code === 0) && source.length > 0 && different.length === 0,
    tables: source.length,
    differentTables: [...new Set(different)],
    exitCodes,
  };
}

/** Tells a running server and database from every other one, copies included. */
const SERVER_ID_SQL = `SELECT concat_ws(' ', system_identifier,
  (extract(epoch FROM pg_postmaster_start_time()) * 1000000)::bigint, current_database()) AS id
  FROM pg_control_system()`;

/**
 * Minimal Prisma-based smoke test against the restored DB. It passes only if the
 * address leads to that database on the server that the drill's commands use.
 *
 * This is exported so Jest tests can mock it instead of touching a real DB.
 */
export async function runRestoreSmokeTest(
  restoreDatabaseUrl: string | undefined,
  dbName: string
): Promise<{ ok: boolean; error?: string }> {
  if (!restoreDatabaseUrl) {
    return {
      ok: false,
      error: 'restoreDatabaseUrl was not provided; cannot perform smoke test against restored DB.',
    };
  }

  let prisma: PrismaClient | null = null;

  try {
    // Prisma 7 needs a driver adapter, as in src/server/database/connection.ts.
    prisma = new PrismaClient({
      adapter: new PrismaPg({ connectionString: restoreDatabaseUrl }),
    });

    await prisma.$connect();
    const [found] = await prisma.$queryRawUnsafe<{ id: string }[]>(SERVER_ID_SQL);
    const expected = await runShellScript(
      `${COMPOSE_PREAMBLE}\${COMPOSE_CMD} exec -T postgres ${PSQL} -d "${dbName}" -At -c "${SERVER_ID_SQL}"`,
      { ...process.env }
    );

    // An answer from a command that failed proves nothing.
    const id = expected.exitCode === 0 ? expected.stdout.trim() : '';
    return id !== '' && found?.id === id
      ? { ok: true }
      : { ok: false, error: 'it leads to a different server or database' };
  } catch (err) {
    // The report gets only the kind of error; the full message goes to the console.
    console.error('Smoke test failed:', err instanceof Error ? err.message : err);
    const { name, code } = err as { name?: string; code?: string };
    return { ok: false, error: [name ?? 'Error', code].filter(Boolean).join(' ') };
  } finally {
    if (prisma) {
      await prisma.$disconnect().catch(() => undefined);
    }
  }
}

/**
 * Parse CLI arguments for the drill harness.
 *
 * Supported flags:
 *   --env <env>                 (required) environment name, e.g. staging
 *   --operator <id>             (optional) operator identifier for audit/reporting
 *   --output <path>              (optional) explicit output path for the JSON report
 *   --sourceDatabaseUrl <url>    (optional) DSN of source DB (alias: --source-database-url)
 *   --restoreDatabaseUrl <url>   (optional) DSN of restore DB (alias: --restore-database-url)
 */
export function parseArgs(argv: string[]): ParsedCliArgs {
  const args: Record<string, string | boolean> = {};

  for (let i = 2; i < argv.length; i += 1) {
    const raw = argv[i];
    if (!raw.startsWith('--')) continue;

    const eqIndex = raw.indexOf('=');
    let key: string;
    let value: string | boolean;
    if (eqIndex !== -1) {
      key = raw.slice(2, eqIndex);
      value = raw.slice(eqIndex + 1);
    } else {
      key = raw.slice(2);
      const next = argv[i + 1];
      if (next && !next.startsWith('--')) {
        value = next;
        i += 1;
      } else {
        value = true;
      }
    }

    args[key] = value;
  }

  const env = args.env as string | undefined;
  if (!env) {
    throw new Error('Missing required --env <env> argument');
  }

  const operator = args.operator as string | undefined;
  const output = (args.output as string | undefined) ?? (args.o as string | undefined);
  const sourceDatabaseUrl =
    (args.sourceDatabaseUrl as string | undefined) ??
    (args['source-database-url'] as string | undefined);
  const restoreDatabaseUrl =
    (args.restoreDatabaseUrl as string | undefined) ??
    (args['restore-database-url'] as string | undefined);

  const result: ParsedCliArgs = { env };

  if (operator !== undefined) {
    result.operator = operator;
  }
  if (output !== undefined) {
    result.output = output;
  }
  if (sourceDatabaseUrl !== undefined) {
    result.sourceDatabaseUrl = sourceDatabaseUrl;
  }
  if (restoreDatabaseUrl !== undefined) {
    result.restoreDatabaseUrl = restoreDatabaseUrl;
  }

  return result;
}

/**
 * Core programmatic entrypoint for the DB backup/restore drill.
 * Orchestrates all checks and writes the JSON report.
 */
export async function runDbBackupRestoreDrill(
  options: DbBackupRestoreDrillOptions
): Promise<{ report: DbBackupRestoreDrillReport; outputPath: string }> {
  const { env, operator } = options;

  const effectiveSourceUrl = options.sourceDatabaseUrl ?? process.env.DATABASE_URL;
  const effectiveRestoreUrl = options.restoreDatabaseUrl ?? process.env.DATABASE_URL_RESTORE;
  const restoreDbName = effectiveRestoreUrl
    ? databaseName(effectiveRestoreUrl)
    : 'ringrift_restore_drill';

  if (!restoreDbName) {
    throw new Error('The restore address must look like postgresql://host:5432/name');
  }
  if (restoreDbName === SOURCE_DB) {
    throw new Error(`Refusing to restore into ${SOURCE_DB}, the database being backed up`);
  }

  // Allow tests (and potential callers) to inject a custom smoke test
  // implementation so we do not need to mock Prisma directly.
  const smokeTestFn = (options as any).smokeTestFn ?? runRestoreSmokeTest;

  // The scratch database does not exist yet, so look for the original at the same address.
  if (effectiveRestoreUrl) {
    const originalUrl = new URL(effectiveRestoreUrl);
    originalUrl.pathname = `/${SOURCE_DB}`;
    const sameServer = await smokeTestFn(originalUrl.toString(), SOURCE_DB);
    if (!sameServer.ok) {
      throw new Error(`Refusing this restore address: ${sameServer.error}`);
    }
  }

  const checks: DrillCheck[] = [];

  // Step 1: backup creation
  const backupResult = await runBackupCommand(env);
  const backupStdoutSnippet = truncateOutput(backupResult.stdout);
  const backupStderrSnippet = truncateOutput(backupResult.stderr);

  const backupStatus: 'pass' | 'fail' = backupResult.exitCode === 0 ? 'pass' : 'fail';
  checks.push({
    name: 'db_backup_create',
    status: backupStatus,
    details: {
      exitCode: backupResult.exitCode,
      stdoutSnippet: backupStdoutSnippet,
      stderrSnippet: backupStderrSnippet,
      backupPath: backupResult.backupPath,
    },
  });

  // Step 2: restore into scratch DB
  let restoreStatus: 'pass' | 'fail' = 'fail';

  if (backupStatus === 'pass' && backupResult.backupPath) {
    const restoreResult = await runRestoreFromBackup(restoreDbName, backupResult.backupPath);
    const restoreStdoutSnippet = truncateOutput(restoreResult.stdout);
    const restoreStderrSnippet = truncateOutput(restoreResult.stderr);

    restoreStatus = restoreResult.exitCode === 0 ? 'pass' : 'fail';

    checks.push({
      name: 'db_restore_to_scratch',
      status: restoreStatus,
      details: {
        exitCode: restoreResult.exitCode,
        stdoutSnippet: restoreStdoutSnippet,
        stderrSnippet: restoreStderrSnippet,
        restoreDatabaseName: restoreDbName,
        backupPath: backupResult.backupPath,
      },
    });
  } else {
    checks.push({
      name: 'db_restore_to_scratch',
      status: 'fail',
      details: {
        skipped: true,
        reason: backupStatus !== 'pass' ? 'backup_failed' : 'backup_path_missing',
        restoreDatabaseName: restoreDbName,
      },
    });
  }

  // Step 3: contents
  if (restoreStatus === 'pass') {
    const { ok, ...details } = await compareWithSource(restoreDbName);
    checks.push({ name: 'db_restore_contents', status: ok ? 'pass' : 'fail', details });
  } else {
    checks.push({
      name: 'db_restore_contents',
      status: 'fail',
      details: { skipped: true, reason: 'restore_failed' },
    });
  }

  // Step 4: smoke test
  if (restoreStatus === 'pass') {
    const smokeResult = await smokeTestFn(effectiveRestoreUrl, restoreDbName);
    checks.push({
      name: 'db_restore_smoke_test',
      status: smokeResult.ok ? 'pass' : 'fail',
      details: {
        restoreDatabaseName: restoreDbName,
        error: smokeResult.error,
      },
    });
  } else {
    checks.push({
      name: 'db_restore_smoke_test',
      status: 'fail',
      details: {
        skipped: true,
        reason: 'restore_failed',
        restoreDatabaseName: restoreDbName,
      },
    });
  }

  const now = new Date();
  const runTimestamp = now.toISOString();
  const overallPass = checks.every((check) => check.status === 'pass');

  const targetDatabase = effectiveRestoreUrl
    ? restoreDbName
    : effectiveSourceUrl && databaseName(effectiveSourceUrl);

  const report: DbBackupRestoreDrillReport = {
    drillType: 'db_backup_restore',
    environment: env,
    runTimestamp,
    checks,
    overallPass,
    ...(targetDatabase !== undefined ? { targetDatabase } : {}),
    ...(operator !== undefined ? { operator } : {}),
  };

  const defaultOutputPath = path.join(
    'results',
    'ops',
    `db_backup_restore.${env}.${formatTimestampForFilename(now)}.json`
  );
  const outputPath = options.outputPath ?? defaultOutputPath;

  const outputDir = path.dirname(outputPath);
  fs.mkdirSync(outputDir, { recursive: true });
  fs.writeFileSync(outputPath, JSON.stringify(report, null, 2), 'utf-8');

  return { report, outputPath };
}

/**
 * CLI entrypoint.
 */
async function main(): Promise<void> {
  try {
    const { env, operator, output, sourceDatabaseUrl, restoreDatabaseUrl } = parseArgs(
      process.argv
    );

    const options: DbBackupRestoreDrillOptions = {
      env,
    };

    if (operator !== undefined) {
      options.operator = operator;
    }
    if (output !== undefined) {
      options.outputPath = output;
    }

    const effectiveSourceUrl = sourceDatabaseUrl ?? process.env.DATABASE_URL;
    const effectiveRestoreUrl = restoreDatabaseUrl ?? process.env.DATABASE_URL_RESTORE;

    if (effectiveSourceUrl !== undefined) {
      options.sourceDatabaseUrl = effectiveSourceUrl;
    }
    if (effectiveRestoreUrl !== undefined) {
      options.restoreDatabaseUrl = effectiveRestoreUrl;
    }

    const { report, outputPath } = await runDbBackupRestoreDrill(options);

    console.log(
      `DB backup/restore drill (env=${report.environment}): ${report.overallPass ? 'PASS' : 'FAIL'}`
    );
    console.log(`Report written to ${outputPath}`);

    process.exit(report.overallPass ? 0 : 1);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    console.error(`DB backup/restore drill failed: ${message}`);
    process.exit(1);
  }
}

if (require.main === module) {
  main();
}
