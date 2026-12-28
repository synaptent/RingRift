/** Local developer diagnostics. Never print configuration values or driver errors. */
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { engines, dependencies, devDependencies } from '../package.json';

const root = join(__dirname, '..');
const timeoutMs = 2000;

type Status = 'ok' | 'warning' | 'error' | 'skipped';
interface Check {
  name: string;
  status: Status;
  message: string;
}

function commandVersion(command: string): string {
  const result = spawnSync(command, ['--version'], { encoding: 'utf8', timeout: timeoutMs });
  return result.status === 0 ? result.stdout.trim() : '';
}

function pythonRequirement(): string {
  const project = readFileSync(join(root, 'ai-service/pyproject.toml'), 'utf8');
  const minimum = project.match(/^requires-python\s*=\s*">=(\d+\.\d+)"$/m)?.[1];
  if (!minimum) throw new Error('Unsupported Python requirement');
  return `>=${minimum}.0`;
}

export function versionCheck(name: string, version: string, range: string, required: boolean): Check {
  const semver: { satisfies(version: string, range: string): boolean } = require('semver');
  const ok = semver.satisfies(version, range);
  return {
    name,
    status: ok ? 'ok' : required ? 'error' : 'warning',
    message: ok ? version : `Install ${name} ${range}.`,
  };
}

function localChecks(strict: boolean): Check[] {
  const npm = process.env.npm_config_user_agent?.match(/^npm\/([^ ]+)/)?.[1] ?? commandVersion('npm');
  const python = commandVersion('python3').replace(/^Python /, '');
  const missing = Object.keys({ ...dependencies, ...devDependencies }).filter(
    (name) => !existsSync(join(root, 'node_modules', name, 'package.json'))
  );
  const generated = existsSync(join(root, 'node_modules/.prisma/client/index.js'));
  const checks: Check[] = [
    {
      name: 'Dependencies',
      status: missing.length ? 'error' : 'ok',
      message: missing.length ? `Missing ${missing.join(', ')}. Run npm ci.` : 'Installed',
    },
    {
      name: 'Prisma',
      status: generated ? 'ok' : 'error',
      message: generated ? 'Client generated' : 'Run npm run db:generate.',
    },
  ];
  if (!missing.includes('semver')) {
    checks.unshift(
      versionCheck('Node.js', process.versions.node, engines.node, true),
      versionCheck('npm', npm, engines.npm, true),
      versionCheck('Python', python, pythonRequirement(), strict)
    );
  }
  return checks;
}

function localEnvironment(): NodeJS.ProcessEnv {
  const { parse } = require('dotenv') as typeof import('dotenv');
  const file = join(root, '.env');
  const defaults = process.env.NODE_ENV !== 'test' && existsSync(file)
    ? parse(readFileSync(file))
    : {};
  return { ...defaults, ...process.env };
}

async function databaseHealthy(url: string): Promise<boolean> {
  const { Client } = await import('pg');
  const client = new Client({
    connectionString: url,
    connectionTimeoutMillis: timeoutMs,
    query_timeout: timeoutMs,
  });
  client.on('error', () => {
    // Avoid logging driver details during teardown.
  });
  try {
    await client.connect();
    await client.query('SELECT 1');
    return true;
  } finally {
    await client.end();
  }
}

async function redisHealthy(url: string, password?: string): Promise<boolean> {
  const { createClient } = await import('redis');
  const client = createClient({
    url,
    ...(password && { password }),
    socket: { connectTimeout: timeoutMs, reconnectStrategy: false },
    disableOfflineQueue: true,
  });
  client.on('error', () => {
    // The probe reports a fixed diagnostic below.
  });
  const timer = setTimeout(() => {
    if (client.isOpen) client.destroy();
  }, timeoutMs);
  try {
    await client.connect();
    return (await client.ping()) === 'PONG';
  } finally {
    clearTimeout(timer);
    if (client.isOpen) client.destroy();
  }
}

async function aiHealthy(url: string): Promise<boolean> {
  const response = await fetch(`${url.replace(/\/+$/, '')}/health`, {
    signal: AbortSignal.timeout(timeoutMs),
    redirect: 'error',
  });
  await response.body?.cancel();
  return response.ok;
}

const probes = { databaseHealthy, redisHealthy, aiHealthy };

async function probe(
  name: string,
  check: () => Promise<boolean>,
  failure: 'error' | 'warning',
  message: string
): Promise<Check> {
  try {
    if (await check()) return { name, status: 'ok', message: 'Reachable' };
  } catch {
    // Connection errors may contain credentials, headers, or full URLs.
  }
  return { name, status: failure, message };
}

export async function serviceChecks(env: NodeJS.ProcessEnv, services = probes): Promise<Check[]> {
  const database = env.DATABASE_URL?.trim();
  const redis = env.REDIS_URL?.trim() || 'redis://localhost:6379';
  const ai = env.AI_SERVICE_URL?.trim() || 'http://localhost:8001';
  const checkAi = ['true', '1'].includes(env.DEV_DOCTOR_CHECK_AI_SERVICE ?? '');
  return Promise.all([
    database
      ? probe('PostgreSQL', () => services.databaseHealthy(database), 'error',
          'Check DATABASE_URL and start PostgreSQL.')
      : { name: 'PostgreSQL', status: 'warning', message: 'Set DATABASE_URL for backend development.' },
    probe('Redis', () => services.redisHealthy(redis, env.REDIS_PASSWORD?.trim()), 'warning',
      'Check REDIS_URL and start Redis.'),
    checkAi
      ? probe('AI service', () => services.aiHealthy(ai), 'warning',
          'Check AI_SERVICE_URL and start the Python service.')
      : { name: 'AI service', status: 'skipped', message: 'Set DEV_DOCTOR_CHECK_AI_SERVICE=true to probe.' },
  ]);
}

export function report(checks: Check[], json: boolean) {
  const ok = checks.every((check) => check.status !== 'error');
  const output = json
    ? JSON.stringify({ ok, checks })
    : checks.map(({ name, status, message }) => `[${status.toUpperCase()}] ${name} — ${message}`).join('\n');
  return { ok, output };
}

export async function runDoctor(args: string[], checkServices = serviceChecks) {
  const { values } = parseArgs({
    args,
    options: { json: { type: 'boolean' }, strict: { type: 'boolean' } },
  });
  const checks = localChecks(Boolean(values.strict));
  if (values.strict) {
    checks.push({ name: 'Services', status: 'skipped', message: 'Offline strict mode' });
  } else if (!checks.some((check) => check.status === 'error')) {
    checks.push(...(await checkServices(localEnvironment())));
  }
  return report(checks, Boolean(values.json));
}

if (require.main === module) {
  const args = process.argv.slice(2);
  runDoctor(args)
    .catch(() =>
      report(
        [{ name: 'Doctor', status: 'error', message: 'Check the arguments and local configuration.' }],
        args.includes('--json')
      )
    )
    .then(({ ok, output }) => {
      process.stdout.write(output + '\n');
      process.exitCode = ok ? 0 : 1;
    });
}
