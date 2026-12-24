/**
 * JWT signing secrets outside production.
 *
 * Development and staging used to fall back to fixed, publicly known secrets
 * ("dev-access-token-secret", or the docker-compose placeholders), and the
 * server listens on all interfaces by default, so anyone who could reach it
 * could sign a login as any user. Outside tests, a missing or placeholder
 * secret is now replaced by a random one kept in a private file, so restarts
 * keep sessions but nobody else knows the key. Tests keep the fixed values.
 */
import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { isPlaceholderSecret } from '../utils/secretsValidation';

export type JwtSecretKind = 'access' | 'refresh';

const FIXED_TEST_SECRETS: Record<JwtSecretKind, string> = {
  access: 'dev-access-token-secret',
  refresh: 'dev-refresh-token-secret',
};

// Values that our demo script and load test guide once gave for local .env files.
// A local server replaces them by its own random secret.
const PUBLISHED_DEMO_SECRETS = new Set([
  'dev-jwt-secret-for-local-demo-only-32chars',
  'dev-refresh-secret-for-local-demo-32chars',
  'dev-jwt-secret-for-local-testing-only-32chars',
  'dev-refresh-secret-for-local-testing-32chars',
]);

function isPublished(value: string): boolean {
  return isPlaceholderSecret(value) || PUBLISHED_DEMO_SECRETS.has(value.trim());
}

export function defaultDevSecretDir(): string {
  return process.env.RINGRIFT_DEV_SECRET_DIR?.trim() || path.join(os.homedir(), '.ringrift');
}

function readOrCreateLocalSecret(kind: JwtSecretKind, dir: string): string {
  const file = path.join(dir, `dev-jwt-${kind}-secret`);
  try {
    const existing = fs.readFileSync(file, 'utf8').trim();
    if (existing.length >= 32 && !isPublished(existing)) return existing;
  } catch {
    // Not created yet.
  }
  const secret = crypto.randomBytes(48).toString('hex');
  try {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
    fs.writeFileSync(file, `${secret}\n`, { mode: 0o600 });
    // The mode above applies only to a new file
    fs.chmodSync(file, 0o600);
  } catch {
    // Unwritable home: a per-process secret still keeps the key private
    // (sessions then end when the server restarts).
  }
  return secret;
}

/**
 * The secret to sign with, given the configured value (if any).
 * Production returns the configured value unchanged; its own checks reject
 * missing and placeholder secrets.
 */
export function resolveNonProductionJwtSecret(options: {
  fromEnv: string | undefined;
  kind: JwtSecretKind;
  nodeEnv: string;
  dir?: string;
}): string | undefined {
  const { fromEnv, kind, nodeEnv } = options;
  if (nodeEnv === 'production') return fromEnv;
  if (fromEnv && !isPublished(fromEnv)) return fromEnv;
  if (nodeEnv === 'test') return fromEnv || FIXED_TEST_SECRETS[kind];
  return readOrCreateLocalSecret(kind, options.dir ?? defaultDevSecretDir());
}
