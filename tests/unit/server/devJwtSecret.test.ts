/**
 * Outside production and tests, JWT secrets are never the public defaults.
 */
import fs from 'fs';
import os from 'os';
import path from 'path';
import { resolveNonProductionJwtSecret } from '../../../src/server/config/devJwtSecret';

describe('resolveNonProductionJwtSecret', () => {
  let dir: string;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-devjwt-'));
  });
  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('development without a secret gets a private random one that survives restarts', () => {
    const a = resolveNonProductionJwtSecret({
      fromEnv: undefined,
      kind: 'access',
      nodeEnv: 'development',
      dir,
    });
    expect(a).toBeDefined();
    expect(a).not.toBe('dev-access-token-secret');
    expect(a!.length).toBeGreaterThanOrEqual(32);
    const again = resolveNonProductionJwtSecret({
      fromEnv: undefined,
      kind: 'access',
      nodeEnv: 'development',
      dir,
    });
    expect(again).toBe(a);
    const mode = fs.statSync(path.join(dir, 'dev-jwt-access-secret')).mode & 0o777;
    expect(mode).toBe(0o600);
    const r = resolveNonProductionJwtSecret({
      fromEnv: undefined,
      kind: 'refresh',
      nodeEnv: 'development',
      dir,
    });
    expect(r).not.toBe(a);
  });

  it('replaces placeholder secrets such as the docker-compose default', () => {
    for (const value of ['change-this-secret', 'dev-access-token-secret']) {
      const s = resolveNonProductionJwtSecret({
        fromEnv: value,
        kind: 'access',
        nodeEnv: 'staging',
        dir,
      });
      expect(s).not.toBe(value);
    }
  });

  it('keeps a real configured secret, fixed test values, and production as configured', () => {
    const real = 'x'.repeat(40);
    expect(
      resolveNonProductionJwtSecret({ fromEnv: real, kind: 'access', nodeEnv: 'development', dir })
    ).toBe(real);
    expect(
      resolveNonProductionJwtSecret({ fromEnv: undefined, kind: 'access', nodeEnv: 'test', dir })
    ).toBe('dev-access-token-secret');
    expect(
      resolveNonProductionJwtSecret({
        fromEnv: 'changeme',
        kind: 'access',
        nodeEnv: 'production',
        dir,
      })
    ).toBe('changeme');
  });
});
