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

  it('replaces a placeholder kept in the file, and makes the file private', () => {
    const file = path.join(dir, 'dev-jwt-access-secret');
    const placeholder = 'your-super-secret-jwt-key-change-this-in-production';
    fs.writeFileSync(file, `${placeholder}\n`);
    fs.chmodSync(file, 0o644);
    const read = () =>
      resolveNonProductionJwtSecret({
        fromEnv: undefined,
        kind: 'access',
        nodeEnv: 'development',
        dir,
      });
    const secret = read();
    expect(secret).not.toBe(placeholder);
    expect(secret?.length).toBeGreaterThanOrEqual(32);
    expect(fs.statSync(file).mode & 0o777).toBe(0o600);
    expect(read()).toBe(secret);
  });

  it('never changes a real secret in the file, also behind a link', () => {
    const real = 'r'.repeat(40);
    const target = path.join(dir, 'kept-elsewhere');
    fs.writeFileSync(target, `${real}\n`);
    fs.symlinkSync(target, path.join(dir, 'dev-jwt-access-secret'));
    expect(
      resolveNonProductionJwtSecret({
        fromEnv: undefined,
        kind: 'access',
        nodeEnv: 'development',
        dir,
      })
    ).toBe(real);
    expect(fs.readFileSync(target, 'utf8')).toBe(`${real}\n`);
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

  it('replaces the values that the demo script and the load test guide once gave', () => {
    for (const value of [
      'dev-jwt-secret-for-local-demo-only-32chars',
      'dev-refresh-secret-for-local-demo-32chars',
      'dev-jwt-secret-for-local-testing-only-32chars',
      'dev-refresh-secret-for-local-testing-32chars',
    ]) {
      const resolve = () =>
        resolveNonProductionJwtSecret({
          fromEnv: value,
          kind: 'access',
          nodeEnv: 'development',
          dir,
        });
      expect(resolve()).not.toBe(value);
      expect(resolve()).toBe(resolve());
    }
  });

  it('the demo script writes no JWT secret', () => {
    const script = fs.readFileSync(
      path.join(__dirname, '../../../scripts/play_local_demo.sh'),
      'utf8'
    );
    expect(script).not.toMatch(/^JWT_(REFRESH_)?SECRET=/m);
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
