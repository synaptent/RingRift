import fs from 'fs';
import os from 'os';
import path from 'path';
import {
  readEnv,
  flagEnabled,
  isSandboxAiStallDiagnosticsEnabled,
  isSandboxCaptureDebugEnabled,
  isSandboxAiCaptureDebugEnabled,
  isSandboxAiTraceModeEnabled,
  isSandboxAiParityModeEnabled,
  isLocalAIHeuristicModeEnabled,
} from '../../src/shared/utils/envFlags';

describe('envFlags helpers', () => {
  const originalEnv = process.env;

  beforeEach(() => {
    process.env = { ...originalEnv };
  });

  afterEach(() => {
    process.env = originalEnv;
  });

  it('readEnv reads from process.env when present', () => {
    delete (process.env as any).RINGRIFT_TEST_FLAG;
    expect(readEnv('RINGRIFT_TEST_FLAG')).toBeUndefined();

    (process.env as any).RINGRIFT_TEST_FLAG = 'abc';
    expect(readEnv('RINGRIFT_TEST_FLAG')).toBe('abc');
  });

  it('flagEnabled returns true only for "1", "true", or "TRUE"', () => {
    (process.env as any).RINGRIFT_FLAG = '1';
    expect(flagEnabled('RINGRIFT_FLAG')).toBe(true);

    (process.env as any).RINGRIFT_FLAG = 'true';
    expect(flagEnabled('RINGRIFT_FLAG')).toBe(true);

    (process.env as any).RINGRIFT_FLAG = 'TRUE';
    expect(flagEnabled('RINGRIFT_FLAG')).toBe(true);

    (process.env as any).RINGRIFT_FLAG = '0';
    expect(flagEnabled('RINGRIFT_FLAG')).toBe(false);

    (process.env as any).RINGRIFT_FLAG = 'false';
    expect(flagEnabled('RINGRIFT_FLAG')).toBe(false);

    delete (process.env as any).RINGRIFT_FLAG;
    expect(flagEnabled('RINGRIFT_FLAG')).toBe(false);
  });

  it('isSandboxAiStallDiagnosticsEnabled proxies the correct env name', () => {
    (process.env as any).RINGRIFT_ENABLE_SANDBOX_AI_STALL_DIAGNOSTICS = '1';
    expect(isSandboxAiStallDiagnosticsEnabled()).toBe(true);

    (process.env as any).RINGRIFT_ENABLE_SANDBOX_AI_STALL_DIAGNOSTICS = '0';
    expect(isSandboxAiStallDiagnosticsEnabled()).toBe(false);
  });

  it('isSandboxCaptureDebugEnabled proxies the correct env name', () => {
    (process.env as any).RINGRIFT_SANDBOX_CAPTURE_DEBUG = '1';
    expect(isSandboxCaptureDebugEnabled()).toBe(true);

    (process.env as any).RINGRIFT_SANDBOX_CAPTURE_DEBUG = '0';
    expect(isSandboxCaptureDebugEnabled()).toBe(false);
  });

  it('isSandboxAiCaptureDebugEnabled proxies the correct env name', () => {
    (process.env as any).RINGRIFT_SANDBOX_AI_CAPTURE_DEBUG = '1';
    expect(isSandboxAiCaptureDebugEnabled()).toBe(true);

    (process.env as any).RINGRIFT_SANDBOX_AI_CAPTURE_DEBUG = '0';
    expect(isSandboxAiCaptureDebugEnabled()).toBe(false);
  });

  it('isSandboxAiTraceModeEnabled proxies the correct env name', () => {
    (process.env as any).RINGRIFT_SANDBOX_AI_TRACE_MODE = '1';
    expect(isSandboxAiTraceModeEnabled()).toBe(true);

    (process.env as any).RINGRIFT_SANDBOX_AI_TRACE_MODE = '0';
    expect(isSandboxAiTraceModeEnabled()).toBe(false);
  });

  it('isSandboxAiParityModeEnabled proxies the correct env name', () => {
    (process.env as any).RINGRIFT_SANDBOX_AI_PARITY_MODE = '1';
    expect(isSandboxAiParityModeEnabled()).toBe(true);

    (process.env as any).RINGRIFT_SANDBOX_AI_PARITY_MODE = '0';
    expect(isSandboxAiParityModeEnabled()).toBe(false);

    delete (process.env as any).RINGRIFT_SANDBOX_AI_PARITY_MODE;
    expect(isSandboxAiParityModeEnabled()).toBe(false);
  });

  it('isLocalAIHeuristicModeEnabled proxies the correct env name', () => {
    (process.env as any).RINGRIFT_LOCAL_AI_HEURISTIC_MODE = '1';
    expect(isLocalAIHeuristicModeEnabled()).toBe(true);

    (process.env as any).RINGRIFT_LOCAL_AI_HEURISTIC_MODE = '0';
    expect(isLocalAIHeuristicModeEnabled()).toBe(false);

    delete (process.env as any).RINGRIFT_LOCAL_AI_HEURISTIC_MODE;
    expect(isLocalAIHeuristicModeEnabled()).toBe(false);
  });

  //
  // Server config / JWT secret validation
  //
  // These tests intentionally live alongside the envFlags helpers to keep
  // environment-related behaviour covered in a single place.
  //

  // The config module treats any process with JEST_WORKER_ID set as NODE_ENV=test
  // (see getEffectiveNodeEnv), so these tests remove JEST_WORKER_ID for the fresh
  // import. dotenv is stubbed so a local .env file cannot supply secrets, and
  // RINGRIFT_DEV_SECRET_DIR points at a scratch dir so no file lands in ~/.ringrift.
  const STRONG_ACCESS = 'strong-access-secret-0123456789-abcdef';
  const STRONG_REFRESH = 'strong-refresh-secret-0123456789-abcdef';

  async function loadConfigAs(env: Record<string, string | undefined>) {
    const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-jwt-cfg-'));
    process.env = { ...originalEnv, RINGRIFT_DEV_SECRET_DIR: scratch } as any;
    delete (process.env as any).JEST_WORKER_ID;
    delete (process.env as any).JWT_SECRET;
    delete (process.env as any).JWT_REFRESH_SECRET;
    for (const [k, v] of Object.entries(env)) {
      if (v === undefined) delete (process.env as any)[k];
      else (process.env as any)[k] = v;
    }
    jest.resetModules();
    jest.doMock('dotenv', () => ({ __esModule: true, default: { config: jest.fn() } }));
    try {
      return await import('../../src/server/config');
    } finally {
      jest.dontMock('dotenv');
      fs.rmSync(scratch, { recursive: true, force: true });
    }
  }

  const PROD_BASE = {
    NODE_ENV: 'production',
    DATABASE_URL: 'postgresql://user:own-db-password@localhost:5432/testdb',
    REDIS_URL: 'redis://localhost:6379',
    AI_SERVICE_URL: 'http://ai-service:8001',
  };

  it('replaces placeholder JWT secrets with private ones in development', async () => {
    const placeholderAccess = 'your-super-secret-jwt-key-change-this-in-production';
    const placeholderRefresh = 'your-super-secret-refresh-key-change-this-in-production';
    const { config } = await loadConfigAs({
      NODE_ENV: 'development',
      JWT_SECRET: placeholderAccess,
      JWT_REFRESH_SECRET: placeholderRefresh,
    });

    // Development does not throw on placeholders; it swaps in a random key.
    expect(config.nodeEnv).toBe('development');
    expect(config.auth.jwtSecret).not.toBe(placeholderAccess);
    expect(config.auth.jwtRefreshSecret).not.toBe(placeholderRefresh);
    expect(config.auth.jwtSecret!.length).toBeGreaterThanOrEqual(32);
    expect(config.auth.jwtRefreshSecret!.length).toBeGreaterThanOrEqual(32);
  });

  it('accepts strong non-placeholder JWT secrets in production', async () => {
    const { config } = await loadConfigAs({
      ...PROD_BASE,
      JWT_SECRET: STRONG_ACCESS,
      JWT_REFRESH_SECRET: STRONG_REFRESH,
    });

    expect(config.nodeEnv).toBe('production');
    expect(config.auth.jwtSecret).toBe(STRONG_ACCESS);
    expect(config.auth.jwtRefreshSecret).toBe(STRONG_REFRESH);
  });

  it('does not start in production with a sample database password', async () => {
    const strong = { JWT_SECRET: STRONG_ACCESS, JWT_REFRESH_SECRET: STRONG_REFRESH };
    const DATABASE_URL = 'postgresql://ringrift:password@localhost:5432/ringrift';
    await expect(loadConfigAs({ ...PROD_BASE, ...strong, DATABASE_URL })).rejects.toThrow(
      'DATABASE_URL must not contain a sample password in production'
    );
    const { config } = await loadConfigAs({ NODE_ENV: 'development', DATABASE_URL });
    expect(config.database.url).toBe(DATABASE_URL);
  });

  it('rejects missing JWT secrets in production', async () => {
    await expect(loadConfigAs({ ...PROD_BASE })).rejects.toThrow(
      /Invalid JWT configuration for NODE_ENV=production: JWT secrets must be non-empty/
    );
  });

  it('rejects placeholder JWT secrets in production', async () => {
    await expect(
      loadConfigAs({
        ...PROD_BASE,
        // Both are 32+ characters, so only the placeholder check can reject them.
        JWT_SECRET: 'your-super-secret-jwt-key-change-this-in-production',
        JWT_REFRESH_SECRET: 'your-super-secret-refresh-key-change-this-in-production',
      })
    ).rejects.toThrow(/JWT secrets must not use placeholder values/);
  });

  it.each([
    '.env.example',
    '.env.production.example',
    '.env.staging.example',
    'docker-compose.yml',
  ])('rejects the JWT secrets of %s in production, also only one of them', async (file) => {
    const text = fs.readFileSync(path.join(__dirname, '../..', file), 'utf8');
    const sample = (name: string) =>
      text.match(new RegExp(`^[ -]*${name}=(?:\\$\\{${name}:-)?([^}\\s]+)`, 'm'))![1];
    const strong = { JWT_SECRET: STRONG_ACCESS, JWT_REFRESH_SECRET: STRONG_REFRESH };
    for (const name of ['JWT_SECRET', 'JWT_REFRESH_SECRET']) {
      await expect(loadConfigAs({ ...PROD_BASE, ...strong, [name]: sample(name) })).rejects.toThrow(
        /JWT secrets must not use placeholder values/
      );
    }
  });

  it.each([
    'dev-jwt-secret-for-local-demo-only-32chars',
    'dev-refresh-secret-for-local-demo-32chars',
    'dev-jwt-secret-for-local-testing-only-32chars',
    'dev-refresh-secret-for-local-testing-32chars',
    'Tg7k3X9p2Qm8Yw6Rh4Bv1Fn5Jc0LdSeAiUo...',
    'Tg7k3X9p2Qm8Yw6Rh4Bv1Fn5Jc0LdSeAiUo',
  ])('rejects the former example value %s in production', async (value) => {
    await expect(
      loadConfigAs({ ...PROD_BASE, JWT_SECRET: value, JWT_REFRESH_SECRET: STRONG_REFRESH })
    ).rejects.toThrow(/JWT secrets must not use placeholder values/);
  });

  it('rejects too-short JWT secrets in production', async () => {
    await expect(
      loadConfigAs({
        ...PROD_BASE,
        JWT_SECRET: 'strong-access-secret-123',
        JWT_REFRESH_SECRET: 'strong-refresh-secret-123',
      })
    ).rejects.toThrow(/JWT_SECRET must be at least 32 characters/);
  });

  it('defaults app topology to "single" when unset', async () => {
    process.env = {
      ...process.env,
      NODE_ENV: 'development',
    } as any;

    delete (process.env as any).RINGRIFT_APP_TOPOLOGY;

    jest.resetModules();
    const { config } = await import('../../src/server/config');

    expect(config.app.topology).toBe('single');
  });

  it('parses RINGRIFT_APP_TOPOLOGY=multi-unsafe', async () => {
    process.env = {
      ...process.env,
      NODE_ENV: 'development',
      RINGRIFT_APP_TOPOLOGY: 'multi-unsafe',
    } as any;

    jest.resetModules();
    const { config } = await import('../../src/server/config');

    expect(config.app.topology).toBe('multi-unsafe');
  });

  it('parses RINGRIFT_APP_TOPOLOGY=multi-sticky', async () => {
    process.env = {
      ...process.env,
      NODE_ENV: 'development',
      RINGRIFT_APP_TOPOLOGY: 'multi-sticky',
    } as any;

    jest.resetModules();
    const { config } = await import('../../src/server/config');

    expect(config.app.topology).toBe('multi-sticky');
  });

  describe('orchestrator config presets', () => {
    // NOTE: rolloutPercentage was removed in Phase 3 migration - orchestrator is permanently enabled
    // NOTE: shadowModeEnabled was removed - FSM is now canonical
    it('config.orchestrator matches CI orchestrator-ON profile (Phase 3)', async () => {
      process.env = {
        ...process.env,
        NODE_ENV: 'test',
        RINGRIFT_RULES_MODE: 'ts',
        ORCHESTRATOR_ADAPTER_ENABLED: 'true',
      } as any;

      jest.resetModules();
      const { config } = await import('../../src/server/config');

      expect(config.orchestrator.rulesMode).toBe('ts');
      expect(config.orchestrator.adapterEnabled).toBe(true);
      // Phase 3: rolloutPercentage removed - orchestrator permanently enabled
      // shadowModeEnabled removed - FSM is now canonical

      expect(config.featureFlags.orchestrator.adapterEnabled).toBe(true);
      // Phase 3: rolloutPercentage removed from featureFlags
      // shadowModeEnabled removed - FSM is now canonical
    });

    // Note: Shadow rules mode test removed - FSM is now canonical and
    // RINGRIFT_RULES_MODE=shadow is no longer a valid configuration.
  });
});
