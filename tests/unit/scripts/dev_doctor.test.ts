/** @jest-environment node */
import { engines } from '../../../package.json';
import { report, runDoctor, serviceChecks, versionCheck } from '../../../scripts/dev_doctor';

describe('developer doctor', () => {
  it.each([
    ['22.11.0', 'error'],
    ['22.12.0', 'ok'],
    ['23.0.0', 'error'],
    ['24.0.0', 'ok'],
  ])('checks Node %s against the package engines', (version, status) => {
    expect(versionCheck('Node.js', version, engines.node, true).status).toBe(status);
  });

  it('keeps strict mode offline even when service probes are available', async () => {
    const services = jest.fn().mockResolvedValue([]);
    const result = await runDoctor(['--strict', '--json'], services);
    expect(services).not.toHaveBeenCalled();
    expect(JSON.parse(result.output).checks).toContainEqual(
      expect.objectContaining({ name: 'Services', status: 'skipped' })
    );
  });

  it('allows a sandbox without a database or AI service', async () => {
    const services = {
      databaseHealthy: jest.fn(),
      redisHealthy: jest.fn().mockResolvedValue(false),
      aiHealthy: jest.fn(),
    };
    const checks = await serviceChecks({}, services);
    expect(services.databaseHealthy).not.toHaveBeenCalled();
    expect(services.aiHealthy).not.toHaveBeenCalled();
    expect(checks.map(({ status }) => status)).toEqual(['warning', 'warning', 'skipped']);
    expect(report(checks, false).ok).toBe(true);
  });

  it('reports a failed configured database without leaking credentials in either format', async () => {
    const secret = 'private-test-password';
    const fail = jest.fn().mockRejectedValue(new Error(secret));
    const checks = await serviceChecks(
      {
        DATABASE_URL: `postgresql://user:${secret}@localhost/db`,
        REDIS_PASSWORD: secret,
        AI_SERVICE_URL: `http://localhost/${secret}`,
        DEV_DOCTOR_CHECK_AI_SERVICE: 'true',
      },
      { databaseHealthy: fail, redisHealthy: fail, aiHealthy: fail }
    );
    expect(fail).toHaveBeenCalledTimes(3);
    expect(checks.map(({ status }) => status)).toEqual(['error', 'warning', 'warning']);
    for (const json of [true, false]) {
      const result = report(checks, json);
      expect(result.ok).toBe(false);
      expect(result.output).not.toContain(secret);
      if (json) expect(JSON.parse(result.output)).toEqual({ ok: false, checks });
    }
  });
});
