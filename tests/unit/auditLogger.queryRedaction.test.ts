import { audit, auditLogger } from '../../src/server/utils/auditLogger';

describe('auditLogger query/fragment secret stripping', () => {
  let infoSpy: jest.SpyInstance;
  let warnSpy: jest.SpyInstance;

  beforeEach(() => {
    infoSpy = jest.spyOn(auditLogger, 'info').mockImplementation(() => auditLogger);
    warnSpy = jest.spyOn(auditLogger, 'warn').mockImplementation(() => auditLogger);
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('strips query strings and fragments from req.originalUrl before logging audit path', () => {
    audit('auth.login.failed', 'failure', {
      req: {
        ip: '10.0.0.2',
        originalUrl: '/api/auth/reset-password?token=SECRET_RESET_TOKEN_99#frag-secret',
        headers: {},
      },
    });

    expect(warnSpy).toHaveBeenCalledTimes(1);
    const entry = warnSpy.mock.calls[0][0] as { path?: string };
    expect(entry.path).toBe('/api/auth/reset-password');
    expect(entry.path).not.toContain('SECRET_RESET_TOKEN_99');
    expect(entry.path).not.toContain('frag-secret');
  });

  it('strips query strings while still redacting invite path segments', () => {
    audit('authz.access.denied', 'blocked', {
      req: {
        ip: '10.0.0.3',
        originalUrl: '/invite/INVITE_SECRET_123?token=QUERY_SECRET_456',
        headers: {},
      },
    });

    expect(warnSpy).toHaveBeenCalledTimes(1);
    const entry = warnSpy.mock.calls[0][0] as { path?: string };
    expect(entry.path).toBe('/invite/:code');
    expect(entry.path).not.toContain('INVITE_SECRET_123');
    expect(entry.path).not.toContain('QUERY_SECRET_456');
    expect(infoSpy).not.toHaveBeenCalled();
  });
});
