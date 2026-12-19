/**
 * Tests for the security audit logger: the level, event name, result and
 * whole entry written by `audit` and by every exported helper.
 *
 * @module tests/unit/auditLogger.test
 */
import {
  audit,
  auditLogger,
  auditLoginSuccess,
  auditLoginFailed,
  auditLogout,
  auditTokenRefresh,
  auditLockout,
  auditRegister,
  auditAccessDenied,
  auditAdminAction,
  auditRateLimitExceeded,
  auditCorsRejected,
  auditValidationFailed,
  auditDataExport,
  auditAccountDeleted,
  auditWsAuthenticated,
  auditWsSessionTerminated,
} from '../../src/server/utils/auditLogger';
import { runWithContext } from '../../src/server/utils/logger';

const NOW = 1700000000000;
const NOW_ISO = '2023-11-14T22:13:20.000Z';
const EMAIL = 'alice.smith@example.com';
const REDACTED = 'ali***@example.com';

describe('auditLogger', () => {
  let infoSpy: jest.SpyInstance;
  let warnSpy: jest.SpyInstance;

  beforeEach(() => {
    jest.spyOn(Date, 'now').mockReturnValue(NOW);
    infoSpy = jest.spyOn(auditLogger, 'info').mockImplementation(() => auditLogger);
    warnSpy = jest.spyOn(auditLogger, 'warn').mockImplementation(() => auditLogger);
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  describe('audit core: level by result', () => {
    it('logs success at info once and never at warn', () => {
      audit('auth.logout', 'success');
      expect(infoSpy).toHaveBeenCalledTimes(1);
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it('logs failure at warn once and never at info', () => {
      audit('auth.login.failed', 'failure');
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(infoSpy).not.toHaveBeenCalled();
    });

    it('logs blocked at warn once and never at info', () => {
      audit('auth.lockout', 'blocked');
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(infoSpy).not.toHaveBeenCalled();
    });
  });

  describe('audit core: entry shape', () => {
    it('writes only event, result and both timestamps when nothing else is known', () => {
      audit('auth.logout', 'success');
      expect(infoSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.logout',
          result: 'success',
          timestamp: NOW,
          timestampIso: NOW_ISO,
        },
      ]);
    });

    it('takes userId from options', () => {
      audit('auth.logout', 'success', { userId: 'opt-user' });
      expect(infoSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.logout',
          result: 'success',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          userId: 'opt-user',
        },
      ]);
    });

    it('takes userId and requestId from the request context when options have none', () => {
      runWithContext({ requestId: 'ctx-req', userId: 'ctx-user' }, () => {
        audit('auth.logout', 'success');
      });
      expect(infoSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.logout',
          result: 'success',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          userId: 'ctx-user',
          requestId: 'ctx-req',
        },
      ]);
    });

    it('prefers options userId and req.requestId over the context', () => {
      runWithContext({ requestId: 'ctx-req', userId: 'ctx-user' }, () => {
        audit('auth.logout', 'success', {
          userId: 'opt-user',
          req: { ip: '1.2.3.4', requestId: 'req-id' },
        });
      });
      expect(infoSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.logout',
          result: 'success',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          ip: '1.2.3.4',
          userId: 'opt-user',
          requestId: 'req-id',
        },
      ]);
    });

    it('omits userId when the context has a requestId but no userId', () => {
      runWithContext({ requestId: 'ctx-req' }, () => {
        audit('auth.logout', 'success');
      });
      expect(infoSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.logout',
          result: 'success',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          requestId: 'ctx-req',
        },
      ]);
    });

    it('redacts the email and never writes the raw address', () => {
      audit('auth.login.failed', 'failure', { email: EMAIL });
      expect(warnSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.login.failed',
          result: 'failure',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          email: 'ali***@example.com',
        },
      ]);
      expect(JSON.stringify(warnSpy.mock.calls[0])).not.toContain(EMAIL);
    });

    it('carries reason and details through unchanged', () => {
      const details = { a: 1, nested: { b: [1, 2] } };
      audit('security.suspicious.activity', 'blocked', { reason: 'because', details });
      expect(warnSpy.mock.calls[0]).toEqual([
        {
          event: 'security.suspicious.activity',
          result: 'blocked',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          reason: 'because',
          details: { a: 1, nested: { b: [1, 2] } },
        },
      ]);
      expect(warnSpy.mock.calls[0][0].details).toBe(details);
    });

    it('writes details as given: an email and a token inside details are not redacted', () => {
      // NOTE(owner): audit copies `details` unchanged (src/server/utils/auditLogger.ts:217),
      // so a caller that puts an email or token in details writes it raw.
      audit('security.suspicious.activity', 'blocked', {
        details: { email: EMAIL, token: 'tok_secret_123' },
      });
      expect(warnSpy.mock.calls[0]).toEqual([
        {
          event: 'security.suspicious.activity',
          result: 'blocked',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          details: { email: 'alice.smith@example.com', token: 'tok_secret_123' },
        },
      ]);
    });
  });

  describe('audit core: client info from the request', () => {
    const base = {
      event: 'auth.logout',
      result: 'success',
      timestamp: NOW,
      timestampIso: NOW_ISO,
    };

    it('adds nothing for no request', () => {
      audit('auth.logout', 'success', {});
      expect(infoSpy.mock.calls[0]).toEqual([base]);
    });

    it('uses ip "unknown" for an empty request', () => {
      audit('auth.logout', 'success', { req: {} });
      expect(infoSpy.mock.calls[0]).toEqual([{ ...base, ip: 'unknown' }]);
    });

    it('uses req.ip when there is no forwarded-for header', () => {
      audit('auth.logout', 'success', { req: { ip: '10.0.0.1' } });
      expect(infoSpy.mock.calls[0]).toEqual([{ ...base, ip: '10.0.0.1' }]);
    });

    it('prefers the first trimmed entry of x-forwarded-for over req.ip', () => {
      audit('auth.logout', 'success', {
        req: { ip: '10.0.0.1', headers: { 'x-forwarded-for': ' 203.0.113.7 , 10.9.9.9' } },
      });
      expect(infoSpy.mock.calls[0]).toEqual([{ ...base, ip: '203.0.113.7' }]);
    });

    it('ignores an array-valued x-forwarded-for and falls back to req.ip', () => {
      audit('auth.logout', 'success', {
        req: { ip: '10.0.0.1', headers: { 'x-forwarded-for': ['203.0.113.7'] } },
      });
      expect(infoSpy.mock.calls[0]).toEqual([{ ...base, ip: '10.0.0.1' }]);
    });

    it('falls back to req.ip when x-forwarded-for is an empty string', () => {
      audit('auth.logout', 'success', {
        req: { ip: '10.0.0.1', headers: { 'x-forwarded-for': '' } },
      });
      expect(infoSpy.mock.calls[0]).toEqual([{ ...base, ip: '10.0.0.1' }]);
    });

    it('adds a string user agent and drops an array one', () => {
      audit('auth.logout', 'success', {
        req: { ip: '10.0.0.1', headers: { 'user-agent': 'Mozilla/5.0' } },
      });
      audit('auth.logout', 'success', {
        req: { ip: '10.0.0.1', headers: { 'user-agent': ['a', 'b'] } },
      });
      expect(infoSpy.mock.calls[0]).toEqual([
        { ...base, ip: '10.0.0.1', userAgent: 'Mozilla/5.0' },
      ]);
      expect(infoSpy.mock.calls[1]).toEqual([{ ...base, ip: '10.0.0.1' }]);
    });

    it('adds method, and prefers originalUrl over path', () => {
      audit('auth.logout', 'success', {
        req: { ip: '10.0.0.1', method: 'POST', originalUrl: '/api/x?y=1', path: '/x' },
      });
      audit('auth.logout', 'success', {
        req: { ip: '10.0.0.1', method: 'GET', path: '/x' },
      });
      expect(infoSpy.mock.calls[0]).toEqual([
        { ...base, ip: '10.0.0.1', method: 'POST', path: '/api/x?y=1' },
      ]);
      expect(infoSpy.mock.calls[1]).toEqual([
        { ...base, ip: '10.0.0.1', method: 'GET', path: '/x' },
      ]);
    });
  });

  describe('audit core: edge inputs', () => {
    it('drops empty-string userId, email and reason', () => {
      // NOTE(owner): the checks are truthiness (auditLogger.ts:206-216), so an empty string is
      // dropped silently, and an empty userId falls through to the context userId.
      runWithContext({ requestId: 'r', userId: 'ctx-user' }, () => {
        audit('auth.login.failed', 'failure', { userId: '', email: '', reason: '' });
      });
      expect(warnSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.login.failed',
          result: 'failure',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          userId: 'ctx-user',
          requestId: 'r',
        },
      ]);
    });

    it('drops an empty-string userId when there is no context', () => {
      audit('auth.logout', 'success', { userId: '' });
      expect(infoSpy.mock.calls[0]).toEqual([
        { event: 'auth.logout', result: 'success', timestamp: NOW, timestampIso: NOW_ISO },
      ]);
    });

    it('writes a non-string userId as given', () => {
      // NOTE(owner): there is no type check on userId at runtime; a number is copied through
      // as a number (auditLogger.ts:206-207).
      audit('auth.logout', 'success', { userId: 42 as unknown as string });
      expect(infoSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.logout',
          result: 'success',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          userId: 42,
        },
      ]);
    });

    it('writes "[REDACTED_EMAIL]" for a value that is not an address', () => {
      audit('auth.login.failed', 'failure', { email: 'not-an-email' });
      expect(warnSpy.mock.calls[0]).toEqual([
        {
          event: 'auth.login.failed',
          result: 'failure',
          timestamp: NOW,
          timestampIso: NOW_ISO,
          email: '[REDACTED_EMAIL]',
        },
      ]);
    });
  });

  describe('helpers', () => {
    const req = {
      ip: '10.0.0.1',
      headers: { 'user-agent': 'UA' },
      method: 'POST',
      path: '/p',
      requestId: 'rid-1',
    };
    const client = {
      ip: '10.0.0.1',
      userAgent: 'UA',
      method: 'POST',
      path: '/p',
      requestId: 'rid-1',
    };
    const head = { timestamp: NOW, timestampIso: NOW_ISO };

    it('auditLoginSuccess: info, auth.login.success, success, redacted email', () => {
      auditLoginSuccess('u1', EMAIL, req);
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [
          {
            event: 'auth.login.success',
            result: 'success',
            ...head,
            ...client,
            userId: 'u1',
            email: REDACTED,
          },
        ],
      ]);
      expect(JSON.stringify(infoSpy.mock.calls)).not.toContain(EMAIL);
    });

    it('auditLoginFailed: warn, auth.login.failed, failure, redacted email and reason', () => {
      auditLoginFailed(EMAIL, 'bad password', req);
      expect(infoSpy).not.toHaveBeenCalled();
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'auth.login.failed',
            result: 'failure',
            ...head,
            ...client,
            email: REDACTED,
            reason: 'bad password',
          },
        ],
      ]);
      expect(JSON.stringify(warnSpy.mock.calls)).not.toContain(EMAIL);
    });

    it('auditLogout: info, auth.logout, success', () => {
      auditLogout('u1', req);
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [{ event: 'auth.logout', result: 'success', ...head, ...client, userId: 'u1' }],
      ]);
    });

    it('auditTokenRefresh: info, auth.token.refresh, success, familyId in details', () => {
      auditTokenRefresh('u1', req, { familyId: 'fam-1' });
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [
          {
            event: 'auth.token.refresh',
            result: 'success',
            ...head,
            ...client,
            userId: 'u1',
            details: { familyId: 'fam-1' },
          },
        ],
      ]);
    });

    it('auditTokenRefresh: no details key without a familyId (absent, or empty string)', () => {
      auditTokenRefresh('u1', req);
      auditTokenRefresh('u1', req, {});
      auditTokenRefresh('u1', req, { familyId: '' });
      const expected = [
        { event: 'auth.token.refresh', result: 'success', ...head, ...client, userId: 'u1' },
      ];
      expect(infoSpy.mock.calls).toEqual([expected, expected, expected]);
    });

    it('auditLockout: warn, auth.lockout, blocked, reason, redacted email, details', () => {
      auditLockout(EMAIL, req, { attempts: 5, lockoutDuration: 900 });
      expect(infoSpy).not.toHaveBeenCalled();
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'auth.lockout',
            result: 'blocked',
            ...head,
            ...client,
            email: REDACTED,
            reason: 'Too many failed attempts',
            details: { attempts: 5, lockoutDuration: 900 },
          },
        ],
      ]);
      expect(JSON.stringify(warnSpy.mock.calls)).not.toContain(EMAIL);
    });

    it('auditLockout: keeps a zero attempts count, and omits details when none are given', () => {
      auditLockout(EMAIL, req, { attempts: 0 });
      auditLockout(EMAIL, req);
      auditLockout(EMAIL, req, {});
      const lone = {
        event: 'auth.lockout',
        result: 'blocked',
        ...head,
        ...client,
        email: REDACTED,
        reason: 'Too many failed attempts',
      };
      expect(warnSpy.mock.calls).toEqual([[{ ...lone, details: { attempts: 0 } }], [lone], [lone]]);
    });

    it('auditLockout: a zero lockoutDuration is written', () => {
      auditLockout(EMAIL, undefined, { lockoutDuration: 0 });
      expect(warnSpy.mock.calls[0][0].details).toEqual({ lockoutDuration: 0 });
    });

    it('auditLockout: lockoutDuration alone is written alone', () => {
      auditLockout(EMAIL, undefined, { lockoutDuration: 60 });
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'auth.lockout',
            result: 'blocked',
            ...head,
            email: REDACTED,
            reason: 'Too many failed attempts',
            details: { lockoutDuration: 60 },
          },
        ],
      ]);
    });

    it('auditRegister: info, auth.register, success, redacted email', () => {
      auditRegister('u1', EMAIL, req);
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [
          {
            event: 'auth.register',
            result: 'success',
            ...head,
            ...client,
            userId: 'u1',
            email: REDACTED,
          },
        ],
      ]);
      expect(JSON.stringify(infoSpy.mock.calls)).not.toContain(EMAIL);
    });

    it('auditAccessDenied: warn, authz.access.denied, blocked, reason and resource', () => {
      auditAccessDenied('u1', '/admin', 'not an admin', req);
      expect(infoSpy).not.toHaveBeenCalled();
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'authz.access.denied',
            result: 'blocked',
            ...head,
            ...client,
            userId: 'u1',
            reason: 'not an admin',
            details: { resource: '/admin' },
          },
        ],
      ]);
    });

    it('auditAccessDenied: accepts an undefined userId', () => {
      auditAccessDenied(undefined, '/admin', 'anonymous');
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'authz.access.denied',
            result: 'blocked',
            ...head,
            reason: 'anonymous',
            details: { resource: '/admin' },
          },
        ],
      ]);
    });

    it('auditAdminAction: info, authz.admin.action, success, action merged with details', () => {
      auditAdminAction('admin-1', 'ban', req, { target: 'u2', days: 7 });
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [
          {
            event: 'authz.admin.action',
            result: 'success',
            ...head,
            ...client,
            userId: 'admin-1',
            details: { action: 'ban', target: 'u2', days: 7 },
          },
        ],
      ]);
    });

    it('auditAdminAction: with no extra details only the action is written', () => {
      auditAdminAction('admin-1', 'ban');
      expect(infoSpy.mock.calls).toEqual([
        [
          {
            event: 'authz.admin.action',
            result: 'success',
            ...head,
            userId: 'admin-1',
            details: { action: 'ban' },
          },
        ],
      ]);
    });

    it('auditAdminAction: a details key named action overrides the action argument', () => {
      // NOTE(owner): `{ action, ...details }` (auditLogger.ts:321) lets details.action win.
      auditAdminAction('admin-1', 'ban', undefined, { action: 'other' });
      expect(infoSpy.mock.calls[0][0].details).toEqual({ action: 'other' });
    });

    it('auditRateLimitExceeded: warn, security.rate_limit.exceeded, blocked, limiter and key', () => {
      auditRateLimitExceeded('login', '203.0.113.7', req);
      expect(infoSpy).not.toHaveBeenCalled();
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'security.rate_limit.exceeded',
            result: 'blocked',
            ...head,
            ...client,
            reason: 'Rate limit exceeded: login',
            details: { limiter: 'login', key: '203.0.113.7' },
          },
        ],
      ]);
    });

    it('auditRateLimitExceeded: a key containing an email or an IP is written raw', () => {
      // NOTE(owner): key is not redacted (auditLogger.ts:332). The only caller passes
      // `req.ip || 'unknown'` (src/server/middleware/rateLimiter.ts:631), so today the key
      // is an IP, which is written raw; an email key would also be written raw.
      auditRateLimitExceeded('login', EMAIL);
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'security.rate_limit.exceeded',
            result: 'blocked',
            ...head,
            reason: 'Rate limit exceeded: login',
            details: { limiter: 'login', key: 'alice.smith@example.com' },
          },
        ],
      ]);
    });

    it('auditCorsRejected: warn, security.cors.rejected, blocked, origin written raw', () => {
      // NOTE(owner): origin is written as given (auditLogger.ts:343). A grep of src finds no
      // caller of auditCorsRejected outside auditLogger.ts.
      auditCorsRejected('https://evil.example.org', req);
      expect(infoSpy).not.toHaveBeenCalled();
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'security.cors.rejected',
            result: 'blocked',
            ...head,
            ...client,
            reason: 'CORS policy violation',
            details: { origin: 'https://evil.example.org' },
          },
        ],
      ]);
    });

    it('auditValidationFailed: warn, security.validation.failed, failure, endpoint and errors', () => {
      auditValidationFailed('/api/auth/login', ['e1', 'e2'], req);
      expect(infoSpy).not.toHaveBeenCalled();
      expect(warnSpy.mock.calls).toEqual([
        [
          {
            event: 'security.validation.failed',
            result: 'failure',
            ...head,
            ...client,
            reason: 'Input validation failed',
            details: { endpoint: '/api/auth/login', errors: ['e1', 'e2'] },
          },
        ],
      ]);
    });

    it('auditValidationFailed: keeps only the first five errors', () => {
      auditValidationFailed('/x', ['1', '2', '3', '4', '5', '6', '7']);
      expect(warnSpy.mock.calls[0][0].details).toEqual({
        endpoint: '/x',
        errors: ['1', '2', '3', '4', '5'],
      });
    });

    it('auditDataExport: info, data.export.requested, success', () => {
      auditDataExport('u1', req);
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [{ event: 'data.export.requested', result: 'success', ...head, ...client, userId: 'u1' }],
      ]);
    });

    it('auditAccountDeleted: info, data.account.deleted, success', () => {
      auditAccountDeleted('u1', req);
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [{ event: 'data.account.deleted', result: 'success', ...head, ...client, userId: 'u1' }],
      ]);
    });

    it('auditWsAuthenticated: info, ws.connection.authenticated, success, socketId and ip', () => {
      auditWsAuthenticated('u1', 'sock-1', '198.51.100.4');
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [
          {
            event: 'ws.connection.authenticated',
            result: 'success',
            ...head,
            ip: '198.51.100.4',
            userId: 'u1',
            details: { socketId: 'sock-1' },
          },
        ],
      ]);
    });

    it('auditWsAuthenticated: without an ip no ip key is written', () => {
      auditWsAuthenticated('u1', 'sock-1');
      auditWsAuthenticated('u1', 'sock-1', '');
      const expected = [
        {
          event: 'ws.connection.authenticated',
          result: 'success',
          ...head,
          userId: 'u1',
          details: { socketId: 'sock-1' },
        },
      ];
      expect(infoSpy.mock.calls).toEqual([expected, expected]);
    });

    it('auditWsSessionTerminated: info, ws.session.terminated, success, reason and count', () => {
      auditWsSessionTerminated('u1', 'password changed', 3);
      expect(warnSpy).not.toHaveBeenCalled();
      expect(infoSpy.mock.calls).toEqual([
        [
          {
            event: 'ws.session.terminated',
            result: 'success',
            ...head,
            userId: 'u1',
            reason: 'password changed',
            details: { sessionsTerminated: 3 },
          },
        ],
      ]);
    });

    it('auditWsSessionTerminated: a count of 0 is still written, an empty reason is dropped', () => {
      auditWsSessionTerminated('u1', '', 0);
      expect(infoSpy.mock.calls).toEqual([
        [
          {
            event: 'ws.session.terminated',
            result: 'success',
            ...head,
            userId: 'u1',
            details: { sessionsTerminated: 0 },
          },
        ],
      ]);
    });
  });
});
