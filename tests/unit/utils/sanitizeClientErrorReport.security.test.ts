import { sanitizeClientErrorReport } from '../../../src/server/utils/sanitizeClientErrorReport';

describe('sanitizeClientErrorReport security regressions', () => {
  it('strips query strings, fragments, and invite/join codes from reported URLs', () => {
    const reset = sanitizeClientErrorReport({
      url: 'https://ringrift.app/reset-password?token=secret-jwt-123#access_token=abc',
    });
    expect(reset.url).toBe('https://ringrift.app/reset-password');

    const invite = sanitizeClientErrorReport({
      url: 'https://ringrift.app/invite/my-private-invite?ref=email#section',
    });
    expect(invite.url).toBe('https://ringrift.app/invite/:code');

    const join = sanitizeClientErrorReport({
      url: '/join/secret-room-code',
    });
    expect(join.url).toBe('/join/:code');
  });

  it('strips prototype-pollution keys and returns a detached clone of context', () => {
    const parsed = JSON.parse(
      '{"safe":"ok","__proto__":{"polluted":true},"nested":{"constructor":"bad","prototype":"bad","keep":1}}'
    );
    const out = sanitizeClientErrorReport({ context: parsed });
    const ctx = out.context as Record<string, unknown>;
    expect(ctx).toEqual({ safe: 'ok', nested: { keep: 1 } });
    expect(Object.prototype.hasOwnProperty.call(ctx, '__proto__')).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(ctx.nested as object, 'constructor')).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(ctx.nested as object, 'prototype')).toBe(false);
    expect(ctx).not.toBe(parsed);
  });
});
