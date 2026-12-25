import type { Request } from 'express';
import { readCookie } from '../../src/server/utils/cookies';

describe('readCookie duplicate empty cookies and array Cookie headers', () => {
  it('skips an earlier empty or quoted-empty cookie and returns the later non-empty value', () => {
    const reqEmpty = {
      headers: { cookie: 'refresh_token=; refresh_token=valid-token-123' },
    } as unknown as Request;
    expect(readCookie(reqEmpty, 'refresh_token')).toBe('valid-token-123');

    const reqQuotedEmpty = {
      headers: { cookie: 'refresh_token=""; other=1; refresh_token=valid-token-456' },
    } as unknown as Request;
    expect(readCookie(reqQuotedEmpty, 'refresh_token')).toBe('valid-token-456');
  });

  it('handles HTTP/2 array Cookie headers and ignores prototype properties on req.cookies', () => {
    const reqArray = {
      headers: { cookie: ['session=abc', 'refresh_token=from-array-789'] },
    } as unknown as Request;
    expect(readCookie(reqArray, 'refresh_token')).toBe('from-array-789');

    const reqProto = {
      cookies: Object.create({ refresh_token: 'inherited-should-ignore' }),
      headers: { cookie: 'refresh_token=own-header-token' },
    } as unknown as Request;
    expect(readCookie(reqProto, 'refresh_token')).toBe('own-header-token');
  });

  it('still returns undefined when all matching cookies are empty or absent', () => {
    const req = {
      headers: { cookie: 'refresh_token=; refresh_token=""' },
    } as unknown as Request;
    expect(readCookie(req, 'refresh_token')).toBeUndefined();
    expect(readCookie({ headers: {} } as unknown as Request, 'refresh_token')).toBeUndefined();
  });
});
