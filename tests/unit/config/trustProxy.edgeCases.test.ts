import { parseTrustProxy } from '../../../src/server/config/trustProxy';

describe('parseTrustProxy edge-case validation', () => {
  it('rejects unsafe-integer hop counts that would effectively trust arbitrary forged headers', () => {
    expect(() => parseTrustProxy('999999999999999999999999')).toThrow(RangeError);
    expect(() => parseTrustProxy('9007199254740992')).toThrow(RangeError);
  });

  it('rejects comma-only proxy lists instead of silently returning an empty array', () => {
    expect(() => parseTrustProxy(',')).toThrow(/empty proxy list/i);
    expect(() => parseTrustProxy(' , , ')).toThrow(/empty proxy list/i);
  });

  it('still allows valid safe hop counts and comma-separated lists', () => {
    expect(parseTrustProxy('0')).toBe(0);
    expect(parseTrustProxy('2')).toBe(2);
    expect(parseTrustProxy('loopback, 10.0.0.1')).toEqual(['loopback', '10.0.0.1']);
  });
});
