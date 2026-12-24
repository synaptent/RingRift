import { __testResetEmailLimits, reserveEmailSend } from '../../../src/server/utils/emailLimits';
import { getRedisClient } from '../../../src/server/cache/redis';

jest.mock('../../../src/server/utils/logger', () => ({ logger: { warn: jest.fn() } }));
jest.mock('../../../src/server/cache/redis', () => ({ getRedisClient: jest.fn(() => null) }));

describe('emailLimits Redis TTL recovery and ttl/expire failure isolation', () => {
  const now = new Date('2026-12-24T12:00:00Z');

  beforeEach(() => {
    __testResetEmailLimits();
    (getRedisClient as jest.Mock).mockReturnValue(null);
  });

  it('restores TTL on an orphaned Redis counter whose ttl() returns -1', async () => {
    const counts = new Map<string, number>();
    const redis = {
      incr: jest.fn(async (key: string) => {
        // Simulate pre-existing counter from a crash between incr() and expire().
        const next = (counts.get(key) ?? 1) + 1;
        counts.set(key, next);
        return next;
      }),
      ttl: jest.fn(async () => -1),
      expire: jest.fn(async () => 1),
    };
    (getRedisClient as jest.Mock).mockReturnValue(redis);

    const result = await reserveEmailSend(
      { to: 'alice@x.test', kind: 'passwordReset' },
      { daily: 10, monthly: 100, perRecipientDaily: 10 },
      now
    );
    expect(result).toBeNull();
    expect(redis.ttl).toHaveBeenCalledTimes(3);
    expect(redis.expire).toHaveBeenCalledTimes(3);
  });

  it('enforces the exact daily limit without falling back to memory when redis.ttl() throws after incr()', async () => {
    const counts = new Map<string, number>();
    const redis = {
      incr: jest.fn(async (key: string) => {
        const next = (counts.get(key) ?? 0) + 1;
        counts.set(key, next);
        return next;
      }),
      ttl: jest.fn(async () => {
        throw new Error('READONLY / ttl command failed');
      }),
      expire: jest.fn(async () => 1),
    };
    (getRedisClient as jest.Mock).mockReturnValue(redis);

    const limits = { daily: 10, monthly: 100, perRecipientDaily: 50 };
    const outcomes: Array<string | null> = [];
    for (let i = 0; i < 12; i++) {
      outcomes.push(
        await reserveEmailSend({ to: `user${i}@x.test`, kind: 'passwordReset' }, limits, now)
      );
    }

    // Exactly 10 allowed, 11th and 12th blocked by 'daily' (never 11 allowed).
    expect(outcomes.slice(0, 10)).toEqual(Array(10).fill(null));
    expect(outcomes.slice(10)).toEqual(['daily', 'daily']);
  });

  it('returns the incr() count without double-counting in memory if expire() throws on count === 1', async () => {
    const counts = new Map<string, number>();
    const redis = {
      incr: jest.fn(async (key: string) => {
        const next = (counts.get(key) ?? 0) + 1;
        counts.set(key, next);
        return next;
      }),
      ttl: jest.fn(async () => 3600),
      expire: jest.fn(async () => {
        throw new Error('expire failed');
      }),
    };
    (getRedisClient as jest.Mock).mockReturnValue(redis);

    const limits = { daily: 1, monthly: 10, perRecipientDaily: 1 };
    expect(
      await reserveEmailSend({ to: 'bob@x.test', kind: 'passwordReset' }, limits, now)
    ).toBeNull();
    expect(await reserveEmailSend({ to: 'bob@x.test', kind: 'passwordReset' }, limits, now)).toBe(
      'daily'
    );
  });

  it('without Redis, flooding other addresses does not clear an existing recipient count', async () => {
    const limits = { daily: 90, monthly: 1000, perRecipientDaily: 3 };
    // Exhaust per-recipient allowance for victim@x.test (3 daily + 1 hourly reset extra = 4 allowed, 5th refused).
    for (let i = 0; i < 4; i++) {
      expect(
        await reserveEmailSend({ to: 'victim@x.test', kind: 'passwordReset' }, limits, now)
      ).toBeNull();
    }
    expect(
      await reserveEmailSend({ to: 'victim@x.test', kind: 'passwordReset' }, limits, now)
    ).toBe('perRecipientDaily');

    // Flood 10,005 distinct other addresses with sign-up verification emails (refused once verificationDaily hits 60,
    // leaving the password-reset reserve open).
    for (let i = 0; i < 10_005; i++) {
      await reserveEmailSend({ to: `other${i}@x.test`, kind: 'verification' }, limits, now);
    }

    // Victim's per-recipient limit must still hold (never lifted by evicting live entries).
    expect(
      await reserveEmailSend({ to: 'victim@x.test', kind: 'passwordReset' }, limits, now)
    ).toBe('perRecipientDaily');
  });
});
