import { __testResetEmailLimits, reserveEmailSend } from '../../../src/server/utils/emailLimits';
import { getRedisClient } from '../../../src/server/cache/redis';

jest.mock('../../../src/server/utils/logger', () => ({ logger: { warn: jest.fn() } }));
jest.mock('../../../src/server/cache/redis', () => ({ getRedisClient: jest.fn(() => null) }));

const limits = { daily: 2, monthly: 3, perRecipientDaily: 10 };
const day = (d: string) => new Date(`2026-12-${d}T23:59:00Z`);

beforeEach(() => {
  __testResetEmailLimits();
  (getRedisClient as jest.Mock).mockReturnValue(null);
});

it('applies the daily limit per UTC day and the monthly limit per UTC month', async () => {
  expect(await reserveEmailSend('a@x.test', limits, day('10'))).toBeNull();
  expect(await reserveEmailSend('b@x.test', limits, day('10'))).toBeNull();
  expect(await reserveEmailSend('c@x.test', limits, day('10'))).toBe('daily');
  expect(await reserveEmailSend('a@x.test', limits, day('11'))).toBeNull();
  expect(await reserveEmailSend('b@x.test', limits, day('11'))).toBe('monthly');
  expect(await reserveEmailSend('b@x.test', limits, new Date('2027-01-01T00:00:00Z'))).toBeNull();
});

it('counts differently written copies of one address together', async () => {
  const one = { ...limits, perRecipientDaily: 1 };
  expect(await reserveEmailSend('A@x.test', one, day('10'))).toBeNull();
  expect(await reserveEmailSend(' a@X.test', one, day('10'))).toBe('perRecipientDaily');
});

it('counts in Redis without storing the address, and expires the counters', async () => {
  const counts = new Map<string, number>();
  const redis = {
    incr: jest.fn(async (key: string) => {
      counts.set(key, (counts.get(key) ?? 0) + 1);
      return counts.get(key);
    }),
    expire: jest.fn(async () => 1),
  };
  (getRedisClient as jest.Mock).mockReturnValue(redis);
  for (let i = 0; i < 2; i++)
    expect(await reserveEmailSend('a@x.test', limits, day('10'))).toBeNull();
  expect(await reserveEmailSend('a@x.test', limits, day('10'))).toBe('daily');
  expect(redis.expire).toHaveBeenCalledTimes(3);
  expect([...counts.keys()].join()).not.toContain('x.test');
});

it('still limits when Redis fails', async () => {
  (getRedisClient as jest.Mock).mockReturnValue({
    incr: jest.fn().mockRejectedValue(new Error('down')),
  });
  for (let i = 0; i < 2; i++)
    expect(await reserveEmailSend('a@x.test', limits, day('10'))).toBeNull();
  expect(await reserveEmailSend('a@x.test', limits, day('10'))).toBe('daily');
});
