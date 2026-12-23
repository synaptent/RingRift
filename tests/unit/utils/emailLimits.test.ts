import { __testResetEmailLimits, reserveEmailSend } from '../../../src/server/utils/emailLimits';
import { getRedisClient } from '../../../src/server/cache/redis';

jest.mock('../../../src/server/utils/logger', () => ({ logger: { warn: jest.fn() } }));
jest.mock('../../../src/server/cache/redis', () => ({ getRedisClient: jest.fn(() => null) }));

const limits = { daily: 2, monthly: 3, perRecipientDaily: 10 };
const day = (d: string) => new Date(`2026-12-${d}T23:59:00Z`);

const reserve = (to: string, max = limits, now?: Date) =>
  reserveEmailSend({ to, kind: 'passwordReset' }, max, now);

beforeEach(() => {
  __testResetEmailLimits();
  (getRedisClient as jest.Mock).mockReturnValue(null);
});

it('applies the daily limit per UTC day and the monthly limit per UTC month', async () => {
  expect(await reserve('a@x.test', limits, day('10'))).toBeNull();
  expect(await reserve('b@x.test', limits, day('10'))).toBeNull();
  expect(await reserve('c@x.test', limits, day('10'))).toBe('daily');
  expect(await reserve('a@x.test', limits, day('11'))).toBeNull();
  expect(await reserve('b@x.test', limits, day('11'))).toBe('monthly');
  expect(await reserve('b@x.test', limits, new Date('2027-01-01T00:00:00Z'))).toBeNull();
});

it('counts differently written copies of one address together', async () => {
  const one = { ...limits, perRecipientDaily: 1 };
  const send = (to: string) => reserveEmailSend({ to, kind: 'verification' }, one, day('10'));
  expect(await send('A@x.test')).toBeNull();
  expect(await send(' a@X.test')).toBe('perRecipientDaily');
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
  for (let i = 0; i < 2; i++) expect(await reserve('a@x.test', limits, day('10'))).toBeNull();
  expect(await reserve('a@x.test', limits, day('10'))).toBe('daily');
  expect(redis.expire).toHaveBeenCalledTimes(3);
  expect([...counts.keys()].join()).not.toContain('x.test');
});

it('still limits when Redis fails', async () => {
  (getRedisClient as jest.Mock).mockReturnValue({
    incr: jest.fn().mockRejectedValue(new Error('down')),
  });
  for (let i = 0; i < 2; i++) expect(await reserve('a@x.test', limits, day('10'))).toBeNull();
  expect(await reserve('a@x.test', limits, day('10'))).toBe('daily');
});

it('past the per-address limit, sends one password reset an hour and nothing else', async () => {
  const roomy = { daily: 90, monthly: 2800, perRecipientDaily: 2 };
  const at = (time: string, kind: 'verification' | 'passwordReset' = 'passwordReset') =>
    reserveEmailSend({ to: 'a@x.test', kind }, roomy, new Date(`2026-12-10T${time}:00Z`));
  expect(await at('10:00')).toBeNull();
  expect(await at('10:01')).toBeNull();
  expect(await at('10:02', 'verification')).toBe('perRecipientDaily');
  expect(await at('10:03')).toBeNull();
  expect(await at('10:59')).toBe('perRecipientDaily');
  expect(await at('11:00')).toBeNull();
  expect(await at('11:30')).toBe('perRecipientDaily');
});

it('keeps a third of the allowance for password resets', async () => {
  const max = { daily: 9, monthly: 2800, perRecipientDaily: 5 };
  const send = (i: number, kind: 'verification' | 'passwordReset') =>
    reserveEmailSend({ to: `${kind}${i}@x.test`, kind }, max, day('10'));
  for (let i = 0; i < 6; i++) expect(await send(i, 'verification')).toBeNull();
  for (let i = 6; i < 50; i++) expect(await send(i, 'verification')).toBe('verificationDaily');
  for (let i = 0; i < 3; i++) expect(await send(i, 'passwordReset')).toBeNull();
  expect(await send(3, 'passwordReset')).toBe('daily');
});
