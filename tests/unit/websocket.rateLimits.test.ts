import { getRedisClient } from '../../src/server/cache/redis';
import {
  checkChatRateLimit,
  checkDiagnosticRateLimit,
  checkMatchmakingRateLimit,
  sweepExpiredInMemoryRateLimitCounters,
} from '../../src/server/websocket/rateLimits';
jest.mock('../../src/server/cache/redis', () => ({ getRedisClient: jest.fn() }));
jest.mock('../../src/server/utils/logger', () => ({ logger: { warn: jest.fn() } }));

const client = { id: 'tab', userId: 'user' };
beforeEach(() => {
  jest.useFakeTimers({ now: 100 });
});
afterEach(() => {
  sweepExpiredInMemoryRateLimitCounters(Infinity);
  jest.useRealTimers();
  jest.resetAllMocks();
});

it('keeps chat per game and user, matchmaking per user, and diagnostics per socket', async () => {
  const other = { ...client, id: 'other' };
  for (let i = 0; i < 20; i++) expect(await checkChatRateLimit(client, 'game')).toBe(true);
  for (let i = 0; i < 5; i++) expect(await checkMatchmakingRateLimit(client)).toBe(true);
  for (let i = 0; i < 60; i++) expect(checkDiagnosticRateLimit(client)).toBe(true);
  jest.setSystemTime(10099);
  expect(await checkChatRateLimit(other, 'game')).toBe(false);
  expect(await checkChatRateLimit(other, 'another')).toBe(true);
  expect(await checkMatchmakingRateLimit(other)).toBe(false);
  expect(checkDiagnosticRateLimit(client)).toBe(false);
  expect(checkDiagnosticRateLimit(other)).toBe(true);
  jest.setSystemTime(10100);
  expect(await checkChatRateLimit(other, 'game')).toBe(true);
  expect(checkDiagnosticRateLimit(client)).toBe(true);
  expect(await checkMatchmakingRateLimit(client)).toBe(false);
  jest.setSystemTime(60100);
  expect(await checkMatchmakingRateLimit(client)).toBe(true);
});

it('preserves Redis keys and expiries, falling back to the local window on failure', async () => {
  const incr = jest
    .fn()
    .mockResolvedValueOnce(1)
    .mockResolvedValueOnce(1)
    .mockResolvedValueOnce(6)
    .mockRejectedValue(new Error('unavailable'));
  const expire = jest.fn().mockResolvedValue(1);
  (getRedisClient as jest.Mock).mockReturnValue({ incr, expire });
  expect(await checkChatRateLimit(client, 'g')).toBe(true);
  expect(await checkMatchmakingRateLimit(client)).toBe(true);
  expect(await checkMatchmakingRateLimit(client)).toBe(false);
  expect(expire.mock.calls).toEqual([
    ['chat:g:user', 10],
    ['matchmaking:join:user', 60],
  ]);
  for (let i = 0; i < 5; i++) expect(await checkMatchmakingRateLimit(client)).toBe(true);
  expect(await checkMatchmakingRateLimit(client)).toBe(false);
});
