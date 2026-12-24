import { CacheKeys, CacheService } from '../../src/server/cache/redis';
import { cacheKeyForLog } from '../../src/server/utils/cacheKeyForLog';
import { logger } from '../../src/server/utils/logger';

jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({ recordCacheHit: jest.fn(), recordCacheMiss: jest.fn() }),
}));

const ADDRESS = 'someone.long@example.com';
const SHORT = 'som***@example.com';

describe('cacheKeyForLog', () => {
  it('shortens email addresses, session ids and invite codes', () => {
    expect(cacheKeyForLog(CacheKeys.authLoginFailures(ADDRESS))).toBe(
      `auth:login:failures:${SHORT}`
    );
    expect(cacheKeyForLog(CacheKeys.authLoginLockout(ADDRESS))).toBe(`auth:login:lockout:${SHORT}`);
    expect(cacheKeyForLog(CacheKeys.userSession('abcd1234efgh5678'))).toBe(
      'session:abcd...[REDACTED]'
    );
    expect(cacheKeyForLog('invite:u_8-EfXz:game')).toBe('invite:[REDACTED]:game');
  });

  it.each([
    CacheKeys.user('user-1'),
    CacheKeys.gameState('6f1c0b52-0000-4000-8000-000000000000'),
    CacheKeys.leaderboard('square8'),
    'lock:game:game-1',
    'key',
    '',
  ])('leaves "%s" as it is', (key) => {
    expect(cacheKeyForLog(key)).toBe(key);
  });
});

describe('CacheService log lines', () => {
  const key = CacheKeys.authLoginFailures(ADDRESS);
  const failure = new Error('connection lost');
  const commands = [
    'get',
    'set',
    'setEx',
    'del',
    'exists',
    'expire',
    'keys',
    'eval',
    'hGet',
    'hSet',
    'hGetAll',
    'hDel',
    'lPush',
    'rPush',
    'lPop',
    'rPop',
    'lRange',
    'sAdd',
    'sRem',
    'sMembers',
    'sIsMember',
  ] as const;
  let client: Record<(typeof commands)[number], jest.Mock>;
  let cache: CacheService;
  let logged: jest.SpyInstance[];

  beforeEach(() => {
    client = Object.fromEntries(
      commands.map((name) => [name, jest.fn().mockRejectedValue(failure)])
    ) as typeof client;
    cache = new CacheService(client as unknown as ConstructorParameters<typeof CacheService>[0]);
    logged = [
      jest.spyOn(logger, 'warn').mockImplementation(() => logger),
      jest.spyOn(logger, 'error').mockImplementation(() => logger),
    ];
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  const operations: Array<[string, (cache: CacheService) => Promise<unknown>]> = [
    ['get', (c) => c.get(key)],
    ['set', (c) => c.set(key, 1)],
    ['set with a lifetime', (c) => c.set(key, 1, 60)],
    ['set with a bad lifetime', (c) => c.set(key, 1, -1)],
    ['set without a value', (c) => c.set(key, undefined)],
    ['del', (c) => c.del(key)],
    ['exists', (c) => c.exists(key)],
    ['expire', (c) => c.expire(key, 60)],
    ['expire with a bad lifetime', (c) => c.expire(key, -1)],
    ['keys', (c) => c.keys(key)],
    ['hGet', (c) => c.hGet(key, ADDRESS)],
    ['hSet', (c) => c.hSet(key, ADDRESS, 'value')],
    ['hGetAll', (c) => c.hGetAll(key)],
    ['hDel', (c) => c.hDel(key, ADDRESS)],
    ['lPush', (c) => c.lPush(key, 'value')],
    ['rPush', (c) => c.rPush(key, 'value')],
    ['lPop', (c) => c.lPop(key)],
    ['rPop', (c) => c.rPop(key)],
    ['lRange', (c) => c.lRange(key, 0, -1)],
    ['sAdd', (c) => c.sAdd(key, 'value')],
    ['sRem', (c) => c.sRem(key, 'value')],
    ['sMembers', (c) => c.sMembers(key)],
    ['sIsMember', (c) => c.sIsMember(key, ADDRESS)],
    ['acquireLock', (c) => c.acquireLock(key, 60)],
    ['acquireLock with a bad lifetime', (c) => c.acquireLock(key, -1)],
    ['releaseLock', (c) => c.releaseLock(key, 'token')],
    ['extendLock', (c) => c.extendLock(key, 'token', 60)],
    ['extendLock with a bad lifetime', (c) => c.extendLock(key, 'token', -1)],
  ];

  it.each(operations)('%s logs the shortened key', async (_name, run) => {
    await run(cache);

    const lines = logged.flatMap((spy) => spy.mock.calls.map((call) => String(call[0])));
    expect(lines).toHaveLength(1);
    expect(lines[0]).toContain(`auth:login:failures:${SHORT}`);
    expect(lines[0]).not.toContain(ADDRESS);
  });

  it('reads and deletes a damaged entry under its full key', async () => {
    client.get.mockResolvedValue('{not json');

    await expect(cache.get(key)).resolves.toBeNull();
    await new Promise((resolve) => setImmediate(resolve));

    expect(client.get).toHaveBeenCalledWith(key);
    expect(client.del).toHaveBeenCalledWith(key);
    const lines = logged.flatMap((spy) => spy.mock.calls.map((call) => String(call[0])));
    expect(lines).toHaveLength(2);
    for (const line of lines) {
      expect(line).toContain(`auth:login:failures:${SHORT}`);
      expect(line).not.toContain(ADDRESS);
    }
  });
});
