import {
  DEFAULT_RETENTION,
  DataRetentionService,
  createDataRetentionService,
} from '../../../src/server/services/DataRetentionService';
import { logger } from '../../../src/server/utils/logger';

jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    debug: jest.fn(),
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
  },
}));

function makeMockPrisma() {
  return {
    user: {
      updateMany: jest.fn().mockResolvedValue({ count: 1 }),
      // One unverified account past its date, none marked by an earlier version.
      findMany: jest.fn(async ({ where }) => (where.deletedAt === null ? [{ id: 'u1' }] : [])),
    },
    refreshToken: {
      deleteMany: jest.fn().mockResolvedValue({ count: 0 }),
    },
  };
}

/** The search for accounts that were deleted long enough ago. */
const EXPIRED = expect.objectContaining({
  where: expect.objectContaining({ deletedAt: { not: null, lt: expect.any(Date) } }),
});

describe('DataRetentionService v3 fail-closed invalid env and large retention safety', () => {
  const originalEnv = process.env;

  beforeEach(() => {
    jest.clearAllMocks();
    process.env = { ...originalEnv };
    delete process.env.DATA_RETENTION_DELETED_USERS_DAYS;
    delete process.env.DATA_RETENTION_INACTIVE_USERS_DAYS;
    delete process.env.DATA_RETENTION_UNVERIFIED_DAYS;
    delete process.env.DATA_RETENTION_GAME_DATA_MONTHS;
    delete process.env.DATA_RETENTION_SESSION_HOURS;
    delete process.env.DATA_RETENTION_EXPIRED_TOKEN_DAYS;
  });

  afterAll(() => {
    process.env = originalEnv;
  });

  it('uses defaults only when env variables are missing or empty/blank', async () => {
    process.env.DATA_RETENTION_DELETED_USERS_DAYS = '';
    process.env.DATA_RETENTION_EXPIRED_TOKEN_DAYS = '   ';

    const prisma = makeMockPrisma();
    const svc = createDataRetentionService(prisma as any);
    expect(svc.getConfig()).toEqual(DEFAULT_RETENTION);
    expect(logger.error).not.toHaveBeenCalled();

    await svc.runRetentionTasks();
    expect(prisma.user.findMany).toHaveBeenCalledWith(EXPIRED);
    expect(prisma.refreshToken.deleteMany).toHaveBeenCalledTimes(1);
    expect(prisma.user.updateMany).toHaveBeenCalledTimes(1);
  });

  it.each([
    '0',
    '00',
    '-5',
    '-1',
    '0.5',
    '30.5',
    '30d',
    '1e3',
    'never',
    'unlimited',
    'Infinity',
    '1000000000',
    '99999999999999999999',
  ])(
    'disables cleanup and logs error naming env var for non-positive/invalid/overflow value %p',
    async (bad) => {
      jest.clearAllMocks();
      process.env.DATA_RETENTION_DELETED_USERS_DAYS = bad;
      process.env.DATA_RETENTION_EXPIRED_TOKEN_DAYS = bad;
      process.env.DATA_RETENTION_UNVERIFIED_DAYS = bad;

      const prisma = makeMockPrisma();
      const svc = createDataRetentionService(prisma as any);
      const report = await svc.runRetentionTasks();

      expect(report.hardDeletedUsers).toBe(0);
      expect(report.deletedTokens).toBe(0);
      expect(report.deletedUnverified).toBe(0);
      expect(prisma.user.findMany).not.toHaveBeenCalledWith(EXPIRED);
      expect(prisma.refreshToken.deleteMany).not.toHaveBeenCalled();
      expect(prisma.user.updateMany).not.toHaveBeenCalled();

      const loggedText = JSON.stringify((logger.error as jest.Mock).mock.calls);
      expect(loggedText).toContain('DATA_RETENTION_DELETED_USERS_DAYS');
      expect(loggedText).toContain('DATA_RETENTION_EXPIRED_TOKEN_DAYS');
      expect(loggedText).toContain('DATA_RETENTION_UNVERIFIED_DAYS');
    }
  );

  it('switches off only the misconfigured cleanup while other cleanups run with exact cutoffs', async () => {
    process.env.DATA_RETENTION_DELETED_USERS_DAYS = 'never';
    process.env.DATA_RETENTION_EXPIRED_TOKEN_DAYS = '14';
    process.env.DATA_RETENTION_UNVERIFIED_DAYS = '100000';

    const prisma = makeMockPrisma();
    const svc = createDataRetentionService(prisma as any);
    expect(svc.getConfig().deletedUserRetentionDays).toBeNull();
    expect(svc.getConfig().expiredTokenRetentionDays).toBe(14);
    expect(svc.getConfig().unverifiedAccountRetentionDays).toBe(100_000);

    const expectedTokenCutoff = new Date();
    expectedTokenCutoff.setDate(expectedTokenCutoff.getDate() - 14);
    const expectedUnverifiedCutoff = new Date();
    expectedUnverifiedCutoff.setDate(expectedUnverifiedCutoff.getDate() - 100_000);

    await svc.runRetentionTasks();

    // Misconfigured deleted-user cleanup must NOT run
    expect(prisma.user.findMany).not.toHaveBeenCalledWith(EXPIRED);
    expect(JSON.stringify((logger.error as jest.Mock).mock.calls)).toContain(
      'DATA_RETENTION_DELETED_USERS_DAYS'
    );

    // Other two cleanups run normally with their configured cutoffs
    expect(prisma.refreshToken.deleteMany).toHaveBeenCalledTimes(1);
    const tokenCutoff: Date =
      prisma.refreshToken.deleteMany.mock.calls[0][0].where.OR[0].expiresAt.lt;
    expect(Math.abs(tokenCutoff.getTime() - expectedTokenCutoff.getTime())).toBeLessThan(60_000);

    expect(prisma.user.updateMany).toHaveBeenCalledTimes(1);
    const unverifiedCutoff: Date =
      prisma.user.updateMany.mock.calls[0][0].where.verificationEmailSentAt.lt;
    expect(Math.abs(unverifiedCutoff.getTime() - expectedUnverifiedCutoff.getTime())).toBeLessThan(
      60_000
    );
  });

  it('rejects fractional retention values in constructor and updateConfig', () => {
    const prisma = makeMockPrisma();
    expect(
      () => new DataRetentionService(prisma as any, { deletedUserRetentionDays: 1.5 })
    ).toThrow(RangeError);
    const svc = new DataRetentionService(prisma as any);
    expect(() => svc.updateConfig({ unverifiedAccountRetentionDays: 0.5 })).toThrow(RangeError);
  });
});
