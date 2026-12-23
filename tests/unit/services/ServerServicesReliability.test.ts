/**
 * Regression tests for DataRetentionService, HealthCheckService, and ServiceStatusManager.
 */

import {
  DataRetentionService,
  DEFAULT_RETENTION,
  createDataRetentionService,
} from '../../../src/server/services/DataRetentionService';
import {
  getLivenessStatus,
  getReadinessStatus,
} from '../../../src/server/services/HealthCheckService';
import {
  ServiceStatusManager,
  resetServiceStatusManager,
} from '../../../src/server/services/ServiceStatusManager';
import { logger } from '../../../src/server/utils/logger';

const mockCheckDatabaseHealth = jest.fn();
const mockGetDatabaseClient = jest.fn();
const mockGetRedisClient = jest.fn();
const mockConfig = {
  aiService: { url: 'http://ai-service:8000/' },
  app: { version: '1.0.0-test' },
};

jest.mock('../../../src/server/database/connection', () => ({
  checkDatabaseHealth: () => mockCheckDatabaseHealth(),
  getDatabaseClient: () => mockGetDatabaseClient(),
}));

jest.mock('../../../src/server/cache/redis', () => ({
  getRedisClient: () => mockGetRedisClient(),
}));

jest.mock('../../../src/server/config', () => ({
  get config() {
    return mockConfig;
  },
}));

jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
}));

const mockFetch = jest.fn();
global.fetch = mockFetch as unknown as typeof fetch;

describe('Server services reliability regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    resetServiceStatusManager();
    mockConfig.aiService.url = 'http://ai-service:8000/';
  });

  afterEach(() => {
    jest.useRealTimers();
    resetServiceStatusManager();
  });

  describe('DataRetentionService validation & env parsing', () => {
    const prisma = {
      user: {
        deleteMany: jest.fn().mockResolvedValue({ count: 0 }),
        updateMany: jest.fn().mockResolvedValue({ count: 0 }),
      },
      refreshToken: {
        deleteMany: jest.fn().mockResolvedValue({ count: 0 }),
      },
    };

    it('rejects negative, zero, NaN, and Infinity retention periods in constructor and updateConfig', () => {
      for (const bad of [-10, 0, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(
          () => new DataRetentionService(prisma as never, { deletedUserRetentionDays: bad })
        ).toThrow(RangeError);
      }

      const svc = new DataRetentionService(prisma as never);
      expect(() => svc.updateConfig({ expiredTokenRetentionDays: -1 })).toThrow(RangeError);
      expect(svc.getConfig().expiredTokenRetentionDays).toBe(
        DEFAULT_RETENTION.expiredTokenRetentionDays
      );
    });

    it('warns and falls back to default on unreadable DATA_RETENTION_* env vars and accepts valid values silently', () => {
      const prev = process.env.DATA_RETENTION_DELETED_USERS_DAYS;
      try {
        // Negative control: valid positive integer applies cleanly without warning
        process.env.DATA_RETENTION_DELETED_USERS_DAYS = '14';
        const validSvc = createDataRetentionService(prisma as never);
        expect(validSvc.getConfig().deletedUserRetentionDays).toBe(14);
        expect(logger.warn).not.toHaveBeenCalled();

        process.env.DATA_RETENTION_DELETED_USERS_DAYS = '7days';
        const svc = createDataRetentionService(prisma as never);
        expect(svc.getConfig().deletedUserRetentionDays).toBe(
          DEFAULT_RETENTION.deletedUserRetentionDays
        );
        expect(logger.warn).toHaveBeenCalledWith(
          expect.stringMatching(/Invalid data retention environment variable/i),
          expect.objectContaining({
            envName: 'DATA_RETENTION_DELETED_USERS_DAYS',
            raw: '7days',
          })
        );
      } finally {
        if (prev === undefined) {
          delete process.env.DATA_RETENTION_DELETED_USERS_DAYS;
        } else {
          process.env.DATA_RETENTION_DELETED_USERS_DAYS = prev;
        }
      }
    });
  });

  describe('HealthCheckService URL normalization, timeout validation, and non-negative uptime', () => {
    it('strips trailing slashes from aiService.url to avoid //health requests', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({ ping: jest.fn().mockResolvedValue('PONG') });
      mockFetch.mockResolvedValueOnce({ ok: true, status: 200 });
      mockConfig.aiService.url = 'http://ai-service:8000///';

      const result = await getReadinessStatus({ timeoutMs: 1000 });
      expect(result.checks?.aiService?.status).toBe('healthy');
      expect(mockFetch).toHaveBeenCalledWith(
        'http://ai-service:8000/health',
        expect.objectContaining({ method: 'GET' })
      );
    });

    it('falls back to default timeout when timeoutMs is non-positive or NaN', async () => {
      jest.useFakeTimers();
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockImplementation(
        () => new Promise((resolve) => setTimeout(() => resolve(true), 20))
      );
      mockGetRedisClient.mockReturnValue({ ping: jest.fn().mockResolvedValue('PONG') });
      mockFetch.mockResolvedValue({ ok: true, status: 200 });

      const pending = getReadinessStatus({ timeoutMs: Number.NaN });
      await jest.advanceTimersByTimeAsync(25);
      const result = await pending;
      expect(result.status).toBe('healthy');
      expect(result.checks?.database?.status).toBe('healthy');
    });

    it('clamps uptime to >= 0 if system clock steps backward', () => {
      const spy = jest.spyOn(Date, 'now').mockReturnValue(0);
      try {
        expect(getLivenessStatus().uptime).toBe(0);
      } finally {
        spy.mockRestore();
      }
    });
  });

  describe('ServiceStatusManager polling safety', () => {
    it('prevents overlapping concurrent runHealthChecks calls during slow polling ticks', async () => {
      jest.useFakeTimers();
      const mgr = new ServiceStatusManager({
        enablePolling: true,
        pollingIntervalMs: 50,
        servicesToPoll: ['database'],
      });
      let inFlight = 0;
      let maxInFlight = 0;
      let resolveFirst!: () => void;
      let callCount = 0;

      mgr.registerHealthCheck('database', () => {
        callCount += 1;
        inFlight += 1;
        maxInFlight = Math.max(maxInFlight, inFlight);
        return new Promise((resolve) => {
          const finish = () => {
            inFlight -= 1;
            resolve({ status: 'healthy', latencyMs: 10 });
          };
          if (callCount === 1) {
            resolveFirst = finish;
          } else {
            finish();
          }
        });
      });

      mgr.startPolling();
      await jest.advanceTimersByTimeAsync(200);
      expect(callCount).toBe(1);
      expect(maxInFlight).toBe(1);

      resolveFirst();
      await Promise.resolve();
      await jest.advanceTimersByTimeAsync(60);
      expect(callCount).toBeGreaterThanOrEqual(2);
      mgr.destroy();
    });

    it('clamps invalid non-positive or NaN pollingIntervalMs instead of spinning at 1ms', () => {
      jest.useFakeTimers();
      const mgr = new ServiceStatusManager({
        enablePolling: true,
        pollingIntervalMs: 0,
        servicesToPoll: ['database'],
      });
      const cb = jest.fn().mockResolvedValue({ status: 'healthy' });
      mgr.registerHealthCheck('database', cb);

      mgr.startPolling();
      jest.advanceTimersByTime(100);
      expect(cb).not.toHaveBeenCalled();
      mgr.destroy();
    });
  });
});
