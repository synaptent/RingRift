/**
 * Unit tests for HealthCheckService
 *
 * Tests cover:
 * - Liveness checks (always healthy)
 * - Readiness checks (healthy, degraded, unhealthy states)
 * - Individual service checks (database, Redis, AI service)
 * - Timeout handling
 * - Error handling
 * - ServiceStatusManager integration
 */

import {
  HealthCheckService,
  getLivenessStatus,
  getReadinessStatus,
  isServiceReady,
  registerHealthChecksWithStatusManager,
  HealthCheckResponse,
} from '../../src/server/services/HealthCheckService';

// Mock dependencies
const mockCheckDatabaseHealth = jest.fn();
const mockGetDatabaseClient = jest.fn();
const mockGetRedisClient = jest.fn();
const mockGetServiceStatusManager = jest.fn();
const mockUpdateServiceStatus = jest.fn();
const mockRegisterHealthCheck = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  checkDatabaseHealth: () => mockCheckDatabaseHealth(),
  getDatabaseClient: () => mockGetDatabaseClient(),
}));

jest.mock('../../src/server/cache/redis', () => ({
  getRedisClient: () => mockGetRedisClient(),
}));

jest.mock('../../src/server/config', () => ({
  config: {
    aiService: {
      url: 'http://ai-service:8000',
    },
    app: {
      version: '1.0.0-test',
    },
  },
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
}));

jest.mock('../../src/server/services/ServiceStatusManager', () => ({
  getServiceStatusManager: () => mockGetServiceStatusManager(),
  ServiceHealthStatus: {
    healthy: 'healthy',
    degraded: 'degraded',
    unhealthy: 'unhealthy',
    unknown: 'unknown',
  },
}));

// Mock global fetch
const mockFetch = jest.fn();
global.fetch = mockFetch;

describe('HealthCheckService', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();

    // Default mock implementations
    mockGetServiceStatusManager.mockReturnValue({
      updateServiceStatus: mockUpdateServiceStatus,
      beginHealthCheck: () => mockUpdateServiceStatus,
      registerHealthCheck: mockRegisterHealthCheck,
    });
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  // ==========================================================================
  // getLivenessStatus Tests
  // ==========================================================================

  describe('getLivenessStatus', () => {
    it('returns healthy status immediately', () => {
      const result = getLivenessStatus();

      expect(result.status).toBe('healthy');
      expect(result.version).toBe('1.0.0-test');
      expect(result.uptime).toBeGreaterThanOrEqual(0);
      expect(result.timestamp).toBeDefined();
    });

    it('returns valid ISO timestamp', () => {
      const result = getLivenessStatus();

      const timestamp = new Date(result.timestamp);
      expect(timestamp.toISOString()).toBe(result.timestamp);
    });

    it('does not include checks in response', () => {
      const result = getLivenessStatus();

      expect(result.checks).toBeUndefined();
    });
  });

  // ==========================================================================
  // getReadinessStatus Tests - Healthy Scenarios
  // ==========================================================================

  describe('fresh service activity', () => {
    const services = jest.requireActual<
      typeof import('../../src/server/services/ServiceStatusManager')
    >('../../src/server/services/ServiceStatusManager');
    function startCheck(ok: boolean) {
      let finish!: () => void;
      mockFetch.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve({ ok, status: ok ? 200 : 503 });
        })
      );
      const read = getReadinessStatus();
      return async () => {
        finish();
        return read;
      };
    }
    beforeEach(() => {
      services.resetServiceStatusManager();
      mockGetServiceStatusManager.mockImplementation(services.getServiceStatusManager);
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({ ping: jest.fn().mockResolvedValue('PONG') });
    });
    afterEach(() => services.resetServiceStatusManager());

    it.each([true, false])(
      'keeps a later direct update when a same-tick probe returns healthy=%s',
      async (ok) => {
        const manager = services.getServiceStatusManager();
        const finish = startCheck(ok);
        const direct = ok ? 'unhealthy' : 'healthy';
        manager.updateServiceStatus('aiService', direct, ok ? 'play unavailable' : undefined, 51);
        const evidence = manager.getServiceStatus('aiService');
        const changes = jest.fn();
        manager.on('statusChange', changes);
        const report = await finish();
        expect(report.checks?.aiService?.status).toBe(ok ? 'healthy' : 'degraded');
        expect(manager.getServiceStatus('aiService')).toBe(evidence);
        expect(manager.getServiceStatus('database')?.status).toBe('healthy');
        expect(changes.mock.calls.map(([name]) => name)).not.toContain('aiService');
        expect((await startCheck(ok)()).status).toBe(report.status);
        expect(manager.getServiceStatus('aiService')?.status).toBe(
          report.checks?.aiService?.status
        );
      }
    );

    it.each(['reset', 'replace', 'reinitialize'])(
      'retires the entire pending report on %s',
      async (how) => {
        await startCheck(true)();
        const original = services.getServiceStatusManager();
        expect(original.getServiceStatus('aiService')?.status).toBe('healthy');
        const finish = startCheck(false);
        if (how === 'reset') original.reset();
        else if (how === 'replace') services.resetServiceStatusManager();
        else services.initServiceStatusManager();
        const fresh = services.getServiceStatusManager();
        const before = fresh.getSystemStatus();
        expect((await finish()).status).toBe('degraded');
        for (const name of ['database', 'aiService', 'redis'] as const) {
          expect(fresh.getServiceStatus(name)?.status).toBe(before.services[name].status);
          expect(fresh.getServiceStatus(name)?.status).toBe('unknown');
        }
        await startCheck(true)();
        expect(fresh.getServiceStatus('aiService')?.status).toBe('healthy');
      }
    );
  });

  describe('overlapping readiness', () => {
    // Observe accepted writes from the real ordering logic, including
    // consecutive reports that leave the status label unchanged.
    beforeEach(() => {
      const { ServiceStatusManager } = jest.requireActual<
        typeof import('../../src/server/services/ServiceStatusManager')
      >('../../src/server/services/ServiceStatusManager');
      const manager = new ServiceStatusManager();
      mockGetServiceStatusManager.mockReturnValue({
        beginHealthCheck: () => {
          const publish = manager.beginHealthCheck();
          return (...args: Parameters<typeof publish>) => {
            const before = manager.getServiceStatus(args[0]);
            publish(...args);
            if (manager.getServiceStatus(args[0]) !== before) mockUpdateServiceStatus(...args);
          };
        },
      });
    });
    function statuses(name: string) {
      return mockUpdateServiceStatus.mock.calls
        .filter(([service]) => service === name)
        .map(([, status]) => status);
    }
    function holdAI() {
      let finish!: (ok: boolean) => void;
      mockFetch.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = (ok) => resolve({ ok, status: ok ? 200 : 503 });
        })
      );
      return finish;
    }
    beforeEach(() => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({ ping: jest.fn().mockResolvedValue('PONG') });
    });

    it('keeps newer outages even if the earlier healthy report finishes last', async () => {
      const finish = holdAI();
      const old = getReadinessStatus();
      mockCheckDatabaseHealth.mockResolvedValueOnce(false);
      mockGetRedisClient.mockReturnValueOnce(null);
      const latest = await getReadinessStatus({ includeAIService: false });
      expect(latest.status).toBe('unhealthy');
      expect(latest.checks?.aiService).toBeUndefined();
      expect(statuses('aiService')).toEqual([]);
      finish(true);
      expect((await old).status).toBe('healthy');
      expect(statuses('database')).toEqual(['unhealthy']);
      expect(statuses('redis')).toEqual(['degraded']);
      expect(statuses('aiService')).toEqual(['healthy']);
    });

    it('does not regress the latest AI status on an old late timeout', async () => {
      holdAI();
      const old = getReadinessStatus({ timeoutMs: 50 });
      mockFetch.mockResolvedValueOnce({ ok: true, status: 200 });
      expect((await getReadinessStatus()).status).toBe('healthy');
      await jest.advanceTimersByTimeAsync(50);
      expect((await old).status).toBe('degraded');
      expect(statuses('aiService')).toEqual(['healthy']);
      expect(mockUpdateServiceStatus).toHaveBeenCalledTimes(3);
    });

    it('allows a complete partial report while a later call is pending, then publishes recovery', async () => {
      mockCheckDatabaseHealth.mockResolvedValueOnce(false);
      const old = getReadinessStatus({ includeAIService: false });
      const finish = holdAI();
      const latest = getReadinessStatus();
      expect((await old).status).toBe('unhealthy');
      expect(statuses('database')).toEqual(['unhealthy']);
      finish(true);
      expect((await latest).status).toBe('healthy');
      expect(statuses('database')).toEqual(['unhealthy', 'healthy']);
      expect(statuses('aiService')).toEqual(['healthy']);
    });

    it('publishes consecutive checks separately at the same clock tick', async () => {
      mockFetch
        .mockResolvedValueOnce({ ok: false, status: 500 })
        .mockResolvedValueOnce({ ok: true, status: 200 });
      await getReadinessStatus();
      await getReadinessStatus();
      expect(statuses('aiService')).toEqual(['degraded', 'healthy']);
      expect(mockUpdateServiceStatus).toHaveBeenCalledTimes(6);
    });
  });

  describe('AI health deadline', () => {
    beforeEach(() => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({ ping: jest.fn().mockResolvedValue('PONG') });
    });

    it.each([true, false])(
      'bounds a fetch that ignores cancellation with database healthy=%s',
      async (healthy) => {
        mockCheckDatabaseHealth.mockResolvedValue(healthy);
        let finish!: () => void;
        mockFetch.mockReturnValueOnce(
          new Promise((resolve) => {
            finish = () => resolve({ ok: true, status: 200 });
          })
        );
        const done = jest.fn();
        const read = getReadinessStatus({ timeoutMs: 100 }).then(done);
        const signal = mockFetch.mock.calls[0][1].signal as AbortSignal;
        await jest.advanceTimersByTimeAsync(99);
        expect(done).not.toHaveBeenCalled();
        expect(signal.aborted).toBe(false);
        await jest.advanceTimersByTimeAsync(1);
        expect(signal.aborted).toBe(true);
        expect(done).toHaveBeenCalledTimes(1);
        const result = done.mock.calls[0][0] as HealthCheckResponse;
        expect(result.status).toBe(healthy ? 'degraded' : 'unhealthy');
        expect(isServiceReady(result)).toBe(healthy);
        expect(result.checks?.aiService).toMatchObject({
          status: 'degraded',
          latency: 100,
          error: expect.stringContaining('timed out'),
        });
        mockFetch.mockResolvedValueOnce({ ok: true, status: 200 });
        const next = await getReadinessStatus({ timeoutMs: 100 });
        expect(next.checks?.aiService?.status).toBe('healthy');
        finish();
        await read;
        await jest.advanceTimersByTimeAsync(100);
        expect(
          mockUpdateServiceStatus.mock.calls
            .filter(([service]) => service === 'aiService')
            .map(([, status]) => status)
        ).toEqual(['degraded', 'healthy']);
        expect(jest.getTimerCount()).toBe(0);
      }
    );

    it('returns a bounded result to the registered AI check even if fetch never settles', async () => {
      registerHealthChecksWithStatusManager(75);
      const check = mockRegisterHealthCheck.mock.calls.find(([name]) => name === 'aiService')?.[1];
      mockFetch.mockReturnValueOnce(new Promise(() => {}));
      const done = jest.fn();
      void check().then(done);
      await jest.advanceTimersByTimeAsync(75);
      expect(done).toHaveBeenCalledWith({
        status: 'degraded',
        error: expect.stringContaining('timed out'),
        latencyMs: 75,
      });
      expect(jest.getTimerCount()).toBe(0);
    });

    it.each([200, 503])('releases the unread probe body after HTTP %i', async (status) => {
      mockFetch.mockResolvedValueOnce({ ok: status === 200, status });
      const result = await getReadinessStatus();
      expect(result.checks?.aiService?.status).toBe(status === 200 ? 'healthy' : 'degraded');
      expect(mockFetch.mock.calls[0][1].signal.aborted).toBe(true);
      expect(jest.getTimerCount()).toBe(0);
    });
  });

  describe('getReadinessStatus - healthy scenarios', () => {
    it('returns healthy when all services are up', async () => {
      // Mock all services as healthy
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('healthy');
      expect(result.checks?.database?.status).toBe('healthy');
      expect(result.checks?.redis?.status).toBe('healthy');
      expect(result.checks?.aiService?.status).toBe('healthy');
    });

    it('includes latency measurements for healthy services', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.checks?.database?.latency).toBeDefined();
      expect(result.checks?.redis?.latency).toBeDefined();
      expect(result.checks?.aiService?.latency).toBeDefined();
    });
  });

  // ==========================================================================
  // getReadinessStatus Tests - Degraded Scenarios
  // ==========================================================================

  describe('getReadinessStatus - degraded scenarios', () => {
    it('returns degraded when Redis is down', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue(null); // Redis not connected
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('degraded');
      expect(result.checks?.database?.status).toBe('healthy');
      expect(result.checks?.redis?.status).toBe('degraded');
      expect(result.checks?.redis?.error).toBe('Redis client not connected');
      expect(result.checks?.aiService?.status).toBe('healthy');
    });

    it('returns degraded when AI service is unavailable', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockRejectedValue(new Error('Connection refused'));

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('degraded');
      expect(result.checks?.database?.status).toBe('healthy');
      expect(result.checks?.redis?.status).toBe('healthy');
      expect(result.checks?.aiService?.status).toBe('degraded');
      expect(result.checks?.aiService?.error).toContain('Connection refused');
    });

    it('returns degraded when AI service returns non-ok response', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: false,
        status: 503,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('degraded');
      expect(result.checks?.aiService?.status).toBe('degraded');
      expect(result.checks?.aiService?.error).toContain('503');
    });

    it('returns degraded when Redis ping fails', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockRejectedValue(new Error('Redis timeout')),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('degraded');
      expect(result.checks?.redis?.status).toBe('degraded');
      expect(result.checks?.redis?.error).toContain('Redis timeout');
    });

    it('returns degraded when Redis returns unexpected response', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('UNEXPECTED'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('degraded');
      expect(result.checks?.redis?.status).toBe('degraded');
      expect(result.checks?.redis?.error).toContain('Unexpected PING response');
    });
  });

  // ==========================================================================
  // getReadinessStatus Tests - Unhealthy Scenarios
  // ==========================================================================

  describe('getReadinessStatus - unhealthy scenarios', () => {
    it('returns unhealthy when database is down', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(false); // Database query failed
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('unhealthy');
      expect(result.checks?.database?.status).toBe('unhealthy');
      expect(result.checks?.database?.error).toBe('Database query failed');
    });

    it('returns unhealthy when database client is not initialized', async () => {
      mockGetDatabaseClient.mockReturnValue(null); // Database not initialized
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('unhealthy');
      expect(result.checks?.database?.status).toBe('unhealthy');
      expect(result.checks?.database?.error).toBe('Database client not initialized');
    });

    it('returns unhealthy when database throws exception', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockRejectedValue(new Error('Connection lost'));
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('unhealthy');
      expect(result.checks?.database?.status).toBe('unhealthy');
      expect(result.checks?.database?.error).toContain('Connection lost');
    });
  });

  // ==========================================================================
  // Timeout Handling Tests
  // ==========================================================================

  describe('timeout handling', () => {
    it('handles database timeout', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      // Never-resolving promise to simulate timeout
      mockCheckDatabaseHealth.mockImplementation(() => new Promise(() => {}));
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const resultPromise = getReadinessStatus({ timeoutMs: 100 });

      // Fast-forward past the timeout
      jest.advanceTimersByTime(150);

      const result = await resultPromise;

      expect(result.status).toBe('unhealthy');
      expect(result.checks?.database?.status).toBe('unhealthy');
      expect(result.checks?.database?.error).toContain('timed out');
    });

    it('handles Redis timeout', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockImplementation(() => new Promise(() => {})),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const resultPromise = getReadinessStatus({ timeoutMs: 100 });

      jest.advanceTimersByTime(150);

      const result = await resultPromise;

      expect(result.status).toBe('degraded');
      expect(result.checks?.redis?.status).toBe('degraded');
      expect(result.checks?.redis?.error).toContain('timed out');
    });

    it('leaves no pending timers after checks that resolve quickly', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({ ok: true, status: 200 });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('healthy');
      expect(jest.getTimerCount()).toBe(0);
    });

    it('leaves no pending timers after a check that rejects', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockRejectedValue(new Error('db down'));
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({ ok: true, status: 200 });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.checks?.database?.status).toBe('unhealthy');
      expect(jest.getTimerCount()).toBe(0);
    });

    it('still reports a timed-out result for a check that never resolves', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockImplementation(() => new Promise(() => {}));
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({ ok: true, status: 200 });

      const resultPromise = getReadinessStatus({ timeoutMs: 100 });
      jest.advanceTimersByTime(100);
      const result = await resultPromise;

      expect(result.checks?.database?.status).toBe('unhealthy');
      expect(result.checks?.database?.error).toBe('Database health check timed out after 100ms');
      expect(jest.getTimerCount()).toBe(0);
    });
  });

  // ==========================================================================
  // isServiceReady Tests
  // ==========================================================================

  describe('isServiceReady', () => {
    it('returns true for healthy status', () => {
      const response: HealthCheckResponse = {
        status: 'healthy',
        timestamp: new Date().toISOString(),
        version: '1.0.0',
        uptime: 100,
      };

      expect(isServiceReady(response)).toBe(true);
    });

    it('returns true for degraded status', () => {
      const response: HealthCheckResponse = {
        status: 'degraded',
        timestamp: new Date().toISOString(),
        version: '1.0.0',
        uptime: 100,
      };

      expect(isServiceReady(response)).toBe(true);
    });

    it('returns false for unhealthy status', () => {
      const response: HealthCheckResponse = {
        status: 'unhealthy',
        timestamp: new Date().toISOString(),
        version: '1.0.0',
        uptime: 100,
      };

      expect(isServiceReady(response)).toBe(false);
    });
  });

  // ==========================================================================
  // registerHealthChecksWithStatusManager Tests
  // ==========================================================================

  describe('registerHealthChecksWithStatusManager', () => {
    it('registers health checks for all services', () => {
      registerHealthChecksWithStatusManager(5000);

      expect(mockRegisterHealthCheck).toHaveBeenCalledTimes(3);
      expect(mockRegisterHealthCheck).toHaveBeenCalledWith('database', expect.any(Function));
      expect(mockRegisterHealthCheck).toHaveBeenCalledWith('redis', expect.any(Function));
      expect(mockRegisterHealthCheck).toHaveBeenCalledWith('aiService', expect.any(Function));
    });

    it('uses provided timeout for health checks', async () => {
      registerHealthChecksWithStatusManager(1000);

      // Get the database health check callback
      const databaseCallback = mockRegisterHealthCheck.mock.calls.find(
        (call: [string, () => Promise<unknown>]) => call[0] === 'database'
      )?.[1];

      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);

      const result = await databaseCallback();

      expect(result.status).toBe('healthy');
    });

    it('handles registration failure gracefully', () => {
      mockGetServiceStatusManager.mockImplementation(() => {
        throw new Error('Status manager not initialized');
      });

      // Should not throw
      expect(() => registerHealthChecksWithStatusManager(5000)).not.toThrow();
    });
  });

  // ==========================================================================
  // Options Tests
  // ==========================================================================

  describe('options handling', () => {
    it('uses default timeout when not specified', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus();

      expect(result.status).toBe('healthy');
    });

    it('excludes AI service check when includeAIService is false', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });

      const result = await getReadinessStatus({ includeAIService: false });

      expect(result.status).toBe('healthy');
      expect(result.checks?.aiService).toBeUndefined();
      expect(mockFetch).not.toHaveBeenCalled();
    });
  });

  // ==========================================================================
  // AI Service URL Configuration Tests
  // ==========================================================================

  describe('AI service URL configuration', () => {
    it('returns degraded when AI service URL is not configured', async () => {
      // Temporarily override the config mock to return empty URL
      const originalAiServiceUrl = jest.requireMock('../../src/server/config').config.aiService.url;
      jest.requireMock('../../src/server/config').config.aiService.url = '';

      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('degraded');
      expect(result.checks?.aiService?.status).toBe('degraded');
      expect(result.checks?.aiService?.error).toBe('AI service URL not configured');
      expect(mockFetch).not.toHaveBeenCalled();

      // Restore original config
      jest.requireMock('../../src/server/config').config.aiService.url = originalAiServiceUrl;
    });
  });

  // ==========================================================================
  // Logging Coverage Tests
  // ==========================================================================

  describe('logging behavior', () => {
    it('logs warning when status is unhealthy', async () => {
      const { logger } = require('../../src/server/utils/logger');

      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(false); // Database unhealthy
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('unhealthy');
      expect(logger.warn).toHaveBeenCalledWith(
        'Readiness check failed',
        expect.objectContaining({
          event: 'health_check_unhealthy',
        })
      );
    });

    it('logs debug when status is degraded', async () => {
      const { logger } = require('../../src/server/utils/logger');

      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue(null); // Redis not connected = degraded
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('degraded');
      expect(logger.debug).toHaveBeenCalledWith(
        'Readiness check degraded',
        expect.objectContaining({
          event: 'health_check_degraded',
        })
      );
    });
  });

  // ==========================================================================
  // ServiceStatusManager Integration Tests
  // ==========================================================================

  describe('ServiceStatusManager integration', () => {
    it('updates service status after health check', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      await getReadinessStatus({ timeoutMs: 1000 });

      expect(mockUpdateServiceStatus).toHaveBeenCalledTimes(3);
      expect(mockUpdateServiceStatus).toHaveBeenCalledWith(
        'database',
        'healthy',
        undefined,
        expect.any(Number)
      );
      expect(mockUpdateServiceStatus).toHaveBeenCalledWith(
        'redis',
        'healthy',
        undefined,
        expect.any(Number)
      );
      expect(mockUpdateServiceStatus).toHaveBeenCalledWith(
        'aiService',
        'healthy',
        undefined,
        expect.any(Number)
      );
    });

    it('continues health check even if status manager update fails', async () => {
      mockUpdateServiceStatus.mockImplementation(() => {
        throw new Error('Update failed');
      });

      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      // Should still complete successfully
      expect(result.status).toBe('healthy');
    });

    it('propagates unhealthy database status into ServiceStatusManager', async () => {
      // Simulate a hard database outage (no client initialised). Redis and AI
      // remain healthy so that database is the only failing dependency.
      mockGetDatabaseClient.mockReturnValue(null);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const result = await getReadinessStatus({ timeoutMs: 1000 });

      expect(result.status).toBe('unhealthy');
      expect(result.checks?.database?.status).toBe('unhealthy');
      expect(result.checks?.database?.error).toBe('Database client not initialized');

      // ServiceStatusManager should be updated with an unhealthy database
      // status and a concrete latency value, which will in turn drive the
      // ringrift_service_status{service="database"} gauge to 0 via the
      // MetricsService bridge in src/server/index.ts.
      expect(mockUpdateServiceStatus).toHaveBeenCalledWith(
        'database',
        'unhealthy',
        'Database client not initialized',
        undefined
      );
    });
  });

  // ==========================================================================
  // HealthCheckService Object Tests
  // ==========================================================================

  describe('HealthCheckService object', () => {
    it('exports all required methods', () => {
      expect(HealthCheckService.getLivenessStatus).toBeDefined();
      expect(HealthCheckService.getReadinessStatus).toBeDefined();
      expect(HealthCheckService.isServiceReady).toBeDefined();
      expect(HealthCheckService.registerHealthChecksWithStatusManager).toBeDefined();
    });

    it('methods work through service object', async () => {
      mockGetDatabaseClient.mockReturnValue({});
      mockCheckDatabaseHealth.mockResolvedValue(true);
      mockGetRedisClient.mockReturnValue({
        ping: jest.fn().mockResolvedValue('PONG'),
      });
      mockFetch.mockResolvedValue({
        ok: true,
        status: 200,
      });

      const livenessResult = HealthCheckService.getLivenessStatus();
      expect(livenessResult.status).toBe('healthy');

      const readinessResult = await HealthCheckService.getReadinessStatus({ timeoutMs: 1000 });
      expect(readinessResult.status).toBe('healthy');

      expect(HealthCheckService.isServiceReady(readinessResult)).toBe(true);
    });
  });
});
