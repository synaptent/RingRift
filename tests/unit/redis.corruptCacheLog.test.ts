const mockWarn = jest.fn();
const mockError = jest.fn();

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    debug: jest.fn(),
    info: jest.fn(),
    warn: mockWarn,
    error: mockError,
  },
}));

jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({
    recordCacheHit: jest.fn(),
    recordCacheMiss: jest.fn(),
  }),
}));

import { CacheService } from '../../src/server/cache/redis';

describe('CacheService corrupted cache log redaction (v2)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('never logs raw payload bytes or JSON.parse quoted text for short or long corrupt values', async () => {
    const cases = [
      { key: 'session:short-secret', raw: 'secret-short-value', leakedToken: 'secret-short-value' },
      {
        key: 'session:long-secret',
        raw: '{"refreshToken":"secret-jwt-value-987654321"',
        leakedToken: 'secret-jwt-value-987654321',
      },
      {
        key: 'session:mid-secret',
        raw: '{"token":"top-secret-mid-token", bad}',
        leakedToken: 'top-secret-mid-token',
      },
    ];

    for (const tc of cases) {
      mockWarn.mockClear();
      const fakeClient = {
        get: jest.fn().mockResolvedValue(tc.raw),
        del: jest.fn().mockResolvedValue(1),
      };

      const cache = new CacheService(fakeClient as any);
      const result = await cache.get(tc.key);
      expect(result).toBeNull();
      expect(fakeClient.del).toHaveBeenCalledWith(tc.key);
      expect(mockWarn).toHaveBeenCalledTimes(1);

      const serializedLog = JSON.stringify(mockWarn.mock.calls);
      expect(serializedLog).not.toContain(tc.leakedToken);

      const [, meta] = mockWarn.mock.calls[0];
      expect(meta).not.toHaveProperty('valuePreview');
      expect(meta).toEqual(
        expect.objectContaining({
          valueLength: tc.raw.length,
          error: expect.stringMatching(/^Invalid JSON (?:payload|at position \d+)$/),
        })
      );
    }
  });
});
