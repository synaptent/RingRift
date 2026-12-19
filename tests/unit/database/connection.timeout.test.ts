/**
 * Unit tests for withQueryTimeout / withQueryTimeoutStrict in database/connection.ts
 *
 * Verifies results and that the internal timeout timer is always cleared.
 */

process.env.DATABASE_URL = 'postgresql://test:test@localhost:5432/test';

jest.mock('../../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn(), debug: jest.fn() },
}));

jest.mock('../../../src/server/config', () => ({
  config: { isDevelopment: false },
}));

jest.mock('pg', () => ({
  __esModule: true,
  default: { Pool: jest.fn(() => ({})) },
}));

jest.mock('@prisma/adapter-pg', () => ({
  PrismaPg: jest.fn(() => ({})),
}));

jest.mock('@prisma/client', () => ({
  PrismaClient: jest.fn(() => ({
    $connect: jest.fn(),
    $disconnect: jest.fn(),
    $queryRaw: jest.fn(),
    $transaction: jest.fn(),
    $on: jest.fn(),
  })),
}));

import {
  withQueryTimeout,
  withQueryTimeoutStrict,
} from '../../../src/server/database/connection';

describe('withQueryTimeout', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('returns the value and clears the timer when the query resolves first', async () => {
    await expect(withQueryTimeout(Promise.resolve('row'), 1000)).resolves.toBe('row');
    expect(jest.getTimerCount()).toBe(0);
  });

  it('returns null when the timeout fires first', async () => {
    const never = new Promise<string>(() => undefined);
    const pending = withQueryTimeout(never, 1000);
    jest.advanceTimersByTime(1000);
    await expect(pending).resolves.toBeNull();
    expect(jest.getTimerCount()).toBe(0);
  });

  it('propagates rejection and clears the timer when the query rejects', async () => {
    const err = new Error('boom');
    await expect(withQueryTimeout(Promise.reject(err), 1000)).rejects.toBe(err);
    expect(jest.getTimerCount()).toBe(0);
  });
});

describe('withQueryTimeoutStrict', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('returns success with data and clears the timer when the query resolves first', async () => {
    await expect(withQueryTimeoutStrict(Promise.resolve('row'), 1000)).resolves.toEqual({
      success: true,
      data: 'row',
    });
    expect(jest.getTimerCount()).toBe(0);
  });

  it('returns success with null data when the query resolves to null', async () => {
    await expect(withQueryTimeoutStrict(Promise.resolve(null), 1000)).resolves.toEqual({
      success: true,
      data: null,
    });
    expect(jest.getTimerCount()).toBe(0);
  });

  it('returns a timeout result when the timeout fires first', async () => {
    const never = new Promise<string>(() => undefined);
    const pending = withQueryTimeoutStrict(never, 1000);
    jest.advanceTimersByTime(1000);
    await expect(pending).resolves.toEqual({ success: false, reason: 'timeout' });
    expect(jest.getTimerCount()).toBe(0);
  });

  it('propagates rejection and clears the timer when the query rejects', async () => {
    const err = new Error('boom');
    await expect(withQueryTimeoutStrict(Promise.reject(err), 1000)).rejects.toBe(err);
    expect(jest.getTimerCount()).toBe(0);
  });
});
