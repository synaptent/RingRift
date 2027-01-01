/**
 * Login lockout: after too many failed logins an email address can't log in for a while.
 * The counts are kept in Redis when it is available, otherwise in this process.
 */

import { getCacheService, CacheKeys } from '../cache/redis';
import { config } from '../config';
import { auditLockout } from '../utils/auditLogger';
import { logger, redactEmail } from '../utils/logger';
import { normalizeEmail } from '../../shared/validation/schemas';

const MAX_IN_MEMORY_LOGIN_RECORDS = 10_000;

type FailedLoginRecord = {
  count: number;
  firstFailureAt: number;
};

const inMemoryFailedLogins = new Map<string, FailedLoginRecord>();
const inMemoryLockouts = new Map<string, number>();
let lastLoginStatePruneAt = 0;

/**
 * Drop expired in-memory login state: failure records whose window has ended
 * and lockouts whose expiry has passed. Runs at most once per window so the
 * cost is amortised; map size stays bounded by recent activity.
 */
const pruneExpiredLoginState = (now: number, windowMs: number, force = false): void => {
  if (!force && now - lastLoginStatePruneAt < windowMs) {
    return;
  }
  lastLoginStatePruneAt = now;
  for (const [email, record] of inMemoryFailedLogins) {
    if (now - record.firstFailureAt > windowMs) {
      inMemoryFailedLogins.delete(email);
    }
  }
  for (const [email, lockoutUntil] of inMemoryLockouts) {
    if (lockoutUntil <= now) {
      inMemoryLockouts.delete(email);
    }
  }
};

const enforceMapCapacity = <K, V>(map: Map<K, V>, maxSize: number): void => {
  while (map.size >= maxSize) {
    const oldestKey = map.keys().next().value;
    if (oldestKey === undefined) {
      break;
    }
    map.delete(oldestKey);
  }
};

const normalizeEmailForLockout = normalizeEmail;

const isLoginLockoutEnabled = (): boolean => config.auth.loginLockoutEnabled;

/**
 * Check whether a given email is currently locked out from logging in.
 * Uses Redis when available, otherwise falls back to in-memory state.
 */
export const isEmailLockedOut = async (email: string, ip?: string): Promise<boolean> => {
  if (!isLoginLockoutEnabled()) {
    return false;
  }

  const normalizedEmail = normalizeEmailForLockout(email);
  const now = Date.now();
  const cache = getCacheService();

  if (cache) {
    const lockoutKey = CacheKeys.authLoginLockout(normalizedEmail);
    const locked = await cache.exists(lockoutKey);
    if (locked) {
      logger.warn('Login attempt while email is locked out', {
        event: 'auth_lockout_attempt',
        email: redactEmail(normalizedEmail),
        ip,
      });
      return true;
    }
    return false;
  }

  const lockoutUntil = inMemoryLockouts.get(normalizedEmail);
  if (lockoutUntil && lockoutUntil > now) {
    logger.warn('Login attempt while email is locked out (in-memory)', {
      event: 'auth_lockout_attempt',
      email: redactEmail(normalizedEmail),
      ip,
    });
    return true;
  }

  if (lockoutUntil && lockoutUntil <= now) {
    inMemoryLockouts.delete(normalizedEmail);
  }

  return false;
};

/**
 * Record a failed login attempt for an email, potentially triggering
 * a temporary lockout when the configured threshold is exceeded
 * within the sliding window.
 */
export const recordFailedLoginAttempt = async (email: string, ip?: string): Promise<void> => {
  if (!isLoginLockoutEnabled()) {
    return;
  }

  const normalizedEmail = normalizeEmailForLockout(email);
  const now = Date.now();
  const { maxFailedLoginAttempts, failedLoginWindowSeconds, lockoutDurationSeconds } = config.auth;
  const windowMs = failedLoginWindowSeconds * 1000;

  const cache = getCacheService();

  if (cache) {
    const failuresKey = CacheKeys.authLoginFailures(normalizedEmail);
    const lockoutKey = CacheKeys.authLoginLockout(normalizedEmail);

    const existing = (await cache.get<FailedLoginRecord>(failuresKey)) || {
      count: 0,
      firstFailureAt: now,
    };

    let record = existing;
    if (now - existing.firstFailureAt > windowMs) {
      record = { count: 0, firstFailureAt: now };
    }

    record = { ...record, count: record.count + 1 };

    if (record.count >= maxFailedLoginAttempts) {
      await cache.set(
        lockoutKey,
        {
          lockedAt: now,
          attempts: record.count,
        },
        lockoutDurationSeconds
      );
      await cache.del(failuresKey);

      logger.warn('Auth login lockout triggered', {
        event: 'auth_lockout',
        email: redactEmail(normalizedEmail),
        ip,
        attempts: record.count,
        lockoutDurationSeconds,
      });

      // Audit log the lockout
      auditLockout(normalizedEmail, ip ? { ip, headers: {} } : undefined, {
        attempts: record.count,
        lockoutDuration: lockoutDurationSeconds,
      });
    } else {
      await cache.set(failuresKey, record, failedLoginWindowSeconds);
    }

    return;
  }

  // In-memory fallback when Redis is not available.
  pruneExpiredLoginState(now, windowMs);
  const existingRecord = inMemoryFailedLogins.get(normalizedEmail);
  let record: FailedLoginRecord;

  if (!existingRecord || now - existingRecord.firstFailureAt > windowMs) {
    record = { count: 1, firstFailureAt: now };
  } else {
    record = { ...existingRecord, count: existingRecord.count + 1 };
  }

  if (record.count >= maxFailedLoginAttempts) {
    if (
      !inMemoryLockouts.has(normalizedEmail) &&
      inMemoryLockouts.size >= MAX_IN_MEMORY_LOGIN_RECORDS
    ) {
      pruneExpiredLoginState(now, windowMs, true);
      enforceMapCapacity(inMemoryLockouts, MAX_IN_MEMORY_LOGIN_RECORDS);
    }
    inMemoryLockouts.set(normalizedEmail, now + lockoutDurationSeconds * 1000);
    inMemoryFailedLogins.delete(normalizedEmail);

    logger.warn('Auth login lockout triggered (in-memory)', {
      event: 'auth_lockout',
      email: redactEmail(normalizedEmail),
      ip,
      attempts: record.count,
      lockoutDurationSeconds,
    });

    // Audit log the lockout
    auditLockout(normalizedEmail, ip ? { ip, headers: {} } : undefined, {
      attempts: record.count,
      lockoutDuration: lockoutDurationSeconds,
    });
  } else {
    if (
      !inMemoryFailedLogins.has(normalizedEmail) &&
      inMemoryFailedLogins.size >= MAX_IN_MEMORY_LOGIN_RECORDS
    ) {
      pruneExpiredLoginState(now, windowMs, true);
      enforceMapCapacity(inMemoryFailedLogins, MAX_IN_MEMORY_LOGIN_RECORDS);
    }
    inMemoryFailedLogins.set(normalizedEmail, record);
  }
};

/**
 * Clear failure/lockout state after a successful login so that
 * occasional mistakes do not accumulate into a lockout.
 */
export const resetLoginFailures = async (email: string): Promise<void> => {
  if (!isLoginLockoutEnabled()) {
    return;
  }

  const normalizedEmail = normalizeEmailForLockout(email);
  const cache = getCacheService();

  if (cache) {
    await cache.del(CacheKeys.authLoginFailures(normalizedEmail));
    await cache.del(CacheKeys.authLoginLockout(normalizedEmail));
    return;
  }

  inMemoryFailedLogins.delete(normalizedEmail);
  inMemoryLockouts.delete(normalizedEmail);
};

export const __testResetLoginLockoutState = () => {
  inMemoryFailedLogins.clear();
  inMemoryLockouts.clear();
  lastLoginStatePruneAt = 0;
};

export const __testGetLoginStateSizes = () => ({
  failures: inMemoryFailedLogins.size,
  lockouts: inMemoryLockouts.size,
});
