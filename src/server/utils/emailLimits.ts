import crypto from 'crypto';
import { getRedisClient } from '../cache/redis';
import { logger } from './logger';

export interface EmailLimits {
  /** Emails per UTC day, all recipients together. */
  daily: number;
  /** Emails per UTC calendar month, all recipients together. */
  monthly: number;
  /** Emails per UTC day to any one address. */
  perRecipientDaily: number;
}

export type EmailLimitName = keyof EmailLimits;

const DAY_SECONDS = 24 * 60 * 60;

/** Used while Redis is unavailable, so the limits still hold within this process. */
const memoryCounts = new Map<string, { count: number; expiresAt: number }>();

function countInMemory(key: string, ttlSeconds: number, now: number): number {
  for (const [storedKey, entry] of memoryCounts) {
    if (entry.expiresAt <= now) memoryCounts.delete(storedKey);
  }
  const entry = memoryCounts.get(key) ?? { count: 0, expiresAt: now + ttlSeconds * 1000 };
  entry.count += 1;
  memoryCounts.set(key, entry);
  return entry.count;
}

async function countSend(key: string, ttlSeconds: number, now: number): Promise<number> {
  const redis = getRedisClient();
  if (redis) {
    try {
      const count = await redis.incr(key);
      if (count === 1) await redis.expire(key, ttlSeconds);
      return count;
    } catch (error) {
      logger.warn('Email limits: Redis unavailable, counting in memory', {
        errorType: error instanceof Error ? error.name : 'UnknownError',
      });
    }
  }
  return countInMemory(key, ttlSeconds, now);
}

/**
 * Count one email against the sending limits before it is sent.
 *
 * The provider's quota is shared by the whole site, so without this one busy
 * (or hostile) day would use it up and stop everybody's password resets.
 * Periods are UTC because that is when the provider resets its daily quota.
 * The recipient is checked first so that repeated requests for one address
 * cannot use up the shared allowance.
 *
 * @returns the limit that was reached, or null if the email may be sent
 */
export async function reserveEmailSend(
  recipient: string,
  limits: EmailLimits,
  now: Date = new Date()
): Promise<EmailLimitName | null> {
  const day = now.toISOString().slice(0, 10);
  const month = day.slice(0, 7);
  // Addresses are hashed so that they are not stored outside the database.
  const recipientHash = crypto
    .createHash('sha256')
    .update(recipient.trim().toLowerCase())
    .digest('hex');

  const checks: Array<[EmailLimitName, string, number]> = [
    ['perRecipientDaily', `email_sent:to:${recipientHash}:${day}`, 2 * DAY_SECONDS],
    ['daily', `email_sent:day:${day}`, 2 * DAY_SECONDS],
    ['monthly', `email_sent:month:${month}`, 32 * DAY_SECONDS],
  ];

  for (const [name, key, ttlSeconds] of checks) {
    if ((await countSend(key, ttlSeconds, now.getTime())) > limits[name]) return name;
  }
  return null;
}

export const __testResetEmailLimits = () => memoryCounts.clear();
