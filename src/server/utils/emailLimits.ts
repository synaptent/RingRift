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

export type EmailKind = 'verification' | 'passwordReset';

/**
 * Share of the daily and monthly limits open to confirmation emails. The rest is
 * kept for password resets, so that a flood of sign-ups cannot block them.
 */
const VERIFICATION_SHARE = 2 / 3;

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
      try {
        if (count === 1) {
          await redis.expire(key, ttlSeconds);
        } else if (typeof redis.ttl === 'function') {
          const remainingTtl = await redis.ttl(key);
          if (remainingTtl < 0) {
            await redis.expire(key, ttlSeconds);
          }
        }
      } catch (ttlError) {
        logger.warn('Failed to ensure Redis TTL for email limit key', {
          error: ttlError instanceof Error ? ttlError.message : String(ttlError),
        });
      }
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
 * Anyone can request a password reset for any address, so the per-address limit
 * must not lock its owner out. Past it, one reset an hour still goes through:
 * reset links work for an hour, so the owner always has a working one or can get
 * one. This is counted here and not read from the account, because an account
 * holder can clear their token by changing their address.
 *
 * @returns the limit that was reached, or null if the email may be sent
 */
export async function reserveEmailSend(
  email: { to: string; kind: EmailKind },
  limits: EmailLimits,
  now: Date = new Date()
): Promise<string | null> {
  const day = now.toISOString().slice(0, 10);
  const month = day.slice(0, 7);
  // Addresses are hashed so that they are not stored outside the database.
  const recipientHash = crypto
    .createHash('sha256')
    .update(email.to.trim().toLowerCase())
    .digest('hex');

  const recipientKey = `email_sent:to:${recipientHash}:${day}`;
  if ((await countSend(recipientKey, 2 * DAY_SECONDS, now.getTime())) > limits.perRecipientDaily) {
    const hour = now.toISOString().slice(0, 13);
    const extraKey = `email_sent:extra:${recipientHash}:${hour}`;
    if (
      email.kind !== 'passwordReset' ||
      (await countSend(extraKey, 2 * 60 * 60, now.getTime())) > 1
    ) {
      return 'perRecipientDaily';
    }
  }

  const checks: Array<[name: string, key: string, ttlSeconds: number, limit: number]> = [];
  if (email.kind === 'verification') {
    checks.push(
      [
        'verificationDaily',
        `email_sent:verification:day:${day}`,
        2 * DAY_SECONDS,
        Math.ceil(limits.daily * VERIFICATION_SHARE),
      ],
      [
        'verificationMonthly',
        `email_sent:verification:month:${month}`,
        32 * DAY_SECONDS,
        Math.ceil(limits.monthly * VERIFICATION_SHARE),
      ]
    );
  }
  checks.push(
    ['daily', `email_sent:day:${day}`, 2 * DAY_SECONDS, limits.daily],
    ['monthly', `email_sent:month:${month}`, 32 * DAY_SECONDS, limits.monthly]
  );

  for (const [name, key, ttlSeconds, limit] of checks) {
    if ((await countSend(key, ttlSeconds, now.getTime())) > limit) return name;
  }
  return null;
}

export const __testResetEmailLimits = () => memoryCounts.clear();
