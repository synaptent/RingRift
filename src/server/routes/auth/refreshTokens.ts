/** Lifetime, cookie options, family and stored form of refresh tokens. */

import crypto from 'crypto';
import { config } from '../../config';

/**
 * Refresh token expiry in milliseconds (7 days).
 * This is used consistently across all token creation points.
 */
export const REFRESH_TOKEN_EXPIRY_MS = 7 * 24 * 60 * 60 * 1000;

/**
 * Extended refresh token expiry in milliseconds (30 days).
 * Used when the user selects "Remember me" during login.
 */
export const REMEMBER_ME_EXPIRY_MS = 30 * 24 * 60 * 60 * 1000;

/**
 * Cookie options for secure refresh token handling.
 * In production: httpOnly, secure (HTTPS only), sameSite=strict
 * In development: httpOnly, sameSite=lax (allows localhost testing)
 *
 * @param expiryMs - Custom expiry in milliseconds (defaults to REFRESH_TOKEN_EXPIRY_MS)
 */
export const getRefreshTokenCookieOptions = (
  expiryMs: number = REFRESH_TOKEN_EXPIRY_MS
): {
  httpOnly: boolean;
  secure: boolean;
  sameSite: 'strict' | 'lax' | 'none';
  maxAge: number;
  path: string;
} => ({
  httpOnly: true,
  secure: config.isProduction,
  sameSite: config.isProduction ? 'strict' : 'lax',
  maxAge: expiryMs,
  path: '/api/auth', // Only send cookie to auth endpoints
});

export const getClearRefreshTokenCookieOptions = (): {
  httpOnly: boolean;
  secure: boolean;
  sameSite: 'strict' | 'lax' | 'none';
  path: string;
} => ({
  httpOnly: true,
  secure: config.isProduction,
  sameSite: config.isProduction ? 'strict' : 'lax',
  path: '/api/auth',
});

export const parseTimestampMs = (value: unknown): number => {
  if (value instanceof Date) {
    return value.getTime();
  }
  if (typeof value === 'number') {
    return value;
  }
  if (typeof value === 'string') {
    return Date.parse(value);
  }
  return Number.NaN;
};

export const formatTimestampIso = (value: unknown): string => {
  const ms = parseTimestampMs(value);
  return Number.isFinite(ms) ? new Date(ms).toISOString() : String(value);
};

/**
 * Generate a new token family ID for tracking refresh token chains.
 * Each login creates a new family; rotated tokens inherit the family.
 */
export const generateFamilyId = (): string => crypto.randomUUID();

/**
 * Hash raw refresh tokens before persisting them, so that a database leak
 * does not expose long-lived bearer tokens directly. The JWT itself is still
 * returned to the client; only the hash is stored server-side.
 */
export const hashRefreshToken = (token: string): string =>
  crypto.createHash('sha256').update(token).digest('hex');
