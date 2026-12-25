import { randomUUID } from 'crypto';
import { Request, Response, NextFunction } from 'express';
import jwt, { SignOptions } from 'jsonwebtoken';
import type { UserRole } from '@prisma/client';
import { getDatabaseClient } from '../database/connection';
import { createError } from './errorHandler';
import { logger, getRequestContext } from '../utils/logger';
import { config } from '../config';

export interface AuthenticatedRequest extends Request {
  user?: {
    id: string;
    email: string;
    username: string;
    role: string;
  };
}

/**
 * Safely get the authenticated user ID from a request.
 * Throws 401 if user is not authenticated.
 */
export function getAuthUserId(req: AuthenticatedRequest): string {
  if (!req.user?.id) {
    throw createError('Authentication required', 401, 'NOT_AUTHENTICATED');
  }
  return req.user.id;
}

export interface VerifiedAccessToken {
  userId: string;
  email: string;
  /**
   * Per-user token version captured at the time the token was issued.
   * When absent, it is treated as version 0 for backwards compatibility.
   */
  tokenVersion?: number;
}

/**
 * JWT payload for access tokens.
 */
interface AccessTokenPayload {
  userId: string;
  email: string;
  tv?: number;
}

/**
 * JWT payload for refresh tokens.
 */
interface RefreshTokenPayload {
  userId: string;
  email: string;
  type: 'refresh';
  jti?: string;
  tv?: number;
}

/**
 * Update the AsyncLocalStorage context with user ID after authentication.
 * This allows all subsequent logs within the request to include the userId.
 */
const updateContextWithUserId = (userId: string): void => {
  const context = getRequestContext();
  if (context) {
    context.userId = userId;
  }
};

export const authenticate = async (
  req: AuthenticatedRequest,
  _res: Response,
  next: NextFunction
) => {
  try {
    const token = extractToken(req);

    if (!token) {
      throw createError('Authentication token required', 401, 'TOKEN_REQUIRED');
    }

    const decoded = verifyToken(token);
    const user = await validateUser(decoded.userId, decoded.tokenVersion);

    req.user = user;

    // Update the AsyncLocalStorage context with the user ID for log correlation
    updateContextWithUserId(user.id);

    logger.debug('User authenticated', {
      userId: user.id,
      username: user.username,
    });

    next();
  } catch (error) {
    next(error);
  }
};

export const optionalAuth = async (
  req: AuthenticatedRequest,
  _res: Response,
  next: NextFunction
) => {
  try {
    const token = extractToken(req);

    if (token) {
      const decoded = verifyToken(token);
      const user = await validateUser(decoded.userId, decoded.tokenVersion);
      req.user = user;

      // Update the AsyncLocalStorage context with the user ID for log correlation
      updateContextWithUserId(user.id);
    }

    next();
  } catch (error) {
    // For optional auth, we don't fail on invalid tokens
    logger.warn('Optional auth failed', {
      error: error instanceof Error ? error.message : String(error),
    });
    next();
  }
};

/** Role names are those of the database, so a misspelled one does not compile. */
export const authorize = (roles: readonly UserRole[]) => {
  return (req: AuthenticatedRequest, _res: Response, next: NextFunction) => {
    if (!req.user) {
      return next(createError('Authentication required', 401, 'AUTH_REQUIRED'));
    }

    if (!roles.some((role) => role === req.user?.role)) {
      return next(createError('Insufficient permissions', 403, 'INSUFFICIENT_PERMISSIONS'));
    }

    next();
  };
};

const extractToken = (req: Request): string | null => {
  // Check Authorization header (RFC 6750 scheme comparison is case-insensitive)
  const authHeader = req.headers?.authorization;
  if (typeof authHeader === 'string') {
    const match = /^bearer\s+(.+)$/i.exec(authHeader.trim());
    if (match) {
      const bearerToken = match[1].trim();
      if (bearerToken.length > 0) {
        return bearerToken;
      }
    }
  }

  // Check cookie
  const cookieToken = req.cookies?.token;
  if (typeof cookieToken === 'string') {
    const trimmedCookie = cookieToken.trim();
    if (trimmedCookie.length > 0) {
      return trimmedCookie;
    }
  }

  // Check query parameter (for WebSocket connections)
  const queryToken = req.query?.token;
  if (typeof queryToken === 'string') {
    const trimmedQuery = queryToken.trim();
    if (trimmedQuery.length > 0) {
      return trimmedQuery;
    }
  }

  return null;
};

const isNonEmptyString = (value: unknown): value is string =>
  typeof value === 'string' && value.trim().length > 0;

const isValidTokenVersion = (value: unknown): value is number =>
  typeof value === 'number' && Number.isInteger(value) && value >= 0;

export const getAccessTokenSecret = (): string => {
  return config.auth.jwtSecret;
};

const getRefreshTokenSecret = (): string => {
  return config.auth.jwtRefreshSecret;
};

/**
 * Verify an access token and extract the core identity claims.
 *
 * The payload includes an optional `tokenVersion` (tv) claim which is used
 * to enforce server-side revocation via the User.tokenVersion field.
 */
export const verifyToken = (token: string): VerifiedAccessToken => {
  try {
    const secret = getAccessTokenSecret();
    const rawDecoded = jwt.verify(token, secret, { algorithms: ['HS256'] });
    if (!rawDecoded || typeof rawDecoded !== 'object') {
      throw new Error('Invalid token payload');
    }
    const decoded = rawDecoded as Partial<AccessTokenPayload> & { type?: unknown };

    if (
      decoded.type === 'refresh' ||
      !isNonEmptyString(decoded.userId) ||
      !isNonEmptyString(decoded.email)
    ) {
      throw new Error('Invalid token payload');
    }

    if (decoded.tv !== undefined && !isValidTokenVersion(decoded.tv)) {
      throw new Error('Invalid token version claim');
    }

    const result: VerifiedAccessToken = {
      userId: decoded.userId,
      email: decoded.email,
    };

    if (decoded.tv !== undefined) {
      result.tokenVersion = decoded.tv;
    }

    return result;
  } catch (error) {
    if (error instanceof jwt.TokenExpiredError) {
      throw createError('Token has expired', 401, 'TOKEN_EXPIRED');
    } else if (error instanceof jwt.JsonWebTokenError) {
      throw createError('Invalid token', 401, 'INVALID_TOKEN');
    } else {
      throw createError('Token verification failed', 401, 'TOKEN_VERIFICATION_FAILED');
    }
  }
};

/**
 * Load and validate a user for an authenticated request.
 *
 * In addition to basic existence / isActive checks, this enforces that the
 * token's embedded tokenVersion (if present) matches the current value in
 * the database. Incrementing User.tokenVersion therefore revokes all
 * previously issued tokens for that user.
 */
export const validateUser = async (userId: string, tokenVersion?: number) => {
  const prisma = getDatabaseClient();
  if (!prisma) {
    throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
  }

  // Use a loosely-typed query here so that the code continues to compile
  // even if the generated Prisma client has not yet been regenerated with
  // the new `User.tokenVersion` field. At runtime, the field will be present
  // once migrations and `prisma generate` have been applied.

  const user = (await prisma.user.findUnique({
    where: { id: userId },
  })) as {
    id: string;
    email: string;
    username: string;
    role: string;
    isActive: boolean;
    deletedAt?: Date | string | null;
    tokenVersion?: number;
  } | null;

  if (!user) {
    throw createError('User not found', 401, 'USER_NOT_FOUND');
  }

  if (!user.isActive || user.deletedAt != null) {
    throw createError('Account is deactivated', 401, 'ACCOUNT_DEACTIVATED');
  }

  const currentVersion: number = typeof user.tokenVersion === 'number' ? user.tokenVersion : 0;
  const claimedVersion: number = typeof tokenVersion === 'number' ? tokenVersion : 0;

  if (claimedVersion !== currentVersion) {
    // Treat mismatched tokenVersion as a revoked / invalid token. We reuse the
    // existing INVALID_TOKEN code so that HTTP and WebSocket callers see a
    // consistent error surface.
    throw createError('Token has been revoked', 401, 'INVALID_TOKEN');
  }

  return {
    id: user.id,
    email: user.email,
    username: user.username,
    role: user.role,
  };
};

export const generateToken = (user: {
  id: string;
  email: string;
  tokenVersion?: number;
}): string => {
  const secret = getAccessTokenSecret();

  const payload: AccessTokenPayload = {
    userId: user.id,
    email: user.email,
  };

  // Embed the per-user token version so that server-side revocation can be
  // enforced on each authenticated request.
  if (typeof user.tokenVersion === 'number') {
    payload.tv = user.tokenVersion;
  }

  return jwt.sign(payload, secret, {
    expiresIn: config.auth.accessTokenExpiresIn,
    issuer: 'ringrift',
    audience: 'ringrift-users',
  } as SignOptions);
};

export const generateRefreshToken = (
  user: {
    id: string;
    email: string;
    tokenVersion?: number;
  },
  options?: {
    expiresIn?: SignOptions['expiresIn'];
  }
): string => {
  const secret = getRefreshTokenSecret();

  const payload: RefreshTokenPayload = {
    userId: user.id,
    email: user.email,
    type: 'refresh',
    jti: randomUUID(),
  };

  // Mirror the access-token tokenVersion claim on refresh tokens so that
  // rotation and revocation can be handled consistently.
  if (typeof user.tokenVersion === 'number') {
    payload.tv = user.tokenVersion;
  }

  return jwt.sign(payload, secret, {
    expiresIn: options?.expiresIn ?? config.auth.refreshTokenExpiresIn,
    issuer: 'ringrift',
    audience: 'ringrift-users',
  } as SignOptions);
};

export const verifyRefreshToken = (
  token: string
): { userId: string; email: string; tokenVersion?: number } => {
  try {
    const secret = getRefreshTokenSecret();

    const rawDecoded = jwt.verify(token, secret, { algorithms: ['HS256'] });
    if (!rawDecoded || typeof rawDecoded !== 'object') {
      throw new Error('Invalid refresh token payload');
    }
    const decoded = rawDecoded as Partial<RefreshTokenPayload>;

    if (
      !isNonEmptyString(decoded.userId) ||
      !isNonEmptyString(decoded.email) ||
      decoded.type !== 'refresh'
    ) {
      throw new Error('Invalid refresh token payload');
    }

    if (decoded.tv !== undefined && !isValidTokenVersion(decoded.tv)) {
      throw new Error('Invalid refresh token version claim');
    }

    const result: { userId: string; email: string; tokenVersion?: number } = {
      userId: decoded.userId,
      email: decoded.email,
    };

    if (decoded.tv !== undefined) {
      result.tokenVersion = decoded.tv;
    }

    return result;
  } catch (error) {
    if (error instanceof jwt.TokenExpiredError) {
      throw createError('Refresh token has expired', 401, 'REFRESH_TOKEN_EXPIRED');
    } else if (error instanceof jwt.JsonWebTokenError) {
      throw createError('Invalid refresh token', 401, 'INVALID_REFRESH_TOKEN');
    } else {
      throw createError(
        'Refresh token verification failed',
        401,
        'REFRESH_TOKEN_VERIFICATION_FAILED'
      );
    }
  }
};
