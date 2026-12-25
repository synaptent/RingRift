import type { Response, NextFunction } from 'express';
import jwt from 'jsonwebtoken';

const mockUserFindUnique = jest.fn();
jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    user: {
      findUnique: mockUserFindUnique,
    },
  })),
}));

jest.mock('../../../src/server/config', () => ({
  config: {
    auth: {
      jwtSecret: 'test-access-secret-key-for-unit-tests',
      jwtRefreshSecret: 'test-refresh-secret-key-for-unit-tests',
      accessTokenExpiresIn: '15m',
      refreshTokenExpiresIn: '7d',
    },
  },
}));

jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    debug: jest.fn(),
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
  },
  getRequestContext: jest.fn(() => undefined),
}));

import {
  authenticate,
  generateRefreshToken,
  generateToken,
  validateUser,
  verifyRefreshToken,
  verifyToken,
  type AuthenticatedRequest,
} from '../../../src/server/middleware/auth';

const ACCESS_SECRET = 'test-access-secret-key-for-unit-tests';
const REFRESH_SECRET = 'test-refresh-secret-key-for-unit-tests';

describe('auth middleware soft-delete rejection and HS256 algorithm pinning', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('rejects soft-deleted users in validateUser even when isActive is still true', async () => {
    mockUserFindUnique.mockResolvedValueOnce({
      id: 'user-soft-deleted',
      email: 'deleted@example.com',
      username: 'deleteduser',
      role: 'USER',
      isActive: true,
      deletedAt: new Date('2026-12-01T00:00:00Z'),
      tokenVersion: 0,
    });

    await expect(validateUser('user-soft-deleted', 0)).rejects.toMatchObject({
      statusCode: 401,
      code: 'AUTH_ACCOUNT_DEACTIVATED',
    });
  });

  it('blocks authenticate middleware for soft-deleted accounts without setting req.user', async () => {
    const token = generateToken({
      id: 'user-soft-deleted',
      email: 'deleted@example.com',
      tokenVersion: 0,
    });
    mockUserFindUnique.mockResolvedValueOnce({
      id: 'user-soft-deleted',
      email: 'deleted@example.com',
      username: 'deleteduser',
      role: 'USER',
      isActive: true,
      deletedAt: new Date('2026-12-01T00:00:00Z'),
      tokenVersion: 0,
    });

    const req = {
      headers: { authorization: `Bearer ${token}` },
    } as unknown as AuthenticatedRequest;
    const res = {} as Response;
    const next = jest.fn() as jest.MockedFunction<NextFunction>;

    await authenticate(req, res, next);

    expect(req.user).toBeUndefined();
    expect(next).toHaveBeenCalledTimes(1);
    expect(next.mock.calls[0][0]).toMatchObject({
      statusCode: 401,
      code: 'AUTH_ACCOUNT_DEACTIVATED',
    });
  });

  it('rejects access tokens signed with non-HS256 algorithms while accepting HS256 tokens', () => {
    const valid = generateToken({ id: 'user-1', email: 'u1@example.com', tokenVersion: 0 });
    expect(verifyToken(valid)).toEqual({
      userId: 'user-1',
      email: 'u1@example.com',
      tokenVersion: 0,
    });

    const hs512Token = jwt.sign(
      { userId: 'user-1', email: 'u1@example.com', tv: 0 },
      ACCESS_SECRET,
      { algorithm: 'HS512', expiresIn: '15m', issuer: 'ringrift', audience: 'ringrift-users' }
    );
    expect(() => verifyToken(hs512Token)).toThrow(
      expect.objectContaining({
        statusCode: 401,
        code: 'AUTH_TOKEN_INVALID',
      })
    );
  });

  it('rejects refresh tokens signed with non-HS256 algorithms while accepting HS256 tokens', () => {
    const valid = generateRefreshToken({ id: 'user-1', email: 'u1@example.com', tokenVersion: 0 });
    expect(verifyRefreshToken(valid)).toEqual({
      userId: 'user-1',
      email: 'u1@example.com',
      tokenVersion: 0,
    });

    const hs512Refresh = jwt.sign(
      { userId: 'user-1', email: 'u1@example.com', type: 'refresh', tv: 0 },
      REFRESH_SECRET,
      { algorithm: 'HS512', expiresIn: '7d', issuer: 'ringrift', audience: 'ringrift-users' }
    );
    expect(() => verifyRefreshToken(hs512Refresh)).toThrow(
      expect.objectContaining({
        statusCode: 401,
        code: 'AUTH_REFRESH_TOKEN_INVALID',
      })
    );
  });
});
