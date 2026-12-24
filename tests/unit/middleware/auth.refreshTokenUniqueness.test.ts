import jwt from 'jsonwebtoken';
import { generateRefreshToken, verifyRefreshToken } from '../../../src/server/middleware/auth';

jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => null),
}));

jest.mock('../../../src/server/config', () => ({
  config: {
    auth: {
      jwtSecret: 'test-jwt-secret-at-least-32-characters',
      jwtRefreshSecret: 'test-refresh-secret-at-least-32-characters',
      accessTokenExpiresIn: '15m',
      refreshTokenExpiresIn: '7d',
    },
    isDevelopment: true,
    isProduction: false,
    isTest: true,
  },
}));

jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    debug: jest.fn(),
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
  },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req, meta) => meta),
}));

describe('generateRefreshToken same-second uniqueness regression (RR83-1)', () => {
  let dateNowSpy: jest.SpyInstance<number, []>;

  beforeEach(() => {
    // Freeze Date.now() to simulate two refresh token rotations within the same Unix second.
    dateNowSpy = jest.spyOn(Date, 'now').mockReturnValue(Date.UTC(2026, 0, 1, 12, 0, 0));
  });

  afterEach(() => {
    dateNowSpy.mockRestore();
  });

  it('produces distinct refresh JWTs with unique jti claims when called twice in the same second', () => {
    const user = { id: 'user-1', email: 'user1@example.com', tokenVersion: 0 };

    const token1 = generateRefreshToken(user);
    const token2 = generateRefreshToken(user);

    // Fails on unpatched origin/main (d375d1ffe), where both calls emit the exact same JWT
    // and collide on Prisma's @unique RefreshToken.token constraint during same-second rotation.
    expect(token1).not.toBe(token2);

    const decoded1 = jwt.decode(token1) as jwt.JwtPayload | null;
    const decoded2 = jwt.decode(token2) as jwt.JwtPayload | null;
    expect(typeof decoded1?.jti).toBe('string');
    expect(typeof decoded2?.jti).toBe('string');
    expect(decoded1?.jti).not.toBe(decoded2?.jti);

    // Both tokens must still verify cleanly with identical core identity claims.
    expect(verifyRefreshToken(token1)).toEqual({
      userId: 'user-1',
      email: 'user1@example.com',
      tokenVersion: 0,
    });
    expect(verifyRefreshToken(token2)).toEqual({
      userId: 'user-1',
      email: 'user1@example.com',
      tokenVersion: 0,
    });
  });
});
