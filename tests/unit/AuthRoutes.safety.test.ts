import request from 'supertest';
import crypto from 'crypto';
import { mockDb, prismaStub, resetPrismaMockDb } from '../utils/prismaTestUtils';

const mockSendPasswordResetEmail = jest.fn(async () => true);
const mockSendVerificationEmail = jest.fn(async () => true);

jest.mock('../../src/server/utils/email', () => ({
  sendVerificationEmail: (...args: unknown[]) => mockSendVerificationEmail(...args),
  sendPasswordResetEmail: (...args: unknown[]) => mockSendPasswordResetEmail(...args),
}));

jest.mock('../../src/server/utils/logger', () => {
  const logger = {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  };
  const withRequestContext = (_req: unknown, meta: Record<string, unknown> = {}) => meta;
  const httpLogger = {
    info: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.info(message, withRequestContext(req, meta)),
    warn: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.warn(message, withRequestContext(req, meta)),
    error: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.error(message, withRequestContext(req, meta)),
    debug: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.debug(message, withRequestContext(req, meta)),
  };
  return {
    logger,
    httpLogger,
    withRequestContext,
    redactEmail: (email: string | null | undefined) => email ?? undefined,
    maskSensitiveData: (obj: unknown) => obj,
    maskHeaders: (headers: Record<string, string | string[] | undefined>) => headers,
    stream: { write: jest.fn() },
  };
});

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  authRegisterRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  authPasswordResetRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  rateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
}));

const mockPrismaStub = prismaStub;

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockPrismaStub,
}));

jest.mock('../../src/server/middleware/auth', () => {
  const actual = jest.requireActual('../../src/server/middleware/auth');
  return {
    ...actual,
    generateToken: jest.fn(() => 'ACCESS_TOKEN'),
    generateRefreshToken: jest.fn(() => 'REFRESH_TOKEN'),
    verifyRefreshToken: jest.fn(() => ({
      userId: 'user-1',
      email: 'user1@example.com',
      tokenVersion: 0,
    })),
    authenticate: jest.fn((req: { user?: unknown }, _res: unknown, next: () => void) => {
      req.user = {
        id: 'auth-user-1',
        email: 'auth@example.com',
        username: 'auth-user',
        role: 'USER',
      };
      next();
    }),
  };
});

jest.mock('bcryptjs', () => ({
  hash: jest.fn(async (password: string) => `hashed:${password}`),
  compare: jest.fn(async (password: string, hashed: string) => hashed === `hashed:${password}`),
}));

import express from 'express';
import authRoutes, { __testResetLoginLockoutState } from '../../src/server/routes/auth';
import { errorHandler } from '../../src/server/middleware/errorHandler';
import { config } from '../../src/server/config';
import { logger } from '../../src/server/utils/logger';

const createTestApp = () => {
  const app = express();
  app.use(express.json());
  app.use('/api/auth', authRoutes);
  app.use(errorHandler);
  return app;
};

describe('Auth HTTP routes safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    resetPrismaMockDb();
    __testResetLoginLockoutState();
    mockSendPasswordResetEmail.mockResolvedValue(true);
  });

  it('clears login lockout and refreshToken cookie after /reset-password so a locked-out user can log in immediately', async () => {
    const email = 'locked@example.com';
    const resetToken = 'valid-reset-token-123';
    mockDb.users.push({
      id: 'user-locked',
      email,
      username: 'lockeduser',
      passwordHash: 'hashed:OldPassword123',
      role: 'USER',
      isActive: true,
      emailVerified: true,
      createdAt: new Date(),
      tokenVersion: 0,
      passwordResetToken: resetToken,
      passwordResetExpires: new Date(Date.now() + 60 * 60 * 1000),
    });

    const app = createTestApp();
    for (let i = 0; i < config.auth.maxFailedLoginAttempts; i++) {
      await request(app)
        .post('/api/auth/login')
        .send({ email, password: 'WrongPassword123' })
        .expect(401);
    }

    // Confirm locked out before password reset
    await request(app)
      .post('/api/auth/login')
      .send({ email, password: 'OldPassword123' })
      .expect(429);

    // Complete password reset
    const resetRes = await request(app)
      .post('/api/auth/reset-password')
      .send({ token: resetToken, newPassword: 'NewPassword123' })
      .expect(200);

    const setCookie = resetRes.headers['set-cookie'];
    expect(setCookie).toBeDefined();
    expect(Array.isArray(setCookie) ? setCookie.join(';') : setCookie).toContain('refreshToken=;');

    // User should now be able to log in with the new password immediately
    await request(app)
      .post('/api/auth/login')
      .send({ email, password: 'NewPassword123' })
      .expect(200);
  });

  it('clears refreshToken cookie on /logout-all', async () => {
    mockDb.users.push({
      id: 'auth-user-1',
      email: 'auth@example.com',
      username: 'auth-user',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      isActive: true,
      emailVerified: true,
      createdAt: new Date(),
      tokenVersion: 0,
    });

    const res = await request(createTestApp()).post('/api/auth/logout-all').send({}).expect(200);
    const setCookie = res.headers['set-cookie'];
    expect(setCookie).toBeDefined();
    expect(Array.isArray(setCookie) ? setCookie.join(';') : setCookie).toContain('refreshToken=;');
  });

  it('handles non-Date revokedAt and clears refreshToken cookie on refresh token reuse detection', async () => {
    const hash = (t: string) => crypto.createHash('sha256').update(t).digest('hex');
    mockDb.users.push({
      id: 'user-1',
      email: 'user1@example.com',
      username: 'user1',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      isActive: true,
      emailVerified: true,
      createdAt: new Date(),
      tokenVersion: 0,
    });
    mockDb.refreshTokens.push({
      id: 'rt-revoked-str',
      token: hash('REUSED_TOKEN'),
      userId: 'user-1',
      familyId: 'fam-1',
      // Serialized ISO string instead of Date instance
      revokedAt: '2025-01-01T00:00:00.000Z',
      expiresAt: new Date(Date.now() + 60 * 60 * 1000),
      user: {
        id: 'user-1',
        email: 'user1@example.com',
        username: 'user1',
        role: 'USER',
        isActive: true,
      },
    });

    const res = await request(createTestApp())
      .post('/api/auth/refresh')
      .send({ refreshToken: 'REUSED_TOKEN' })
      .expect(401);

    expect(res.body.error.code).toBe('AUTH_REFRESH_TOKEN_REUSED');
    const setCookie = res.headers['set-cookie'];
    expect(setCookie).toBeDefined();
    expect(Array.isArray(setCookie) ? setCookie.join(';') : setCookie).toContain('refreshToken=;');
  });

  it('rejects expired refresh token even when expiresAt is an ISO string', async () => {
    const hash = (t: string) => crypto.createHash('sha256').update(t).digest('hex');
    mockDb.users.push({
      id: 'user-1',
      email: 'user1@example.com',
      username: 'user1',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      isActive: true,
      emailVerified: true,
      createdAt: new Date(),
      tokenVersion: 0,
    });
    mockDb.refreshTokens.push({
      id: 'rt-expired-str',
      token: hash('EXPIRED_STR_TOKEN'),
      userId: 'user-1',
      familyId: 'fam-2',
      revokedAt: null,
      expiresAt: '2020-01-01T00:00:00.000Z',
      user: {
        id: 'user-1',
        email: 'user1@example.com',
        username: 'user1',
        role: 'USER',
        isActive: true,
      },
    });

    const res = await request(createTestApp())
      .post('/api/auth/refresh')
      .send({ refreshToken: 'EXPIRED_STR_TOKEN' })
      .expect(401);

    expect(res.body.error.code).toBe('AUTH_REFRESH_TOKEN_EXPIRED');
  });

  it('returns USERNAME_EXISTS on P2002 race targeting username in /register', async () => {
    const p2002 = Object.assign(new Error('Unique constraint failed'), {
      code: 'P2002',
      meta: { target: ['username'] },
    });
    (prismaStub.user.create as jest.Mock).mockRejectedValueOnce(p2002);

    const res = await request(createTestApp())
      .post('/api/auth/register')
      .send({
        email: 'fresh@example.com',
        username: 'taken_race',
        password: 'Secret123',
        confirmPassword: 'Secret123',
      })
      .expect(409);

    expect(res.body.error.code).toBe('RESOURCE_USERNAME_EXISTS');
  });

  it('ignores non-string refreshToken body on /logout without hashing error warning', async () => {
    const res = await request(createTestApp())
      .post('/api/auth/logout')
      .send({ refreshToken: 12345 })
      .expect(200);

    expect(res.body.success).toBe(true);
    expect(logger.warn).not.toHaveBeenCalledWith(
      'Failed to revoke refresh token on logout',
      expect.anything()
    );
  });

  describe('email delivery', () => {
    const REPLY = {
      success: true,
      message: 'If an account exists with this email, a password reset link has been sent.',
    };
    const flush = () => new Promise((resolve) => setImmediate(resolve));
    const addUser = (extra: Record<string, unknown> = {}) =>
      mockDb.users.push({
        id: 'user-mail',
        email: 'known@example.com',
        username: 'knownuser',
        passwordHash: 'hashed:Secret123',
        role: 'USER',
        isActive: true,
        emailVerified: false,
        createdAt: new Date(),
        ...extra,
      });
    const stored = () => mockDb.users.find((u) => u.id === 'user-mail');
    const forgot = (email: string) =>
      request(createTestApp()).post('/api/auth/forgot-password').send({ email });

    it.each([
      ['sent', async () => true],
      ['refused', async () => false],
      [
        'failing',
        async () => {
          throw new Error('provider down');
        },
      ],
      ['never answered', () => new Promise<boolean>(() => {})],
    ])('/forgot-password answers the same as for an unknown address when %s', async (_n, send) => {
      addUser();
      mockSendPasswordResetEmail.mockImplementationOnce(send);

      const known = await forgot('known@example.com');
      const unknown = await forgot('unknown@example.com');

      expect(known.status).toBe(200);
      expect(unknown.status).toBe(200);
      expect(known.body).toEqual(REPLY);
      expect(unknown.body).toEqual(REPLY);
      expect(mockSendPasswordResetEmail).toHaveBeenCalledTimes(1);
    });

    it('stores the emailed reset token', async () => {
      addUser();
      await forgot('known@example.com');
      await flush();
      expect(mockSendPasswordResetEmail).toHaveBeenCalledWith(
        'known@example.com',
        stored()?.passwordResetToken,
        { earlierLinkWorks: false }
      );
      expect(stored()?.passwordResetToken).toMatch(/^[0-9a-f]{64}$/);
    });

    it('drops the reset token when the email is not sent, keeping an earlier link working', async () => {
      addUser();
      mockSendPasswordResetEmail.mockResolvedValueOnce(false);
      await forgot('known@example.com');
      await flush();
      expect(stored()?.passwordResetToken).toBeNull();
      expect(stored()?.passwordResetExpires).toBeNull();

      const expires = new Date(Date.now() + 1000 * 60);
      Object.assign(stored()!, { passwordResetToken: 'earlier', passwordResetExpires: expires });
      mockSendPasswordResetEmail.mockResolvedValueOnce(false);
      await forgot('known@example.com');
      await flush();
      expect(stored()?.passwordResetToken).toBe('earlier');
      expect(stored()?.passwordResetExpires).toBe(expires);
    });

    it('does not bring back a link when the token changed while sending failed', async () => {
      addUser({
        passwordResetToken: 'earlier',
        passwordResetExpires: new Date(Date.now() + 60_000),
      });
      mockSendPasswordResetEmail.mockImplementationOnce(async () => {
        // A reset completes meanwhile and clears the token
        Object.assign(stored()!, { passwordResetToken: null, passwordResetExpires: null });
        return false;
      });
      await forgot('known@example.com');
      await flush();
      expect(mockSendPasswordResetEmail).toHaveBeenLastCalledWith(
        'known@example.com',
        expect.any(String),
        { earlierLinkWorks: true }
      );
      expect(stored()?.passwordResetToken).toBeNull();
    });

    it('refuses a reset whose token was cleared after it was looked up', async () => {
      addUser({
        passwordResetToken: 'old-address-token',
        passwordResetExpires: new Date(Date.now() + 60_000),
      });
      prismaStub.user.findFirst.mockImplementationOnce(async () => {
        const found = { ...stored()! };
        Object.assign(stored()!, { email: 'changed@example.com', passwordResetToken: null });
        return found;
      });
      await request(createTestApp())
        .post('/api/auth/reset-password')
        .send({ token: 'old-address-token', newPassword: 'NewPassword123' })
        .expect(400);
      expect(stored()?.emailVerified).toBe(false);
      expect(stored()?.passwordHash).toBe('hashed:Secret123');
    });

    it('lets an unverified account log in, and verifies it by password reset', async () => {
      addUser({
        passwordResetToken: 'emailed-token',
        passwordResetExpires: new Date(Date.now() + 60_000),
      });
      const app = createTestApp();
      await request(app)
        .post('/api/auth/login')
        .send({ email: 'known@example.com', password: 'Secret123' })
        .expect(200);
      await request(app)
        .post('/api/auth/reset-password')
        .send({ token: 'emailed-token', newPassword: 'NewPassword123' })
        .expect(200);
      expect(stored()?.emailVerified).toBe(true);
    });

    const register = () =>
      request(createTestApp()).post('/api/auth/register').send({
        email: 'new@example.com',
        username: 'newuser',
        password: 'Secret123',
        confirmPassword: 'Secret123',
      });
    const registered = () => mockDb.users.find((u) => u.email === 'new@example.com');

    it('records when the confirmation email was sent', async () => {
      await register().expect(201);
      await flush();
      expect(registered()?.verificationEmailSentAt).toBeInstanceOf(Date);
    });

    it.each([
      ['refused', async () => false],
      [
        'failing',
        async () => {
          throw new Error('provider down');
        },
      ],
      ['never answered', () => new Promise<boolean>(() => {})],
    ])('registers without marking the email as sent when sending is %s', async (_n, send) => {
      mockSendVerificationEmail.mockImplementationOnce(send);
      await register().expect(201);
      await flush();
      expect(registered()).toBeDefined();
      expect(registered()?.verificationEmailSentAt).toBeUndefined();
    });
  });
});
