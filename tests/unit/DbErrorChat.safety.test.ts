import { Request, Response, NextFunction } from 'express';

process.env.DATABASE_URL = 'postgresql://test:test@localhost:5432/test';

const mockLogger = {
  info: jest.fn(),
  warn: jest.fn(),
  error: jest.fn(),
  debug: jest.fn(),
};

jest.mock('../../src/server/utils/logger', () => ({
  logger: mockLogger,
  withRequestContext: jest.fn((_req: unknown, ctx: unknown) => ctx),
}));

jest.mock('../../src/server/config', () => ({
  config: {
    isDevelopment: false,
    isProduction: true,
  },
}));

const mockSentryCaptureException = jest.fn();
jest.mock('@sentry/node', () => ({
  captureException: (...args: unknown[]) => mockSentryCaptureException(...args),
}));

const mockPoolEnd = jest.fn().mockResolvedValue(undefined);
const mockPoolConstructor = jest.fn(() => ({ end: mockPoolEnd }));
jest.mock('pg', () => ({
  __esModule: true,
  default: { Pool: mockPoolConstructor },
}));

jest.mock('@prisma/adapter-pg', () => ({
  PrismaPg: jest.fn(() => ({})),
}));

const mockPrismaInstance = {
  $connect: jest.fn(),
  $disconnect: jest.fn(),
  $queryRaw: jest.fn(),
  $transaction: jest.fn(),
  $on: jest.fn(),
  chatMessage: {
    create: jest.fn(),
    findMany: jest.fn(),
    count: jest.fn(),
    deleteMany: jest.fn(),
  },
};

const mockPrismaConstructor = jest.fn(() => mockPrismaInstance);
jest.mock('@prisma/client', () => ({
  PrismaClient: mockPrismaConstructor,
}));

import {
  connectDatabase,
  disconnectDatabase,
  getDatabaseClient,
  withQueryTimeout,
  withQueryTimeoutStrict,
} from '../../src/server/database/connection';
import { errorHandler, notFoundHandler } from '../../src/server/middleware/errorHandler';
import { ApiError, ErrorCodes } from '../../src/server/errors';
import { ChatPersistenceService } from '../../src/server/services/ChatPersistenceService';

describe('database/connection safety regressions', () => {
  beforeEach(async () => {
    mockPrismaInstance.$disconnect.mockResolvedValue(undefined);
    mockPoolEnd.mockResolvedValue(undefined);
    await disconnectDatabase();
    jest.clearAllMocks();
    mockPrismaInstance.$connect.mockResolvedValue(undefined);
    mockPrismaInstance.$disconnect.mockResolvedValue(undefined);
    mockPoolEnd.mockResolvedValue(undefined);
  });

  it('clears cached prisma client and ends pg.Pool when $connect() fails so retry works', async () => {
    mockPrismaInstance.$connect
      .mockRejectedValueOnce(new Error('DB refused'))
      .mockResolvedValueOnce(undefined);

    await expect(connectDatabase()).rejects.toThrow('DB refused');
    expect(getDatabaseClient()).toBeNull();
    expect(mockPoolEnd).toHaveBeenCalledTimes(1);

    const client = await connectDatabase();
    expect(client).toBe(mockPrismaInstance);
    expect(mockPrismaInstance.$connect).toHaveBeenCalledTimes(2);
  });

  it('closes pg.Pool on disconnectDatabase() and still clears singleton if $disconnect() throws', async () => {
    await connectDatabase();
    mockPrismaInstance.$disconnect.mockRejectedValueOnce(new Error('disconnect timeout'));

    await expect(disconnectDatabase()).rejects.toThrow('disconnect timeout');
    expect(getDatabaseClient()).toBeNull();
    expect(mockPoolEnd).toHaveBeenCalledTimes(1);
  });

  it('coalesces concurrent connectDatabase() calls and waits for $connect() before resolving', async () => {
    let resolveConnect: (() => void) | undefined;
    let p2SettledEarly = false;
    mockPrismaInstance.$connect.mockImplementationOnce(
      () =>
        new Promise<void>((resolve) => {
          resolveConnect = resolve;
        })
    );

    const p1 = connectDatabase();
    const p2 = connectDatabase().then((c) => {
      p2SettledEarly = true;
      return c;
    });
    await Promise.resolve();
    expect(p2SettledEarly).toBe(false);
    expect(getDatabaseClient()).toBeNull();
    resolveConnect?.();

    const [c1, c2] = await Promise.all([p1, p2]);
    expect(c1).toBe(c2);
    expect(mockPoolConstructor).toHaveBeenCalledTimes(1);
    expect(mockPrismaConstructor).toHaveBeenCalledTimes(1);
  });

  it('guards non-positive or NaN timeoutMs in withQueryTimeout and withQueryTimeoutStrict', async () => {
    jest.useFakeTimers();
    try {
      let resolveSlow: ((v: string) => void) | undefined;
      const slow = new Promise<string>((resolve) => {
        resolveSlow = resolve;
      });
      const p1 = withQueryTimeout(slow, Number.NaN);
      jest.advanceTimersByTime(100);
      resolveSlow?.('ok');
      await expect(p1).resolves.toBe('ok');

      let resolveSlow2: ((v: string) => void) | undefined;
      const slow2 = new Promise<string>((resolve) => {
        resolveSlow2 = resolve;
      });
      const p2 = withQueryTimeoutStrict(slow2, -50);
      jest.advanceTimersByTime(100);
      resolveSlow2?.('ok2');
      await expect(p2).resolves.toEqual({ success: true, data: 'ok2' });
    } finally {
      jest.useRealTimers();
    }
  });
});

describe('middleware/errorHandler safety regressions', () => {
  let mockReq: Partial<Request & { requestId?: string }>;
  let mockRes: Partial<Response>;
  let mockNext: jest.Mock;
  let statusCode: number;
  let jsonBody: unknown;

  beforeEach(() => {
    jest.clearAllMocks();
    statusCode = 0;
    jsonBody = null;
    mockReq = {
      url: '/api/games/invite/SECRET99',
      originalUrl: '/api/games/invite/SECRET99/unknown',
      method: 'GET',
      ip: '127.0.0.1',
      requestId: 'req-123',
      get: jest.fn().mockReturnValue('jest'),
    };
    mockRes = {
      headersSent: false,
      status: jest.fn((code: number) => {
        statusCode = code;
        return mockRes as Response;
      }),
      json: jest.fn((body: unknown) => {
        jsonBody = body;
        return mockRes as Response;
      }),
    };
    mockNext = jest.fn();
  });

  it('handles non-Error / null thrown values without crashing with TypeError', () => {
    errorHandler(null as unknown as Error, mockReq as Request, mockRes as Response, mockNext);

    expect(statusCode).toBe(500);
    expect(jsonBody).toMatchObject({
      success: false,
      error: expect.objectContaining({ code: ErrorCodes.SERVER_INTERNAL_ERROR }),
    });
  });

  it('maps MongoError code 11000 to RESOURCE_ALREADY_EXISTS instead of SERVER_INTERNAL_ERROR', () => {
    const err = Object.assign(new Error('duplicate key'), {
      name: 'MongoError',
      code: 11000,
    });

    errorHandler(err, mockReq as Request, mockRes as Response, mockNext);

    expect(statusCode).toBe(409);
    expect(jsonBody).toMatchObject({
      success: false,
      error: expect.objectContaining({ code: ErrorCodes.RESOURCE_ALREADY_EXISTS }),
    });
  });

  it('sanitizes out-of-range legacy statusCode values instead of crashing res.status()', () => {
    const err = Object.assign(new Error('weird error'), { statusCode: 999 });

    errorHandler(err, mockReq as Request, mockRes as Response, mockNext);

    expect(statusCode).toBe(500);
    expect(jsonBody).toMatchObject({ success: false });
  });

  it('delegates to next(error) when headersSent is already true instead of sending twice', () => {
    mockRes.headersSent = true;
    const err = new Error('late stream error');

    errorHandler(err, mockReq as Request, mockRes as Response, mockNext);

    expect(mockNext).toHaveBeenCalledWith(err);
    expect(mockRes.status).not.toHaveBeenCalled();
  });

  it('still sends standardized 500 response if Sentry.captureException throws', () => {
    mockSentryCaptureException.mockImplementationOnce(() => {
      throw new Error('sentry transport failed');
    });

    errorHandler(
      new ApiError({ code: ErrorCodes.SERVER_INTERNAL_ERROR, message: 'boom' }),
      mockReq as Request,
      mockRes as Response,
      mockNext
    );

    expect(statusCode).toBe(500);
    expect(jsonBody).toMatchObject({
      success: false,
      error: expect.objectContaining({ code: ErrorCodes.SERVER_INTERNAL_ERROR }),
    });
  });

  it('redacts invite codes in notFoundHandler error message', () => {
    notFoundHandler(mockReq as Request, mockRes as Response, mockNext as NextFunction);

    expect(mockNext).toHaveBeenCalledTimes(1);
    const passed = mockNext.mock.calls[0][0] as ApiError;
    expect(passed.message).not.toContain('SECRET99');
  });
});

describe('services/ChatPersistenceService safety regressions', () => {
  let service: ChatPersistenceService;

  beforeEach(async () => {
    jest.clearAllMocks();
    mockPrismaInstance.$connect.mockResolvedValue(undefined);
    await connectDatabase();
    service = new ChatPersistenceService();
  });

  it('rejects Invalid Date in getMessagesSince() before querying Prisma', async () => {
    await expect(service.getMessagesSince('game-1', new Date('not-a-date'))).rejects.toThrow(
      'Invalid afterDate'
    );
    expect(mockPrismaInstance.chatMessage.findMany).not.toHaveBeenCalled();
  });

  it('handles missing user relation in toDTO() without crashing with TypeError', async () => {
    mockPrismaInstance.chatMessage.findMany.mockResolvedValueOnce([
      {
        id: 'msg-1',
        gameId: 'game-1',
        userId: 'deleted-user',
        message: 'hello',
        createdAt: new Date('2026-12-22T01:00:00Z'),
        user: null,
      },
    ]);

    const messages = await service.getMessagesForGame('game-1');
    expect(messages).toHaveLength(1);
    expect(messages[0].username).toBe('Unknown');
  });
});
