import type { NextFunction, Request, Response } from 'express';
import * as Sentry from '@sentry/node';
import { logger } from '../../../src/server/utils/logger';
import { errorHandler } from '../../../src/server/middleware/errorHandler';

jest.mock('@sentry/node', () => ({
  captureException: jest.fn(),
}));

describe('errorHandler query-string secret redaction in logs and Sentry tags', () => {
  afterEach(() => {
    jest.restoreAllMocks();
    (Sentry.captureException as jest.Mock).mockClear();
  });

  it('strips query-string tokens from logged URLs and Sentry tags on 500 errors', () => {
    const errorSpy = jest.spyOn(logger, 'error').mockImplementation(() => logger);
    const sentrySpy = Sentry.captureException as jest.Mock;
    const secret = 'reset_secret_token_0123456789abcdef';

    const req = {
      url: `/api/auth/reset-password?token=${secret}&redirect=/lobby`,
      method: 'POST',
      ip: '127.0.0.1',
      requestId: 'req-1',
      get: jest.fn().mockReturnValue('jest-agent'),
    } as unknown as Request;

    const res = {
      headersSent: false,
      status: jest.fn().mockReturnThis(),
      json: jest.fn().mockReturnThis(),
    } as unknown as Response;

    const next: NextFunction = jest.fn();
    errorHandler(new Error('unexpected db error'), req, res, next);

    expect(errorSpy).toHaveBeenCalled();
    const loggedMeta = errorSpy.mock.calls[0][1] as { url?: string };
    expect(loggedMeta.url).toBe('/api/auth/reset-password');
    expect(JSON.stringify(loggedMeta)).not.toContain(secret);

    expect(sentrySpy).toHaveBeenCalled();
    const sentryContext = sentrySpy.mock.calls[0][1] as { tags?: { url?: string } };
    expect(sentryContext.tags?.url).toBe('/api/auth/reset-password');
    expect(JSON.stringify(sentryContext)).not.toContain(secret);
  });

  it('strips query-string tokens when headersSent is already true', () => {
    const errorSpy = jest.spyOn(logger, 'error').mockImplementation(() => logger);
    const secret = 'verify_secret_token_fedcba9876543210';

    const req = {
      url: `/api/auth/verify-email?token=${secret}`,
      method: 'GET',
      ip: '127.0.0.1',
      requestId: 'req-2',
      get: jest.fn().mockReturnValue('jest-agent'),
    } as unknown as Request;

    const res = {
      headersSent: true,
    } as unknown as Response;

    const next: NextFunction = jest.fn();
    errorHandler(new Error('late stream error'), req, res, next);

    expect(errorSpy).toHaveBeenCalled();
    const loggedMeta = errorSpy.mock.calls[0][1] as { url?: string };
    expect(loggedMeta.url).toBe('/api/auth/verify-email');
    expect(JSON.stringify(loggedMeta)).not.toContain(secret);
    expect(next).toHaveBeenCalledTimes(1);
  });
});
