import type { Request, Response, NextFunction } from 'express';
import { notFoundHandler } from '../../../src/server/middleware/errorHandler';
import { ApiError } from '../../../src/server/errors';

describe('notFoundHandler query string and invite redaction', () => {
  it('strips query strings and redacts invite/join codes in 404 error messages', () => {
    const next = jest.fn() as unknown as NextFunction;
    const req = {
      originalUrl: '/api/missing/invite/SECRET_INVITE_99?token=jwt-secret-123&apiKey=sk-abc',
    } as unknown as Request;

    notFoundHandler(req, {} as Response, next);

    expect(next).toHaveBeenCalledTimes(1);
    const err = (next as unknown as jest.Mock).mock.calls[0][0];
    expect(err).toBeInstanceOf(ApiError);
    expect(err.message).toBe('Route /api/missing/invite/:code not found');
    expect(err.message).not.toContain('jwt-secret-123');
    expect(err.message).not.toContain('sk-abc');
    expect(err.message).not.toContain('SECRET_INVITE_99');
  });

  it('strips query strings on ordinary missing paths', () => {
    const next = jest.fn() as unknown as NextFunction;
    const req = {
      originalUrl: '/api/v1/unknown?resetToken=top-secret',
    } as unknown as Request;

    notFoundHandler(req, {} as Response, next);

    const err = (next as unknown as jest.Mock).mock.calls[0][0];
    expect(err.message).toBe('Route /api/v1/unknown not found');
    expect(err.message).not.toContain('top-secret');
  });
});
