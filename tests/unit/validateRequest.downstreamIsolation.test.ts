import type { NextFunction, Request, Response } from 'express';
import { z } from 'zod';
import {
  getValidatedQuery,
  validateBody,
  validateParams,
  validateQuery,
} from '../../src/server/middleware/validateRequest';

describe('validateRequest downstream synchronous throw isolation', () => {
  it('does not catch synchronous downstream throws or call next twice in validateBody', () => {
    const middleware = validateBody(z.object({ name: z.string() }));
    const req = { body: { name: 'ok' } } as unknown as Request;
    const res = {} as Response;
    const downstreamError = new Error('downstream body handler boom');
    const next: NextFunction = jest.fn(() => {
      throw downstreamError;
    });

    expect(() => middleware(req, res, next)).toThrow(downstreamError);
    expect(next).toHaveBeenCalledTimes(1);
    expect(next).toHaveBeenCalledWith();
  });

  it('does not catch synchronous downstream throws or clear validated query in validateQuery', () => {
    const middleware = validateQuery(z.object({ limit: z.coerce.number().int().min(1) }));
    const req = { query: { limit: '10' } } as unknown as Request;
    const res = {} as Response;
    const downstreamError = new Error('downstream query handler boom');
    const next: NextFunction = jest.fn(() => {
      throw downstreamError;
    });

    expect(() => middleware(req, res, next)).toThrow(downstreamError);
    expect(next).toHaveBeenCalledTimes(1);
    expect(next).toHaveBeenCalledWith();
    expect(getValidatedQuery<{ limit: number }>(req)).toEqual({ limit: 10 });
  });

  it('does not catch synchronous downstream throws or call next twice in validateParams', () => {
    const middleware = validateParams(z.object({ id: z.string().min(1) }));
    const req = { params: { id: 'game-1' } } as unknown as Request;
    const res = {} as Response;
    const downstreamError = new Error('downstream params handler boom');
    const next: NextFunction = jest.fn(() => {
      throw downstreamError;
    });

    expect(() => middleware(req, res, next)).toThrow(downstreamError);
    expect(next).toHaveBeenCalledTimes(1);
    expect(next).toHaveBeenCalledWith();
  });
});
