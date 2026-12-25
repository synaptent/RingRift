import type { NextFunction, Request, Response } from 'express';

const mockRecordHttpRequest = jest.fn();
jest.mock('../../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({
    recordHttpRequest: mockRecordHttpRequest,
  }),
}));

import {
  metricsMiddleware,
  safeMetricsMiddleware,
} from '../../../src/server/middleware/metricsMiddleware';

describe('metricsMiddleware Content-Length validation and safeMetricsMiddleware downstream error safety', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('ignores negative or malformed Content-Length headers instead of recording negative/partial request sizes', () => {
    for (const rawHeader of ['-50', '123abc', '  -1  ']) {
      mockRecordHttpRequest.mockClear();
      const req = {
        path: '/api/games',
        method: 'POST',
        headers: { 'content-length': rawHeader },
        body: undefined,
      } as unknown as Request;
      const res = {
        on: jest.fn(),
        statusCode: 200,
        write: jest.fn().mockReturnValue(true),
        end: jest.fn().mockReturnThis(),
      } as unknown as Response;
      const next: NextFunction = jest.fn();

      metricsMiddleware(req, res, next);
      (res.end as unknown as () => Response)();

      expect(mockRecordHttpRequest).toHaveBeenCalledTimes(1);
      expect(mockRecordHttpRequest.mock.calls[0][4]).toBeUndefined();
    }
  });

  it('does not swallow a synchronous downstream error or invoke next() twice in safeMetricsMiddleware', () => {
    const req = {
      path: '/api/games',
      method: 'GET',
      headers: {},
      body: undefined,
    } as unknown as Request;
    const res = {
      on: jest.fn(),
      statusCode: 200,
      write: jest.fn().mockReturnValue(true),
      end: jest.fn().mockReturnThis(),
    } as unknown as Response;
    const downstreamError = new Error('downstream route boom');
    const next = jest.fn(() => {
      throw downstreamError;
    });
    const consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation();

    try {
      expect(() => safeMetricsMiddleware(req, res, next as unknown as NextFunction)).toThrow(
        downstreamError
      );
      expect(next).toHaveBeenCalledTimes(1);
      expect(consoleErrorSpy).not.toHaveBeenCalled();
    } finally {
      consoleErrorSpy.mockRestore();
    }
  });
});
