import type { Response } from 'express';
import { requestContext, type RequestWithId } from '../../../src/server/middleware/requestContext';
import { getRequestContext } from '../../../src/server/utils/logger';

describe('requestContext invite/join path redaction', () => {
  it('redacts private /invite/:code and /join/:code tokens in AsyncLocalStorage context path', () => {
    for (const [rawPath, expectedPath] of [
      ['/api/games/invite/SECRET_INVITE_42', '/api/games/invite/:code'],
      ['/join/PRIVATE_ROOM_99', '/join/:code'],
    ] as const) {
      let observedPath: string | undefined;
      const req = {
        method: 'GET',
        path: rawPath,
        header: () => undefined,
      } as unknown as RequestWithId;
      const res = {
        locals: {},
        setHeader: jest.fn(),
      } as unknown as Response;

      requestContext(req, res, () => {
        observedPath = getRequestContext()?.path;
      });

      expect(observedPath).toBe(expectedPath);
      expect(observedPath).not.toContain('SECRET_INVITE_42');
      expect(observedPath).not.toContain('PRIVATE_ROOM_99');
    }
  });
});
