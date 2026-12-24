import express, { type Request, type Response, type NextFunction } from 'express';
import request from 'supertest';

const mockCountHumanVsAiGames = jest.fn();
const mockExportHumanVsAiGamesAsJsonl = jest.fn();

jest.mock('../../../src/server/middleware/auth', () => ({
  authenticate: (req: Request, _res: Response, next: NextFunction) => {
    Object.assign(req, { user: { id: 'admin-1', role: 'admin' } });
    next();
  },
  authorize: () => (_req: Request, _res: Response, next: NextFunction) => next(),
}));

jest.mock('../../../src/server/services/GameRecordRepository', () => ({
  GameRecordRepository: jest.fn().mockImplementation(() => ({
    countHumanVsAiGames: (...args: unknown[]) => mockCountHumanVsAiGames(...args),
    exportHumanVsAiGamesAsJsonl: (...args: unknown[]) => mockExportHumanVsAiGamesAsJsonl(...args),
  })),
}));

import trainingExportRouter from '../../../src/server/routes/training-export';

describe('training-export iterator cleanup regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('closes the async iterator if setting streaming headers throws before pipeline starts', async () => {
    const returnSpy = jest.fn().mockResolvedValue({ value: undefined, done: true });
    let pulls = 0;
    mockCountHumanVsAiGames.mockResolvedValueOnce(2);
    mockExportHumanVsAiGamesAsJsonl.mockReturnValueOnce({
      [Symbol.asyncIterator]() {
        return {
          async next() {
            pulls += 1;
            if (pulls === 1) {
              return { value: '{"id":"g1"}', done: false };
            }
            return { value: undefined, done: true };
          },
          return: returnSpy,
        };
      },
    });

    const app = express();
    app.use((_req, res, next) => {
      const origSetHeader = res.setHeader.bind(res);
      res.setHeader = ((name: string, value: number | string | readonly string[]) => {
        if (name.toLowerCase() === 'x-total-count') {
          throw new Error('header failure before pipeline');
        }
        return origSetHeader(name, value);
      }) as typeof res.setHeader;
      next();
    });
    app.use('/api/training-export', trainingExportRouter);

    const res = await request(app).get('/api/training-export/human-games');

    expect(res.status).toBe(500);
    expect(res.headers['content-type']).toMatch(/application\/json/);
    expect(res.body).toEqual({ error: 'Review failed' });
    expect(returnSpy).toHaveBeenCalledTimes(1);
  });

  it('closes the async iterator if the response is already destroyed before pipeline pulls from lines()', async () => {
    const returnSpy = jest.fn().mockResolvedValue({ value: undefined, done: true });
    mockCountHumanVsAiGames.mockResolvedValueOnce(1);
    mockExportHumanVsAiGamesAsJsonl.mockReturnValueOnce({
      [Symbol.asyncIterator]() {
        return {
          async next() {
            return { value: '{"id":"g1"}', done: false };
          },
          return: returnSpy,
        };
      },
    });

    const app = express();
    app.use((_req, res, next) => {
      const origSetHeader = res.setHeader.bind(res);
      res.setHeader = ((name: string, value: number | string | readonly string[]) => {
        const result = origSetHeader(name, value);
        if (name.toLowerCase() === 'x-total-count') {
          res.destroy();
        }
        return result;
      }) as typeof res.setHeader;
      next();
    });
    app.use('/api/training-export', trainingExportRouter);

    await expect(request(app).get('/api/training-export/human-games')).rejects.toThrow();
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(returnSpy).toHaveBeenCalledTimes(1);
  });
});
