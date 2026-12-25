import express, { type Request, type Response, type NextFunction } from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../helpers/loopbackApp';
import { GameRecordRepository } from '../../src/server/services/GameRecordRepository';
import trainingExport from '../../src/server/routes/training-export';

const mockDeleteMany = jest.fn();
jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({ game: { deleteMany: mockDeleteMany } }),
}));
let mockRole: string | undefined;
jest.mock('../../src/server/middleware/auth', () => ({
  ...jest.requireActual('../../src/server/middleware/auth'),
  authenticate: (req: Request, res: Response, next: NextFunction) => {
    if (!mockRole) {
      res.sendStatus(401);
      return;
    }
    Object.assign(req, { user: { role: mockRole } });
    next();
  },
}));

describe('review-only export', () => {
  const server = useLoopbackApp(() => {
    const app = express();
    app.use('/api/training-export', trainingExport);
    app.use((err: { statusCode?: number }, _req: Request, res: Response, _next: NextFunction) => {
      res.sendStatus(err.statusCode ?? 500);
    });
    return app;
  });
  beforeEach(() => {
    mockRole = 'ADMIN';
    jest.spyOn(GameRecordRepository.prototype, 'getHumanVsAiStats').mockResolvedValue({
      totalGames: 0,
      humanWins: 0,
      aiWins: 0,
      draws: 0,
      byBoardType: {},
      latestGameAt: null,
    });
    jest.spyOn(GameRecordRepository.prototype, 'countHumanVsAiGames').mockResolvedValue(0);
    jest
      .spyOn(GameRecordRepository.prototype, 'exportHumanVsAiGamesAsJsonl')
      .mockImplementation(async function* () {
        yield JSON.stringify({ metadata: { eligibleForTraining: false } });
      });
  });
  afterEach(() => jest.restoreAllMocks());
  it.each(['human-games', 'stats'])('protects %s before any query', async (endpoint) => {
    mockRole = undefined;
    await request(server())
      .get('/api/training-export/' + endpoint)
      .expect(401);
    mockRole = 'USER';
    await request(server())
      .get('/api/training-export/' + endpoint)
      .expect(403);
    expect(GameRecordRepository.prototype.countHumanVsAiGames).not.toHaveBeenCalled();
    expect(GameRecordRepository.prototype.getHumanVsAiStats).not.toHaveBeenCalled();
  });
  it.each(['limit=1x', 'numPlayers=3.5', 'boardType=wrong', 'limit=1&limit=2', 'since=tomorrow'])(
    'rejects %s without a query',
    async (query) => {
      await request(server())
        .get('/api/training-export/human-games?' + query)
        .expect(400);
      expect(GameRecordRepository.prototype.countHumanVsAiGames).not.toHaveBeenCalled();
    }
  );
  it('serves non-cacheable review data with a normalized board filter', async () => {
    const reply = await request(server())
      .get('/api/training-export/human-games?boardType=HEX8')
      .expect(200);
    expect(GameRecordRepository.prototype.countHumanVsAiGames).toHaveBeenCalledWith({
      boardType: 'hex8',
      limit: 500,
    });
    expect(reply.headers['cache-control']).toContain('no-store');
    expect(reply.headers['x-training-eligible']).toBe('false');
  });
  it('does not echo database errors to the caller', async () => {
    jest
      .mocked(GameRecordRepository.prototype.getHumanVsAiStats)
      .mockRejectedValueOnce(Error('fixture-private'));
    const reply = await request(server()).get('/api/training-export/stats').expect(500);
    expect(reply.text).not.toContain('fixture-private');
  });
});

it('keeps a requested source on the retention query', async () => {
  const cutoff = new Date('2026-01-01');
  mockDeleteMany.mockResolvedValue({ count: 0 });
  await new GameRecordRepository().deleteOldRecords(cutoff, 'soak_test');
  expect(mockDeleteMany).toHaveBeenCalledWith({
    where: expect.objectContaining({
      endedAt: { lt: cutoff },
      recordMetadata: { path: ['source'], equals: 'soak_test' },
    }),
  });
});
