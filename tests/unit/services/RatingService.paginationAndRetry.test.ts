import { RatingService } from '../../../src/server/services/RatingService';
import { getDatabaseClient } from '../../../src/server/database/connection';

jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
}));

jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
}));

describe('RatingService deterministic pagination and pending-job backoff isolation', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('orders getLeaderboard deterministically by rating DESC, id ASC for tied players', async () => {
    const mockPrisma = {
      user: {
        findMany: jest.fn().mockResolvedValue([]),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(mockPrisma);

    await RatingService.getLeaderboard(20, 20);

    expect(mockPrisma.user.findMany).toHaveBeenCalledWith(
      expect.objectContaining({
        orderBy: [{ rating: 'desc' }, { id: 'asc' }],
        take: 20,
        skip: 20,
      })
    );
  });

  it('orders getRatingHistory deterministically by timestamp DESC, id DESC', async () => {
    const mockPrisma = {
      ratingHistory: {
        findMany: jest.fn().mockResolvedValue([]),
        count: jest.fn().mockResolvedValue(0),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(mockPrisma);

    await RatingService.getRatingHistory('u-1', 10, 10);

    expect(mockPrisma.ratingHistory.findMany).toHaveBeenCalledWith(
      expect.objectContaining({
        orderBy: [{ timestamp: 'desc' }, { id: 'desc' }],
        take: 10,
        skip: 10,
      })
    );
  });

  it('continues retrying subsequent pending rating jobs if postponing a failed job throws', async () => {
    const mockPrisma = {
      gameRatingJob: {
        findMany: jest.fn().mockResolvedValue([{ gameId: 'game-bad' }, { gameId: 'game-good' }]),
        updateMany: jest.fn().mockRejectedValueOnce(new Error('transient backoff write failure')),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(mockPrisma);

    const consumeSpy = jest
      .spyOn(
        RatingService as unknown as { consumeJob: (id: string) => Promise<unknown[]> },
        'consumeJob'
      )
      .mockRejectedValueOnce(new Error('corrupt game-bad'))
      .mockResolvedValueOnce([{ playerId: 'p1', oldRating: 1200, newRating: 1216, change: 16 }]);

    const processed = await RatingService.retryPendingRatings();

    expect(processed).toBe(1);
    expect(consumeSpy).toHaveBeenNthCalledWith(1, 'game-bad');
    expect(consumeSpy).toHaveBeenNthCalledWith(2, 'game-good');
  });
});
