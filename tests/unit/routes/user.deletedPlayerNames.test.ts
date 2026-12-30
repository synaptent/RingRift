import express, { type NextFunction, type Request, type Response } from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../../helpers/loopbackApp';

const mockSeatPlayers = jest.fn();
const mockUserFindUnique = jest.fn();
const mockGameFindMany = jest.fn();

jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({
    $transaction(read: (tx: unknown) => unknown) {
      return read(this);
    },
    user: {
      findUnique: mockUserFindUnique,
      findMany: mockSeatPlayers,
    },
    game: { findMany: mockGameFindMany, count: async () => 1 },
  }),
  withQueryTimeoutStrict: async (promise: Promise<unknown>) => ({
    success: true,
    data: await promise,
  }),
}));

jest.mock('../../../src/server/services/RatingService', () => ({
  RatingService: {
    getRatingHistory: jest.fn().mockResolvedValue({ history: [], total: 0 }),
  },
}));

import userRoutes from '../../../src/server/routes/user';

const aliceId = '11111111-1111-4111-8111-111111111111';
const alice = { id: aliceId, username: 'Alice' };
const firstDeleted = {
  id: '22222222-2222-4222-8222-2222ab12cd34',
  username: 'DeletedPlayer_ab12cd34',
};
const secondDeleted = {
  id: '33333333-3333-4333-8333-333399887766',
  username: 'DeletedPlayer_99887766',
};

describe('Names of deleted players in game lists', () => {
  const server = useLoopbackApp(() => {
    const app = express();
    app.use((req: Request, _res: Response, next: NextFunction) => {
      Object.assign(req, { user: { ...alice, email: 'alice@example.invalid', role: 'USER' } });
      next();
    });
    app.use('/api/users', userRoutes);
    return app;
  });

  beforeEach(() => {
    mockSeatPlayers.mockResolvedValue([firstDeleted, secondDeleted, alice]);
    mockUserFindUnique.mockResolvedValue({
      ...alice,
      rating: 1450,
      gamesPlayed: 10,
      gamesWon: 6,
      createdAt: new Date('2026-01-01T00:00:00Z'),
    });
    mockGameFindMany.mockResolvedValue([
      {
        id: 'four-player-game',
        boardType: 'square8',
        winnerId: aliceId,
        gameState: {},
        endedAt: new Date('2026-02-01T00:00:00Z'),
        maxPlayers: 4,
        player1Id: alice.id,
        player2Id: firstDeleted.id,
        player3Id: null,
        player4Id: secondDeleted.id,
        player1: alice,
        player2: firstDeleted,
        player3: null,
        player4: secondDeleted,
      },
    ]);
  });

  it.each([
    ['the public profile', `/api/users/${aliceId}/public-profile`, 'recentGames'],
    ["the player's own list", '/api/users/games', 'games'],
  ])('shows "Deleted Player" in %s and keeps the ids', async (_name, path, list) => {
    const { body } = await request(server()).get(path).expect(200);

    expect(body.data[list]).toEqual([
      expect.objectContaining({
        player1: alice,
        player2: { id: firstDeleted.id, username: 'Deleted Player' },
        player3: null,
        player4: { id: secondDeleted.id, username: 'Deleted Player' },
      }),
    ]);
    expect(JSON.stringify(body)).not.toContain('DeletedPlayer_');
  });
});
