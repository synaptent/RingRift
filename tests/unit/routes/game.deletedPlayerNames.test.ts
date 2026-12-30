import express, { type NextFunction, type Request, type Response } from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../../helpers/loopbackApp';

const mockSeatPlayers = jest.fn();
const mockFindUnique = jest.fn();
const mockFindMany = jest.fn();
const mockUpdate = jest.fn();
const mockMoves = jest.fn();

jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({
    $transaction(read: (tx: unknown) => unknown) {
      return read(this);
    },
    user: { findMany: mockSeatPlayers },
    game: {
      findUnique: mockFindUnique,
      findMany: mockFindMany,
      update: mockUpdate,
      count: async () => 1,
    },
    move: { findMany: mockMoves },
  }),
}));

jest.mock('../../../src/server/middleware/rateLimiter', () => {
  const pass = (_req: Request, _res: Response, next: NextFunction) => next();
  return {
    consumeRateLimit: jest.fn().mockResolvedValue(undefined),
    adaptiveRateLimiter: () => pass,
    sandboxAiRateLimiter: pass,
    dataExportRateLimiter: pass,
    userRatingRateLimiter: pass,
    userSearchRateLimiter: pass,
  };
});

jest.mock('../../../src/server/services/AIServiceClient', () => ({
  getAIServiceClient: jest.fn(() => null),
}));

import gameRoutes, { setWebSocketServer } from '../../../src/server/routes/game';

const alice = { id: 'alice-id', username: 'Alice', rating: 1500 };
const joiner = { id: 'joiner-id', username: 'Joiner', rating: 1400 };
const firstDeleted = {
  id: 'cmfirstdeletedab12cd34',
  username: 'DeletedPlayer_ab12cd34',
  rating: 1600,
};
const secondDeleted = {
  id: 'cmseconddeleted99887766',
  username: 'DeletedPlayer_99887766',
  rating: 1300,
};
const shown = (player: typeof firstDeleted) => ({ ...player, username: 'Deleted Player' });

const gameId = '550e8400-e29b-41d4-a716-446655440002';
const inviteCode = 'abcdefgh';
const finished = {
  id: gameId,
  status: 'completed',
  boardType: 'square8',
  maxPlayers: 4,
  allowSpectators: true,
  player1Id: alice.id,
  player2Id: firstDeleted.id,
  player3Id: null,
  player4Id: secondDeleted.id,
  player1: alice,
  player2: firstDeleted,
  player3: null,
  player4: secondDeleted,
  gameState: '{}',
};
const waiting = {
  ...finished,
  status: 'waiting',
  inviteCode,
  player1Id: firstDeleted.id,
  player2Id: null,
  player4Id: null,
  player1: firstDeleted,
  player2: null,
  player4: null,
};
const move = (moveNumber: number, player: typeof alice) => ({
  id: `move-${moveNumber}`,
  moveNumber,
  playerId: player.id,
  player: { id: player.id, username: player.username },
});
const moves = [move(1, alice), move(2, firstDeleted), move(3, secondDeleted)];
const movers = [
  { id: alice.id, username: 'Alice' },
  { id: firstDeleted.id, username: 'Deleted Player' },
  { id: secondDeleted.id, username: 'Deleted Player' },
];

describe('Names of deleted players in games', () => {
  let user = alice;
  const server = useLoopbackApp(() => {
    const app = express();
    app.use(express.json());
    app.use((req: Request, _res: Response, next: NextFunction) => {
      Object.assign(req, { user: { ...user, email: 'user@example.invalid', role: 'USER' } });
      next();
    });
    app.use('/api/games', gameRoutes);
    return app;
  });

  beforeEach(() => {
    mockSeatPlayers.mockResolvedValue([secondDeleted, alice, firstDeleted]);
    user = alice;
    setWebSocketServer(null);
    mockUpdate.mockReset();
  });

  /** Reads a reply that must not contain the internal name anywhere. */
  const data = async (call: request.Test) => {
    const { body } = await call.expect(200);
    expect(JSON.stringify(body)).not.toContain('DeletedPlayer_');
    return body.data;
  };

  it('one game: the seats, the winner and each move, with the ids unchanged', async () => {
    mockFindUnique.mockResolvedValue({ ...finished, winner: firstDeleted, moves });

    const { game } = await data(request(server()).get(`/api/games/${gameId}`));

    expect(game).toMatchObject({
      player1: alice,
      player2: shown(firstDeleted),
      player3: null,
      player4: shown(secondDeleted),
      winner: shown(firstDeleted),
    });
    expect(game.moves.map((row: { player: unknown }) => row.player)).toEqual(movers);
  });

  it('the moves of a game', async () => {
    mockFindUnique.mockResolvedValue(finished);
    mockMoves.mockResolvedValue(moves);

    const reply = await data(request(server()).get(`/api/games/${gameId}/moves`));

    expect(reply.moves.map((row: { player: unknown }) => row.player)).toEqual(movers);
  });

  it("the player's own games", async () => {
    mockFindMany.mockResolvedValue([finished]);

    const { games } = await data(request(server()).get('/api/games'));

    expect(games).toEqual([
      expect.objectContaining({
        player1: alice,
        player2: shown(firstDeleted),
        player3: null,
        player4: shown(secondDeleted),
      }),
    ]);
  });

  it('the lobby', async () => {
    mockFindMany.mockResolvedValue([waiting]);

    const { games } = await data(request(server()).get('/api/games/lobby/available'));

    expect(games).toEqual([
      expect.objectContaining({ player1: shown(firstDeleted), player2: null }),
    ]);
  });

  it('an invitation', async () => {
    mockFindUnique.mockResolvedValue(waiting);

    const { game } = await data(request(server()).get(`/api/games/invite/${inviteCode}`));

    expect(game.players).toEqual([shown(firstDeleted)]);
  });

  it('the answer to joining a game', async () => {
    user = joiner;
    mockFindUnique.mockResolvedValue(waiting);
    mockUpdate.mockResolvedValue({ ...waiting, player2Id: joiner.id, player2: joiner });

    const { game } = await data(request(server()).post(`/api/games/${gameId}/join`));

    expect(game).toMatchObject({ player1: shown(firstDeleted), player2: joiner });
  });
});
