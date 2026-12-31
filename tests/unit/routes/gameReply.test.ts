import express, { type NextFunction, type Request, type Response } from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../../helpers/loopbackApp';

const mockSeatPlayers = jest.fn();
const mockGame = {
  count: jest.fn().mockResolvedValue(1),
  findMany: jest.fn(),
  findUnique: jest.fn(),
  update: jest.fn(),
};

jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({
    $transaction(read: (tx: unknown) => unknown) {
      return read(this);
    },
    user: { findMany: mockSeatPlayers },
    game: mockGame,
  }),
  withQueryTimeoutStrict: async (query: Promise<unknown>) => ({ success: true, data: await query }),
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
import { toGameReply } from '../../../src/server/routes/game/gameReply';
import userRoutes from '../../../src/server/routes/user';

const user = { id: 'user-id', username: 'Alice', rating: 1500 };
const other = { id: 'other-id', username: 'Deleted Player', rating: 1400 };
const aiOpponents = { count: 1, difficulty: [5], mode: 'service' };
const saved = { players: [{ id: other.id, username: 'Only in the saved position' }] };

const id = '550e8400-e29b-41d4-a716-446655440003';
const row = {
  id,
  status: 'completed',
  boardType: 'square8',
  maxPlayers: 3,
  allowSpectators: true,
  player1Id: other.id,
  player2Id: user.id,
  player3Id: null,
  player4Id: null,
  player1: other,
  player2: user,
  player3: null,
  player4: null,
  gameState: { ...saved, aiOpponents },
  finalState: { ...saved, gameResult: { reason: 'resignation' } },
  recordMetadata: { source: 'online_game', tags: ['Only in the saved position'] },
};
const waiting = { ...row, status: 'waiting', player2Id: null, player2: null };

describe('Games as sent to clients', () => {
  const server = useLoopbackApp(() => {
    const app = express();
    app.use(express.json());
    app.use((req: Request, _res: Response, next: NextFunction) => {
      Object.assign(req, { user: { ...user, email: 'user@example.invalid', role: 'USER' } });
      next();
    });
    app.use('/api/games', gameRoutes);
    app.use('/api/users', userRoutes);
    return app;
  });

  beforeEach(() => {
    mockSeatPlayers.mockResolvedValue([user, other]);
    setWebSocketServer(null);
    mockGame.findMany.mockResolvedValue([row]);
    mockGame.findUnique.mockResolvedValue({ ...row, winner: null, moves: [] });
  });

  /** Reads a reply that must have no saved position, only the computer players' settings. */
  const readGame = async (call: request.Test) => {
    const { body } = await call.expect(200);
    const game = body.data.game ?? body.data.games[0];
    expect(game).toMatchObject({ id, player1: other });
    expect(game.gameState).toEqual({ aiOpponents });
    expect(game).not.toHaveProperty('finalState');
    expect(game).not.toHaveProperty('recordMetadata');
    expect(JSON.stringify(body)).not.toContain('Only in the saved position');
    return game;
  };

  it('one game', async () => {
    await readGame(request(server()).get(`/api/games/${id}`));
  });

  it("the player's own games, still with the way each one ended", async () => {
    const game = await readGame(request(server()).get('/api/games'));
    expect(game.resultReason).toBe('resignation');
  });

  it("the player's own games in the user routes", async () => {
    await readGame(request(server()).get('/api/users/games'));
  });

  it('the lobby', async () => {
    mockGame.findMany.mockResolvedValue([waiting]);
    await readGame(request(server()).get('/api/games/lobby/available'));
  });

  it('the answer to joining', async () => {
    mockGame.findUnique.mockResolvedValue(waiting);
    mockGame.update.mockResolvedValue({ ...waiting, player2Id: user.id, player2: user });
    await readGame(request(server()).post(`/api/games/${id}/join`));
  });

  it.each([
    ['JSON text, as in older rows', JSON.stringify(row.gameState), { aiOpponents }],
    ['no computer players', saved, {}],
    ['an unreadable position', '{"aiOpponents":', {}],
    ['no position', null, {}],
  ])('a saved game with %s', (_name, gameState, sent) => {
    expect(toGameReply({ ...row, gameState }).gameState).toEqual(sent);
  });

  it('a player whose account was removed for good', () => {
    const gone = { id: 'gone-id', username: 'Only in the saved position', type: 'human' };
    const finalState = { players: [{ ...gone, playerNumber: 3 }] };
    const sent = toGameReply({ ...row, finalState });
    expect(sent).toMatchObject({
      player3: { id: 'gone-id', username: 'Deleted Player' },
      player3Id: null,
      player4: null,
    });
    expect(JSON.stringify(sent)).not.toContain('Only in the saved position');
    expect(toGameReply({ ...row, finalState: '{"players":' }).player3).toBeNull();
  });
});
