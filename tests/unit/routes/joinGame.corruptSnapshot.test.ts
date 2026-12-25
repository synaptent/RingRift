import type { Response } from 'express';
import { joinGame } from '../../../src/server/routes/game/joinGame';
import type { GameRouteContext } from '../../../src/server/routes/game/routeContext';
import type { AuthenticatedRequest } from '../../../src/server/middleware/auth';
import { getDatabaseClient } from '../../../src/server/database/connection';
import { logger } from '../../../src/server/utils/logger';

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
  httpLogger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
  },
}));

describe('joinGame fail-closed on corrupt waiting gameState', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('rejects joining with 409 GAME_NOT_JOINABLE without mutating seats when gameState is malformed JSON', async () => {
    const waitingGame = {
      id: 'game-corrupt-snapshot',
      status: 'waiting',
      allowSpectators: true,
      maxPlayers: 2,
      player1Id: 'host-1',
      player2Id: null,
      player3Id: null,
      player4Id: null,
      gameState: '{not-valid-json',
    };
    const prisma = {
      game: {
        findUnique: jest.fn().mockResolvedValue(waitingGame),
        update: jest.fn(),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(prisma);

    const context = {
      getWebSocketServer: () => null,
    } as unknown as GameRouteContext;
    const req = { user: { id: 'joiner-2' } } as unknown as AuthenticatedRequest;
    const res = { json: jest.fn() } as unknown as Response;

    await expect(
      joinGame(req, res, context, { id: 'game-corrupt-snapshot' })
    ).rejects.toMatchObject({
      statusCode: 409,
      code: 'GAME_NOT_JOINABLE',
    });

    expect(prisma.game.update).not.toHaveBeenCalled();
    expect(logger.warn).toHaveBeenCalledWith(
      'Refusing join for waiting game with unreadable gameState',
      expect.objectContaining({
        gameId: 'game-corrupt-snapshot',
        userId: 'joiner-2',
      })
    );
  });

  it('rejects joining with 409 GAME_NOT_JOINABLE when gameState is a non-object JSON array', async () => {
    const waitingGame = {
      id: 'game-array-snapshot',
      status: 'waiting',
      allowSpectators: true,
      maxPlayers: 2,
      player1Id: 'host-1',
      player2Id: null,
      player3Id: null,
      player4Id: null,
      gameState: [1, 2, 3],
    };
    const prisma = {
      game: {
        findUnique: jest.fn().mockResolvedValue(waitingGame),
        update: jest.fn(),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(prisma);

    const context = {
      getWebSocketServer: () => null,
    } as unknown as GameRouteContext;
    const req = { user: { id: 'joiner-2' } } as unknown as AuthenticatedRequest;
    const res = { json: jest.fn() } as unknown as Response;

    await expect(joinGame(req, res, context, { id: 'game-array-snapshot' })).rejects.toMatchObject({
      statusCode: 409,
      code: 'GAME_NOT_JOINABLE',
    });

    expect(prisma.game.update).not.toHaveBeenCalled();
  });
});
