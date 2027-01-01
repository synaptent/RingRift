/**
 * RematchService Unit Tests
 *
 * Tests for the rematch request system including:
 * - Creating rematch requests
 * - Accepting/declining rematch requests
 * - Request expiration
 * - Validation rules
 */

import { restoreRematch } from '../../src/server/websocket/roomEvents';
import { RematchService, getRematchService } from '../../src/server/services/RematchService';

// Mock dependencies
const mockPrisma = {
  $transaction: jest.fn(),
  rematchRequest: {
    findFirst: jest.fn(),
    findUnique: jest.fn(),
    create: jest.fn(),
    update: jest.fn(),
    updateMany: jest.fn(),
  },
  game: {
    findUnique: jest.fn(),
  },
};

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => mockPrisma),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    error: jest.fn(),
    warn: jest.fn(),
    debug: jest.fn(),
  },
}));

describe('RematchService', () => {
  let service: RematchService;

  const mockGame = {
    id: 'game-1',
    status: 'completed',
    maxPlayers: 2,
    gameState: {},
    isRated: false,
    player1Id: 'user-1',
    player2Id: 'user-2',
    player3Id: null,
    player4Id: null,
  };

  const mockRequest = {
    id: 'request-1',
    gameId: 'game-1',
    requesterId: 'user-1',
    status: 'pending',
    expiresAt: new Date(Date.now() + 30000),
    createdAt: new Date(),
    respondedAt: null,
    newGameId: null,
    requester: { username: 'User1' },
    game: mockGame,
  };

  beforeEach(() => {
    jest.clearAllMocks();
    service = new RematchService();
    mockPrisma.$transaction.mockImplementation((callback) => callback(mockPrisma));
    mockPrisma.rematchRequest.updateMany.mockResolvedValue({ count: 1 });
  });

  describe('createRematchRequest', () => {
    it.each([
      { maxPlayers: 3, player2Id: null, player3Id: 'user-3' },
      { maxPlayers: 3, player3Id: null },
      { maxPlayers: 3, player3Id: 'user-2' },
      { maxPlayers: 2, player2Id: null, gameState: { aiOpponents: { count: 1, difficulty: [2] } } },
    ])('does not invite an incomplete lineup or a lone human %#', async (seats) => {
      mockPrisma.game.findUnique.mockResolvedValue({ ...mockGame, ...seats });
      mockPrisma.rematchRequest.create.mockResolvedValue(mockRequest);
      const result = await service.createRematchRequest('game-1', 'user-1');
      expect(result.success).toBe(false);
      expect(mockPrisma.rematchRequest.create).not.toHaveBeenCalled();
    });

    it('accepts a third seat reserved for a computer in a serialized game', async () => {
      mockPrisma.game.findUnique.mockResolvedValue({
        ...mockGame,
        maxPlayers: 3,
        gameState: JSON.stringify({ aiOpponents: { count: 1, difficulty: [2] } }),
      });
      mockPrisma.rematchRequest.create.mockResolvedValue(mockRequest);
      expect((await service.createRematchRequest('game-1', 'user-1')).success).toBe(true);
    });

    it('should create a rematch request successfully', async () => {
      mockPrisma.rematchRequest.findFirst.mockResolvedValue(null);
      mockPrisma.game.findUnique.mockResolvedValue(mockGame);
      mockPrisma.rematchRequest.create.mockResolvedValue(mockRequest);

      const result = await service.createRematchRequest('game-1', 'user-1');

      expect(result.success).toBe(true);
      expect(result.request).toBeDefined();
      expect(result.request?.gameId).toBe('game-1');
      expect(result.request?.requesterId).toBe('user-1');
      expect(mockPrisma.rematchRequest.updateMany).toHaveBeenCalledWith({
        where: { gameId: 'game-1', status: 'pending', expiresAt: { lte: expect.any(Date) } },
        data: { status: 'expired', respondedAt: expect.any(Date) },
      });
      expect(mockPrisma.rematchRequest.updateMany.mock.invocationCallOrder[0]).toBeLessThan(
        mockPrisma.rematchRequest.create.mock.invocationCallOrder[0]
      );
    });

    it('scopes a recoverable rematch to the authenticated requester', async () => {
      const attemptId = '0303e160-dead-4cf3-a8dc-34a56bec38cf';
      mockPrisma.game.findUnique.mockResolvedValue(mockGame);
      mockPrisma.rematchRequest.create.mockResolvedValue(mockRequest);
      for (const requester of ['user-1', 'user-2']) {
        await service.createRematchRequest('game-1', requester, attemptId);
        expect(mockPrisma.rematchRequest.create).toHaveBeenLastCalledWith(
          expect.objectContaining({
            data: expect.objectContaining({
              id: `${requester}:${attemptId}`,
              requesterId: requester,
            }),
          })
        );
      }
    });

    it('should reject if pending request already exists', async () => {
      mockPrisma.game.findUnique.mockResolvedValue(mockGame);
      mockPrisma.rematchRequest.create.mockRejectedValueOnce({ code: 'P2002' });
      const result = await service.createRematchRequest('game-1', 'user-1');

      expect(result.success).toBe(false);
      expect(result.error).toContain('already pending');
    });

    it('should reject if game not found', async () => {
      mockPrisma.rematchRequest.findFirst.mockResolvedValue(null);
      mockPrisma.game.findUnique.mockResolvedValue(null);

      const result = await service.createRematchRequest('game-1', 'user-1');

      expect(result.success).toBe(false);
      expect(result.error).toBe('Game not found');
    });

    it('should reject if game is not completed', async () => {
      mockPrisma.rematchRequest.findFirst.mockResolvedValue(null);
      mockPrisma.game.findUnique.mockResolvedValue({ ...mockGame, status: 'active' });

      const result = await service.createRematchRequest('game-1', 'user-1');

      expect(result.success).toBe(false);
      expect(result.error).toContain('completed games');
    });

    it('should reject if requester was not a player', async () => {
      mockPrisma.rematchRequest.findFirst.mockResolvedValue(null);
      mockPrisma.game.findUnique.mockResolvedValue(mockGame);

      const result = await service.createRematchRequest('game-1', 'user-3');

      expect(result.success).toBe(false);
      expect(result.error).toContain('Only players');
    });

    it('should accept finished status as completed', async () => {
      mockPrisma.rematchRequest.findFirst.mockResolvedValue(null);
      mockPrisma.game.findUnique.mockResolvedValue({ ...mockGame, status: 'finished' });
      mockPrisma.rematchRequest.create.mockResolvedValue(mockRequest);

      const result = await service.createRematchRequest('game-1', 'user-1');

      expect(result.success).toBe(true);
    });
  });

  describe('acceptRematch', () => {
    const createGameFn = jest.fn().mockResolvedValue('new-game-id');

    beforeEach(() => {
      createGameFn.mockClear();
    });

    it('should accept rematch and create new game', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue(mockRequest);
      mockPrisma.rematchRequest.update.mockResolvedValue({
        ...mockRequest,
        status: 'accepted',
        newGameId: 'new-game-id',
      });

      const result = await service.acceptRematch('request-1', 'user-2', createGameFn);

      expect(result.success).toBe(true);
      expect(result.newGameId).toBe('new-game-id');
      expect(createGameFn).toHaveBeenCalledTimes(1);
      expect(createGameFn).toHaveBeenCalledWith('game-1', mockPrisma);
    });

    it.each([3, 4])('waits for every other human in a %i-player rematch', async (seats) => {
      const game = { ...mockGame, player3Id: 'user-3', player4Id: seats === 4 ? 'user-4' : null };
      const pending = { ...mockRequest, game };
      const acceptedSeats = new Set<number>();
      mockPrisma.rematchRequest.updateMany.mockImplementation(async ({ data }) => {
        if (data.acceptedSeats) {
          const seat = data.acceptedSeats.push;
          if (acceptedSeats.has(seat)) return { count: 0 };
          acceptedSeats.add(seat);
        }
        return { count: 1 };
      });
      mockPrisma.rematchRequest.findUnique.mockImplementation(async ({ select }) =>
        select ? { acceptedSeats: [...acceptedSeats] } : pending
      );
      mockPrisma.rematchRequest.update.mockResolvedValue({
        ...pending,
        status: 'accepted',
        newGameId: 'new-game-id',
      });

      // Repeating a reply cannot fill another seat.
      for (const user of seats === 4 ? [2, 2, 3] : [2, 2]) {
        const result = await service.acceptRematch('request-1', 'user-' + user, createGameFn);
        expect(createGameFn).not.toHaveBeenCalled();
        expect(result).toMatchObject({
          success: true,
          request: { status: 'pending', alreadyAccepted: true },
        });
        expect(result.newGameId).toBeUndefined();
        expect(result.request).not.toHaveProperty('acceptedSeats');
        expect(mockPrisma.rematchRequest.updateMany).toHaveBeenLastCalledWith({
          where: {
            id: 'request-1',
            status: 'pending',
            expiresAt: { gt: expect.any(Date) },
            NOT: { acceptedSeats: { has: user } },
          },
          data: { acceptedSeats: { push: user } },
        });
      }
      const result = await service.acceptRematch('request-1', 'user-' + seats, createGameFn);
      expect(result).toMatchObject({ success: true, newGameId: 'new-game-id' });
      expect(createGameFn).toHaveBeenCalledTimes(1);
    });

    it('counts human seats at their original indices and ignores computer seats', async () => {
      const game = { ...mockGame, player2Id: null, player3Id: 'user-3', player4Id: 'user-4' };
      const pending = { ...mockRequest, game, requesterId: 'user-3' };
      mockPrisma.rematchRequest.findUnique.mockImplementation(async ({ select }) =>
        select ? { acceptedSeats: [1, 4] } : pending
      );
      mockPrisma.rematchRequest.update.mockResolvedValue({
        ...pending,
        status: 'accepted',
        newGameId: 'new-game-id',
      });
      const result = await service.acceptRematch('request-1', 'user-4', createGameFn);
      expect(mockPrisma.rematchRequest.updateMany).toHaveBeenNthCalledWith(
        1,
        expect.objectContaining({ data: { acceptedSeats: { push: 4 } } })
      );
      expect(result.newGameId).toBe('new-game-id');
    });

    it('does not acknowledge a partial vote after another transaction closed the offer', async () => {
      mockPrisma.rematchRequest.findUnique
        .mockResolvedValueOnce({ ...mockRequest, game: { ...mockGame, player3Id: 'user-3' } })
        .mockResolvedValueOnce(null);
      mockPrisma.rematchRequest.updateMany.mockResolvedValueOnce({ count: 0 });
      const result = await service.acceptRematch('request-1', 'user-2', createGameFn);
      expect(result.success).toBe(false);
      expect(mockPrisma.rematchRequest.findUnique).toHaveBeenLastCalledWith({
        where: { id: 'request-1', status: 'pending', expiresAt: { gt: expect.any(Date) } },
        select: { acceptedSeats: true },
      });
      expect(createGameFn).not.toHaveBeenCalled();
    });

    it('never creates a game after another transaction wins the response', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue(mockRequest);
      mockPrisma.rematchRequest.updateMany.mockResolvedValueOnce({ count: 0 });
      const result = await service.acceptRematch('request-1', 'user-2', createGameFn);
      expect(result.success).toBe(false);
      expect(createGameFn).not.toHaveBeenCalled();
    });

    it('should reject if request not found', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue(null);

      const result = await service.acceptRematch('request-1', 'user-2', createGameFn);

      expect(result.success).toBe(false);
      expect(result.error).toBe('Rematch request not found');
    });

    it('should reject if request not pending', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue({
        ...mockRequest,
        status: 'declined',
      });

      const result = await service.acceptRematch('request-1', 'user-2', createGameFn);

      expect(result.success).toBe(false);
      expect(result.error).toContain('already declined');
    });

    it('should reject if request expired', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue({
        ...mockRequest,
        expiresAt: new Date(Date.now() - 1000),
      });
      mockPrisma.rematchRequest.update.mockResolvedValue({
        ...mockRequest,
        status: 'expired',
      });

      const result = await service.acceptRematch('request-1', 'user-2', createGameFn);

      expect(result.success).toBe(false);
      expect(result.error).toContain('expired');
      // Expired requests must not result in a new game being created.
      expect(createGameFn).not.toHaveBeenCalled();
    });

    it('should reject if accepter was not a player', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue(mockRequest);

      const result = await service.acceptRematch('request-1', 'user-3', createGameFn);

      expect(result.success).toBe(false);
      expect(result.error).toContain('Only players');
    });

    it('should reject if accepter is the requester', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue(mockRequest);

      const result = await service.acceptRematch('request-1', 'user-1', createGameFn);

      expect(result.success).toBe(false);
      expect(result.error).toContain('Cannot accept your own');
    });
  });

  describe('declineRematch', () => {
    it('expires rather than declining a stale offer', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue({
        ...mockRequest,
        expiresAt: new Date(0),
      });
      const result = await service.declineRematch('request-1', 'user-2');
      expect(result.error).toMatch(/expired/);
      expect(mockPrisma.rematchRequest.update).not.toHaveBeenCalled();
    });

    it('should decline rematch successfully', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue(mockRequest);
      mockPrisma.rematchRequest.update.mockResolvedValue({
        ...mockRequest,
        status: 'declined',
      });

      const result = await service.declineRematch('request-1', 'user-2');

      expect(result.success).toBe(true);
      expect(result.request?.status).toBe('declined');
    });

    it('should reject if request not found', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue(null);

      const result = await service.declineRematch('request-1', 'user-2');

      expect(result.success).toBe(false);
      expect(result.error).toBe('Rematch request not found');
    });

    it('should reject if request not pending', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue({
        ...mockRequest,
        status: 'accepted',
      });

      const result = await service.declineRematch('request-1', 'user-2');

      expect(result.success).toBe(false);
      expect(result.error).toContain('already accepted');
    });

    it('should reject if decliner was not a player', async () => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValue(mockRequest);

      const result = await service.declineRematch('request-1', 'user-3');

      expect(result.success).toBe(false);
      expect(result.error).toContain('Only players');
    });
  });

  describe('getAcceptedGameId', () => {
    const accepted = { ...mockRequest, status: 'accepted', newGameId: 'next' };
    const recover = () => service.getAcceptedGameId('game-1', 'request-1', 'user-1');

    it.each(['waiting', 'active', 'paused'])(
      'finds the %s rematch after the offer deadline',
      async (status) => {
        mockPrisma.rematchRequest.findUnique.mockResolvedValueOnce({
          ...accepted,
          expiresAt: new Date(0),
        });
        mockPrisma.game.findUnique.mockResolvedValueOnce({
          ...mockGame,
          id: 'next',
          status,
          player1Id: 'user-2',
          player2Id: 'user-1',
        });
        await expect(recover()).resolves.toBe('next');
        expect(mockPrisma.rematchRequest.findUnique).toHaveBeenCalledWith(
          expect.objectContaining({ where: { id: 'request-1' } })
        );
        expect(mockPrisma.game.findUnique).toHaveBeenCalledWith(
          expect.objectContaining({ where: { id: 'next' } })
        );
      }
    );

    it.each([
      null,
      mockRequest,
      { ...accepted, gameId: 'other' },
      { ...accepted, status: 'declined' },
      { ...accepted, newGameId: 'game-1' },
    ])('ignores an unrelated or unresolved offer %#', async (request) => {
      mockPrisma.rematchRequest.findUnique.mockResolvedValueOnce(request);
      await expect(recover()).resolves.toBeNull();
      expect(mockPrisma.game.findUnique).not.toHaveBeenCalled();
    });

    it.each([null, mockGame, { ...mockGame, status: 'active', player1Id: 'other' }])(
      'skips a missing, closed or unseated destination %#',
      async (game) => {
        mockPrisma.rematchRequest.findUnique.mockResolvedValueOnce(accepted);
        mockPrisma.game.findUnique.mockResolvedValueOnce(game);
        await expect(recover()).resolves.toBeNull();
      }
    );
  });

  describe('getPendingRequest', () => {
    it.each([3, 4])('restores only the returning voter’s acceptance in seat %i', async (seat) => {
      const game = { ...mockGame, player2Id: null, player3Id: 'user-3', player4Id: 'user-4' };
      mockPrisma.rematchRequest.findFirst.mockResolvedValue({
        ...mockRequest,
        game,
        acceptedSeats: [seat],
      });
      for (const userId of ['user-1', 'user-3', 'user-4']) {
        const emit = jest.fn();
        await restoreRematch({ userId, emit } as never, game.id, userId, undefined, () => true);
        expect(emit).toHaveBeenCalledWith('rematch_requested', {
          id: mockRequest.id,
          gameId: game.id,
          requesterId: mockRequest.requesterId,
          requesterUsername: mockRequest.requester.username,
          expiresAt: mockRequest.expiresAt.toISOString(),
          ...(userId === 'user-' + seat && { alreadyAccepted: true }),
        });
      }
    });

    it('should return pending request if exists', async () => {
      mockPrisma.rematchRequest.findFirst.mockResolvedValue(mockRequest);

      const result = await service.getPendingRequest('game-1');

      expect(result).not.toBeNull();
      expect(result?.gameId).toBe('game-1');
    });

    it('should return null if no pending request', async () => {
      mockPrisma.rematchRequest.findFirst.mockResolvedValue(null);

      const result = await service.getPendingRequest('game-1');

      expect(result).toBeNull();
    });
  });

  describe('expireOldRequests', () => {
    it('should expire old pending requests', async () => {
      mockPrisma.rematchRequest.updateMany.mockResolvedValue({ count: 5 });

      const result = await service.expireOldRequests();

      expect(result).toBe(5);
      expect(mockPrisma.rematchRequest.updateMany).toHaveBeenCalledWith(
        expect.objectContaining({
          where: expect.objectContaining({
            status: 'pending',
          }),
          data: expect.objectContaining({
            status: 'expired',
          }),
        })
      );
    });

    it('should return 0 when no requests to expire', async () => {
      mockPrisma.rematchRequest.updateMany.mockResolvedValue({ count: 0 });

      const result = await service.expireOldRequests();

      expect(result).toBe(0);
    });
  });

  describe('getRematchService singleton', () => {
    it('should return a RematchService instance', () => {
      const instance = getRematchService();
      expect(instance).toBeInstanceOf(RematchService);
    });

    it('should return same instance on multiple calls', () => {
      const instance1 = getRematchService();
      const instance2 = getRematchService();
      expect(instance1).toBe(instance2);
    });
  });
});

describe('RematchService - Database unavailable', () => {
  let service: RematchService;
  const { getDatabaseClient } = require('../../src/server/database/connection');

  beforeEach(() => {
    jest.clearAllMocks();
    service = new RematchService();
    mockPrisma.$transaction.mockImplementation((callback) => callback(mockPrisma));
    mockPrisma.rematchRequest.updateMany.mockResolvedValue({ count: 1 });
    getDatabaseClient.mockReturnValue(null);
  });

  afterEach(() => {
    getDatabaseClient.mockReturnValue(mockPrisma);
  });

  it('should return error on createRematchRequest when database unavailable', async () => {
    const result = await service.createRematchRequest('game-1', 'user-1');

    expect(result.success).toBe(false);
    expect(result.error).toBe('Database not available');
  });

  it('should return error on acceptRematch when database unavailable', async () => {
    const result = await service.acceptRematch('request-1', 'user-2', jest.fn());

    expect(result.success).toBe(false);
    expect(result.error).toBe('Database not available');
  });

  it('should return error on declineRematch when database unavailable', async () => {
    const result = await service.declineRematch('request-1', 'user-2');

    expect(result.success).toBe(false);
    expect(result.error).toBe('Database not available');
  });

  it('should throw on getPendingRequest when database unavailable', async () => {
    await expect(service.getPendingRequest('game-1')).rejects.toThrow('Database not available');
  });

  it('should throw on expireOldRequests when database unavailable', async () => {
    await expect(service.expireOldRequests()).rejects.toThrow('Database not available');
  });
});

describe('RematchService error handling', () => {
  let service: RematchService;

  beforeEach(() => {
    jest.clearAllMocks();
    service = new RematchService();
    mockPrisma.$transaction.mockImplementation((callback) => callback(mockPrisma));
    mockPrisma.rematchRequest.updateMany.mockResolvedValue({ count: 1 });
  });

  it('should handle database errors in createRematchRequest', async () => {
    mockPrisma.game.findUnique.mockRejectedValueOnce(new Error('DB error'));

    const result = await service.createRematchRequest('game-1', 'user-1');

    expect(result.success).toBe(false);
    expect(result.error).toBe('Failed to create rematch request');
  });

  it('should handle database errors in acceptRematch', async () => {
    mockPrisma.rematchRequest.findUnique.mockRejectedValue(new Error('DB error'));

    const result = await service.acceptRematch('request-1', 'user-2', jest.fn());

    expect(result.success).toBe(false);
    expect(result.error).toBe('Failed to accept rematch');
  });

  it('should handle database errors in declineRematch', async () => {
    mockPrisma.rematchRequest.findUnique.mockRejectedValue(new Error('DB error'));

    const result = await service.declineRematch('request-1', 'user-2');

    expect(result.success).toBe(false);
    expect(result.error).toBe('Failed to decline rematch');
  });

  it('should throw on database errors in getPendingRequest', async () => {
    mockPrisma.rematchRequest.findFirst.mockRejectedValue(new Error('DB error'));

    await expect(service.getPendingRequest('game-1')).rejects.toThrow('DB error');
  });

  it('should throw on database errors in expireOldRequests', async () => {
    mockPrisma.rematchRequest.updateMany.mockRejectedValue(new Error('DB error'));

    await expect(service.expireOldRequests()).rejects.toThrow('DB error');
  });
});
