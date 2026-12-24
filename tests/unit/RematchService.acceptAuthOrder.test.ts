import { RematchService } from '../../src/server/services/RematchService';

const mockPrisma = {
  rematchRequest: {
    findUnique: jest.fn(),
    updateMany: jest.fn(),
    update: jest.fn(),
  },
  $transaction: jest.fn(),
};

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockPrisma,
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
}));

describe('RematchService.acceptRematch authorization-before-mutation regression (RR96-1)', () => {
  const service = new RematchService();
  const createGameFn = jest.fn(async () => 'new-game-id');

  const expiredPendingRequest = {
    id: 'rematch-1',
    gameId: 'game-1',
    requesterId: 'player-1',
    status: 'pending',
    createdAt: new Date(Date.now() - 60_000),
    expiresAt: new Date(Date.now() - 1_000),
    respondedAt: null,
    newGameId: null,
    requester: { username: 'Alice' },
    game: {
      id: 'game-1',
      boardType: 'square8',
      maxPlayers: 2,
      player1Id: 'player-1',
      player2Id: 'player-2',
      player3Id: null,
      player4Id: null,
    },
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockPrisma.rematchRequest.findUnique.mockResolvedValue(expiredPendingRequest);
    mockPrisma.rematchRequest.updateMany.mockResolvedValue({ count: 1 });
  });

  it('rejects a non-participant without mutating an expired pending rematch request in the database', async () => {
    const result = await service.acceptRematch('rematch-1', 'outsider-999', createGameFn);

    // Fails on unpatched origin/main (d375d1ffe): mutates status to 'expired' via updateMany
    // and returns "Rematch request has expired" before verifying caller membership.
    expect(result.success).toBe(false);
    expect(result.error).toContain('Only players in the game');
    expect(mockPrisma.rematchRequest.updateMany).not.toHaveBeenCalled();
    expect(createGameFn).not.toHaveBeenCalled();
  });

  it('rejects the requester trying to accept their own expired rematch without mutating the DB', async () => {
    const result = await service.acceptRematch('rematch-1', 'player-1', createGameFn);

    expect(result.success).toBe(false);
    expect(result.error).toContain('Cannot accept your own rematch request');
    expect(mockPrisma.rematchRequest.updateMany).not.toHaveBeenCalled();
    expect(createGameFn).not.toHaveBeenCalled();
  });

  it('still expires an expired rematch request when called by an authorized opponent', async () => {
    const result = await service.acceptRematch('rematch-1', 'player-2', createGameFn);

    expect(result.success).toBe(false);
    expect(result.error).toContain('expired');
    expect(mockPrisma.rematchRequest.updateMany).toHaveBeenCalledWith({
      where: { id: 'rematch-1', status: 'pending' },
      data: { status: 'expired', respondedAt: expect.any(Date) },
    });
    expect(createGameFn).not.toHaveBeenCalled();
  });
});
