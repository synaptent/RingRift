jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
}));

jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    debug: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
  },
}));

import { getOrCreateAIUser } from '../../../src/server/services/AIUserService';
import { getDatabaseClient } from '../../../src/server/database/connection';

describe('AIUserService.getOrCreateAIUser concurrent P2002 race regression (RR98-1)', () => {
  let mockPrisma: {
    user: {
      findUnique: jest.Mock;
      create: jest.Mock;
    };
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockPrisma = {
      user: {
        findUnique: jest.fn(),
        create: jest.fn(),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(mockPrisma);
  });

  it('recovers from a concurrent Prisma P2002 unique-constraint error by returning the winning AI user row', async () => {
    const winningAIUser = {
      id: 'ai-user-winner',
      email: 'ai@ringrift.internal',
      username: 'RingRift AI',
      role: 'USER',
      rating: 1500,
    };

    mockPrisma.user.findUnique.mockResolvedValueOnce(null).mockResolvedValueOnce(winningAIUser);
    mockPrisma.user.create.mockRejectedValueOnce(
      Object.assign(new Error('Unique constraint failed on the fields: (`email`)'), {
        code: 'P2002',
      })
    );

    // Fails on unpatched origin/main (d375d1ffe) by rejecting with P2002.
    await expect(getOrCreateAIUser()).resolves.toEqual(winningAIUser);
    expect(mockPrisma.user.findUnique).toHaveBeenCalledTimes(2);
  });

  it('rethrows P2002 if the AI user still cannot be found by email and rethrows non-P2002 errors', async () => {
    const p2002 = Object.assign(new Error('Unique constraint on username'), { code: 'P2002' });
    mockPrisma.user.findUnique.mockResolvedValue(null);
    mockPrisma.user.create.mockRejectedValueOnce(p2002);

    await expect(getOrCreateAIUser()).rejects.toBe(p2002);

    const genericErr = new Error('Connection reset');
    mockPrisma.user.create.mockRejectedValueOnce(genericErr);
    await expect(getOrCreateAIUser()).rejects.toBe(genericErr);
  });
});
