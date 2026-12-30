import { gameRecordRepository } from '../../src/server/services/GameRecordRepository';

const mockFindMany = jest.fn();
jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({ game: { findMany: mockFindMany } }),
}));

function row(id: string, endedAt: Date | null) {
  return {
    id,
    endedAt,
    createdAt: new Date(0),
    boardType: 'hex8',
    status: 'completed',
    maxPlayers: 2,
    player1Id: 'p1',
    player2Id: 'p2',
    player1: { username: 'One', rating: 1200 },
    player2: { username: 'Two', rating: 1200 },
    outcome: 'resignation',
    winnerId: 'p1',
    gameState: { result: { reason: 'resignation', winner: 1 } },
    finalState: { winner: 1 },
    moves: [],
  };
}

describe('GameRecordRepository JSONL pagination', () => {
  beforeEach(() => {
    mockFindMany.mockReset();
  });

  it.each([new Date('2026-01-10T12:00:00.123Z'), null])(
    'resumes after a full page ending at %s without a second offset or a cursor row',
    async (endedAt) => {
      const page = Array.from({ length: 100 }, (_, i) => row(String(100 + i), endedAt));
      mockFindMany
        .mockResolvedValueOnce(page)
        .mockResolvedValueOnce([row('200', endedAt), row('201', new Date('2025-01-01'))]);

      const ids = [];
      for await (const line of gameRecordRepository.exportAsJsonl({
        offset: 3,
        limit: 102,
        boardType: 'hex8',
        playerId: 'p1',
        tags: ['example'],
      })) {
        ids.push(JSON.parse(line).id);
      }
      expect(ids).toEqual([...page.map((game) => game.id), '200', '201']);
      expect(mockFindMany).toHaveBeenCalledTimes(2);
      const [[first], [second]] = mockFindMany.mock.calls;
      expect(first).toMatchObject({
        skip: 3,
        take: 100,
        where: {
          boardType: 'hex8',
          OR: expect.any(Array),
          AND: expect.any(Array),
        },
      });
      // A later completion can shift the offset. Retention can remove the
      // boundary row. Continue with its values and keep all original filters.
      expect(second.skip).toBe(0);
      expect(second.take).toBe(2);
      expect(second.cursor).toBeUndefined();
      expect(first.orderBy).toEqual([{ endedAt: { sort: 'desc', nulls: 'first' } }, { id: 'asc' }]);
      expect(second.orderBy).toEqual(first.orderBy);
      expect(second.where).toEqual({
        AND: [
          first.where,
          {
            OR: [
              { endedAt, id: { gt: '199' } },
              { endedAt: endedAt === null ? { not: null } : { lt: endedAt } },
            ],
          },
        ],
      });
    }
  );

  it('stops after a short page even with no limit', async () => {
    mockFindMany.mockResolvedValueOnce([row('old', null)]).mockResolvedValue([]);
    const records = [];
    for await (const line of gameRecordRepository.exportAsJsonl())
      records.push(JSON.parse(line).id);
    expect(records).toEqual(['old']);
    expect(mockFindMany).toHaveBeenCalledTimes(1);
  });
});
