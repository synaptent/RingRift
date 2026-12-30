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

  it.each([
    ['object snapshot', { lastMoveAt: '2024-01-15T10:05:42.000Z' }, 42000],
    ['text snapshot', JSON.stringify({ lastMoveAt: '2024-01-15T11:05:42+01:00' }), 42000],
    ['no move time', {}, 0],
    ['invalid move time', { lastMoveAt: 'not a date' }, 0],
    ['local time without a zone', { lastMoveAt: '2024-01-15T10:06:00' }, 0],
    ['move before start', { lastMoveAt: '2024-01-15T10:00:00Z' }, 0],
  ] as const)('keeps undated results stable in summaries and JSONL (%s)', async (_, data, ms) => {
    const startedAt = new Date('2024-01-15T10:05:00Z');
    const endedAt = new Date(startedAt.getTime() + ms);
    const game = { ...row('old', null), startedAt, finalState: data };
    mockFindMany.mockResolvedValue([{ ...game, _count: { moves: 0 } }]);

    const [summary] = await gameRecordRepository.listGameRecords();
    expect(summary).toMatchObject({ startedAt, endedAt, totalDurationMs: ms });
    const { value } = await gameRecordRepository.exportAsJsonl().next();
    expect(JSON.parse(value)).toMatchObject({
      startedAt: startedAt.toISOString(),
      endedAt: endedAt.toISOString(),
      totalDurationMs: ms,
      metadata: { createdAt: endedAt.toISOString() },
    });
  });

  it('keeps an explicit finish after the last move and the original record timestamp', async () => {
    const endedAt = new Date(52000);
    const metadata = { createdAt: new Date(61000).toISOString() };
    mockFindMany.mockResolvedValue([
      {
        ...row('timeout', endedAt),
        finalState: { winner: 1, lastMoveAt: new Date(42000).toISOString() },
        recordMetadata: metadata,
        _count: { moves: 0 },
      },
    ]);
    const [summary] = await gameRecordRepository.listGameRecords();
    expect(summary).toMatchObject({ startedAt: new Date(0), endedAt, totalDurationMs: 52000 });
    const { value } = await gameRecordRepository.exportAsJsonl().next();
    expect(JSON.parse(value)).toMatchObject({
      endedAt: endedAt.toISOString(),
      totalDurationMs: 52000,
      metadata,
    });
  });

  it('stops after a short page even with no limit', async () => {
    mockFindMany.mockResolvedValueOnce([row('old', null)]).mockResolvedValue([]);
    const records = [];
    for await (const line of gameRecordRepository.exportAsJsonl())
      records.push(JSON.parse(line).id);
    expect(records).toEqual(['old']);
    expect(mockFindMany).toHaveBeenCalledTimes(1);
  });
});
