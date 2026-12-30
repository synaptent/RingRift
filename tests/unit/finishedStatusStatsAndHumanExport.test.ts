import type { Request, Response } from 'express';
import { setupRoutes } from '../../src/server/routes/index';
import { GameRecordRepository } from '../../src/server/services/GameRecordRepository';
import { getDatabaseClient } from '../../src/server/database/connection';
import type { WebSocketServer } from '../../src/server/websocket/server';

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
}));
jest.mock('../../src/server/utils/logger');

type FakeRow = {
  id: string;
  boardType: 'square8' | 'hex8';
  maxPlayers: number;
  status: 'completed' | 'finished' | 'abandoned' | 'active' | 'waiting';
  outcome: string | null;
  winnerId: string | null;
  isRated: boolean;
  allowSpectators: boolean;
  player1Id: string | null;
  player2Id: string | null;
  player3Id: string | null;
  player4Id: string | null;
  recordMetadata: Record<string, unknown> | null;
  finalState: Record<string, unknown> | null;
  gameState: Record<string, unknown> | string | null;
  createdAt: Date;
  startedAt: Date;
  endedAt: Date | null;
  moves: Array<{
    moveNumber: number;
    playerId: string | null;
    moveType: string;
    position: string;
    moveData: Record<string, unknown>;
    timestamp: Date;
    player: { username: string } | null;
  }>;
  player1: { id: string; username: string; rating: number } | null;
  player2: { id: string; username: string; rating: number } | null;
  player3: { id: string; username: string; rating: number } | null;
  player4: { id: string; username: string; rating: number } | null;
};

function matchesStatus(rowStatus: string, filter: unknown): boolean {
  if (filter === undefined) return true;
  if (typeof filter === 'string') return rowStatus === filter;
  if (filter && typeof filter === 'object' && 'in' in filter) {
    const allowed = (filter as { in: unknown }).in;
    return Array.isArray(allowed) && allowed.includes(rowStatus);
  }
  return false;
}

function matchesWhere(row: FakeRow, where: Record<string, unknown> | undefined): boolean {
  if (!where) return true;
  if ('status' in where && !matchesStatus(row.status, where.status)) return false;
  if ('allowSpectators' in where && row.allowSpectators !== where.allowSpectators) return false;
  if ('maxPlayers' in where && row.maxPlayers !== where.maxPlayers) return false;
  if ('player2Id' in where && row.player2Id !== where.player2Id) return false;
  if ('player3Id' in where && row.player3Id !== where.player3Id) return false;
  if ('player4Id' in where && row.player4Id !== where.player4Id) return false;
  if (Array.isArray(where.OR) && !where.OR.some((clause) => matchesWhere(row, clause)))
    return false;
  if (where.NOT && matchesWhere(row, where.NOT as Record<string, unknown>)) return false;
  if ('winnerId' in where) {
    const wf = where.winnerId;
    if (wf === null && row.winnerId !== null) return false;
    if (wf && typeof wf === 'object' && 'not' in wf && (wf as { not: unknown }).not === null) {
      if (row.winnerId === null) return false;
    }
  }
  if ('outcome' in where) {
    const of = where.outcome;
    if (typeof of === 'string' && row.outcome !== of) return false;
    if (of && typeof of === 'object' && 'in' in of) {
      const allowed = (of as { in: unknown }).in;
      if (!Array.isArray(allowed) || !allowed.includes(row.outcome)) return false;
    }
    if (of && typeof of === 'object' && 'not' in of && (of as { not: unknown }).not === null) {
      if (row.outcome === null) return false;
    }
  }
  if (Array.isArray(where.AND)) {
    for (const clause of where.AND) {
      if (!matchesWhere(row, clause as Record<string, unknown>)) return false;
    }
  }
  return true;
}

function makeHumanVsAiRow(
  id: string,
  status: FakeRow['status'],
  boardType: FakeRow['boardType'],
  winnerId: string | null,
  outcome: string,
  endedAt: Date
): FakeRow {
  return {
    id,
    boardType,
    maxPlayers: 2,
    status,
    outcome,
    winnerId,
    isRated: false,
    allowSpectators: true,
    player1Id: 'human-1',
    player2Id: null,
    player3Id: null,
    player4Id: null,
    recordMetadata: {
      recordVersion: '1.0.0',
      createdAt: endedAt.toISOString(),
      source: 'human_vs_ai',
      tags: ['human_vs_ai'],
    },
    finalState: {
      boardType,
      players: [
        { playerNumber: 1, eliminatedRings: 5, territorySpaces: 12 },
        { playerNumber: 2, eliminatedRings: 2, territorySpaces: 4 },
      ],
      board: { stacks: new Map() },
      winner: winnerId ? 1 : 2,
      totalRingsEliminated: 7,
    },
    gameState: {
      aiOpponents: {
        count: 1,
        difficulty: [5],
        mode: 'service',
        aiType: 'mcts',
      },
    },
    createdAt: new Date(endedAt.getTime() - 60_000),
    startedAt: new Date(endedAt.getTime() - 60_000),
    endedAt,
    moves: [],
    player1: { id: 'human-1', username: 'RealHumanName', rating: 1500 },
    player2: null,
    player3: null,
    player4: null,
  };
}

describe('finished game status parity in public stats and human-vs-AI export', () => {
  const mockedGetDatabaseClient = getDatabaseClient as jest.Mock;

  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('includes finished games alongside completed games in GET /api/stats gamesPlayed', async () => {
    const rows: FakeRow[] = [
      makeHumanVsAiRow(
        'g-comp',
        'completed',
        'square8',
        'human-1',
        'ring_elimination',
        new Date('2026-12-01T10:00:00Z')
      ),
      makeHumanVsAiRow(
        'g-fin',
        'finished',
        'hex8',
        null,
        'territory_control',
        new Date('2026-12-02T10:00:00Z')
      ),
      makeHumanVsAiRow(
        'g-aband',
        'abandoned',
        'square8',
        null,
        'abandonment',
        new Date('2026-12-03T10:00:00Z')
      ),
      makeHumanVsAiRow(
        'g-active',
        'active',
        'square8',
        null,
        'ring_elimination',
        new Date('2026-12-04T10:00:00Z')
      ),
    ];
    const count = jest.fn(
      async ({ where }: { where: Record<string, unknown> }) =>
        rows.filter((r) => matchesWhere(r, where)).length
    );
    mockedGetDatabaseClient.mockReturnValue({ game: { count } });

    const router = setupRoutes({
      getPublicStats: jest.fn().mockReturnValue({ playersOnline: 3, activeGames: 1 }),
    } as unknown as WebSocketServer);

    const payload = await new Promise<{ gamesPlayed: number | null }>((resolve, reject) => {
      router(
        { method: 'GET', url: '/stats' } as Request,
        { json: resolve } as unknown as Response,
        (err?: unknown) => reject(err ?? new Error('Missing stats route'))
      );
    });

    expect(count).toHaveBeenCalledWith({ where: { status: { in: ['completed', 'finished'] } } });
    expect(payload.gamesPlayed).toBe(2);
  });

  function useGames(rows: FakeRow[]) {
    const mockDb = {
      game: {
        count: jest.fn(
          async ({ where }: { where: Record<string, unknown> }) =>
            rows.filter((r) => matchesWhere(r, where)).length
        ),
        findMany: jest.fn(
          async ({
            where,
            take,
          }: {
            where: Record<string, unknown> & { id?: { gt: string } };
            take?: number;
          }) => {
            const matched = rows.filter(
              (r) => matchesWhere(r, where) && (!where.id || r.id > where.id.gt)
            );
            return matched.slice(0, take);
          }
        ),
        groupBy: jest.fn(async ({ where }: { where: Record<string, unknown> }) => {
          const counts = new Map<string, number>();
          for (const row of rows.filter((r) => matchesWhere(r, where))) {
            counts.set(row.boardType, (counts.get(row.boardType) ?? 0) + 1);
          }
          return Array.from(counts.entries()).map(([boardType, _count]) => ({
            boardType,
            _count,
          }));
        }),
        findFirst: jest.fn(async ({ where }: { where: Record<string, unknown> }) => {
          const matched = rows
            .filter((r) => matchesWhere(r, where) && r.endedAt !== null)
            .sort((a, b) => (b.endedAt?.getTime() ?? 0) - (a.endedAt?.getTime() ?? 0));
          return matched[0] ? { endedAt: matched[0].endedAt } : null;
        }),
      },
    };
    mockedGetDatabaseClient.mockReturnValue(mockDb);
    return mockDb.game;
  }

  it('counts human and AI tiebreak winners once and keeps a genuine draw', async () => {
    const date = new Date('2026-12-04T10:00:00Z');
    const humanWin = makeHumanVsAiRow('human', 'completed', 'square8', 'human-1', 'draw', date);
    const aiWin = makeHumanVsAiRow('computer', 'finished', 'hex8', null, 'draw', date);
    const draw = makeHumanVsAiRow('draw', 'completed', 'hex8', null, 'draw', date);
    draw.finalState = { winner: null };
    draw.gameState = { result: { reason: 'draw' } };
    useGames([humanWin, aiWin, draw]);

    const stats = await new GameRecordRepository().getHumanVsAiStats();
    expect(stats).toEqual({
      totalGames: 3,
      humanWins: 1,
      aiWins: 1,
      draws: 1,
      byBoardType: { square8: 1, hex8: 2 },
      latestGameAt: date,
    });
  });

  it('counts awarded departures without awarding an undecided or hidden game', async () => {
    const date = new Date('2026-12-04T10:00:00Z');
    const bot = makeHumanVsAiRow('bot', 'completed', 'square8', null, 'abandonment', date);
    bot.gameState = JSON.stringify({ result: { reason: 'abandonment', winner: 2 } });
    const human = makeHumanVsAiRow('human', 'finished', 'square8', 'human-1', 'abandonment', date);
    const undecided = { ...bot, id: 'none', maxPlayers: 3, gameState: {}, finalState: {} };
    useGames([
      bot,
      human,
      undecided,
      { ...bot, id: 'hidden', allowSpectators: false },
      { ...bot, id: 'dropped', status: 'abandoned' },
    ]);

    expect(await new GameRecordRepository().getHumanVsAiStats()).toMatchObject({
      totalGames: 3,
      humanWins: 1,
      aiWins: 1,
      draws: 0,
    });
  });

  it.each([3, 4])('keeps a removed human winner in a decisive %ip game', async (maxPlayers) => {
    const date = new Date('2026-12-04T10:00:00Z');
    const row = makeHumanVsAiRow('removed', 'completed', 'square8', null, 'resignation', date);
    row.maxPlayers = maxPlayers;
    const winner = maxPlayers - 1;
    row.player2Id = maxPlayers === 4 ? 'human-2' : null;
    row.finalState = { winner, players: [{ playerNumber: winner, type: 'human' }] };
    const bot = { ...row, id: 'bot', finalState: { winner: maxPlayers } };
    const full = { ...bot, id: 'full', [`player${winner}Id`]: 'present' };
    useGames([row, bot, full]);

    expect(await new GameRecordRepository().getHumanVsAiStats()).toMatchObject({
      totalGames: 3,
      humanWins: 1,
      aiWins: 2,
      draws: 0,
    });
  });

  it('reads saved result seats across batches without including private games or guessing invalid winners', async () => {
    const date = new Date('2026-12-04T10:00:00Z');
    const rows = Array.from({ length: 21 }, (_, i) =>
      makeHumanVsAiRow(`g-${100 + i}`, 'completed', 'hex8', null, 'draw', date)
    );
    for (const row of rows) {
      row.finalState = {};
      row.gameState = JSON.stringify({ result: { reason: 'game_completed', winner: 2 } });
    }
    rows[0].allowSpectators = false;
    rows[1].gameState = { result: { winner: 5, reason: 'game_completed' } };
    rows[2].gameState = '{broken';
    const removed = makeHumanVsAiRow('g-121', 'finished', 'hex8', null, 'draw', date);
    removed.maxPlayers = 3;
    removed.finalState = { winner: 2, players: [{ playerNumber: 2, type: 'human' }] };
    const db = useGames([...rows, removed]);
    const stats = await new GameRecordRepository().getHumanVsAiStats(date);
    expect(stats).toMatchObject({ totalGames: 21, aiWins: 18, humanWins: 1, draws: 0 });
    expect(db.findMany).toHaveBeenCalledTimes(2);
    for (const [query] of db.findMany.mock.calls) {
      expect(query.where).toMatchObject({
        allowSpectators: true,
        recordMetadata: { path: ['source'], equals: 'human_vs_ai' },
        AND: expect.arrayContaining([expect.objectContaining({ endedAt: { gte: date } })]),
        winnerId: null,
        OR: expect.arrayContaining([{ outcome: { in: ['draw', 'abandonment'] } }]),
      });
    }
  });

  it('counts, exports, and aggregates finished human-vs-AI games while still excluding abandoned ones', async () => {
    const rows: FakeRow[] = [
      makeHumanVsAiRow(
        'g-comp',
        'completed',
        'square8',
        'human-1',
        'ring_elimination',
        new Date('2026-12-01T10:00:00Z')
      ),
      makeHumanVsAiRow(
        'g-fin',
        'finished',
        'hex8',
        null,
        'territory_control',
        new Date('2026-12-02T10:00:00Z')
      ),
      makeHumanVsAiRow(
        'g-aband',
        'abandoned',
        'square8',
        null,
        'abandonment',
        new Date('2026-12-03T10:00:00Z')
      ),
    ];

    useGames(rows);
    const repo = new GameRecordRepository();

    await expect(repo.countHumanVsAiGames()).resolves.toBe(2);

    const exported: Array<{ id: string; players: Array<{ username: string }> }> = [];
    for await (const line of repo.exportHumanVsAiGamesAsJsonl()) {
      exported.push(JSON.parse(line));
    }
    expect(exported.map((r) => r.id)).toEqual(['g-comp', 'g-fin']);
    expect(exported.every((r) => r.players[0].username === 'Player 1')).toBe(true);

    const stats = await repo.getHumanVsAiStats();
    expect(stats).toEqual({
      totalGames: 2,
      humanWins: 1,
      aiWins: 1,
      draws: 0,
      byBoardType: { square8: 1, hex8: 1 },
      latestGameAt: new Date('2026-12-02T10:00:00Z'),
    });
  });
});
