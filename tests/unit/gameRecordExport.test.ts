/**
 * Unit tests for the GameRecord JSONL export pipeline.
 *
 * These tests validate:
 * - Mapping from DB rows (via GameRecordRepository.exportAsJsonl)
 *   into canonical GameRecord objects/JSONL lines.
 * - Basic CLI/filter helpers used by scripts/export-game-records-jsonl.ts.
 */

import fs from 'fs';
import os from 'os';
import path from 'path';
import { Prisma } from '@prisma/client';

import {
  gameRecordRepository,
  type GameRecordFilter,
} from '../../src/server/services/GameRecordRepository';
import { jsonlLineToGameRecord } from '../../src/shared/types/gameRecord';
import {
  buildFilterFromCliArgs,
  parseArgs,
  resolveOutputPath,
  runExport,
  type CliArgs,
} from '../../scripts/export-game-records-jsonl';
import * as SelfPlayService from '../../src/server/services/SelfPlayGameService';
import type { SerializedGameState } from '../../src/shared/engine/contracts/serialization';
import { selfPlayFixture } from '../utils/selfPlayDetail';

// Mock database client used by GameRecordRepository and self-play import
// to avoid touching a real database.
const mockGameFindMany = jest.fn();
const mockGameFindUnique = jest.fn();
const mockGameCreate = jest.fn();
const mockGameUpdate = jest.fn();
const mockMoveCreate = jest.fn();
const mockReplayBatch = jest.fn();
const mockTransaction = jest.fn((execute) =>
  execute({
    game: { create: mockGameCreate, update: mockGameUpdate },
    move: { createMany: mockReplayBatch },
  })
);
const mockUserFindUnique = jest.fn();
const mockUserCreate = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({
    $transaction: mockTransaction,
    game: {
      findMany: mockGameFindMany,
      findUnique: mockGameFindUnique,
      create: mockGameCreate,
      update: mockGameUpdate,
    },
    move: {
      create: mockMoveCreate,
    },
    user: {
      findUnique: mockUserFindUnique,
      create: mockUserCreate,
    },
  }),
}));

// Mock logger to keep test output clean.
jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    error: jest.fn(),
    warn: jest.fn(),
    debug: jest.fn(),
  },
}));

describe('GameRecordRepository.exportAsJsonl mapping', () => {
  beforeEach(() => {
    mockGameFindMany.mockReset();
    mockGameFindUnique.mockReset();
    mockGameCreate.mockReset();
    mockGameUpdate.mockReset();
    mockMoveCreate.mockReset();
    mockUserFindUnique.mockReset();
    mockUserCreate.mockReset();
  });

  const staleResult = {
    id: 'old-result',
    boardType: 'square8',
    maxPlayers: 2,
    createdAt: new Date(0),
    endedAt: new Date(500),
    player1Id: 'one',
    player2Id: 'two',
    player1: { username: 'One', rating: 1200 },
    player2: { username: 'Two', rating: 1200 },
    gameState: { result: { winner: 1, reason: 'resignation' } },
    finalState: { winner: 1 },
    winnerId: 'one',
    outcome: 'resignation',
    moves: [],
  };

  it.each(['waiting', 'active', 'paused', 'cancelled'])(
    'ignores old result fields when the game status is %s',
    async (status) => {
      mockGameFindUnique.mockResolvedValueOnce({ ...staleResult, status });
      await expect(gameRecordRepository.getGameRecord(staleResult.id)).resolves.toBeNull();
    }
  );

  it.each(['completed', 'finished', 'abandoned'])(
    'keeps complete %s records accessible by ID and in the list filter',
    async (status) => {
      const ending =
        status === 'abandoned'
          ? {
              gameState: { result: { reason: 'abandonment' } },
              finalState: {},
              winnerId: null,
              outcome: 'abandonment',
            }
          : {};
      mockGameFindUnique.mockResolvedValueOnce({ ...staleResult, ...ending, status });
      await expect(gameRecordRepository.getGameRecord(staleResult.id)).resolves.toMatchObject({
        id: staleResult.id,
        outcome: ending.outcome ?? staleResult.outcome,
      });
      mockGameFindMany.mockResolvedValueOnce([]);
      await gameRecordRepository.listGameRecords();
      expect(mockGameFindMany.mock.calls[0][0].where.status.in).toContain(status);
    }
  );

  it.each(['outcome', 'finalState'])(
    'keeps a terminal row without %s out of replay',
    async (field) => {
      mockGameFindUnique.mockResolvedValueOnce({
        ...staleResult,
        status: 'finished',
        [field]: null,
      });
      await expect(gameRecordRepository.getGameRecord(staleResult.id)).resolves.toBeNull();
    }
  );

  it('loads the same ordered moves and selected player fields for all full records only', async () => {
    mockGameFindUnique.mockResolvedValue(null);
    mockGameFindMany.mockResolvedValue([]);
    await gameRecordRepository.getGameRecord('sample');
    await gameRecordRepository.exportAsJsonl().next();
    await gameRecordRepository.exportHumanVsAiGamesAsJsonl().next();
    await gameRecordRepository.listGameRecords();

    const player = { select: { username: true, rating: true } };
    const include = {
      moves: {
        orderBy: { moveNumber: 'asc' },
        include: { player: { select: { username: true } } },
      },
      player1: player,
      player2: player,
      player3: player,
      player4: player,
      winner: { select: { username: true } },
    };
    expect(mockGameFindUnique).toHaveBeenCalledWith({ where: { id: 'sample' }, include });
    const [all, evaluation, summaries] = mockGameFindMany.mock.calls;
    expect(all[0].include).toEqual(include);
    expect(evaluation[0].include).toEqual(include);
    expect(summaries[0].include).toEqual({
      _count: { select: { moves: true } },
      moves: { where: { moveType: 'swap_sides' }, select: { moveNumber: true } },
    });
  });

  it('maps a completed DB game row into a canonical GameRecord JSONL line', async () => {
    const createdAt = new Date('2024-01-15T10:00:00Z');
    const startedAt = new Date('2024-01-15T10:05:00Z');
    const endedAt = new Date('2024-01-15T10:10:00Z');

    // Minimal Game row with relations matching GameWithRelations shape.
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const sampleGame: any = {
      id: 'game-1',
      boardType: 'square8',
      maxPlayers: 2,
      isRated: true,
      rngSeed: 123,
      status: 'completed',
      createdAt,
      startedAt,
      endedAt,
      finalState: { some: 'state' },
      gameState: JSON.stringify({
        rulesOptions: { lpsRoundsRequired: 4 },
        result: { winner: 1, reason: 'ring_elimination' },
      }),
      finalScore: {
        ringsEliminated: { 1: 5, 2: 3 },
        territorySpaces: { 1: 8, 2: 4 },
        ringsRemaining: { 1: 13, 2: 15 },
      },
      outcome: 'ring_elimination',
      recordMetadata: {
        recordVersion: '1.0.0',
        createdAt: endedAt.toISOString(),
        source: 'online_game',
        tags: ['test'],
      },
      moves: [
        {
          id: 'm1',
          moveNumber: 1,
          moveType: 'place_ring',
          moveData: {
            player: 1,
            type: 'place_ring',
            to: { x: 3, y: 3 },
            placementCount: 1,
            thinkTime: 500,
          },
          timestamp: new Date('2024-01-15T10:05:30Z'),
          player: { username: 'Alice' },
        },
        {
          id: 'm2',
          moveNumber: 2,
          moveType: 'move_stack',
          moveData: {
            player: 2,
            type: 'move_stack',
            eliminationContext: 'line',
            extractionStacks: [],
            from: { x: 3, y: 3 },
            to: { x: 4, y: 4 },
            thinkTime: 700,
            captureTarget: { x: 4, y: 4 },
            formedLines: [
              {
                player: 2,
                length: 2,
                direction: { x: 1, y: 1 },
                positions: [
                  { x: 4, y: 4 },
                  { x: 5, y: 5 },
                ],
              },
            ],
            collapsedMarkers: [{ x: 4, y: 4 }],
          },
          timestamp: new Date('2024-01-15T10:06:00Z'),
          player: { username: 'Bob' },
        },
      ],
      player1: { username: 'Alice', rating: 1600 },
      player2: { username: 'Bob', rating: 1500 },
      player3: null,
      player4: null,
      winner: { username: 'Alice' },
    };

    let lastWhere: unknown;
    let lastTake: number | undefined;
    let lastSkip: number | undefined;

    mockGameFindMany.mockImplementation(
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      ({ where, take, skip }: any) => {
        lastWhere = where;
        lastTake = take;
        lastSkip = skip;

        // Single page of results followed by empty page.
        if (skip && skip > 0) {
          return [];
        }
        return [sampleGame];
      }
    );

    const filter: GameRecordFilter = {
      // BoardType is a string union under the hood; using string literal here is sufficient.
      boardType: 'square8',
      isRated: true,
      limit: 1,
    };

    const lines: string[] = [];
    for await (const line of gameRecordRepository.exportAsJsonl(filter)) {
      lines.push(line);
    }

    expect(lines).toHaveLength(1);

    const record = jsonlLineToGameRecord(lines[0]);

    // Top-level fields
    expect(record.id).toBe('game-1');
    expect(record.boardType).toBe('square8');
    expect(record.numPlayers).toBe(2);
    expect(record.isRated).toBe(true);
    expect(record.rngSeed).toBe(123);
    expect(record.rulesOptions).toEqual({ lpsRoundsRequired: 4 });
    expect(record.moves[1]).toMatchObject({ eliminationContext: 'line', extractionStacks: [] });

    // Players
    expect(record.players).toHaveLength(2);
    expect(record.players[0]).toMatchObject({
      playerNumber: 1,
      username: 'Alice',
      playerType: 'human',
      ratingBefore: 1600,
    });
    expect(record.players[1]).toMatchObject({
      playerNumber: 2,
      username: 'Bob',
      playerType: 'human',
      ratingBefore: 1500,
    });

    // Outcome & score
    expect(record.winner).toBe(1);
    expect(record.outcome).toBe('ring_elimination');
    expect(record.finalScore.ringsEliminated[1]).toBe(5);
    expect(record.finalScore.ringsEliminated[2]).toBe(3);

    // Timing
    expect(record.totalMoves).toBe(2);
    expect(record.totalDurationMs).toBeGreaterThan(0);

    // Moves – ensure mapping from moveData -> MoveRecord is conservative and structured.
    expect(record.moves).toHaveLength(2);
    expect(record.moves[0]).toMatchObject({
      moveNumber: 1,
      player: 1,
      type: 'place_ring',
      thinkTimeMs: 500,
      to: { x: 3, y: 3 },
      placementCount: 1,
    });
    expect(record.moves[1]).toMatchObject({
      moveNumber: 2,
      player: 2,
      type: 'move_stack',
      thinkTimeMs: 700,
      from: { x: 3, y: 3 },
      to: { x: 4, y: 4 },
      captureTarget: { x: 4, y: 4 },
    });

    // Metadata
    expect(record.metadata.source).toBe('online_game');
    expect(record.metadata.tags).toEqual(['test']);

    // Underlying Prisma filter & pagination honour the GameRecordFilter.
    expect(lastWhere).toMatchObject({
      boardType: 'square8',
      isRated: true,
      finalState: { not: Prisma.DbNull },
      outcome: { not: null },
    });
    expect(lastTake).toBe(1);
    expect(lastSkip).toBe(0);
  });
});

describe('export-game-records-jsonl CLI helpers', () => {
  it.each(['square8', 'square19', 'hex8', 'hexagonal'])(
    'preserves the %s board and exact output path',
    (board) => {
      const args = parseArgs([
        'node',
        'export',
        '--board-type=' + board,
        '--output=dir/board=' + board + '.jsonl',
      ]);
      expect(args?.boardType).toBe(board);
      expect(args?.output).toBe('dir/board=' + board + '.jsonl');
    }
  );

  it.each([
    ['--board-type', 'square10'],
    ['--boardtype', 'square8'],
    ['--rtaed-only'],
    ['--limit', '1.5'],
    ['--limit=12games'],
    ['--limit=9007199254740992'],
    ['--rated-only=maybe'],
    ['--since=2026-03-02', '--until=2026-03-01'],
  ])('refuses invalid filters instead of silently changing the export (%s)', (...flags) => {
    const report = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      expect(parseArgs(['node', 'export', ...flags])).toBeNull();
    } finally {
      report.mockRestore();
    }
  });

  it.each([
    ['true', true],
    ['false', false],
    ['1', true],
    ['0', false],
  ] as const)('retains explicit --rated-only %s', (flag, expected) => {
    expect(parseArgs(['node', 'export', '--rated-only', flag])?.ratedOnly).toBe(expected);
    expect(parseArgs(['node', 'export', '--rated-only=' + flag])?.ratedOnly).toBe(expected);
  });

  it('parses CLI arguments into CliArgs and builds a matching GameRecordFilter', () => {
    const sinceIso = '2024-01-01T00:00:00Z';
    const untilIso = '2024-02-01T00:00:00Z';

    const argv = [
      'node',
      'export-game-records-jsonl.ts',
      '--output',
      'custom.jsonl',
      '--board-type',
      'square8',
      '--limit',
      '10',
      '--rated-only',
      '--since',
      sinceIso,
      '--until',
      untilIso,
    ];

    const args = parseArgs(argv);
    expect(args).not.toBeNull();

    const nonNullArgs = args as CliArgs;
    expect(nonNullArgs.output).toBe('custom.jsonl');
    expect(nonNullArgs.boardType).toBe('square8');
    expect(nonNullArgs.limit).toBe(10);
    expect(nonNullArgs.ratedOnly).toBe(true);

    const expectedSince = new Date(sinceIso);
    const expectedUntil = new Date(untilIso);

    expect(nonNullArgs.since?.getTime()).toBe(expectedSince.getTime());
    expect(nonNullArgs.until?.getTime()).toBe(expectedUntil.getTime());

    const filter = buildFilterFromCliArgs(nonNullArgs);
    expect(filter.boardType).toBe('square8');
    expect(filter.isRated).toBe(true);
    expect(filter.limit).toBe(10);
    expect(filter.fromDate?.getTime()).toBe(expectedSince.getTime());
    expect(filter.toDate?.getTime()).toBe(expectedUntil.getTime());
  });

  it('resolves a default output path when --output is omitted', () => {
    const resolved = resolveOutputPath(undefined);

    // Should be absolute and end with the expected directory & extension.
    expect(path.isAbsolute(resolved)).toBe(true);
    expect(resolved).toContain(path.join('results', 'game-records'));
    expect(resolved.endsWith('.jsonl')).toBe(true);
  });
});

describe('game record JSONL files', () => {
  let dir: string;
  let output: string;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-jsonl-'));
    output = path.join(dir, 'export.jsonl');
  });
  afterEach(() => {
    jest.restoreAllMocks();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('publishes complete UTF-8 lines only after the last game', async () => {
    const rows = [JSON.stringify({ id: '棋', moves: 'a'.repeat(128 * 1024) }), '{"id":"b"}'];
    const read = jest
      .spyOn(gameRecordRepository, 'exportAsJsonl')
      .mockImplementation(async function* () {
        yield rows[0];
        await fs.promises.readdir(dir);
        expect(fs.existsSync(output)).toBe(false);
        yield rows[1];
      });
    await expect(runExport({ boardType: 'hex8' }, output)).resolves.toBe(2);
    expect(read).toHaveBeenCalledWith({ boardType: 'hex8' });
    expect(fs.readFileSync(output, 'utf8')).toBe(rows.join('\n') + '\n');
    expect(fs.readdirSync(dir)).toEqual(['export.jsonl']);
  });

  it('leaves no partial file when validation fails on a later game', async () => {
    jest.spyOn(gameRecordRepository, 'exportAsJsonl').mockImplementation(async function* () {
      yield '{"id":"first"}';
      await fs.promises.readdir(dir);
      throw new Error('incomplete history');
    });
    await expect(runExport({}, output)).rejects.toThrow('incomplete history');
    expect(fs.readdirSync(dir)).toEqual([]);
  });

  it('rejects an existing file before reading any games', async () => {
    fs.writeFileSync(output, 'previous');
    const read = jest
      .spyOn(gameRecordRepository, 'exportAsJsonl')
      .mockImplementation(async function* () {
        yield '{"id":"new"}';
      });
    await expect(runExport({}, output)).rejects.toThrow();
    expect(fs.readFileSync(output, 'utf8')).toBe('previous');
    expect(read).not.toHaveBeenCalled();
  });

  it('leaves a concurrent writer intact even after our first row', async () => {
    jest.spyOn(gameRecordRepository, 'exportAsJsonl').mockImplementation(async function* () {
      yield '{"id":"first"}';
      await fs.promises.readdir(dir);
      fs.writeFileSync(output, 'other export');
      yield '{"id":"second"}';
    });
    await expect(runExport({}, output)).rejects.toMatchObject({ code: 'EEXIST' });
    expect(fs.readFileSync(output, 'utf8')).toBe('other export');
    expect(fs.readdirSync(dir)).toEqual(['export.jsonl']);
  });

  it('reports a sink error and cleans up the staging directory', async () => {
    const create = fs.createWriteStream;
    jest.spyOn(fs, 'createWriteStream').mockImplementationOnce(() => create(dir));
    jest.spyOn(gameRecordRepository, 'exportAsJsonl').mockImplementation(async function* () {
      yield '{"id":"first"}';
    });
    await expect(runExport({}, output)).rejects.toMatchObject({ code: expect.any(String) });
    expect(fs.readdirSync(dir)).toEqual([]);
  });

  it('publishes an empty result in a new directory', async () => {
    mockGameFindMany.mockResolvedValueOnce([]);
    const empty = path.join(dir, 'new', 'empty.jsonl');
    await expect(runExport({}, empty)).resolves.toBe(0);
    expect(fs.readFileSync(empty, 'utf8')).toBe('');
  });
});

describe('SelfPlayGameService.importSelfPlayGameAsGameRecord', () => {
  beforeEach(() => {
    mockTransaction.mockClear();
    mockGameCreate.mockReset().mockResolvedValue({ id: 'imported-game-1' });
    mockGameUpdate.mockReset().mockResolvedValue({});
    mockUserFindUnique.mockReset().mockResolvedValue({ id: 'ai-user-1' });
    mockReplayBatch.mockReset();
  });

  it('imports a self-play game and saves a GameRecord with source "self_play"', async () => {
    const { detail, final } = selfPlayFixture();

    mockUserFindUnique.mockResolvedValueOnce(null);
    mockUserCreate.mockResolvedValueOnce({ id: 'ai-user-1' });

    const stubService = {
      getGame: jest.fn().mockReturnValue(detail),
      getStateAtMove: jest.fn().mockReturnValue(final),
    };

    stubService.getGame.mockReturnValueOnce({ ...detail, terminationReason: null });
    await expect(
      SelfPlayService.importSelfPlayGameAsGameRecord(
        { dbPath: '/tmp/selfplay/games.db', gameId: 'sp-1' },
        stubService
      )
    ).rejects.toThrow('termination reason');
    expect(mockTransaction).not.toHaveBeenCalled();

    stubService.getStateAtMove.mockReturnValueOnce(null);
    await expect(
      SelfPlayService.importSelfPlayGameAsGameRecord(
        { dbPath: '/tmp/selfplay/games.db', gameId: 'sp-1' },
        stubService
      )
    ).rejects.toThrow('terminal result');
    expect(mockGameCreate).not.toHaveBeenCalled();

    mockReplayBatch
      .mockResolvedValueOnce({ count: 0 })
      .mockResolvedValueOnce({ count: detail.totalMoves });
    await expect(
      SelfPlayService.importSelfPlayGameAsGameRecord(
        { dbPath: '/tmp/selfplay/games.db', gameId: 'sp-1' },
        stubService
      )
    ).rejects.toThrow('Incomplete replay import');
    expect(mockGameUpdate).not.toHaveBeenCalled();

    const gameId = await SelfPlayService.importSelfPlayGameAsGameRecord(
      {
        dbPath: '/tmp/selfplay/games.db',
        gameId: 'sp-1',
      },
      stubService
    );

    expect(gameId).toBe('imported-game-1');
    expect(mockTransaction).toHaveBeenCalledTimes(2);
    expect(mockReplayBatch).toHaveBeenCalledWith({
      data: expect.arrayContaining([
        expect.objectContaining({ moveNumber: 1, gameId, playerId: 'ai-user-1' }),
        expect.objectContaining({ moveNumber: detail.totalMoves, gameId, playerId: 'ai-user-1' }),
      ]),
    });

    // One of the Game.update calls should be the GameRecordRepository.saveGameRecord
    // write, which includes recordMetadata with source/tags for self-play.
    const metadata = mockGameUpdate.mock.calls
      .map(([arg]) => arg.data.recordMetadata)
      .find(Boolean);
    expect(metadata).toBeDefined();
    expect(metadata.source).toBe('self_play');
    expect(metadata.tags).toEqual(
      expect.arrayContaining([
        'self_play',
        'import:selfplay_sqlite',
        'db:games.db',
        'selfplay_game_id:sp-1',
        'selfplay_source:self_play_pipeline',
        'players:2',
        'winner_seat:1',
        'termination:ring_elimination',
      ])
    );
  });

  it.each([2, 3, 4])(
    'keeps all %i AI seats through a compact replay, import and read',
    async (count) => {
      const { detail } = selfPlayFixture(count);
      const start = detail.initialState as SerializedGameState;
      const service = new SelfPlayService.SelfPlayGameService();
      const read = jest.spyOn(service, 'getGame').mockReturnValueOnce(detail).mockReturnValue(null);
      const options = { dbPath: 'synthetic.db', gameId: detail.gameId };
      mockReplayBatch.mockResolvedValue({ count: detail.totalMoves });

      const id = await SelfPlayService.importSelfPlayGameAsGameRecord(options, service);
      expect(read).toHaveBeenCalledTimes(1);
      // No human accounts own these seats. Read the actual writes as a completed row.
      mockGameFindUnique.mockResolvedValueOnce({
        id,
        player1Id: null,
        player2Id: null,
        player3Id: null,
        player4Id: null,
        ...mockGameCreate.mock.calls[0][0].data,
        ...Object.assign({}, ...mockGameUpdate.mock.calls.map(([arg]) => arg.data)),
        moves: mockReplayBatch.mock.calls[0][0].data,
      });
      const record = await gameRecordRepository.getGameRecord(id);
      expect(record?.players.map((p) => [p.playerType, p.username])).toEqual(
        detail.players.map((p) => ['ai', 'AI Player ' + p.playerNumber])
      );
      expect(record?.winner).toBe(detail.winner);
      expect(record?.totalMoves).toBe(detail.totalMoves);
      expect(record?.metadata.eligibleForTraining).toBe(false);
      expect(start.players.every((p) => p.type === undefined)).toBe(true);
    }
  );

  it('does not infer AI seats from missing, repeated or mixed player rows', async () => {
    const { detail } = selfPlayFixture();
    const [first, second] = detail.players;
    const service = new SelfPlayService.SelfPlayGameService();
    const read = jest.spyOn(service, 'getGame');
    const options = { dbPath: 'synthetic.db', gameId: detail.gameId };
    for (const players of [[first], [first, first], [first, { ...second, playerType: 'human' }]]) {
      read.mockReturnValue({ ...detail, players });
      const start = service.getStateAtMove(options.dbPath, detail.gameId, 0);
      expect(start?.players.map((p) => p.type)).toEqual(['human', 'human']);
      await expect(
        SelfPlayService.importSelfPlayGameAsGameRecord(options, service)
      ).rejects.toThrow(/player|seat/i);
    }
    expect(mockTransaction).not.toHaveBeenCalled();
  });

  it('does not replace an explicit human with a bot during strict import', async () => {
    const { detail } = selfPlayFixture();
    const start = detail.initialState as SerializedGameState;
    start.players[0].type = 'human';
    const service = new SelfPlayService.SelfPlayGameService();
    jest.spyOn(service, 'getGame').mockReturnValue(detail);
    mockReplayBatch.mockResolvedValue({ count: detail.totalMoves });
    const options = { dbPath: 'synthetic.db', gameId: detail.gameId };
    expect(service.getStateAtMove(options.dbPath, detail.gameId, 0)?.players[0].type).toBe('human');
    await expect(SelfPlayService.importSelfPlayGameAsGameRecord(options, service)).rejects.toThrow(
      /player|seat/i
    );
    expect(mockTransaction).not.toHaveBeenCalled();
  });
});

describe('Hosted opponent identity in game exports', () => {
  const read = async (mode: string, local: boolean, changed: boolean) => {
    const stamp = new Date('2026-12-16T00:00:00Z');
    const id = 'g-a1';
    const playerId = 'ai-g-a1-2';
    mockGameFindMany.mockReset().mockResolvedValueOnce([
      {
        id,
        boardType: 'hex8',
        maxPlayers: 3,
        createdAt: stamp,
        endedAt: stamp,
        isRated: false,
        status: 'completed',
        player1: { username: 'Human', rating: 1200 },
        player2: null,
        player3: null,
        gameState: JSON.stringify({
          aiOpponents: { count: 2, difficulty: [8, 7], mode, aiTypes: ['mcts', 'heuristic'] },
          _localOpponents: local ? [playerId] : [],
          _opponentChanges: changed
            ? [{ playerId, afterMove: 1, playerNumber: 2, aiTier: 8, reason: 'timeout' }]
            : [],
          _pendingAI: { offer: { hostId: 'private-host', offerId: 'private-nonce' } },
          result: { reason: 'resignation', winner: 2 },
        }),
        finalState: {},
        outcome: 'resignation',
        recordMetadata: {
          source: 'human_vs_ai',
          recordVersion: '1',
          createdAt: stamp,
          tags: ['unrated'],
          aiDifficulty: 8,
          aiType: 'mcts',
          eligibleForTraining: true,
        },
        moves: [
          {
            moveNumber: 1,
            moveType: 'place_ring',
            moveData: {
              player: 1,
              type: 'place_ring',
              placementCount: 1,
              to: { x: 0, y: 0, z: 0 },
            },
            timestamp: stamp,
          },
        ],
      },
    ]);
    const lines = [];
    for await (const line of gameRecordRepository.exportAsJsonl({ limit: 1 })) lines.push(line);
    expect(lines).toHaveLength(1);
    expect(lines[0]).not.toMatch(/private-host|private-nonce/);
    return jsonlLineToGameRecord(lines[0]);
  };
  it('keeps a change scoped to the actual AI seat and removes numbered level claims', async () => {
    const r = await read('service', true, true);
    expect(r.players[1]).toMatchObject({
      playerNumber: 2,
      aiMode: 'local_heuristic',
      requestedDifficulty: 8,
      localAfterMove: 1,
    });
    expect(r.players[1].aiDifficulty).toBeUndefined();
    expect(r.players[1].aiType).toBeUndefined();
    expect(r.players[2]).toMatchObject({
      playerNumber: 3,
      aiMode: 'service',
      aiDifficulty: 7,
      aiType: 'heuristic',
    });
    expect(r.metadata.tags).toContain('local_opponent');
    expect(r.metadata.aiDifficulty).toBeUndefined();
    expect(r.metadata.aiType).toBeUndefined();
    expect(r.metadata.eligibleForTraining).toBe(false);
  });
  it('distinguishes local setup from a legacy substitution without a known action', async () => {
    const setup = await read('local_heuristic', false, false);
    for (const seat of setup.players.slice(1))
      expect(seat).toMatchObject({ aiMode: 'local_heuristic', localAfterMove: 0 });
    const legacy = await read('service', true, false);
    expect(legacy.players[1].aiMode).toBe('local_heuristic');
    expect(legacy.players[1].localAfterMove).toBeUndefined();
  });
  it('keeps numbered opponents when no substitution occurred', async () => {
    const r = await read('service', false, false);
    expect(r.players[1]).toMatchObject({ aiMode: 'service', aiDifficulty: 8, aiType: 'mcts' });
    expect(r.metadata.tags).not.toContain('local_opponent');
    expect(r.metadata.eligibleForTraining).toBe(false);
  });
});
