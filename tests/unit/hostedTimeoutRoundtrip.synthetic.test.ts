import type { Move as Row } from '@prisma/client';
import { getDatabaseClient } from '../../src/server/database/connection';
import { GamePersistenceService } from '../../src/server/services/GamePersistenceService';
import { GameRecordRepository } from '../../src/server/services/GameRecordRepository';
import { HostedHistoryConflict } from '../../src/server/services/hostedHistory';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import { reconstructStateAtMoveWithOptions as replay } from '../../src/shared/engine/replayHelpers';
import { scorePosition } from '../../src/shared/engine/finalScore';
import type { Move } from '../../src/shared/types/game';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: jest.fn() }));
jest.mock('../../src/server/utils/logger', () => ({ logger: {} }));
jest.mock('../../src/server/routes/user', () => ({}));
jest.mock('../../src/server/services/RatingService', () => ({}));
jest.mock('../../src/server/services/AIUserService', () => ({}));

const rules = { turnProtocol: 'explicit-v2', departureProtocol: 'r185-v1' } as const;
async function save(
  boardType: 'square8' | 'hex8',
  numPlayers: number,
  options?: { prior: 'resign' | 'timeout'; winner?: number }
) {
  const config = { boardType, numPlayers, gameId: 'synthetic', strictReplay: true };
  const start = new CanonicalReplayEngine(config).getState();
  const players = start.players.map((p, i) => ({
    ...p,
    id: 's' + (i + 1),
    username: 'P' + (i + 1),
    type: 'human' as const,
  }));
  const engine = new CanonicalReplayEngine({
    ...config,
    initialState: { ...start, players, rulesOptions: rules },
  });
  const rows: Row[] = [];
  const saved = {
    id: config.gameId,
    boardType,
    maxPlayers: numPlayers,
    createdAt: new Date(0),
    isRated: false,
    gameState: JSON.stringify({ rulesOptions: rules }),
    winnerId: null as null | string,
    status: 'active',
    moves: rows,
    player1Id: 's1',
    player2Id: 's2',
    player3Id: numPlayers >= 3 ? 's3' : null,
    player4Id: numPlayers >= 4 ? 's4' : null,
    player1: players[0],
    player2: players[1],
    player3: players[2],
    player4: players[3],
  };
  const tx = {
    game: {
      findUniqueOrThrow: async () => saved,
      findUnique: async () => saved,
      update: async ({ data }: { data: object }) => Object.assign(saved, data),
    },
    move: {
      findFirst: async () => rows.at(-1) ?? null,
      createMany: async ({ data }: { data: Row[] }) => {
        for (const item of data) rows.push({ ...item, id: 'r' + item.moveNumber });
        return { count: data.length };
      },
    },
    $queryRaw: async () => [],
  };
  (getDatabaseClient as jest.Mock).mockReturnValue({
    ...tx,
    $transaction: (fn: (arg: typeof tx) => unknown) => fn(tx),
  });
  for (let n = 1; n < numPlayers; n++) {
    const state = engine.getState();
    const player = state.currentPlayer;
    const move: Move = {
      id: 'm' + n,
      player,
      moveNumber: n,
      type: n === numPlayers - 1 ? 'timeout' : (options?.prior ?? 'resign'),
      to: { x: 0, y: 0 },
      timestamp: new Date(n * 1000),
      thinkTime: 0,
    };
    const next = await engine.applyMove(move);
    expect(next.success).toBe(true);
    const result =
      n === numPlayers - 1
        ? { reason: 'timeout' as const, winner: numPlayers, finalScore: scorePosition(next.state) }
        : undefined;
    if (result) expect(next.victoryResult).toMatchObject({ reason: 'timeout', winner: numPlayers });
    // Simulate an inconsistent terminal handoff to the writer, without editing
    // any rows, hashes or metadata after commit. Preserve all departure actions.
    let committed = next.state;
    if (result && options?.winner !== undefined) {
      expect(options.winner).toBeLessThan(player);
      const winner = options.winner;
      result.winner = winner;
      committed = { ...committed, winner, currentPlayer: winner };
    }
    await GamePersistenceService.commitTurn(
      config.gameId,
      [{ gameId: config.gameId, playerId: 's' + player, moveNumber: n, move }],
      committed,
      {},
      [],
      result
    );
  }
  expect(saved.status).toBe('completed');
  expect(saved.winnerId).toBe('s' + (options?.winner ?? numPlayers));
  expect(rows.at(-1)).toMatchObject({ moveType: 'timeout', playerId: 's' + (numPlayers - 1) });
  const read = () => new GameRecordRepository().getGameRecord(config.gameId);
  return { saved, read };
}

describe.each(['square8', 'hex8'] as const)('%s persisted departures', (board) => {
  it.each([2, 3, 4])(
    'replays %i seats, ending with the current player timing out',
    async (count) => {
      const { read } = await save(board, count);
      const record = await read();
      if (!record) throw new Error('No saved record');
      expect(record.metadata.eligibleForTraining).toBe(false);
      expect(record.rulesOptions).toMatchObject(rules);
      expect(record).toMatchObject({ outcome: 'timeout', winner: count, totalMoves: count - 1 });
      expect(replay(record, count - 2, {})).toMatchObject({
        currentPlayer: count - 1,
        gameStatus: 'active',
      });
      expect(replay(record, count - 1, {})).toMatchObject({
        currentPlayer: count,
        gameStatus: 'completed',
        winner: count,
      });
    }
  );
  it('keeps the last eligible seat after two earlier clock expiries', async () => {
    const { read } = await save(board, 4, { prior: 'timeout' });
    const record = await read();
    if (!record) throw new Error('No saved record');
    expect(record.moves.map((move) => move.type)).toEqual(['timeout', 'timeout', 'timeout']);
    expect(replay(record, 3, {})).toMatchObject({ gameStatus: 'completed', winner: 4 });
  });
  it('uses final rules when no checkpoint options exist', async () => {
    const { saved, read } = await save(board, 2);
    const snapshot = JSON.parse(saved.gameState);
    delete snapshot.rulesOptions;
    saved.gameState = JSON.stringify(snapshot);
    await expect(read()).resolves.toMatchObject({ winner: 2, rulesOptions: rules });
  });
  it('blocks a forged winner account', async () => {
    const { saved, read } = await save(board, 2);
    saved.winnerId = 's1';
    await expect(read()).rejects.toThrow('Saved winner disagrees with account');
  });
  it('rejects an earlier leaver recorded as the owner of the last clock', async () => {
    const { saved, read } = await save(board, 3);
    saved.moves[1].playerId = 's1';
    await expect(read()).rejects.toThrow(HostedHistoryConflict);
    await expect(read()).rejects.toThrow('move 2');
  });
  it.each([
    [3, 'resign', 1],
    [4, 'timeout', 1],
    [4, 'resign', 2],
  ] as const)(
    'blocks an impossible win in %i seats after %s by seat %i',
    async (count, prior, winner) => {
      const { saved, read } = await save(board, count, { prior, winner });
      const snapshot = JSON.parse(saved.gameState);
      expect(snapshot.result.winner).toBe(winner);
      expect(snapshot.currentPlayer).toBe(winner);
      expect(snapshot.moveHistory[winner - 1]).toMatchObject({ type: prior, player: winner });
      expect(saved.moves.at(-1)?.playerId).not.toBe(saved.winnerId);
      // Late rejection at the replay consumer is insufficient for repository callers.
      const returned = await read().catch((err: unknown) => {
        if (!(err instanceof HostedHistoryConflict)) throw err;
        return 'rejected' as const;
      });
      if (returned && returned !== 'rejected') {
        expect(returned.winner).toBe(winner);
        expect(() => replay(returned, count - 1, {})).toThrow(/winner disagrees with the board/);
      }
      expect(returned === 'rejected').toBe(true);
    }
  );
});
