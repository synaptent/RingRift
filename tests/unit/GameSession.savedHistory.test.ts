/**
 * The whole game is saved again with every turn. Its history must be saved without
 * the pictures of the whole board, or long games on large boards grow to 10 MB.
 */
import type { Move as Row } from '@prisma/client';
import { getDatabaseClient } from '../../src/server/database/connection';
import { GameSession } from '../../src/server/game/GameSession';
import type { GameEngine } from '../../src/server/game/GameEngine';
import { GameRecordRepository } from '../../src/server/services/GameRecordRepository';
import { hashGameStateSHA256 } from '../../src/shared/engine/core';
import type { GameHistoryEntry, GameState, PlayerChoice } from '../../src/shared/types/game';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: jest.fn() }));

const LISTINGS = [
  'boardBeforeSummary',
  'boardAfterSummary',
  'stateHashBefore',
  'stateHashAfter',
] as const;
const json = <T>(value: T): T => JSON.parse(JSON.stringify(value));

/** One game in a pretend database, as Prisma would return it. */
function database() {
  const rows: Row[] = [];
  const user = (n: number) => ({ id: `p${n}`, username: `Player${n}`, rating: 1200 });
  const game = {
    id: 'g',
    boardType: 'square8',
    maxPlayers: 2,
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    isRated: false,
    allowSpectators: true,
    status: 'active',
    gameState: '{}' as string,
    finalState: null as null | { history: GameHistoryEntry[]; board: { stacks: object } },
    outcome: null as null | string,
    winnerId: null as null | string,
    rngSeed: 7,
    createdAt: new Date(0),
    updatedAt: new Date(),
    player1Id: 'p1',
    player2Id: 'p2',
    player3Id: null,
    player4Id: null,
    player1: user(1),
    player2: user(2),
    moves: rows,
  };
  const db = {
    game: {
      findUnique: async () => ({ ...game, moves: [...rows] }),
      findUniqueOrThrow: async () => ({ ...game, ratingJob: null }),
      update: async ({ data }: { data: object }) => Object.assign(game, data),
    },
    move: {
      findFirst: async () => rows.at(-1) ?? null,
      createMany: async ({ data }: { data: Row[] }) => {
        for (const row of data) rows.push({ ...row, id: `r${row.moveNumber}` });
        return { count: data.length };
      },
    },
    $queryRaw: async () => [],
    $transaction: (write: (tx: unknown) => unknown) => write(db),
  };
  jest.mocked(getDatabaseClient).mockReturnValue(db as never);
  return game;
}

const sessions: GameSession[] = [];
const engineOf = (session: GameSession) =>
  (session as unknown as { gameEngine: GameEngine }).gameEngine;

async function open(): Promise<GameSession> {
  const io = { to: () => ({ emit: () => {} }), sockets: { adapter: { rooms: new Map() } } };
  const session = new GameSession('g', io as never, {} as never, new Map());
  sessions.push(session);
  await session.initialize();
  // Nobody has a page open here: every question gets its first option.
  session.getInteractionHandler().requestChoice = async (choice: PlayerChoice) => ({
    choiceId: choice.id,
    playerNumber: choice.playerNumber,
    choiceType: choice.type,
    selectedOption: choice.options[0],
  });
  return session;
}

/** Plays `turns` moves, or to the end. Always the same game. */
async function play(session: GameSession, turns = Infinity): Promise<GameState> {
  for (let n = 0; n < turns; n++) {
    const state = session.getGameState();
    if (state.gameStatus !== 'active') return state;
    const moves = engineOf(session).getValidMoves(state.currentPlayer);
    const move = moves[(state.moveHistory.length * 31) % moves.length];
    const player = state.players.find((p) => p.playerNumber === state.currentPlayer);
    await session.handlePlayerMoveById({ userId: player?.id } as never, move.id);
  }
  return session.getGameState();
}

function expectNoListings(history: GameHistoryEntry[], played: GameState) {
  // Everything else is still there, for every move.
  expect(history).toEqual(
    json(
      played.history.map((entry) => {
        const rest = { ...entry };
        for (const key of LISTINGS) delete rest[key];
        return rest;
      })
    )
  );
  for (const entry of history) for (const key of LISTINGS) expect(entry).not.toHaveProperty(key);
}

afterEach(() => {
  for (const session of sessions.splice(0)) session.terminate();
});

it('saves a whole game without the board pictures, and it can be read again', async () => {
  const game = database();
  const end = await play(await open());

  expect(end.moveHistory.length).toBeGreaterThan(40);
  expect(end.history[5].boardAfterSummary).toBeDefined();
  expect(game.status).toBe('completed');
  expectNoListings(JSON.parse(game.gameState).history, end);
  if (!game.finalState) throw new Error('No final state');
  expectNoListings(game.finalState.history, end);
  expect(Object.keys(game.finalState.board.stacks)).toHaveLength(end.board.stacks.size);
  expect(game.gameState.length / end.moveHistory.length).toBeLessThan(2048);

  const record = await new GameRecordRepository().getGameRecord('g');
  expect(record).toMatchObject({ winner: end.winner, totalMoves: end.moveHistory.length });
  const again = (await open()).getGameState();
  expect(hashGameStateSHA256(again)).toBe(hashGameStateSHA256(end));
});

it('goes on after an interruption exactly as without one', async () => {
  database();
  const whole = await play(await open());

  database();
  const first = await open();
  const before = await play(first, 25);
  first.terminate();
  const second = await open();
  expect(hashGameStateSHA256(second.getGameState())).toBe(hashGameStateSHA256(before));
  const end = await play(second);

  expect(end.gameStatus).toBe('completed');
  expect(hashGameStateSHA256(end)).toBe(hashGameStateSHA256(whole));
});

it('opens a game that was saved with the pictures, and saves it without them', async () => {
  const game = database();
  const session = await open();
  const before = await play(session, 25);
  session.terminate();
  // As the versions before this change saved it.
  game.gameState = JSON.stringify({ ...JSON.parse(game.gameState), history: before.history });
  const older = game.gameState.length;
  expect(JSON.parse(game.gameState).history[3]).toHaveProperty('stateHashAfter');

  const later = await open();
  expect(hashGameStateSHA256(later.getGameState())).toBe(hashGameStateSHA256(before));
  const after = await play(later, 1);

  expectNoListings(JSON.parse(game.gameState).history, after);
  expect(game.gameState.length).toBeLessThan(older);
  expect((await play(later)).gameStatus).toBe('completed');
});

// The original account keys do not swap. Older rows may rely on those keys
// instead of duplicating the colour number in the JSON move payload.
it.each([false, true])(
  'keeps legacy seats across restarts and new turns, swap %s',
  async (swap) => {
    const game = database();
    const header = JSON.stringify({ rulesOptions: { swapRuleEnabled: swap } });
    game.gameState = header;
    const first = await open();
    for (let n = 0; n < 8 && first.getGameState().currentPlayer === 1; n++) await play(first, 1);
    expect(first.getGameState().currentPlayer).toBe(2);
    if (swap) {
      const action = first.getValidMoves(2).find((move) => move.type === 'swap_sides');
      if (!action) throw new Error('Missing swap');
      await first.handlePlayerMoveById({ userId: 'p2' } as never, action.id);
    }
    const original = await play(first, 5);
    first.terminate();
    game.gameState = header;
    const expected = original.moveHistory.map((move) => move.player);
    for (const [i, row] of game.moves.entries()) {
      const { player, ...data } = row.moveData as Record<string, unknown>;
      expect(player).toBe(expected[i]);
      if (i === 1) continue; // A mixed prefix includes an explicitly numbered row.
      row.moveData = i % 2 === 0 ? JSON.stringify(data) : (data as Row['moveData']);
    }
    const prefix = json(game.moves);
    const last = game.moves[game.moves.length - 1];
    const owner = last.playerId;
    last.playerId = 'unknown';
    await expect(open()).rejects.toThrow('Invalid replay player at move ' + last.moveNumber);
    last.playerId = owner;
    const second = await open();
    const restored = second.getGameState();
    expect(restored.moveHistory.map((move) => move.player)).toEqual(expected);
    expect(hashGameStateSHA256(restored)).toBe(hashGameStateSHA256(original));
    const after = await play(second, 1);
    second.terminate();
    expect(json(game.moves.slice(0, prefix.length))).toEqual(prefix);
    const again = await open();
    expect(hashGameStateSHA256(again.getGameState())).toBe(hashGameStateSHA256(after));
    const next = await play(again);
    expect(next.gameStatus).toBe('completed');
    again.terminate();
    expect(hashGameStateSHA256((await open()).getGameState())).toBe(hashGameStateSHA256(next));
    const record = await new GameRecordRepository().getGameRecord('g');
    expect(record?.moves.map((move) => move.player)).toEqual(
      next.moveHistory.map((move) => move.player)
    );

    // Neither the explicit row in the prefix nor the first new row may lose its seat.
    for (const i of [1, prefix.length]) {
      const row = game.moves[i];
      const saved = row.moveData;
      const { player: _player, ...data } = saved as Record<string, unknown>;
      row.moveData = data as Row['moveData'];
      await expect(open()).rejects.toThrow('Inconsistent hosted checkpoint at move ' + (i + 1));
      row.moveData = saved;
    }
    const checkpoint = game.gameState;
    const { moveHistory: _mirror, ...rest } = JSON.parse(checkpoint);
    game.gameState = JSON.stringify(rest);
    await expect(open()).rejects.toThrow('Invalid legacy seat list');
    game.gameState = checkpoint;
    const row = game.moves[0];
    row.playerId = 'p2';
    await expect(open()).rejects.toThrow('Inconsistent hosted checkpoint at move 1');
    row.playerId = 'p1';
    const originalData = JSON.parse(row.moveData as string);
    row.moveData = { ...originalData, player: null };
    await expect(open()).rejects.toThrow('Inconsistent hosted checkpoint at move 1');
    row.moveData = { ...originalData, thinkTime: 987654 };
    await expect(open()).rejects.toThrow('Inconsistent hosted checkpoint at move 1');
  }
);

it.each([0, null, false, ''])('does not infer a seat over an explicit %p', async (player) => {
  const game = database();
  const first = await open();
  await play(first, 1);
  first.terminate();
  game.gameState = '{}';
  const row = game.moves[0];
  row.moveData = { ...(row.moveData as object), player };
  await expect(open()).rejects.toThrow(/player|replay/i);
});
