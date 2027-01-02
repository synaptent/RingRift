/**
 * What may be written for a saved move, and how saved games are read again.
 * These rules protect the stored history: a gap or a changed move could not be replayed.
 */
import type { Move as Row } from '@prisma/client';
import { getDatabaseClient } from '../../src/server/database/connection';
import { GamePersistenceService } from '../../src/server/services/GamePersistenceService';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import type { GameHistoryEntry, GameState, Move } from '../../src/shared/types/game';
import { addCollapsedSpace, addMarker, addStack, createTestPlayer, pos } from '../utils/fixtures';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: jest.fn() }));

const move = (moveNumber: number, more: object = {}) =>
  ({
    id: `m${moveNumber}`,
    type: 'place_ring',
    player: 1,
    to: { x: moveNumber, y: 0 },
    timestamp: new Date(1000 * moveNumber),
    thinkTime: 5,
    moveNumber,
    ...more,
  }) as Move;

const importMoves = async (history: Move[], count = history.length) => {
  const createMany = jest.fn().mockResolvedValue({ count });
  await GamePersistenceService.insertReplayMoves(
    { move: { createMany } } as never,
    'g',
    'p1',
    history
  );
  return createMany.mock.calls[0][0].data as Row[];
};

describe('writing moves', () => {
  it('stores the searchable fields and the whole move', async () => {
    const [row] = await importMoves([move(1, { from: { x: 0, y: 0 }, placementCount: 2 })]);
    expect(row).toEqual({
      gameId: 'g',
      playerId: 'p1',
      moveNumber: 1,
      timestamp: new Date(1000),
      moveType: 'place_ring',
      position: { from: { x: 0, y: 0 }, to: { x: 1, y: 0 } },
      moveData: {
        id: 'm1',
        type: 'place_ring',
        player: 1,
        from: { x: 0, y: 0 },
        to: { x: 1, y: 0 },
        timestamp: '1970-01-01T00:00:01.000Z',
        thinkTime: 5,
        moveNumber: 1,
        placementCount: 2,
      },
    });
  });

  it('copies the move, so that a later change does not reach the database', async () => {
    const original = move(1);
    const [row] = await importMoves([original]);
    original.timestamp.setTime(9);
    original.to.x = 7;
    expect(row.timestamp).toEqual(new Date(1000));
    expect(row.position).toEqual({ to: { x: 1, y: 0 } });
    expect(row.moveData).toMatchObject({ to: { x: 1, y: 0 } });
  });

  it.each([
    ['starts after the first move', [move(2)]],
    ['leaves a gap', [move(1), move(3)]],
    ['repeats a number', [move(1), move(1)]],
    ['counts from zero', [move(0)]],
    ['has a fraction', [move(1.5)]],
  ])('refuses a history that %s', async (_name, history) => {
    await expect(importMoves(history)).rejects.toThrow('Non-contiguous move sequence');
  });

  it.each([
    ['not a date', new Date(NaN)],
    ['another way to write the time', '1970-01-01T00:00:01Z'],
    ['missing', undefined],
  ])('refuses a time that is %s', async (_name, timestamp) => {
    await expect(importMoves([move(1, { timestamp })])).rejects.toThrow('Invalid move timestamp');
  });

  it('notices when the database took only some of the moves', async () => {
    await expect(importMoves([move(1), move(2)], 1)).rejects.toThrow('Incomplete replay import');
  });

  it('refuses a turn with a move of another game before it opens the database', async () => {
    const $transaction = jest.fn();
    jest.mocked(getDatabaseClient).mockReturnValue({ $transaction } as never);
    const rows = [{ gameId: 'other', playerId: 'p1', moveNumber: 1, move: move(1) }];
    const state = { moveHistory: [move(1)] } as GameState;
    await expect(GamePersistenceService.commitTurn('g', rows, state, {}, [])).rejects.toThrow(
      'Move belongs to another game'
    );
    expect($transaction).not.toHaveBeenCalled();
  });

  it('does not save a single move whose two numbers differ', async () => {
    const create = jest.fn().mockResolvedValue({});
    jest.mocked(getDatabaseClient).mockReturnValue({ move: { create } } as never);
    const save = (moveNumber: number) =>
      GamePersistenceService.saveMoveSync({
        gameId: 'g',
        playerId: 'p1',
        moveNumber,
        move: move(2),
      });
    await expect(save(1)).resolves.toBe(false);
    expect(create).not.toHaveBeenCalled();
    await expect(save(2)).resolves.toBe(true);
    expect(create.mock.calls[0][0].data).toMatchObject({
      game: { connect: { id: 'g' } },
      player: { connect: { id: 'p1' } },
      moveNumber: 2,
    });
  });
});

describe('reading moves', () => {
  const players = [1, 2].map((n) => ({ ...createTestPlayer(n), id: `p${n}` }));
  const row = (moveNumber: number, playerId: string, moveData: object) =>
    ({
      id: `r${moveNumber}`,
      gameId: 'g',
      playerId,
      moveNumber,
      moveType: 'skip_capture',
      position: {},
      timestamp: new Date(moveNumber),
      moveData,
    }) as unknown as Row;

  it('finds a missing seat from the account, also after the sides were swapped', () => {
    const { history, legacySeatMoves } = GamePersistenceService.deserializeSessionMoves(
      [
        row(1, 'p1', {}),
        row(2, 'p2', { player: 2, type: 'swap_sides' }),
        row(3, 'p1', {}),
        row(4, 'p1', { player: 1 }),
      ],
      players
    );
    expect(history.map((m) => m.player)).toEqual([1, 2, 2, 1]);
    expect(legacySeatMoves).toEqual([1, 3]);
  });

  it('refuses a move of a seat that is not in the game', () => {
    expect(() =>
      GamePersistenceService.deserializeSessionMoves([row(1, 'p1', { player: 3 })], players)
    ).toThrow('Invalid replay player at move 1');
  });
});

describe('the saved position', () => {
  it('comes back the same, without the listings of the whole board', async () => {
    const state = createInitialGameState(
      'g',
      'square8',
      [createTestPlayer(1), createTestPlayer(2)],
      { type: 'rapid', initialTime: 600, increment: 0 }
    );
    addStack(state.board, pos(2, 2), 1, 3);
    addMarker(state.board, pos(4, 4), 2);
    addCollapsedSpace(state.board, pos(5, 5), 1);
    state.moveHistory = [move(1)];
    const entry = { moveNumber: 1, action: move(1), actor: 1 };
    state.history = [{ ...entry, stateHashBefore: 'a', stateHashAfter: 'b' }] as GameHistoryEntry[];

    const update = jest.fn().mockResolvedValue({});
    const findUnique = jest.fn().mockResolvedValue({ gameState: '{}' });
    jest.mocked(getDatabaseClient).mockReturnValue({ game: { update, findUnique } } as never);
    await GamePersistenceService.updateGameState('g', state);

    const saved = update.mock.calls[0][0].data.gameState;
    expect(GamePersistenceService.deserializeGameState(saved)).toEqual({
      ...JSON.parse(JSON.stringify(state)),
      board: state.board,
      createdAt: state.createdAt,
      lastMoveAt: state.lastMoveAt,
      moveHistory: state.moveHistory,
      history: [entry],
    });
  });
});
