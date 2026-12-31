import { matchesRoomStackPayment } from '../../../src/client/services/reviewStackPayment';
import { addStack, createTestBoard } from '../../utils/fixtures';
import { gameApi } from '../../../src/client/services/api';
import {
  loadGuestReview,
  loadOnlineReview,
  loadSandboxReview,
  reconstructReviewPosition,
} from '../../../src/client/services/gameReview';
import type { GameRecord, MoveRecord } from '../../../src/shared/types/gameRecord';
import { getGuestGame } from '../../../src/client/services/LocalGameStorage';
import { createHistoryEntry } from '../../../src/shared/engine/historyHelpers';
import { scorePosition } from '../../../src/shared/engine/finalScore';
import { reconstructStateAtMoveWithOptions } from '../../../src/shared/engine/replayHelpers';
import type { GameState, Move } from '../../../src/shared/types/game';
import archived from '../../fixtures/territory-label-148.json';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({ getGuestGame: jest.fn() }));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

// In the archived game, seat 2 pays the three-ring cap at d5 on move 147.
// An incorrect annotation can produce exactly the same final board.
const rows = archived.history.map((row) => ({ ...row, thinkTimeMs: 0 })) as MoveRecord[];
const record: GameRecord = {
  id: 'territory-caps',
  numPlayers: 2,
  boardType: 'square8',
  isRated: false,
  players: [1, 2].map((playerNumber) => ({
    playerNumber,
    id: 'p' + playerNumber,
    playerType: 'human',
    username: 'P' + playerNumber,
  })),
  moves: rows,
  winner: 1,
  outcome: 'ring_elimination',
  totalMoves: rows.length,
  startedAt: new Date(0),
  endedAt: new Date(1000),
  totalDurationMs: 1000,
  finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
  metadata: { recordVersion: '1', createdAt: new Date(0), source: 'manual_import', tags: [] },
};
const payment = 146;
const room = archived.history.map((row) => ({
  ...row,
  id: String(row.moveNumber),
  thinkTime: 0,
  timestamp: new Date(0),
})) as Move[];
const oneRing = [{ player: 2, count: 1 }];
function copyWithoutCost() {
  const moves = rows.slice();
  const move = { ...moves[payment] };
  delete move.eliminatedRings;
  moves[payment] = move;
  return { ...record, moves };
}

describe('pre-payment frame', () => {
  it('accepts a three-ring cap and an older recording without the annotation', () => {
    const before = reconstructReviewPosition(record, payment, room);
    expect(before.board.stacks.get('3,3')?.rings).toEqual([2, 2, 2]);
    const after = reconstructReviewPosition(record, payment + 1, room);
    expect(after.board.stacks.has('3,3')).toBe(false);
    expect(reconstructReviewPosition(copyWithoutCost(), payment + 1, room).board).toEqual(
      after.board
    );
  });
  it('rejects a false cap even if both records agree or the room supplied no timeline', () => {
    const moves = rows.slice();
    moves[payment] = { ...moves[payment], eliminatedRings: oneRing };
    const changed = room.slice();
    changed[payment] = { ...changed[payment], eliminatedRings: oneRing };
    const saved = { ...record, moves };
    expect(() => reconstructReviewPosition(saved, payment, changed)).not.toThrow();
    expect(() => reconstructReviewPosition(saved, payment + 1, changed)).toThrow(/move 147\b/i);
    expect(() => reconstructReviewPosition(saved, payment + 1)).toThrow(/move 147\b/i);
  });
  it.each<[string, Partial<Move>]>([
    ['amount', { eliminatedRings: oneRing }],
    ['payer', { eliminatedRings: [{ player: 1, count: 3 }] }],
    ['empty cost', { eliminatedRings: [] }],
    ['two costs', { eliminatedRings: [{ player: 2, count: 2 }, ...oneRing] }],
    [
      'cap height',
      { eliminationFromStack: { position: { x: 3, y: 3 }, capHeight: 1, totalHeight: 3 } },
    ],
    [
      'source',
      { eliminationFromStack: { position: { x: 3, y: 4 }, capHeight: 3, totalHeight: 3 } },
    ],
  ])('rejects a wrong room %s even with no saved cost', (_, patch) => {
    const changed = room.slice();
    changed[payment] = { ...room[payment], ...patch };
    expect(() => reconstructReviewPosition(copyWithoutCost(), payment + 1, changed)).toThrow(
      /move 147\b/i
    );
  });
});

it('checks the same pre-payment frame in the end-of-game review', async () => {
  const end = reconstructReviewPosition(record, rows.length);
  const players = record.players.map((p) => ({ ...p, id: 'p' + p.playerNumber, rating: 1500 }));
  const timestamp = new Date(0).toISOString();
  jest.mocked(gameApi.getGameDetails).mockResolvedValue({
    id: record.id,
    status: 'completed',
    boardType: record.boardType,
    maxPlayers: 2,
    isRated: false,
    allowSpectators: true,
    players,
    winner: players[0],
    createdAt: timestamp,
    updatedAt: timestamp,
    moveCount: rows.length,
  });
  jest.mocked(gameApi.getGameHistory).mockResolvedValue({
    gameId: record.id,
    totalMoves: rows.length,
    moves: copyWithoutCost().moves.map((m) => ({
      playerId: 'p' + m.player,
      playerName: 'P' + m.player,
      moveNumber: m.moveNumber,
      moveType: m.type,
      moveData: { ...m },
      timestamp,
    })),
    result: { winner: 1, reason: 'ring_elimination' },
  });
  const review = await loadOnlineReview(end);
  expect(review.moves).toHaveLength(rows.length);
  expect(review.localReason).toBe('ring_elimination');
  const changed = room.slice();
  changed[payment] = { ...room[payment], eliminatedRings: oneRing };
  await expect(loadOnlineReview({ ...end, moveHistory: changed })).rejects.toThrow(/move 147\b/i);
});

it('checks a line against the recorded context even when the room omits the context', () => {
  const board = createTestBoard('square8');
  const action = { ...room[payment], eliminatedRings: oneRing };
  delete action.eliminationContext;
  addStack(board, action.to, 2, 3);
  expect(matchesRoomStackPayment(board, action, 'line')).toBe(true);
  expect(matchesRoomStackPayment(board, action, undefined)).toBe(false);
  expect(matchesRoomStackPayment(board, room[payment], undefined)).toBe(true);
  expect(
    matchesRoomStackPayment(board, { ...action, eliminationContext: 'line' }, 'territory')
  ).toBe(false);
});

it('charges one buried ring for recovery under an opposing Hex8 cap', () => {
  const board = createTestBoard('hex8');
  const to = { x: 1, y: -3, z: 2 };
  board.stacks.set('1,-3,2', {
    position: to,
    controllingPlayer: 1,
    rings: [1, 1, 2],
    stackHeight: 3,
    capHeight: 2,
  });
  const action: Move = {
    ...room[payment],
    to,
    eliminationContext: 'recovery',
    eliminatedRings: [{ player: 2, count: 1 }],
    eliminationFromStack: { position: { x: 1, y: -3 }, capHeight: 2, totalHeight: 3 },
  };
  expect(matchesRoomStackPayment(board, action, 'recovery')).toBe(true);
  expect(
    matchesRoomStackPayment(
      board,
      { ...action, eliminatedRings: [{ player: 2, count: 2 }] },
      'recovery'
    )
  ).toBe(false);
});

describe('saved stack payments', () => {
  const frames: GameState[] = [];
  const end = reconstructStateAtMoveWithOptions(record, rows.length, {
    onBeforeMove: (state) => frames.push(state),
  });
  frames.push(end);
  const read = (i: number) => frames[i];
  const result = { reason: 'ring_elimination' as const, winner: 1, finalScore: scorePosition(end) };
  const history = room.map((m, i) => createHistoryEntry(read(i), read(i + 1), m));
  const game = { ...end, moveHistory: room, history };

  function guest(finalState: GameState, moves = finalState.moveHistory) {
    jest.mocked(getGuestGame).mockResolvedValueOnce({
      id: record.id,
      initialState: read(0),
      finalState,
      moves,
      synced: false,
      createdAt: new Date(0).toISOString(),
      metadata: {
        source: 'sandbox',
        boardType: record.boardType,
        numPlayers: 2,
        playerTypes: ['human', 'human'],
        victoryReason: result.reason,
        winnerPlayerNumber: 1,
      },
    });
    return loadGuestReview(record.id);
  }

  const changed = room.slice();
  changed[payment] = {
    ...room[payment],
    eliminationFromStack: { position: room[payment].to, capHeight: 1, totalHeight: 3 },
  };
  const badHistory = history.slice();
  badHistory[payment] = {
    ...history[payment],
    action: { ...room[payment], eliminatedRings: oneRing },
  };

  it('reviews the full game and a save reloaded immediately before the payment', async () => {
    expect((await loadSandboxReview(game, read, result)).boardAt(147)).toEqual(read(147).board);
    expect((await guest({ ...game, history: history.slice(payment) })).boardAt(147)).toEqual(
      read(147).board
    );
  });

  it('allows a missing cost and source in an older history entry', async () => {
    const omitted = { ...room[payment] };
    delete omitted.eliminatedRings;
    delete omitted.eliminationFromStack;
    const entries = history.slice();
    entries[payment] = { ...entries[payment], action: omitted };
    const old = { ...game, history: entries };
    expect((await loadSandboxReview(old, read, result)).moves).toHaveLength(rows.length);
    expect((await guest(old)).moves).toHaveLength(rows.length);
  });

  it('checks the side panel against the practice board', async () => {
    await expect(
      loadSandboxReview({ ...game, moveHistory: changed }, read, result)
    ).rejects.toThrow(/move 147\b/i);
  });

  it('checks the actual cap even if both practice logs agree on a wrong cost', async () => {
    const moveHistory = room.slice();
    moveHistory[payment] = badHistory[payment].action;
    await expect(
      loadSandboxReview({ ...game, moveHistory, history: badHistory }, read, result)
    ).rejects.toThrow(/move 147\b/i);
  });

  it('checks an incorrect cost in the structured practice action', async () => {
    await expect(loadSandboxReview({ ...game, history: badHistory }, read, result)).rejects.toThrow(
      /move 147\b/i
    );
  });

  it('uses the original action number after the guest history restarts', async () => {
    await expect(guest({ ...game, history: badHistory.slice(payment) })).rejects.toThrow(
      /move 147\b/i
    );
  });

  it('checks the raw guest source before the stored move parser discards it', async () => {
    await expect(guest({ ...game, history: history.slice(payment + 1) }, changed)).rejects.toThrow(
      /move 147\b/i
    );
  });

  it('checks the guest copy in the final position independently', async () => {
    await expect(
      guest({ ...game, history: history.slice(payment + 1), moveHistory: changed }, room)
    ).rejects.toThrow(/move 147\b/i);
  });

  it('does not lose the practice payment source on a later reload', async () => {
    const restored = { ...game, history: history.slice(payment + 1) };
    expect((await loadSandboxReview(restored, read, result)).moves).toHaveLength(rows.length);
    await expect(
      loadSandboxReview({ ...restored, moveHistory: changed }, read, result)
    ).rejects.toThrow(/move 147\b/i);
  });
});
