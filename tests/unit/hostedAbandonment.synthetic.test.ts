import { adaptHistoryToGameRecord } from '../../src/client/services/ReplayService';
import type { GameDetailsResponse, GameHistoryResponse } from '../../src/client/services/api';
import { closeGamesWithoutPeople } from '../../src/server/services/openGames';
import { replayMetadata } from '../../src/server/services/replayMetadata';
import { departureRulesForNewGame } from '../../src/shared/engine/departures';
import { reconstructStateAtMove } from '../../src/shared/engine/replayHelpers';

const id = 'closed-without-players';
const timestamp = '2025-01-01T00:00:00.000Z';

async function closedGame(count: number) {
  const updateMany = jest.fn().mockResolvedValue({ count: 1 });
  const db = {
    game: {
      findMany: jest.fn().mockResolvedValue([
        {
          id,
          allowSpectators: true,
          player1: { deletedAt: new Date(timestamp) },
          player2: null,
          player3: null,
          player4: null,
        },
      ]),
      updateMany,
    },
  };
  await expect(
    closeGamesWithoutPeople(db as unknown as Parameters<typeof closeGamesWithoutPeople>[0], 'p1')
  ).resolves.toEqual([{ id, allowSpectators: true }]);
  const closed = updateMany.mock.calls[0][0].data;
  expect(closed).toEqual({ status: 'abandoned', endedAt: expect.any(Date) });
  const metadata = replayMetadata({
    status: closed.status,
    maxPlayers: count,
    gameState: { rulesOptions: departureRulesForNewGame(count) },
  });
  if (!('result' in metadata) || metadata.result?.reason !== 'abandonment')
    throw new Error('Expected a closed game');
  expect(metadata.result).toEqual({ reason: 'abandonment' });
  const details: GameDetailsResponse = {
    id,
    status: closed.status,
    boardType: 'square8',
    maxPlayers: count,
    isRated: false,
    allowSpectators: true,
    players: [{ id: 'p1', username: 'Former player', rating: 1200 }],
    winner: null,
    createdAt: timestamp,
    updatedAt: timestamp,
    endedAt: closed.endedAt.toISOString(),
    moveCount: 1,
  };
  const history: GameHistoryResponse = {
    ...metadata,
    result: { ...metadata.result, reason: metadata.result.reason },
    gameId: id,
    totalMoves: 1,
    moves: [
      {
        moveNumber: 1,
        playerId: 'p1',
        playerName: 'Former player',
        moveType: 'place_ring',
        moveData: { type: 'place_ring', player: 1, to: { x: 1, y: 1 }, placementCount: 1 },
        timestamp,
      },
    ],
  };
  return { history, details };
}

it.each([3, 4])(
  'replays the last move of a closed %i-seat game without inventing a departure',
  async (count) => {
    const { history, details } = await closedGame(count);
    const { record } = adaptHistoryToGameRecord(history, details);
    expect(record.metadata?.eligibleForTraining).toBe(false);
    expect(reconstructStateAtMove(record, 0).gameStatus).toBe('active');
    const last = reconstructStateAtMove(record, 1);
    expect(last.gameStatus).toBe('abandoned');
    expect(last.currentPhase).toBe('game_over');
    expect(last.winner).toBeUndefined();
    expect(last.moveHistory.map((move) => move.type)).toEqual(['place_ring']);
    expect(last.board.stacks.get('1,1')?.controllingPlayer).toBe(1);
  }
);

it('requires matching host details and does not turn a closure into a scored result', async () => {
  const { history, details } = await closedGame(3);
  const { record } = adaptHistoryToGameRecord(history, details);
  const missing = /Missing effective departure/;
  const marker = 'host_closed_without_winner';
  // History can arrive before the host closes the game. A later response
  // from the details endpoint alone cannot attest to the ending.
  const unfinished = { ...history };
  delete unfinished.result;
  const prefix = adaptHistoryToGameRecord(unfinished, details).record;
  expect(prefix.metadata.tags).toContain('result_unavailable');
  expect(prefix.metadata.tags).not.toContain(marker);
  expect(reconstructStateAtMove(prefix, 1).gameStatus).toBe('active');
  for (const status of ['active', 'completed']) {
    const other = adaptHistoryToGameRecord(history, { ...details, status });
    expect(other.record.metadata.tags).not.toContain(marker);
    expect(() => reconstructStateAtMove(other.record, 1)).toThrow(missing);
  }
  for (const outcome of ['abandonment', 'timeout', 'resignation'] as const) {
    expect(() => reconstructStateAtMove({ ...record, outcome, winner: 2 }, 1)).toThrow(missing);
  }
  for (const omitted of [marker, 'backend_history']) {
    const tags = record.metadata.tags.filter((tag) => tag !== omitted);
    expect(() =>
      reconstructStateAtMove({ ...record, metadata: { ...record.metadata, tags } }, 1)
    ).toThrow(missing);
  }
  expect(() =>
    reconstructStateAtMove(
      {
        ...record,
        metadata: { ...record.metadata, sourceId: 'other-game' },
      },
      1
    )
  ).toThrow(missing);
  const zero = { 1: 0, 2: 0, 3: 0 };
  const finalScore = { ringsEliminated: zero, territorySpaces: zero, ringsRemaining: zero };
  expect(() => reconstructStateAtMove({ ...record, finalScore }, 1)).toThrow(/score/);
  expect(() =>
    reconstructStateAtMove(
      {
        ...record,
        metadata: { ...record.metadata, eligibleForTraining: true },
      },
      1
    )
  ).toThrow(missing);
  expect(() => reconstructStateAtMove({ ...record, totalMoves: 2 }, 1)).toThrow(/length/);
});
