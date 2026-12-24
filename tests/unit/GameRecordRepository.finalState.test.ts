/**
 * The stored finalState of a finished game used to have an empty board: a
 * plain JSON copy turns the board's Maps (stacks, markers, collapsed spaces,
 * territories) into {}.
 */
import {
  GameRecordRepository,
  toJsonWithMaps,
} from '../../src/server/services/GameRecordRepository';

describe('GameRecordRepository final state storage', () => {
  it('keeps the contents of board Maps', () => {
    const state = {
      gameResult: { winner: 1, reason: 'ring_elimination' },
      board: {
        stacks: new Map([['3,3', { stackHeight: 2, controllingPlayer: 1 }]]),
        markers: new Map([['2,2', { player: 2 }]]),
        collapsedSpaces: new Map([['4,4', 1]]),
        territories: new Map(),
      },
    };

    const stored = toJsonWithMaps(state) as any;

    expect(stored.board.stacks).toEqual({ '3,3': { stackHeight: 2, controllingPlayer: 1 } });
    expect(stored.board.markers).toEqual({ '2,2': { player: 2 } });
    expect(stored.board.collapsedSpaces).toEqual({ '4,4': 1 });
    expect(stored.gameResult).toEqual({ winner: 1, reason: 'ring_elimination' });
  });
});

import { removedPlayers, replayOpponents } from '../../src/server/services/replayMetadata';

describe('Opponent history projection', () => {
  const game = {
    id: 'g',
    maxPlayers: 2,
    gameState: {
      aiOpponents: { count: 1, difficulty: [8], mode: 'service' },
      _localOpponents: ['ai-g-2'],
      _opponentChanges: [
        { playerId: 'ai-g-2', playerNumber: 1, afterMove: 5, reason: 'private error' },
      ],
      _pendingAI: { hostId: 'private-host', offerId: 'private-offer' },
    },
  };
  it('attributes a post-swap consent to the original identity and omits private data', () => {
    const [opponent] = replayOpponents(game, 8);
    expect(opponent).toMatchObject({
      playerNumber: 2,
      requestedDifficulty: 8,
      localAfterMove: 5,
      aiMode: 'local_heuristic',
    });
    expect(JSON.stringify(opponent)).not.toContain('private');
  });
  it('rejects future and unknown changes', () => {
    expect(() => replayOpponents(game, 4)).toThrow('transition');
    expect(() => replayOpponents({ ...game, id: 'bad' }, 8)).toThrow('opponent');
  });
});

describe('Players whose accounts were removed for good', () => {
  const person = (id: string, playerNumber: number) => ({
    id,
    playerNumber,
    type: 'human',
    username: 'name at that time',
  });
  const game = (extra: object) => ({
    id: 'g',
    status: 'completed',
    maxPlayers: 2,
    player1Id: 'ann',
    player2Id: null,
    player3Id: null,
    player4Id: null,
    ...extra,
  });
  const deleted = { username: 'Deleted Player' };

  it.each([
    ['the final position', { finalState: { players: [person('ann', 1), person('ben', 2)] } }],
    ['the last turn', { gameState: JSON.stringify({ players: [person('ben', 2)] }) }],
  ])('are found in %s', (_name, saved) => {
    expect([...removedPlayers(game(saved))]).toEqual([[2, { id: 'ben', ...deleted }]]);
  });

  it.each([
    ['a computer player', { players: [person('ann', 1), { ...person('ai-g-2', 2), type: 'ai' }] }],
    // Ann has the number of the empty seat, but her account is still there.
    [
      'a swap with a computer player',
      { players: [{ ...person('ai-g-2', 1), type: 'ai' }, person('ann', 2)] },
    ],
    ['an imported game', {}],
  ])('are not confused with %s', (_name, finalState) => {
    expect(removedPlayers(game({ finalState })).size).toBe(0);
  });

  it('are not looked for in a game that has not ended', () => {
    const finalState = { players: [person('ann', 1), person('ben', 2)] };
    expect(removedPlayers(game({ status: 'active', finalState })).size).toBe(0);
  });

  it('are people in the game record, not computer players', () => {
    const row = game({
      player1: { username: 'Ann', rating: 1500 },
      moves: [],
      createdAt: new Date(0),
      outcome: 'resignation',
      finalState: { players: [person('ann', 1), person('ben', 2)] },
    });
    const { players } = (new GameRecordRepository() as any).gameToGameRecord(row);
    expect(players).toEqual([
      { playerNumber: 1, username: 'Ann', playerType: 'human', ratingBefore: 1500 },
      { playerNumber: 2, playerType: 'human', ...deleted },
    ]);
  });
});
