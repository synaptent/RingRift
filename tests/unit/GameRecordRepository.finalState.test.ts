/**
 * The stored finalState of a finished game used to have an empty board: a
 * plain JSON copy turns the board's Maps (stacks, markers, collapsed spaces,
 * territories) into {}.
 */
import { toJsonWithMaps } from '../../src/server/services/GameRecordRepository';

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

import { replayOpponents } from '../../src/server/services/replayMetadata';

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
