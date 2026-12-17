/**
 * Bare-board stalemate tie-breaks compare only the players still tied after
 * the earlier steps (territory -> eliminated rings -> markers -> last actor).
 * They used to rank all players at every step, so a player who lost the
 * territory comparison could still win on eliminated rings or as last actor.
 */
import { evaluateVictory } from '../../src/shared/engine/aggregates/VictoryAggregate';

function bareState(opts: {
  territory: Record<number, string[]>;
  eliminated: Record<number, number>;
  markers?: Array<[string, number]>;
  lastActor: number;
}): any {
  const collapsed = new Map<string, number>();
  for (const [player, cells] of Object.entries(opts.territory)) {
    for (const c of cells) collapsed.set(c, Number(player));
  }
  const markers = new Map<string, any>(
    (opts.markers ?? []).map(([k, p]) => [k, { player: p, position: k }])
  );
  return {
    boardType: 'square8',
    players: [1, 2, 3].map((n) => ({
      playerNumber: n,
      ringsInHand: 0,
      eliminatedRings: opts.eliminated[n] ?? 0,
      territorySpaces: 0,
    })),
    victoryThreshold: 24,
    territoryVictoryMinimum: 22,
    board: { type: 'square8', size: 8, stacks: new Map(), markers, collapsedSpaces: collapsed },
    moveHistory: [{ player: opts.lastActor, type: 'no_territory_action' }],
    history: [],
  };
}

describe('stalemate tie-breaks among tied players only', () => {
  it('a player behind on territory cannot win on eliminated rings', () => {
    const state = bareState({
      territory: { 1: ['0,0', '0,1', '0,2'], 2: ['7,0', '7,1', '7,2'], 3: ['3,7', '4,7'] },
      eliminated: { 1: 6, 2: 5, 3: 20 },
      lastActor: 3,
    });
    const result = evaluateVictory(state);
    expect(result.isGameOver).toBe(true);
    expect(result.winner).toBe(1);
    expect(result.reason).toBe('ring_elimination');
  });

  it('a player behind on markers cannot win as last actor', () => {
    const state = bareState({
      territory: {},
      eliminated: { 1: 5, 2: 5, 3: 5 },
      markers: [
        ['1,1', 1],
        ['1,2', 1],
        ['2,1', 2],
        ['2,2', 2],
        ['5,5', 3],
      ],
      lastActor: 3,
    });
    const result = evaluateVictory(state);
    expect(result.isGameOver).toBe(true);
    expect(result.winner).toBe(1);
    expect(result.reason).toBe('tiebreaker_by_player_number');
  });

  it('last actor still wins a full tie it is part of', () => {
    const state = bareState({ territory: {}, eliminated: { 1: 5, 2: 5, 3: 5 }, lastActor: 2 });
    const result = evaluateVictory(state);
    expect(result.winner).toBe(2);
    expect(result.reason).toBe('last_player_standing');
  });
});
