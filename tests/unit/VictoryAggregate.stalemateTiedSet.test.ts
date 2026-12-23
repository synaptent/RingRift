/**
 * Bare-board stalemate tie-breaks compare only the players still tied after
 * the earlier steps (territory -> eliminated rings -> markers -> last actor).
 * They used to rank all players at every step, so a player who lost the
 * territory comparison could still win on eliminated rings or as last actor.
 *
 * The last step (RR-CANON-R173) is the tied player who most recently completed
 * a turn action; there is no seat-number fallback.
 */
import { evaluateVictory } from '../../src/shared/engine/aggregates/VictoryAggregate';

function bareState(opts: {
  territory: Record<number, string[]>;
  eliminated: Record<number, number>;
  markers?: Array<[string, number]>;
  /** moveHistory as [player, move type] pairs, oldest first. */
  history: Array<[number, string]>;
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
    moveHistory: opts.history.map(([player, type]) => ({ player, type })),
    history: [],
  };
}

describe('stalemate tie-breaks among tied players only', () => {
  it('a player behind on territory cannot win on eliminated rings', () => {
    const state = bareState({
      territory: { 1: ['0,0', '0,1', '0,2'], 2: ['7,0', '7,1', '7,2'], 3: ['3,7', '4,7'] },
      eliminated: { 1: 6, 2: 5, 3: 20 },
      history: [[3, 'place_ring']],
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
      history: [
        [1, 'place_ring'],
        [2, 'move_stack'],
        [3, 'move_stack'],
      ],
    });
    const result = evaluateVictory(state);
    expect(result.isGameOver).toBe(true);
    expect(result.winner).toBe(2);
    expect(result.reason).toBe('last_player_standing');
  });

  const fullTie = { territory: {}, eliminated: { 1: 5, 2: 5, 3: 5 } };
  // P1 and P3 lead on markers; P2 is behind.
  const p1p3Tie = {
    territory: {},
    eliminated: { 1: 5, 2: 5, 3: 5 },
    markers: [
      ['1,1', 1],
      ['5,5', 3],
    ] as Array<[string, number]>,
  };

  it('the tied player who acted most recently wins, not the lowest seat (V4)', () => {
    const state = bareState({
      ...p1p3Tie,
      history: [
        [1, 'place_ring'],
        [3, 'move_stack'],
        [2, 'move_stack'],
      ],
    });
    expect(evaluateVictory(state).winner).toBe(3);
  });

  it('a bookkeeping no-action move does not count as acting', () => {
    const state = bareState({
      ...fullTie,
      history: [
        [1, 'place_ring'],
        [2, 'eliminate_rings_from_stack'],
        [1, 'no_territory_action'],
      ],
    });
    expect(evaluateVictory(state).winner).toBe(2);
  });

  it('a recovery slide counts as acting', () => {
    const state = bareState({
      ...fullTie,
      history: [
        [1, 'place_ring'],
        [2, 'move_stack'],
        [3, 'recovery_slide'],
        [2, 'no_line_action'],
      ],
    });
    expect(evaluateVictory(state).winner).toBe(3);
  });

  it.each(['skip_placement', 'skip_capture', 'skip_recovery', 'skip_territory_processing'])(
    '%s after another tied player acted does not count',
    (skip) => {
      const state = bareState({
        ...fullTie,
        history: [
          [1, 'move_stack'],
          [2, 'move_stack'],
          [1, skip],
          [1, 'swap_sides'],
        ],
      });
      expect(evaluateVictory(state).winner).toBe(2);
    }
  );

  it('throws instead of picking a seat when no tied player has a turn action', () => {
    const state = bareState({
      ...p1p3Tie,
      history: [
        [2, 'move_stack'],
        [1, 'no_territory_action'],
        [3, 'skip_placement'],
      ],
    });
    expect(() => evaluateVictory(state)).toThrow(
      'Unresolved stalemate tie between players 1, 3: no turn action by any tied player (RR-CANON-R173)'
    );
  });

  it('old states without territoryVictoryMinimum use floor(spaces / players) + 1 (V1)', () => {
    // 22 of 64 cells in a 3-player game; the legacy 2-player threshold is 33.
    const cells = Array.from({ length: 22 }, (_, i) => `${i % 8},${Math.floor(i / 8)}`);
    const state = bareState({ territory: { 1: cells }, eliminated: {}, history: [] });
    delete state.territoryVictoryMinimum;
    state.territoryVictoryThreshold = 33;
    state.board.stacks.set('7,7', { controllingPlayer: 1, rings: [1] });
    state.board.stacks.set('7,5', { controllingPlayer: 2, rings: [2] });
    expect(evaluateVictory(state)).toMatchObject({ winner: 1, reason: 'territory_control' });

    // A deliberately lowered threshold still applies.
    state.territoryVictoryThreshold = 10;
    state.board.collapsedSpaces = new Map(cells.slice(0, 10).map((c) => [c, 1]));
    expect(evaluateVictory(state)).toMatchObject({ winner: 1, reason: 'territory_control' });
  });

  it('a null territoryVictoryMinimum (Python JSON) counts as missing, not as zero', () => {
    const state = bareState({ territory: { 1: ['0,0'] }, eliminated: {}, history: [] });
    (state as { territoryVictoryMinimum?: number | null }).territoryVictoryMinimum = null;
    state.board.stacks.set('7,7', { controllingPlayer: 1, rings: [1] });
    state.board.stacks.set('7,5', { controllingPlayer: 2, rings: [2] });
    expect(evaluateVictory(state).isGameOver).toBe(false);
  });
});
