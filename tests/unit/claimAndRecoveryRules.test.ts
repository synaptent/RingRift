/**
 * When territory may be claimed (`rulesOptions.territoryClaim`) and when a marker may slide to
 * recover (`rulesOptions.recovery`). Options for each game: see docs/rules/STANDARD_RULES.md.
 */
import { fingerprintGameState } from '../../src/shared/engine/core';
import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { ZodSerializedGameStateSchema } from '../../src/shared/engine/contracts/validators';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { farAheadPlayer } from '../../src/shared/engine/multiplierScoring';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GameState, Move, Player, RulesOptions } from '../../src/shared/types/game';

const TARGET = 40;
const key = (x: number, y: number) => `${x},${y}`;

interface Setup {
  rules: RulesOptions;
  hands: number[];
  markers?: [x: number, y: number, player: number][];
  stacks?: [x: number, y: number, ...rings: number[]][];
  /** Spaces that are not collapsed. Everything else belongs to player two. */
  open?: [number, number][];
  points?: number[];
}

function position({ rules, hands, markers = [], stacks = [], open, points }: Setup): GameState {
  const players = hands.map(
    (_, i) =>
      ({ id: `p${i + 1}`, username: `P${i + 1}`, type: 'human', playerNumber: i + 1 }) as Player
  );
  const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
  const state = createInitialGameState('g', 'square8', players, time, false, 1, {
    scoring: 'multiplier',
    pointsTarget: TARGET,
    realMoves: 'played',
    ...rules,
  });
  const free = open && new Set(open.map(([x, y]) => key(x, y)));
  for (let n = 0; free && n < 64; n++) {
    const at = key(n % 8, Math.floor(n / 8));
    if (!free.has(at)) state.board.collapsedSpaces.set(at, 2);
  }
  for (const [x, y, player] of markers)
    state.board.markers.set(key(x, y), { player, position: { x, y }, type: 'regular' });
  for (const [x, y, ...rings] of stacks) {
    const other = rings.findIndex((ring) => ring !== rings[0]);
    state.board.stacks.set(key(x, y), {
      position: { x, y },
      rings,
      stackHeight: rings.length,
      capHeight: other < 0 ? rings.length : other,
      controllingPlayer: rings[0],
    });
  }
  return {
    ...state,
    gameStatus: 'active',
    players: state.players.map((p, i) => ({ ...p, ringsInHand: hands[i] })),
    ...(points && { turnPoints: { points, ringsAtTurnStart: 0 } }),
  };
}

const types = (state: GameState) => new Set(getValidMoves(state).map((m) => m.type));

/** Plays the first legal move of that type, to and from those spaces if they are given. */
function play(
  state: GameState,
  type: Move['type'],
  x?: number,
  y?: number,
  from?: string
): GameState {
  const fixed: Partial<Record<string, Move['type']>> = {
    line_processing: 'no_line_action',
    territory_processing: 'no_territory_action',
  };
  const move =
    getValidMoves(state).find(
      (m) =>
        m.type === type &&
        (x === undefined || (m.to?.x === x && m.to.y === y)) &&
        (!from || (m.from && key(m.from.x, m.from.y) === from))
    ) ??
    (fixed[state.currentPhase] === type
      ? ({ id: 'n', type, player: state.currentPlayer, to: { x: 0, y: 0 } } as Move)
      : undefined);
  if (!move) throw new Error(`${type} is not legal in ${state.currentPhase}`);
  const next = processTurn(state, move).nextState;
  return next.moveHistory.length > state.moveHistory.length
    ? next
    : { ...next, moveHistory: [...state.moveHistory, move] };
}

describe('recovery', () => {
  /** Player one has a marker that can slide and a ring below an opponent's ring. */
  const ringBelow = {
    markers: [[0, 0, 1]] as Setup['markers'],
    stacks: [[5, 5, 2, 1]] as Setup['stacks'],
  };
  const own: [number, number, number] = [3, 6, 1];

  it.each(['no-placement', 'empty-hand'] as const)(
    '%s: without a stack a ring has to be placed if it can be',
    (recovery) => {
      const withRing = position({ rules: { recovery }, hands: [1, 5], ...ringBelow });
      expect(types(withRing)).toEqual(new Set(['place_ring']));
      const empty = position({ rules: { recovery }, hands: [0, 5], ...ringBelow });
      expect(types(play(empty, 'no_placement_action'))).toEqual(
        new Set(['skip_recovery', 'recovery_slide'])
      );
    }
  );

  it.each(['no-placement', 'empty-hand', 'empty-hand-or-no-stack'] as const)(
    '%s: a player who cannot place any ring may slide with rings in hand, or pass',
    (recovery) => {
      // The marker can only move onto the stack next to it, which takes that stack's top ring.
      const state = position({
        rules: { recovery },
        hands: [1, 5],
        markers: [[0, 0, 1]],
        stacks: [[0, 1, 2, 2, 1]],
        open: [
          [0, 0],
          [0, 1],
        ],
      });
      expect(types(state)).toEqual(new Set(['no_placement_action']));
      expect(types(play(state, 'no_placement_action'))).toEqual(
        new Set(['skip_recovery', 'recovery_slide'])
      );
    }
  );

  it('empty-hand-or-no-stack: sliding may replace placing, but then there is no pass', () => {
    const rules = { recovery: 'empty-hand-or-no-stack' } as const;
    const state = position({ rules, hands: [1, 5], ...ringBelow });
    expect(types(state)).toEqual(new Set(['place_ring', 'skip_placement']));
    const sliding = play(state, 'skip_placement');
    expect(types(sliding)).toEqual(new Set(['recovery_slide']));
    const pass = { id: 'x', type: 'skip_recovery', player: 1, to: { x: 0, y: 0 } } as Move;
    expect(validateMoveWithFSM(sliding, pass).valid).toBe(false);
  });

  it('empty-hand-or-no-stack: without a slide a ring has to be placed', () => {
    const rules = { recovery: 'empty-hand-or-no-stack' } as const;
    const state = position({ rules, hands: [1, 5], ...ringBelow, markers: [] });
    expect(types(state)).toEqual(new Set(['place_ring']));
  });

  it('without the option a player may still pass over a slide, as in earlier games', () => {
    const state = position({ rules: {}, hands: [1, 5], ...ringBelow });
    expect(types(play(state, 'skip_placement'))).toEqual(
      new Set(['skip_recovery', 'recovery_slide'])
    );
  });

  it.each([
    [undefined, false],
    ['no-placement', false],
    ['empty-hand', true],
    ['empty-hand-or-no-stack', true],
  ] as const)('%s: a player with stacks and an empty hand may slide: %s', (recovery, may) => {
    const rules = recovery ? { recovery } : {};
    const state = position({
      rules,
      hands: [0, 5],
      markers: ringBelow.markers,
      stacks: [[5, 5, 2, 1], own],
    });
    const moving = types(play(state, 'no_placement_action'));
    expect(moving.has('recovery_slide')).toBe(may);
    expect(moving.has('move_stack')).toBe(true);
    expect(moving.has('skip_recovery')).toBe(false);
  });

  it('the hand has to be empty when the turn begins', () => {
    const state = position({
      rules: { recovery: 'empty-hand' },
      hands: [1, 5],
      markers: ringBelow.markers,
      stacks: [[5, 5, 2, 1], own],
    });
    expect(types(play(state, 'skip_placement')).has('recovery_slide')).toBe(false);
    expect(types(play(state, 'place_ring', 6, 1)).has('recovery_slide')).toBe(false);
  });

  it('a ring below an own ring can pay for the slide', () => {
    const state = position({
      rules: { recovery: 'empty-hand' },
      hands: [0, 5],
      markers: ringBelow.markers,
      stacks: [
        [3, 6, 1, 2, 1],
        [6, 2, 2],
      ],
    });
    const slide = play(play(state, 'no_placement_action'), 'recovery_slide');
    expect(slide.board.stacks.get('3,6')?.rings).toEqual([1, 2]);
    expect(slide.players[0].eliminatedRings).toBe(1);
  });

  it('a blocked player with stacks may slide, or pass and lose a cap', () => {
    const state = position({
      rules: { recovery: 'empty-hand', territoryClaim: 'keep-a-stack' },
      hands: [0, 5],
      markers: [[7, 7, 1]],
      stacks: [
        [0, 0, 1, 2, 1],
        [4, 4, 2],
      ],
      open: [
        [0, 0],
        [4, 4],
        [7, 7],
        [7, 6],
      ],
    });
    const blocked = play(state, 'no_placement_action');
    expect(types(blocked)).toEqual(new Set(['skip_recovery', 'recovery_slide']));
    const passed = play(play(blocked, 'skip_recovery'), 'no_line_action');
    expect(types(passed)).toEqual(new Set(['forced_elimination']));
    const slid = play(play(blocked, 'recovery_slide'), 'no_line_action');
    expect(play(slid, 'no_territory_action').currentPlayer).toBe(2);
  });

  it('is no real move, and starts the count again when there was a real move', () => {
    const turn = (stacks: Setup['stacks']) => {
      let state = position({
        rules: { recovery: 'empty-hand' },
        hands: [0, 5],
        markers: ringBelow.markers,
        ...(stacks && { stacks }),
      });
      state = { ...state, realMoves: { idle: [2], solo: 2, soloTurns: 1 } };
      state = play(play(state, 'no_placement_action'), 'recovery_slide');
      return play(play(state, 'no_line_action'), 'no_territory_action');
    };
    const byChoice = turn([[5, 5, 2, 1], own]);
    expect(byChoice.realMoves).toEqual({ idle: [], solo: 2, soloTurns: 1 });
    expect(byChoice.gameStatus).toBe('active');
  });
});

describe('claims', () => {
  /** The corner is walled by two markers of player one. */
  const corner = {
    markers: [
      [1, 0, 1],
      [0, 1, 1],
    ] as Setup['markers'],
  };
  const other: [number, number, number] = [6, 6, 2];

  /** Player one places the only ring, moves it, and is asked about claims. */
  function afterPlacing(rules: RulesOptions, points: number[]) {
    const state = position({ rules, hands: [1, 5], ...corner, stacks: [other], points });
    return play(play(play(state, 'place_ring', 4, 3), 'move_stack', 4, 5), 'no_line_action');
  }

  it.each([
    ['keep-a-stack', [39, 0], false],
    ['stack-at-start', [39, 0], false],
    ['any-when-ahead', [39, 20], false],
    ['any-when-ahead', [20, 0], false],
    ['any-when-ahead', [21, 10], true],
    ['any-when-ahead', [10, 21], true],
  ] as const)(
    '%s with points %j: a player who began without a stack may claim: %s',
    (territoryClaim, points, may) => {
      const state = afterPlacing({ territoryClaim }, [...points]);
      expect(types(state).has('choose_territory_option')).toBe(may);
    }
  );

  it.each([
    ['keep-a-stack', false],
    ['stack-at-start', true],
    ['any-when-ahead', true],
  ] as const)('%s: the only stack may pay if it was there at the start: %s', (claim, may) => {
    let state = position({
      rules: { territoryClaim: claim },
      hands: [0, 5],
      ...corner,
      stacks: [other, [4, 3, 1]],
    });
    state = play(play(state, 'no_placement_action'), 'move_stack', 4, 5);
    state = play(state, 'no_line_action');
    expect(types(state).has('choose_territory_option')).toBe(may);
  });

  it('after a slide by a player with stacks a claim has its usual price: a cap', () => {
    let state = position({
      rules: { territoryClaim: 'stack-at-start', recovery: 'empty-hand' },
      hands: [0, 5],
      markers: [
        [1, 0, 1],
        [0, 2, 1],
      ],
      stacks: [other, [4, 3, 1, 1, 2, 1]],
    });
    state = play(play(state, 'no_placement_action'), 'recovery_slide', 0, 1, '0,2');
    state = play(play(state, 'no_line_action'), 'choose_territory_option');
    const payments = getValidMoves(state);
    expect(payments.map((m) => [m.eliminationContext, m.to])).toEqual([
      ['territory', { x: 4, y: 3 }],
    ]);
    expect(play(state, 'eliminate_rings_from_stack').board.stacks.get('4,3')?.rings).toEqual([2]);
  });

  it('after a slide by a player without stacks a claim costs a ring below another', () => {
    let state = position({
      rules: { territoryClaim: 'stack-at-start', recovery: 'empty-hand' },
      hands: [0, 5],
      markers: [
        [1, 0, 1],
        [0, 2, 1],
      ],
      stacks: [
        [6, 6, 2, 1, 1],
        [4, 3, 2],
      ],
    });
    state = play(play(state, 'no_placement_action'), 'recovery_slide', 0, 1, '0,2');
    state = play(play(state, 'no_line_action'), 'choose_territory_option');
    expect(getValidMoves(state).map((m) => m.eliminationContext)).toEqual(['recovery']);
  });

  it('a player is far ahead above half the target and above twice the points of each other', () => {
    const ahead = (points: number[]) =>
      farAheadPlayer(position({ rules: {}, hands: points.map(() => 1), points }));
    expect(ahead([20, 0])).toBeUndefined();
    expect(ahead([21, 11])).toBeUndefined();
    expect(ahead([21, 10])).toBe(1);
    expect(ahead([10, 3, 21])).toBe(3);
    expect(ahead([10, 11, 21])).toBeUndefined();
  });
});

describe('a game with these options', () => {
  const rules: RulesOptions = {
    territoryClaim: 'any-when-ahead',
    recovery: 'empty-hand-or-no-stack',
    landSpaces: 32,
  };

  it('needs the land of the option', () => {
    expect(position({ rules, hands: [5, 5] }).territoryVictoryMinimum).toBe(32);
  });

  it('keeps them when it is saved, with what a turn began with', () => {
    const state = play(position({ rules, hands: [5, 5] }), 'place_ring', 4, 3);
    expect(state.turnPoints?.stackAtTurnStart).toBe(false);
    const saved = ZodSerializedGameStateSchema.parse(serializeGameState(state));
    const loaded = deserializeGameState(saved as Parameters<typeof deserializeGameState>[0]);
    expect(loaded.rulesOptions).toEqual(state.rulesOptions);
    expect(loaded.turnPoints).toEqual(state.turnPoints);
    const began = { ...state, turnPoints: { ...state.turnPoints!, stackAtTurnStart: true } };
    expect(fingerprintGameState(began)).not.toBe(fingerprintGameState(state));
    for (const name of ['territoryClaim', 'recovery']) {
      const other = { ...saved, rulesOptions: { ...saved.rulesOptions, [name]: 'other' } };
      expect(ZodSerializedGameStateSchema.safeParse(other).success).toBe(false);
    }
  });

  it('keeps them in its notation', () => {
    const rulesOptions: RulesOptions = { scoring: 'multiplier', pointsTarget: TARGET, ...rules };
    const text = serializeGameNotation({
      boardType: 'square8',
      numPlayers: 2,
      moves: [],
      rulesOptions,
    });
    expect(text).toContain('[TerritoryClaim "any-when-ahead"]');
    expect(text).toContain('[Recovery "empty-hand-or-no-stack"]');
    expect(replayGameNotation(text).finalState.rulesOptions).toMatchObject(rulesOptions);
    expect(() => replayGameNotation(text.replace('or-no-stack', 'or-else'))).toThrow('Recovery');
  });

  it('notes nothing about the start of a turn in other games', () => {
    const plain = position({ rules: { territoryClaim: 'keep-a-stack' }, hands: [5, 5] });
    expect(play(plain, 'place_ring', 4, 3).turnPoints).toEqual({
      points: [0, 0],
      ringsAtTurnStart: 0,
    });
  });
});
