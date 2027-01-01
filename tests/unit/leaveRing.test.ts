/**
 * An option for each game: a stack that moves or jumps may leave its top or bottom ring instead of
 * a marker. See docs/rules/STANDARD_RULES.md. The Python half is ai-service/tests/unit/rules/test_leave_ring.py.
 */
import { GameEngine } from '../../src/shared/engine/GameEngine';
import { moveToGameAction } from '../../src/shared/engine/moveActionAdapter';
import {
  applyMovement,
  validateMovement,
} from '../../src/shared/engine/aggregates/MovementAggregate';
import { applyCapture, validateCapture } from '../../src/shared/engine/aggregates/CaptureAggregate';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { ZodMoveSchema } from '../../src/shared/engine/contracts/validators';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { formatMove } from '../../src/shared/engine/notation';
import {
  getValidMoves,
  processTurn,
  validateMove,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../../src/shared/engine/serviceMove';
import {
  canLeaveRings,
  hasTrialRules,
  rulesForNewGame,
  staysOnDevice,
} from '../../src/shared/engine/standardRules';
import type { GameState, Move, Player, RulesOptions } from '../../src/shared/types/game';
import { moveRecordToRRN, moveToMoveRecord, parseRRNMove } from '../../src/shared/types/gameRecord';

const EITHER: RulesOptions = { scoring: 'multiplier', pointsTarget: 1000, leaveRing: 'either' };
type Stack = [x: number, y: number, ...rings: number[]];

/** 8x8, player 1 to move a stack. The rings of a stack from the top down. */
function position(
  stacks: Stack[],
  {
    markers = [],
    rules = EITHER,
  }: { markers?: [number, number, number][]; rules?: RulesOptions } = {}
): GameState {
  const players = [1, 2].map(
    (n) => ({ id: `p${n}`, username: `P${n}`, type: 'human', playerNumber: n }) as Player
  );
  const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
  const state = createInitialGameState('g', 'square8', players, time, false, 1, rules);
  for (const [x, y, ...rings] of stacks) {
    const other = rings.findIndex((ring) => ring !== rings[0]);
    state.board.stacks.set(`${x},${y}`, {
      position: { x, y },
      rings,
      stackHeight: rings.length,
      capHeight: other < 0 ? rings.length : other,
      controllingPlayer: rings[0],
    });
  }
  for (const [x, y, player] of markers) {
    state.board.markers.set(`${x},${y}`, { player, position: { x, y }, type: 'regular' });
  }
  return { ...state, gameStatus: 'active', currentPhase: 'movement' };
}

const at = (p: Move['from']) => (p ? `${p.x},${p.y}` : '');

function step(state: GameState, from: string, to: string, leaves?: Move['leaves'], over = '') {
  const move = getValidMoves(state).find(
    (m) =>
      at(m.from) === from && at(m.to) === to && m.leaves === leaves && at(m.captureTarget) === over
  );
  if (!move) throw new Error(`${from} to ${to} is not legal`);
  return move;
}

const play = (state: GameState, move: Move) => {
  const next = processTurn(state, move).nextState;
  const rings = Object.fromEntries([...next.board.stacks].map(([key, s]) => [key, s.rings]));
  return { next, rings, markers: [...next.board.markers.keys()] };
};

describe('action engine and ring choices', () => {
  it.each([
    ['standard', {}, [1, 2], 'top'],
    ['joined sides, single ring', { ...EITHER, boardEdges: 'joined' }, [1], 'top'],
    [
      'joined corners',
      { ...EITHER, boardEdges: 'joined', territoryJoins: 'corners' },
      [1, 2],
      'bottom',
    ],
    ['single ring', EITHER, [1], 'top'],
    ['one colour', EITHER, [1, 1], 'bottom'],
  ] as const)(
    'rejects a forbidden split on %s before changing the board',
    (_, rules, rings, leaves) => {
      const state = position(
        [
          [0, 0, ...rings],
          [0, 2, 2],
        ],
        { rules }
      );
      for (const move of [step(state, '0,0', '3,0'), step(state, '0,0', '0,3', undefined, '0,2')]) {
        const action = moveToGameAction({ ...move, leaves }, state);
        const engine = new GameEngine(state);
        expect(engine.processAction(action).type).toBe('ERROR_OCCURRED');
        expect(engine.getGameState()).toBe(state);
        if (action.type === 'MOVE_STACK') {
          expect(validateMovement(state, action).valid).toBe(false);
        } else if (action.type === 'OVERTAKING_CAPTURE') {
          expect(validateCapture(state, action).valid).toBe(false);
        }
        expect(engine.processAction(moveToGameAction(move, state)).type).toBe('ACTION_PROCESSED');
      }
    }
  );

  it('preserves the chosen path across the joined edge and leaves a marker there', () => {
    const state = position(
      [
        [0, 0, 1, 2],
        [7, 7, 2],
      ],
      { rules: { boardEdges: 'joined' } }
    );
    const wrap = getValidMoves(state).find(
      (m) => m.type === 'move_stack' && at(m.to) === '6,0' && m.direction?.x === -1
    );
    if (!wrap) throw new Error('Expected a move across the left edge');
    const engine = new GameEngine(state);
    expect(engine.processAction(moveToGameAction({ ...wrap, leaves: 'top' }, state)).type).toBe(
      'ERROR_OCCURRED'
    );
    expect(engine.processAction(moveToGameAction(wrap, state)).type).toBe('ACTION_PROCESSED');
    expect(engine.getGameState().board.stacks.get('6,0')?.rings).toEqual([1, 2]);
    expect(engine.getGameState().board.markers.get('0,0')?.player).toBe(1);
  });

  it('refuses an illegal split through the direct movement and capture APIs', () => {
    const state = position([
      [0, 0, 1],
      [0, 2, 2],
    ]);
    const move = step(state, '0,0', '3,0');
    const jump = step(state, '0,0', '0,3', undefined, '0,2');
    expect(applyMovement(state, { ...move, leaves: 'top' }).success).toBe(false);
    expect(applyCapture(state, { ...jump, leaves: 'top' }).success).toBe(false);
    expect(applyMovement(state, move).success).toBe(true);
    expect(applyCapture(state, jump).success).toBe(true);
  });

  it.each([undefined, 'top', 'bottom'] as const)('keeps %s legal on a mixed stack', (leaves) => {
    const state = position([
      [0, 0, 1, 2],
      [0, 2, 2],
    ]);
    for (const move of [
      step(state, '0,0', '3,0', leaves),
      step(state, '0,0', '0,3', leaves, '0,2'),
    ]) {
      const engine = new GameEngine(state);
      expect(engine.processAction(moveToGameAction(move, state)).type).toBe('ACTION_PROCESSED');
      const { board } = engine.getGameState();
      const expected = processTurn(state, move).nextState.board;
      expect(board.stacks).toEqual(expected.stacks);
      expect(board.markers).toEqual(expected.markers);
    }
  });

  it('checks the ring again on a continuation jump', () => {
    const state = position(
      [
        [0, 0, 1],
        [0, 2, 2],
        [3, 3, 2],
      ],
      { rules: {} }
    );
    // The action engine keeps the landing separately from the prior move log.
    state.moveHistory.push({
      id: 'placed',
      type: 'place_ring',
      player: 1,
      to: { x: 0, y: 0 },
      placementCount: 1,
      moveNumber: 1,
      timestamp: new Date(),
      thinkTime: 0,
    });
    const jump = step(state, '0,0', '0,3', undefined, '0,2');
    const engine = new GameEngine(state);
    expect(engine.processAction(moveToGameAction(jump, state)).type).toBe('ACTION_PROCESSED');
    const next = engine.getGameState();
    expect(next.currentPhase).toBe('chain_capture');
    expect(next.chainCapturePosition).toEqual(jump.to);
    const continuation = getValidMoves(processTurn(state, jump).nextState).find(
      (m) => m.type === 'continue_capture_segment'
    );
    if (!continuation) throw new Error('Expected a continuation jump');
    const action = moveToGameAction(continuation, next);
    expect(action.type).toBe('CONTINUE_CHAIN');
    expect(
      engine.processAction(moveToGameAction({ ...continuation, leaves: 'top' }, next)).type
    ).toBe('ERROR_OCCURRED');
    expect(engine.getGameState()).toBe(next);
    expect(engine.processAction(action).type).toBe('ACTION_PROCESSED');
  });
});

describe('leaving a ring', () => {
  it('is a choice for every stack of two or more', () => {
    const state = position([
      [0, 0, 1, 2],
      [4, 4, 1, 1],
      [7, 0, 1],
      [3, 7, 2],
    ]);
    const found: Record<string, Set<string>> = {};
    for (const move of getValidMoves(state)) {
      (found[at(move.from)] ??= new Set()).add(move.leaves ?? 'marker');
    }
    expect(found).toEqual({
      '0,0': new Set(['marker', 'top', 'bottom']),
      // With rings of one colour both ends are the same.
      '4,4': new Set(['marker', 'top']),
      '7,0': new Set(['marker']),
    });
  });

  it.each([
    { scoring: 'multiplier' as const },
    { ...EITHER, boardEdges: 'joined' as const, territoryJoins: 'corners' as const },
  ])('does not exist with %j', (rules) => {
    const state = position(
      [
        [0, 0, 1, 2],
        [3, 7, 2],
      ],
      { rules }
    );
    expect(getValidMoves(state).some((m) => m.leaves)).toBe(false);
    const move = step(state, '0,0', '0,3');
    expect(validateMove(state, move).valid).toBe(true);
    expect(validateMove(state, { ...move, leaves: 'top' }).valid).toBe(false);
  });

  it.each([{ scoring: 'multiplier' as const }, EITHER])(
    'reads null, which Python writes for a step without a ring, as a marker with %j',
    (rules) => {
      const fromPython = (move: Move) => ({ ...move, leaves: null }) as unknown as Move;
      const start = createInitialGameState(
        'g',
        'square8',
        position([]).players,
        { initialTime: 600, increment: 0, type: 'rapid' },
        false,
        1,
        rules
      );
      const placed: GameState = { ...start, gameStatus: 'active' };
      const place = getValidMoves(placed)[0];
      expect(place.type).toBe('place_ring');
      expect(play(placed, fromPython(place)).rings).toEqual(play(placed, place).rings);

      const jump: Stack[] = [
        [0, 0, 1, 2],
        [0, 2, 2],
      ];
      const state = position(jump, { rules });
      for (const move of [step(state, '0,0', '3,0'), step(state, '0,0', '0,3', undefined, '0,2')]) {
        expect(validateMove(state, fromPython(move)).valid).toBe(true);
        const after = play(state, fromPython(move));
        expect(after.markers).toEqual(['0,0']);
        expect(after.rings).toEqual(play(state, move).rings);
        expect(moveToMoveRecord(fromPython(move))).toEqual(moveToMoveRecord(move));
        const wrong = { ...move, leaves: 'both' } as unknown as Move;
        expect(validateMove(state, wrong).valid).toBe(false);
      }
    }
  );

  it.each([
    [undefined, { '0,3': [1, 2, 1] }, ['0,0']],
    ['top', { '0,0': [1], '0,3': [2, 1] }, []],
    ['bottom', { '0,0': [1], '0,3': [1, 2] }, []],
  ] as const)('puts a stack of one where %s stays', (leaves, stacks, markers) => {
    const state = position([
      [0, 0, 1, 2, 1],
      [7, 7, 2],
    ]);
    const after = play(state, step(state, '0,0', '0,3', leaves));
    expect(after.rings).toEqual({ ...stacks, '7,7': [2] });
    expect(after.markers).toEqual(markers);
    // The height at the start decides how far it goes.
    expect(() => step(state, '0,0', '0,2', leaves)).toThrow('not legal');
  });

  it.each([
    [undefined, [2, 1]],
    ['top', [1]],
    ['bottom', [2]],
  ] as const)('leaving %s, a marker takes the ring that is on top then', (leaves, goes) => {
    const state = position(
      [
        [0, 0, 1, 2, 1],
        [7, 7, 2],
      ],
      { markers: [[0, 3, 2]] }
    );
    const { next, rings } = play(state, step(state, '0,0', '0,3', leaves));
    expect(rings['0,3']).toEqual(goes);
    // It counts for the player who moved, also if it is the other player's ring.
    expect(next.players.map((p) => p.eliminatedRings)).toEqual([1, 0]);
  });

  it('jumps with the cap it had, and chooses again in the next jump', () => {
    const state = position([
      [0, 0, 1, 1],
      [0, 2, 2, 2],
      [3, 4, 2],
      [7, 7, 2],
    ]);
    const { next, rings } = play(state, step(state, '0,0', '0,4', 'top', '0,2'));
    expect(rings).toMatchObject({ '0,0': [1], '0,2': [2], '0,4': [1, 2] });
    expect(next.currentPhase).toBe('chain_capture');
    expect(new Set(getValidMoves(next).map((m) => m.leaves))).toEqual(
      new Set([undefined, 'top', 'bottom'])
    );
    // Hosts that show the options of the decision offer the same moves.
    const { pendingDecision } = processTurn(state, step(state, '0,0', '0,4', 'top', '0,2'));
    expect(pendingDecision?.options.map(moveMatchKey)).toEqual(
      getValidMoves(next).map(moveMatchKey)
    );
  });

  it('ends the jumps when the stack becomes the other player’s', () => {
    const state = position([
      [0, 0, 1, 2],
      [0, 2, 2],
      [3, 4, 2],
      [7, 7, 2],
    ]);
    const { next, rings } = play(state, step(state, '0,0', '0,4', 'top', '0,2'));
    expect(rings['0,4']).toEqual([2, 2]);
    expect(next.currentPhase).not.toBe('chain_capture');
  });

  it('is kept in every written form of a move', () => {
    const state = position([
      [0, 0, 1, 2],
      [0, 2, 2],
      [7, 7, 2],
    ]);
    for (const move of [
      step(state, '0,0', '2,0', 'bottom'),
      step(state, '0,0', '0,3', 'top', '0,2'),
    ]) {
      const { leaves, ...marker } = move;
      expect(moveMatchKey(move)).not.toBe(moveMatchKey(marker));
      expect(formatMove(move)).toBe(`${formatMove(marker)} [${leaves}]`);
      const record = moveToMoveRecord(move);
      expect(record.leaves).toBe(leaves);
      const text = moveRecordToRRN(record, 'square8');
      expect(text).toBe(`${moveRecordToRRN(moveToMoveRecord(marker), 'square8')}[${leaves}]`);
      expect(parseRRNMove(text, 'square8')).toMatchObject({ moveType: move.type, leaves });
      const wire = { ...move, timestamp: '2026-01-01T00:00:00.000Z' };
      expect(ZodMoveSchema.parse(wire)).toMatchObject({ leaves });
      expect(ZodMoveSchema.safeParse({ ...wire, leaves: 'both' }).success).toBe(false);
    }
  });

  it('comes back from a written game', () => {
    const rulesOptions = rulesForNewGame('square8', 2, { leaveRing: true });
    const players = [1, 2].map(
      (n) => ({ id: `p${n}`, username: `P${n}`, type: 'human', playerNumber: n }) as Player
    );
    const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
    let state: GameState = {
      ...createInitialGameState('g', 'square8', players, time, false, 1, rulesOptions),
      gameStatus: 'active',
    };
    const moves: Move[] = [];
    while (moves.filter((m) => m.leaves).length < 6) {
      const legal = getValidMoves(state);
      const nothing = {
        line_processing: 'no_line_action',
        territory_processing: 'no_territory_action',
      };
      const none = nothing[state.currentPhase as keyof typeof nothing];
      if (!legal.length) {
        legal.push({ type: none, player: state.currentPlayer, to: { x: 0, y: 0 } } as Move);
      }
      const chosen =
        legal.filter((m) => m.leaves)[moves.length % 5] ??
        legal.find((m) => m.placementCount === 3) ??
        legal[(moves.length * 7) % legal.length];
      const move = {
        ...chosen,
        moveNumber: moves.length + 1,
        timestamp: new Date(0),
        thinkTime: 0,
      };
      state = processTurn(state, move).nextState;
      moves.push(move);
      if (state.moveHistory.length < moves.length) state = { ...state, moveHistory: [...moves] };
    }
    const text = serializeGameNotation({
      boardType: 'square8',
      numPlayers: 2,
      moves,
      rulesOptions,
    });
    expect(text).toContain('[LeaveRing "either"]');
    const again = replayGameNotation(text);
    expect(again.finalState.rulesOptions).toEqual(rulesOptions);
    const board = (s: GameState) =>
      [...s.board.stacks].map(([key, { rings }]) => [key, rings]).sort();
    expect(board(again.finalState)).toEqual(board(state));
    expect(() => replayGameNotation(text.replace('"either"', '"both"'))).toThrow(/LeaveRing/);
  });
});

describe('the option in a new game', () => {
  const STARTER = { leaveRing: false } as const;

  it.each([
    ['square8', undefined, 'either', 72, 48],
    ['square8', 'sides', 'either', 54, 40],
    ['hex8', undefined, 'jumps', 96, 60],
  ] as const)(
    'is on for two on %s (edges: %s), with its own target, except in the starter rules',
    (board, edges, leaveRing, points, starterPoints) => {
      const rules = rulesForNewGame(board, 2, { edges });
      expect(rules).toMatchObject({
        leaveRing,
        leftRings: 'safe',
        realMoves: 'played',
        pointsTarget: points,
        territoryClaim: 'keep-a-stack',
      });
      expect(canLeaveRings(board, 2, edges)).toBe(true);
      const starter = rulesForNewGame(board, 2, { edges, ...STARTER });
      expect(starter).toMatchObject({ pointsTarget: starterPoints });
      expect(starter).not.toHaveProperty('leaveRing');
      expect(starter).not.toHaveProperty('leftRings');
      if (edges) return;
      // Both are played online. Another mix stays on the practice board.
      expect([rules, starter].map((r) => staysOnDevice(board, r))).toEqual([false, false]);
      const other = leaveRing === 'either' ? 'jumps' : 'either';
      for (const change of [
        { leaveRing: other },
        { leftRings: undefined },
        { realMoves: undefined },
        { territoryClaim: undefined },
      ] as const) {
        expect(hasTrialRules(board, { ...rules, ...change } as RulesOptions)).toBe(true);
      }
      expect(hasTrialRules(board, { ...starter, realMoves: 'played' })).toBe(true);
    }
  );

  it('is off in sudden death, in classic games and where it was not tested', () => {
    for (const board of ['square8', 'hex8'] as const) {
      const starter = rulesForNewGame(board, 2, STARTER);
      const { territoryClaim: _, ...sudden } = starter;
      expect(rulesForNewGame(board, 2, { claim: 'last-stack' })).toEqual(sudden);
    }
    for (const [board, players, edges] of [
      ['square8', 3, undefined],
      ['hex8', 4, undefined],
      ['square10', 2, undefined],
      ['square19', 2, undefined],
      ['hexagonal', 2, undefined],
      ['square8', 2, 'corners'],
    ] as const) {
      expect(canLeaveRings(board, players, edges)).toBe(false);
      const usual = rulesForNewGame(board, players, { edges });
      expect(usual).not.toHaveProperty('leaveRing');
      for (const leaveRing of [true, false]) {
        expect(rulesForNewGame(board, players, { leaveRing, edges })).toEqual(usual);
      }
    }
    expect(rulesForNewGame('square8', 2, { leaveRing: true, classic: true })).toEqual(
      rulesForNewGame('square8', 2, { classic: true })
    );
  });
});

describe('the rules of a new game', () => {
  const jumps = { ...EITHER, leaveRing: 'jumps' } as const;

  it('let only a jump leave a ring where that is the rule', () => {
    const state = position(
      [
        [0, 0, 1, 1],
        [1, 1, 2],
      ],
      { rules: jumps }
    );
    const moves = getValidMoves(state);
    const left = (type: Move['type']) =>
      new Set(moves.filter((m) => m.type === type).map((m) => m.leaves));
    expect(left('move_stack')).toEqual(new Set([undefined]));
    expect(left('overtaking_capture')).toEqual(new Set([undefined, 'top']));
    const slide = step(state, '0,0', '0,2');
    expect(validateMove(state, { ...slide, leaves: 'top' }).valid).toBe(false);
  });

  it.each([EITHER, jumps])('protect a ring just left until the turn is over (%j)', (rules) => {
    const stacks: Stack[] = [
      [1, 0, 1, 1, 1],
      [2, 0, 2],
      [5, 1, 2],
    ];
    for (const leftRings of ['safe', undefined] as const) {
      const state = position(stacks, { rules: { ...rules, leftRings } });
      const { next } = play(state, step(state, '1,0', '4,0', 'top', '2,0'));
      expect(next.currentPhase).toBe('chain_capture');
      expect(next.board.leftRings).toEqual(leftRings && ['1,0']);
      const over = getValidMoves(next).map((m) => at(m.captureTarget));
      expect(over).toContain('5,1');
      expect(over.includes('1,0')).toBe(!leftRings);
    }
  });
});
