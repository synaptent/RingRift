/**
 * Optional, off by default: a square8 board on which left joins right and top
 * joins bottom. See docs/rules/STANDARD_RULES.md.
 */
import { GameEngine } from '../../src/shared/engine/GameEngine';
import { moveToGameAction } from '../../src/shared/engine/moveActionAdapter';
import { fingerprintGameState, hashGameState } from '../../src/shared/engine/core';
import { enumerateProcessLineMoves } from '../../src/shared/engine/aggregates/LineAggregate';
import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { ZodSerializedGameStateSchema } from '../../src/shared/engine/contracts/validators';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { findLinesForPlayer } from '../../src/shared/engine/lineDetection';
import { moveMatchKey } from '../../src/shared/engine/serviceMove';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { findDisconnectedRegions } from '../../src/shared/engine/territoryDetection';
import { detectTerritoryMiniRegions } from '../../src/shared/engine/victoryExplanation';
import {
  getValidMoves,
  processTurn,
  validateMove,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import {
  positionToString,
  type BoardType,
  type GameState,
  type Move,
  type Player,
  type RulesOptions,
} from '../../src/shared/types/game';

const SIDES: RulesOptions = { swapRuleEnabled: false, boardEdges: 'joined' };
const CORNERS: RulesOptions = { ...SIDES, territoryJoins: 'corners' };
const NORMAL: RulesOptions = { swapRuleEnabled: false };

const cell = (at: string) => ({ x: at.charCodeAt(0) - 97, y: Number(at[1]) - 1 });
const key = (at: string) => `${cell(at).x},${cell(at).y}`;
const name = ({ x, y }: { x: number; y: number }) => `${String.fromCharCode(97 + x)}${y + 1}`;

/** A movement turn of player 1. Rings are named from the top. */
function position(
  rules: RulesOptions,
  stacks: Record<string, number[]>,
  markers: Record<string, number> = {},
  boardType: BoardType = 'square8'
): GameState {
  const players = [1, 2].map(
    (playerNumber) =>
      ({
        id: `p${playerNumber}`,
        username: `Player ${playerNumber}`,
        playerNumber,
        type: 'human',
        isReady: true,
        timeRemaining: 0,
        ringsInHand: 5,
        eliminatedRings: 0,
        territorySpaces: 0,
      }) as Player
  );
  const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
  const state = createInitialGameState('g', boardType, players, time, false, 1, rules);
  for (const [at, rings] of Object.entries(stacks)) {
    const other = rings.findIndex((ring) => ring !== rings[0]);
    state.board.stacks.set(key(at), {
      position: cell(at),
      rings,
      stackHeight: rings.length,
      capHeight: other < 0 ? rings.length : other,
      controllingPlayer: rings[0],
    });
  }
  for (const [at, player] of Object.entries(markers)) {
    state.board.markers.set(key(at), { player, position: cell(at), type: 'regular' });
  }
  return { ...state, gameStatus: 'active', currentPhase: 'movement' };
}

const movesOf = (state: GameState, type: Move['type'], to?: string) =>
  getValidMoves(state).filter((m) => m.type === type && (!to || name(m.to) === to));

const ways = (moves: Move[]) => moves.map((m) => [m.direction?.x, m.direction?.y]);

describe('moves over joined edges', () => {
  it('go over the edge, with the square on the board and the direction', () => {
    const state = position(SIDES, { a1: [1, 1] });
    const [left] = movesOf(state, 'move_stack', 'g1').filter((m) => m.direction?.x === -1);
    expect(left).toMatchObject({ from: { x: 0, y: 0 }, to: { x: 6, y: 0 } });
    expect(movesOf(position(NORMAL, { a1: [1, 1] }), 'move_stack')[0]).not.toHaveProperty(
      'direction'
    );
  });

  it('are two moves when two ways lead to one space', () => {
    // 4 steps right or 4 steps left. The marker lies on one of the two.
    const state = position(SIDES, { a1: [1, 1] }, { g1: 2 });
    const both = movesOf(state, 'move_stack', 'e1');
    expect(ways(both)).toEqual(
      expect.arrayContaining([
        [1, 0],
        [-1, 0],
      ])
    );
    expect(both).toHaveLength(2);
    expect(new Set(both.map((m) => m.id)).size).toBe(2);
    expect(new Set(both.map(moveMatchKey)).size).toBe(2);

    const after = (x: number) =>
      processTurn(state, both.find((m) => m.direction?.x === x) as Move).nextState.board;
    expect(after(1).markers.get(key('g1'))?.player).toBe(2);
    expect(after(-1).markers.get(key('g1'))?.player).toBe(1);
    expect(after(-1).stacks.has(key('e1'))).toBe(true);
  });

  it('go at most 7 squares, never back to the start', () => {
    const all = movesOf(position(SIDES, { d4: [1] }), 'move_stack');
    expect(all).toHaveLength(8 * 7);
    expect(all.some((m) => name(m.to) === 'd4')).toBe(false);
    expect(movesOf(position(SIDES, { d4: Array(8).fill(1) }), 'move_stack')).toHaveLength(0);
  });

  it('need the direction to be valid', () => {
    const state = position(SIDES, { a1: [1, 1] });
    const [move] = movesOf(state, 'move_stack', 'e1');
    const { direction: _direction, ...without } = move;
    expect(validateMove(state, move).valid).toBe(true);
    expect(validateMove(state, without as Move).valid).toBe(false);
    expect(validateMove(state, { ...move, direction: { x: 0, y: 1 } }).valid).toBe(false);
    expect(validateMove(state, { ...move, direction: { x: 2, y: 0 } }).valid).toBe(false);
  });

  it.each([
    ['third coordinate', { x: -1, y: 0, z: 0 }],
    ['string component', { x: '-1', y: 0 }],
  ] as const)('rejects a %s in a joined direction before applying the step', (_, malformed) => {
    const walk = position(SIDES, { a1: [1, 1] });
    const jump = position(CORNERS, { a1: [1, 1], h1: [2], d1: [2] });
    const left = (state: GameState, type: Move['type'], to: string) => {
      const move = movesOf(state, type, to).find((m) => m.direction?.x === -1);
      if (!move) throw new Error(`Missing ${type} to ${to}`);
      return move;
    };
    const first = left(jump, 'overtaking_capture', 'f1');
    const chain = processTurn(jump, first).nextState;
    for (const [state, move] of [
      [walk, left(walk, 'move_stack', 'g1')],
      [jump, first],
      [chain, left(chain, 'continue_capture_segment', 'b1')],
    ] as const) {
      const bad = { ...move, direction: malformed } as Move;
      expect(moveMatchKey(bad)).not.toBe(moveMatchKey(move));
      expect(() => processTurn(state, bad)).toThrow(/Invalid move/);
      expect(validateMove(state, bad).valid).toBe(false);
      const legacy = { ...move, direction: { x: -1, y: 0, z: null } } as unknown as Move;
      expect(moveMatchKey(legacy)).toBe(moveMatchKey(move));
      const board = processTurn(state, legacy).nextState.board;
      expect(board.stacks.get(positionToString(move.to))?.controllingPlayer).toBe(1);
    }
  });

  it('jump over the edge, also from both sides at once', () => {
    // From a1: h1 is the next stack to the left, d1 the next one to the right.
    const state = position(SIDES, { a1: [1, 1], h1: [2], d1: [2] });
    const jumps = movesOf(state, 'overtaking_capture', 'f1');
    expect(jumps.map((m) => name(m.captureTarget as never)).sort()).toEqual(['d1', 'h1']);
    expect(jumps.every((m) => validateMove(state, m).valid)).toBe(true);
    const left = jumps.find((m) => m.direction?.x === -1) as Move;
    const { board } = processTurn(state, left).nextState;
    expect(board.stacks.get(key('f1'))?.rings).toEqual([1, 1, 2]);
    expect(board.stacks.has(key('h1'))).toBe(false);
    expect(board.stacks.has(key('d1'))).toBe(true);
  });

  it.each([SIDES, CORNERS])(
    'recovers across joined edges using the on-board destination (%#)',
    (rules) => {
      const state = position(rules, { d4: [2, 1] }, { a1: 1 });
      state.players[0].ringsInHand = 0;
      const [slide] = movesOf(state, 'recovery_slide', 'h1');
      expect(slide).toMatchObject({ recoveryMode: 'fallback', to: cell('h1') });
      const after = processTurn(state, slide).nextState;
      expect(after.board.markers.get(key('h1'))?.player).toBe(1);
      expect(after.board.stacks.get(key('d4'))?.rings).toEqual([2]);
      expect(after.board.markers.has(key('a1'))).toBe(false);
    }
  );

  it('do not exist on other boards', () => {
    const board = createInitialGameState(
      'g',
      'square19',
      position(SIDES, {}).players,
      { initialTime: 600, increment: 0, type: 'rapid' },
      false,
      1,
      SIDES
    ).board;
    expect(board).not.toHaveProperty('edges');
  });
});

describe('lines over joined edges', () => {
  it.each([
    ['standard', NORMAL, 5],
    ['either ring', { leaveRing: 'either' }, 5],
    ['joined sides', SIDES, 8],
    ['joined corners', CORNERS, 8],
  ] as const)(
    'applies every generated four-marker reward through the action engine on %s',
    (_, rules, count) => {
      for (const row of [true, false]) {
        const cells = Array.from({ length: 8 }, (_, x) => name({ x, y: row ? 2 : x }));
        const markers = Object.fromEntries(cells.map((at) => [at, 1]));
        const state = {
          ...position(rules, { d1: [1, 1] }, markers),
          currentPhase: 'line_processing' as const,
        };
        state.board.formedLines = findLinesForPlayer(state.board, 1, 2);
        const choices = movesOf(state, 'choose_line_option').filter(
          (m) => m.collapsedMarkers?.length === 4
        );
        expect(choices).toHaveLength(count);
        const rejected = [];
        for (const move of choices) {
          const engine = new GameEngine(state);
          const action = moveToGameAction(move, state);
          const result = engine.processAction(action);
          if (result.type !== 'ACTION_PROCESSED') {
            rejected.push([move.collapsedMarkers?.map(name), result.payload]);
            continue;
          }
          const after = engine.getGameState();
          expect([...after.board.collapsedSpaces.keys()].sort()).toEqual(
            move.collapsedMarkers?.map(positionToString).sort()
          );
          const canonical = processTurn(state, move).nextState;
          expect(after.board.collapsedSpaces).toEqual(canonical.board.collapsedSpaces);
          expect(after.board.markers).toEqual(canonical.board.markers);
          expect(after.board.markers.size).toBe(4);
          expect(after.players[0].territorySpaces).toBe(4);
        }

        expect(rejected).toEqual([]);

        const invalid = [
          [0, 1, 2, 2],
          [0, 1, 3, 4],
        ];
        if (!state.board.edges) invalid.push([6, 7, 0, 1]);
        for (const indices of invalid) {
          const engine = new GameEngine(state);
          const result = engine.processAction({
            type: 'CHOOSE_LINE_REWARD',
            playerId: 1,
            lineIndex: 0,
            selection: 'MINIMUM_COLLAPSE',
            collapsedPositions: indices.map((i) => cell(cells[i])),
          });
          expect(result).toMatchObject({
            type: 'ERROR_OCCURRED',
            payload: { code: 'NON_CONSECUTIVE' },
          });
          expect(engine.getGameState()).toBe(state);
        }
      }
    }
  );

  it.each([5, 6, 7])('keeps the ends of a %i-marker line distinct across a join', (length) => {
    const cells = ['g3', 'h3', 'a3', 'b3', 'c3', 'd3', 'e3'].slice(0, length);
    const markers = Object.fromEntries(cells.map((at) => [at, 1]));
    const state = {
      ...position(SIDES, { d1: [1, 1] }, markers),
      currentPhase: 'line_processing' as const,
    };
    state.board.formedLines = findLinesForPlayer(state.board, 1, 2);
    const engine = new GameEngine(state);
    const choose = (segment: string[]) =>
      engine.processAction({
        type: 'CHOOSE_LINE_REWARD',
        playerId: 1,
        lineIndex: 0,
        selection: 'MINIMUM_COLLAPSE',
        collapsedPositions: segment.map(cell),
      });
    expect(choose([...cells.slice(-2), ...cells.slice(0, 2)])).toMatchObject({
      type: 'ERROR_OCCURRED',
      payload: { code: 'NON_CONSECUTIVE' },
    });
    expect(choose(cells.slice(0, 4))).toMatchObject({ type: 'ACTION_PROCESSED' });
  });

  it('go over the edge', () => {
    const markers = { g1: 1, h1: 1, a1: 1, b1: 1 };
    const [line, ...others] = findLinesForPlayer(position(SIDES, {}, markers).board, 1, 2);
    expect(others).toHaveLength(0);
    expect(line.positions.map(name).sort()).toEqual(['a1', 'b1', 'g1', 'h1']);
    expect(findLinesForPlayer(position(NORMAL, {}, markers).board, 1, 2)).toHaveLength(0);
  });

  it.each([
    ['a row', (i: number) => name({ x: i, y: 2 })],
    ['a diagonal', (i: number) => name({ x: i, y: (i + 3) % 8 })],
  ])('that go once around in %s are one line of 8 with eight pieces', (_what, at) => {
    const markers = Object.fromEntries(Array.from({ length: 8 }, (_, i) => [at(i), 1]));
    const state = {
      ...position(SIDES, { d1: [1, 1] }, markers),
      currentPhase: 'line_processing' as const,
    };
    const lines = findLinesForPlayer(state.board, 1, 2);
    expect(lines.map((line) => line.positions.length)).toEqual([8]);
    expect(enumerateProcessLineMoves(state, 1)).toHaveLength(1);

    const pieces = movesOf(state, 'choose_line_option').filter(
      (m) => m.collapsedMarkers?.length === 4
    );
    const sets = pieces.map((m) => m.collapsedMarkers?.map(name).sort().join());
    expect(new Set(sets).size).toBe(8);
    expect(pieces.every((m) => validateMove(state, m).valid)).toBe(true);
  });
});

describe('territory over joined edges', () => {
  const RING = ['g1', 'a1', 'h2', 'h8'];
  const areas = (rules: RulesOptions, wall: string[]) =>
    findDisconnectedRegions(
      position(rules, { d4: [1], e6: [2] }, Object.fromEntries(wall.map((at) => [at, 1]))).board,
      1
    ).map((area) => area.spaces.map(name).sort());

  it('is closed off by markers past the edge', () => {
    // h1 is enclosed by its four neighbours; a player is missing inside.
    expect(areas(SIDES, RING)).toContainEqual(['h1']);
  });

  it('connects over corners only when the rules say so', () => {
    expect(areas(CORNERS, RING)).toHaveLength(0);
    const corners = ['g8', 'a8', 'g2', 'a2'];
    expect(areas(CORNERS, [...RING, ...corners])).toContainEqual(['h1']);
  });

  it('is not walled in by an edge', () => {
    // Without joined edges these two markers cut off the corner.
    expect(areas(NORMAL, ['b1', 'a2'])).toContainEqual(['a1']);
    expect(areas(SIDES, ['b1', 'a2'])).toHaveLength(0);
  });

  it('keeps the boards apart, whichever is asked first', () => {
    expect(areas(SIDES, RING)).toHaveLength(1);
    expect(areas(CORNERS, RING)).toHaveLength(0);
    expect(areas(SIDES, RING)).toHaveLength(1);
  });
});

describe('the state of the board', () => {
  it('keeps joined edges when it is saved and played on', () => {
    const before = position(CORNERS, { a1: [1, 1] });
    const saved = JSON.parse(JSON.stringify(serializeGameState(before)));
    expect(ZodSerializedGameStateSchema.safeParse(saved).success).toBe(true);
    const back = deserializeGameState(saved);
    expect(back.board).toMatchObject({ edges: 'joined', territoryJoins: 'corners' });
    expect(movesOf(back, 'move_stack').map(moveMatchKey)).toEqual(
      movesOf(before, 'move_stack').map(moveMatchKey)
    );
    const [move] = movesOf(back, 'move_stack', 'e1');
    expect(processTurn(back, move).nextState.board.edges).toBe('joined');
  });

  it('is unchanged for normal rules', () => {
    const normal = position(NORMAL, { a1: [1, 1] });
    expect(normal.board).not.toHaveProperty('edges');
    expect(normal.board).not.toHaveProperty('territoryJoins');
    expect(Object.keys(serializeGameState(normal).board)).not.toContain('edges');
    // The property only adds to what tells two positions apart.
    const joined = position(SIDES, { a1: [1, 1] });
    expect(fingerprintGameState(joined)).not.toBe(fingerprintGameState(normal));
    expect(hashGameState(normal)).toBe(hashGameState(position({}, { a1: [1, 1] })));
  });

  it('explains a territory win with regions that go over the edge', () => {
    const regions = (rules: RulesOptions, ...at: string[]) => {
      const { board } = position(rules, {});
      at.forEach((square) => board.collapsedSpaces.set(key(square), 1));
      return detectTerritoryMiniRegions(board, 1).regionCount;
    };
    expect(regions(NORMAL, 'a1', 'h1')).toBe(2);
    expect(regions(SIDES, 'a1', 'h1')).toBe(1);
    expect(regions(SIDES, 'a1', 'h8')).toBe(2);
    expect(regions(CORNERS, 'a1', 'h8')).toBe(1);
  });

  it('exists for two players on square8 only', () => {
    const sides = { scoring: 'multiplier', boardEdges: 'joined', pointsTarget: 40 };
    expect(rulesForNewGame('square8', 2, { edges: 'sides' })).toMatchObject(sides);
    expect(rulesForNewGame('square8', 2, { edges: 'sides' })).not.toHaveProperty('territoryJoins');
    expect(rulesForNewGame('square8', 2, { edges: 'corners' })).toMatchObject({
      ...sides,
      pointsTarget: 60,
      territoryJoins: 'corners',
    });
    expect(rulesForNewGame('square8', 3, { edges: 'sides' })).not.toHaveProperty('boardEdges');
    expect(rulesForNewGame('hex8', 2, { edges: 'sides' })).not.toHaveProperty('boardEdges');
    expect(rulesForNewGame('square8', 2)).not.toHaveProperty('boardEdges');
  });
});
