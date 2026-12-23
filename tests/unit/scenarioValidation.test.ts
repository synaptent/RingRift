/**
 * Refusal coverage for the saved-scenario position gate,
 * src/client/sandbox/scenarioValidation.ts (scenarioPositionError).
 *
 * The real shared parser (validateSerializedGameState) runs unmocked, so some
 * inputs the gate could in principle refuse are refused earlier, by the parser,
 * with an 'Invalid saved position. ' message. Those cases pin that prefix and
 * say so in a comment.
 *
 * Board types: BoardType is 'square8' | 'square19' | 'hex8' | 'hexagonal'
 * (src/shared/types/game.ts:1). All four are covered for the accepted base state
 * and for the size check. Cell-edge checks run on square8 and hex8 (two edges
 * of each) and on the largest board of each family (square19, hexagonal)
 * once; the remaining conditions do not depend on the board type, only on
 * whether the key is square-shaped or hex-shaped, so they run on square8 and
 * hex8 only.
 */
import { scenarioPositionError } from '../../src/client/sandbox/scenarioValidation';
import { validateSerializedGameState } from '../../src/shared/engine/contracts/validators';
import type { BoardType } from '../../src/shared/types/game';

// ---------------------------------------------------------------------------
// Typed literal states. Fields the gate reads are typed; the rest are the
// smallest set the shared parser (validators.ts:333-361) requires.
// ---------------------------------------------------------------------------

interface Pos {
  x: number;
  y: number;
  z?: number;
}
interface StackLit {
  position: Pos;
  rings: number[];
  stackHeight: number;
  capHeight: number;
  controllingPlayer: number;
}
interface MarkerLit {
  position: Pos;
  player: number;
  type: 'regular';
}
interface PlayerLit {
  playerNumber: number;
  ringsInHand: number;
  eliminatedRings: number;
  territorySpaces: number;
}
interface MoveLit {
  id: string;
  type: 'move_stack';
  player: number;
  to: Pos;
  // unknown so tests can feed values the parser must judge (null, numbers).
  timestamp: unknown;
  thinkTime: number;
  moveNumber: number;
}
interface Scenario {
  board: {
    type: BoardType;
    size: number;
    stacks: Record<string, StackLit>;
    markers: Record<string, MarkerLit>;
    collapsedSpaces: Record<string, number>;
    eliminatedRings: Record<string, number>;
  };
  players: PlayerLit[];
  currentPlayer: number;
  currentPhase: 'movement';
  turnNumber: number;
  moveHistory: MoveLit[];
  gameStatus: 'active';
  winner?: number;
}

const player = (playerNumber: number): PlayerLit => ({
  playerNumber,
  ringsInHand: 10,
  eliminatedRings: 0,
  territorySpaces: 0,
});

/** square8, `playerCount` players (2..4): two stacks, one marker, one collapsed space. */
function square8Base(playerCount = 2): Scenario {
  const s: Scenario = {
    board: {
      type: 'square8',
      size: 8,
      stacks: {
        '2,3': {
          position: { x: 2, y: 3 },
          rings: [1, 1, 2],
          stackHeight: 3,
          capHeight: 2,
          controllingPlayer: 1,
        },
        '5,4': {
          position: { x: 5, y: 4 },
          rings: [2],
          stackHeight: 1,
          capHeight: 1,
          controllingPlayer: 2,
        },
      },
      markers: { '3,3': { position: { x: 3, y: 3 }, player: 1, type: 'regular' } },
      collapsedSpaces: { '0,0': 2 },
      eliminatedRings: {},
    },
    players: [player(1), player(2)],
    currentPlayer: 1,
    currentPhase: 'movement',
    turnNumber: 1,
    moveHistory: [],
    gameStatus: 'active',
  };
  if (playerCount >= 3) {
    s.players.push(player(3));
    s.board.stacks['6,6'] = {
      position: { x: 6, y: 6 },
      rings: [3],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 3,
    };
  }
  if (playerCount >= 4) {
    s.players.push(player(4));
    s.board.stacks['6,7'] = {
      position: { x: 6, y: 7 },
      rings: [4],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 4,
    };
  }
  return s;
}

/** hex8 (size 9, radius 4), two players, cube coordinates with x+y+z = 0. */
function hex8Base(): Scenario {
  return {
    board: {
      type: 'hex8',
      size: 9,
      stacks: {
        '1,-1,0': {
          position: { x: 1, y: -1, z: 0 },
          rings: [1, 2],
          stackHeight: 2,
          capHeight: 1,
          controllingPlayer: 1,
        },
        '-2,1,1': {
          position: { x: -2, y: 1, z: 1 },
          rings: [2],
          stackHeight: 1,
          capHeight: 1,
          controllingPlayer: 2,
        },
      },
      markers: { '0,2,-2': { position: { x: 0, y: 2, z: -2 }, player: 1, type: 'regular' } },
      collapsedSpaces: { '3,-3,0': 2 },
      eliminatedRings: {},
    },
    players: [player(1), player(2)],
    currentPlayer: 1,
    currentPhase: 'movement',
    turnNumber: 1,
    moveHistory: [],
    gameStatus: 'active',
  };
}

/** square19: the square8 base with the board header changed (all cells still on board). */
function square19Base(): Scenario {
  const s = square8Base();
  s.board.type = 'square19';
  s.board.size = 19;
  return s;
}

/** hexagonal (size 25, radius 12): the hex8 base with the board header changed. */
function hexagonalBase(): Scenario {
  const s = hex8Base();
  s.board.type = 'hexagonal';
  s.board.size = 25;
  return s;
}

const move = (overrides: Partial<MoveLit> = {}): MoveLit => ({
  id: 'm1',
  type: 'move_stack',
  player: 1,
  to: { x: 1, y: 1 },
  timestamp: '2026-01-01T00:00:00.000Z',
  thinkTime: 0,
  moveNumber: 1,
  ...overrides,
});

/** Fresh base, one mutation applied. */
function edit(mutate: (s: Scenario) => void, make: () => Scenario = square8Base): Scenario {
  const s = make();
  mutate(s);
  return s;
}

type CellMap = 'stacks' | 'markers' | 'collapsedSpaces';

/** Add one well-formed cell (owner 1, position as given) to the named map. */
function addCell(s: Scenario, map: CellMap, key: string, position: Pos): void {
  if (map === 'stacks') {
    s.board.stacks[key] = {
      position,
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    };
  } else if (map === 'markers') {
    s.board.markers[key] = { position, player: 1, type: 'regular' };
  } else {
    s.board.collapsedSpaces[key] = 1;
  }
}

const MAPS: CellMap[] = ['stacks', 'markers', 'collapsedSpaces'];

const check = (s: unknown, boardType: BoardType = 'square8', playerCount = 2) =>
  scenarioPositionError(s, boardType, playerCount);

const OWN_MESSAGES = [
  "The saved turn must start from the current player's stack.",
  'Board type or size does not match the scenario.',
  'Player numbers do not match the scenario.',
  'Invalid or overlapping board cells.',
  'Stack data is inconsistent with its cell.',
  'Marker data is inconsistent with its cell.',
  'Invalid territory owner.',
  'Invalid move history.',
];

/**
 * A refusal made by the shared parser: exact repo prefix, one segment only,
 * not one of this module's own messages, and (when given) the field path that
 * formatZodError puts before ': ' (validators.ts:588, 595).
 */
function expectParserRefusal(got: string | undefined, path?: string): void {
  expect(got).toBeDefined();
  const text = got as string; // checked defined on the line above
  expect(text.startsWith('Invalid saved position. ')).toBe(true);
  expect(text).not.toContain(';');
  expect(OWN_MESSAGES).not.toContain(text);
  if (path !== undefined) {
    expect(text.startsWith('Invalid saved position. ' + path + ': ')).toBe(true);
  }
}

// ---------------------------------------------------------------------------

describe('scenarioPositionError', () => {
  describe.each([
    {
      state: square8Base(),
      own: '2,3',
      other: '5,4',
      empty: '5,5',
      invalid: '2, 3',
      gap: { x: 5, y: 5 },
    },
    {
      state: hex8Base(),
      own: '1,-1,0',
      other: '-2,1,1',
      empty: '0,0,0',
      invalid: '1, -1,0',
      gap: { x: 0, y: 0, z: 0 },
    },
  ])('saved turn origins on $state.board.type', ({ state, own, other, empty, invalid, gap }) => {
    const validate = (changes: Record<string, unknown>) =>
      check({ ...state, ...changes }, state.board.type);
    const chain = { currentPhase: 'chain_capture' };
    const message = "The saved turn must start from the current player's stack.";
    it.each([empty, other, invalid])('rejects an unusable movement origin %s', (key) => {
      expect(validate({ mustMoveFromStackKey: key })).toBe(message);
    });
    it('requires a supplied chain origin to point to a controlled stack', () => {
      for (const pos of [gap, state.board.stacks[other].position]) {
        expect(validate({ ...chain, chainCapturePosition: pos })).toBe(message);
      }
    });
    it('accepts absent and controlled origins for the current player', () => {
      expect(validate({ mustMoveFromStackKey: own })).toBeUndefined();
      expect(validate({ currentPlayer: 2, mustMoveFromStackKey: other })).toBeUndefined();
      expect(validate(chain)).toBeUndefined();
      expect(
        validate({ ...chain, chainCapturePosition: state.board.stacks[own].position })
      ).toBeUndefined();
    });
    it('ignores inactive constraints outside the corresponding live phase', () => {
      const stale = { mustMoveFromStackKey: empty, chainCapturePosition: gap };
      expect(validate({ ...stale, currentPhase: 'line_processing' })).toBeUndefined();
      expect(validate({ ...stale, gameStatus: 'completed' })).toBeUndefined();
      expect(validate({ ...chain, ...stale, gameStatus: 'completed' })).toBeUndefined();
    });
  });

  describe('accepted base states (positive controls)', () => {
    test.each<[string, Scenario, BoardType, number]>([
      ['square8 / 2 players', square8Base(2), 'square8', 2],
      ['square8 / 3 players', square8Base(3), 'square8', 3],
      ['square8 / 4 players', square8Base(4), 'square8', 4],
      ['hex8 / 2 players', hex8Base(), 'hex8', 2],
      ['square19 / 2 players', square19Base(), 'square19', 2],
      ['hexagonal / 2 players', hexagonalBase(), 'hexagonal', 2],
    ])('%s returns undefined', (_n, s, bt, pc) => {
      expect(check(s, bt, pc)).toBeUndefined();
    });

    test('an empty position (no stacks, markers or collapsed spaces) is accepted', () => {
      const s = edit((x) => {
        x.board.stacks = {};
        x.board.markers = {};
        x.board.collapsedSpaces = {};
      });
      expect(check(s)).toBeUndefined();
    });
  });

  describe('input the shared parser refuses (validators.ts validateSerializedGameState)', () => {
    // Repo's part: formatZodError (validators.ts:567-598) builds each segment's
    // path prefix as `${normalizedPath.join('.')}: ` (line 588), returns each
    // segment as `${pathPrefix}${message}` (line 595) and joins segments with '; '
    // (line 597), and scenarioValidation.ts:23 adds the prefix and keeps only the
    // first segment. The library's part: the sentence after "<path>: ". These tests
    // assert only the repo's part (prefix, no ';', the path) and that the result is
    // not one of this module's own seven messages.
    test('null is refused with the first parser segment only', () => {
      expectParserRefusal(check(null));
    });

    test('a string is refused with the first parser segment only', () => {
      expectParserRefusal(check('not a state'));
    });

    test('{} is refused with only the first of several parser segments (board)', () => {
      const full = validateSerializedGameState({});
      expect(full.success).toBe(false);
      // The parser reports several problems joined by ';' ...
      expect(full.success ? '' : full.error).toContain(';');
      // ... and the gate returns only the first one.
      const got = check({});
      expectParserRefusal(got, 'board');
      expect(got).not.toContain(';');
    });

    test('a state whose board is missing is refused at board', () => {
      const withoutBoard = Object.fromEntries(
        Object.entries(square8Base()).filter(([key]) => key !== 'board')
      );
      expectParserRefusal(check(withoutBoard), 'board');
    });

    test('a state with several parser errors keeps only the first segment', () => {
      const s = edit((x) => {
        x.currentPlayer = 0; // parser: validators.ts:351
        x.turnNumber = 0; // parser: validators.ts:353
      });
      const full = validateSerializedGameState(s);
      expect(full.success ? '' : full.error).toContain(';');
      const got = check(s);
      expectParserRefusal(got, 'currentPlayer');
      expect(got).not.toContain(';');
    });
  });

  describe("'Board type or size does not match the scenario.'", () => {
    test.each<[BoardType, BoardType]>([
      ['square8', 'hex8'],
      ['square8', 'square19'],
      ['square8', 'hexagonal'],
      ['hex8', 'square8'],
      ['hex8', 'hexagonal'],
      ['hex8', 'square19'],
      ['square19', 'square8'],
      ['hexagonal', 'hex8'],
    ])('state type %s with boardType argument %s', (stateType, argument) => {
      const make: Record<BoardType, () => Scenario> = {
        square8: square8Base,
        hex8: hex8Base,
        square19: square19Base,
        hexagonal: hexagonalBase,
      };
      const s = make[stateType]();
      expect(check(s, stateType)).toBeUndefined(); // control: same state, matching argument
      expect(check(s, argument)).toBe('Board type or size does not match the scenario.');
    });

    test.each<[BoardType, number, () => Scenario]>([
      ['square8', 8, square8Base],
      ['square19', 19, square19Base],
      ['hex8', 9, hex8Base],
      ['hexagonal', 25, hexagonalBase],
    ])(
      '%s: board.size one below / one above the configured size %i is refused',
      (type, size, make) => {
        expect(
          check(
            edit((s) => (s.board.size = size), make),
            type
          )
        ).toBeUndefined(); // control
        expect(
          check(
            edit((s) => (s.board.size = size - 1), make),
            type
          )
        ).toBe('Board type or size does not match the scenario.');
        expect(
          check(
            edit((s) => (s.board.size = size + 1), make),
            type
          )
        ).toBe('Board type or size does not match the scenario.');
      }
    );
  });

  describe("'Player numbers do not match the scenario.'", () => {
    const MSG = 'Player numbers do not match the scenario.';

    test('players.length one fewer than playerCount (argument 3, two players)', () => {
      expect(check(square8Base(), 'square8', 2)).toBeUndefined(); // control
      expect(check(square8Base(), 'square8', 3)).toBe(MSG);
    });

    test('players.length one more than playerCount (third player added, argument 2)', () => {
      const s = edit((x) => x.players.push(player(3)));
      expect(check(s, 'square8', 3)).toBeUndefined(); // control: same state, argument 3
      expect(check(s, 'square8', 2)).toBe(MSG);
    });

    test('five players with playerCount 5 is refused by the > 4 clause alone', () => {
      const five = edit((x) => x.players.push(player(3), player(4), player(5)));
      // Everything else is consistent: length equals playerCount, numbers are 1..5,
      // currentPlayer 1 <= 5. The same shape with four players is accepted.
      const four = edit((x) => x.players.push(player(3), player(4)));
      expect(check(four, 'square8', 4)).toBeUndefined();
      expect(check(five, 'square8', 5)).toBe(MSG);
    });

    test('players numbered 2,1 (swapped) is refused', () => {
      expect(check(edit((x) => x.players.reverse()))).toBe(MSG);
    });

    test('players numbered 1,3 (gap) is refused', () => {
      expect(check(edit((x) => (x.players[1].playerNumber = 3)))).toBe(MSG);
    });

    test('players numbered 1,1 (duplicate) is refused', () => {
      expect(check(edit((x) => (x.players[1].playerNumber = 1)))).toBe(MSG);
    });

    test('three players numbered 1,2,4 (gap at the end) is refused', () => {
      const ok = edit((x) => x.players.push(player(3)));
      const gap = edit((x) => x.players.push(player(4)));
      expect(check(ok, 'square8', 3)).toBeUndefined();
      expect(check(gap, 'square8', 3)).toBe(MSG);
    });

    test('currentPlayer 3 with playerCount 2 is refused; currentPlayer 2 is accepted', () => {
      expect(check(edit((x) => (x.currentPlayer = 2)))).toBeUndefined();
      expect(check(edit((x) => (x.currentPlayer = 3)))).toBe(MSG);
    });

    test('winner 3 with playerCount 2 is refused; winner 2 and no winner are accepted', () => {
      expect(check(square8Base())).toBeUndefined(); // winner undefined
      expect(check(edit((x) => (x.winner = 2)))).toBeUndefined();
      expect(check(edit((x) => (x.winner = 3)))).toBe(MSG);
    });

    test('currentPlayer 0 and -1 are refused by the parser, before the gate (validators.ts:351)', () => {
      expectParserRefusal(check(edit((x) => (x.currentPlayer = 0))), 'currentPlayer');
      expectParserRefusal(check(edit((x) => (x.currentPlayer = -1))), 'currentPlayer');
    });

    test('winner 0 is refused by the parser, before the gate (validators.ts:356)', () => {
      expectParserRefusal(check(edit((x) => (x.winner = 0))), 'winner');
    });

    test('player number 0 is refused by the parser, before the gate (validators.ts:242)', () => {
      expectParserRefusal(
        check(edit((x) => (x.players[0].playerNumber = 0))),
        'players.0.playerNumber'
      );
    });

    // NOTE(owner): ran it: a 'winner' of 2 on a state whose gameStatus is 'active' and
    // currentPhase 'movement' returns undefined (test above), so a saved position
    // can claim a winner while the game is still active. validators.ts:356 only
    // requires winner to be a positive integer, and scenarioValidation.ts:32 only
    // bounds it above. Whether that is intended for teaching positions: cause not
    // established.
    test('a winner is accepted on a game that is still active (recorded, see NOTE(owner))', () => {
      const s = edit((x) => (x.winner = 1));
      expect(s.gameStatus).toBe('active');
      expect(check(s)).toBeUndefined();
    });
  });

  describe("'Invalid or overlapping board cells.'", () => {
    const MSG = 'Invalid or overlapping board cells.';

    describe('the same key in two maps', () => {
      test('stack + marker at 2,3 (marker added on the stack cell)', () => {
        expect(check(edit((s) => addCell(s, 'markers', '4,4', { x: 4, y: 4 })))).toBeUndefined();
        expect(check(edit((s) => addCell(s, 'markers', '2,3', { x: 2, y: 3 })))).toBe(MSG);
      });
      test('stack + collapsed space at 2,3 (collapsed space added on the stack cell)', () => {
        expect(
          check(edit((s) => addCell(s, 'collapsedSpaces', '4,4', { x: 4, y: 4 })))
        ).toBeUndefined();
        expect(check(edit((s) => addCell(s, 'collapsedSpaces', '2,3', { x: 2, y: 3 })))).toBe(MSG);
      });
      test('marker + collapsed space at 3,3 (collapsed space added on the marker cell)', () => {
        expect(
          check(edit((s) => addCell(s, 'collapsedSpaces', '4,4', { x: 4, y: 4 })))
        ).toBeUndefined(); // control
        expect(check(edit((s) => addCell(s, 'collapsedSpaces', '3,3', { x: 3, y: 3 })))).toBe(MSG);
      });
      test('marker + collapsed space on hex8 (collapsed space added on the marker cell 0,2,-2)', () => {
        expect(
          check(
            edit((s) => addCell(s, 'collapsedSpaces', '1,1,-2', { x: 1, y: 1, z: -2 }), hex8Base),
            'hex8'
          )
        ).toBeUndefined();
        expect(
          check(
            edit((s) => addCell(s, 'collapsedSpaces', '0,2,-2', { x: 0, y: 2, z: -2 }), hex8Base),
            'hex8'
          )
        ).toBe(MSG);
      });
    });

    // Each bad key is added to each map in turn. The key's position object is
    // well-formed where it can be, so only the key differs from the control.
    // Cell checks run before the stack/marker checks, so a bad key is reported
    // by this message whatever the entry's position says.
    describe('key text that does not round-trip through stringToPosition/positionToString', () => {
      test.each(MAPS)('%s: control "1,2" is accepted', (map) => {
        expect(check(edit((s) => addCell(s, map, '1,2', { x: 1, y: 2 })))).toBeUndefined();
      });
      test.each(
        MAPS.flatMap(
          (map) =>
            ['01,2', '1, 2', '1,2,', '+1,2', '-0,1', '0x1,2'].map((key) => [map, key] as const) // as const: keep the [map, key] pair a tuple for test.each
        )
      )('%s: key %j', (map, key) => {
        expect(check(edit((s) => addCell(s, map, key, { x: 1, y: 2 })))).toBe(MSG);
      });
    });

    describe('keys that are not two or three numbers', () => {
      test.each(['', ',', 'a,b', '1', 'NaN,2'])('marker key %j', (key) => {
        expect(check(edit((s) => addCell(s, 'markers', key, { x: 1, y: 2 })))).toBe(MSG);
      });
    });

    describe('non-integer or unsafe coordinates', () => {
      // '1.5,2' and '1e+21,2' round-trip and (square) '1.5' passes the bounds
      // test, so on square8 only the Number.isSafeInteger clause refuses '1.5,2'.
      test.each(['1.5,2', '2,1.5', '1e+21,2', '1e400,2', 'NaN,2', '9007199254740992,2'])(
        'square8 marker key %j',
        (key) => {
          expect(check(edit((s) => addCell(s, 'markers', key, { x: 1, y: 2 })))).toBe(MSG);
        }
      );
      test('control for the largest safe integer: 9007199254740991,2 is also refused, by the bounds check', () => {
        // Safe integer but far off an 8-wide board: shows MAX_SAFE_INTEGER alone is not an isolated case.
        expect(
          check(edit((s) => addCell(s, 'markers', '9007199254740991,2', { x: 1, y: 2 })))
        ).toBe(MSG);
      });
      test.each(['0.5,-0.5,0', '0,0.5,-0.5', '1e+21,-1e+21,0'])('hex8 marker key %j', (key) => {
        const control = edit(
          (s) => addCell(s, 'markers', '0,1,-1', { x: 0, y: 1, z: -1 }),
          hex8Base
        );
        expect(check(control, 'hex8')).toBeUndefined();
        expect(
          check(
            edit((s) => addCell(s, 'markers', key, { x: 0, y: 1, z: -1 }), hex8Base),
            'hex8'
          )
        ).toBe(MSG);
      });
    });

    describe('wrong coordinate shape for the board family', () => {
      test('square8 key with a z coordinate (1,2,0) is refused; 1,2 is accepted', () => {
        expect(check(edit((s) => addCell(s, 'markers', '1,2', { x: 1, y: 2 })))).toBeUndefined();
        expect(check(edit((s) => addCell(s, 'markers', '1,2,0', { x: 1, y: 2, z: 0 })))).toBe(MSG);
      });
      test('hex8 key without z (1,-1) is refused; 0,1,-1 is accepted', () => {
        expect(
          check(
            edit((s) => addCell(s, 'markers', '0,1,-1', { x: 0, y: 1, z: -1 }), hex8Base),
            'hex8'
          )
        ).toBeUndefined();
        expect(
          check(
            edit((s) => addCell(s, 'markers', '1,-1', { x: 1, y: -1 }), hex8Base),
            'hex8'
          )
        ).toBe(MSG);
      });
      test.each(MAPS)('hex8 %s: key without z is refused', (map) => {
        expect(
          check(
            edit((s) => addCell(s, map, '0,1', { x: 0, y: 1 }), hex8Base),
            'hex8'
          )
        ).toBe(MSG);
      });
      test.each(MAPS)('square8 %s: key with z is refused', (map) => {
        expect(check(edit((s) => addCell(s, map, '4,4,0', { x: 4, y: 4, z: 0 })))).toBe(MSG);
      });
    });

    describe('cells off the board', () => {
      test.each(MAPS)(
        'square8 %s: 7,7 (corner) accepted, 8,0 / 0,8 / -1,0 / 0,-1 refused',
        (map) => {
          expect(check(edit((s) => addCell(s, map, '7,7', { x: 7, y: 7 })))).toBeUndefined();
          expect(check(edit((s) => addCell(s, map, '0,7', { x: 0, y: 7 })))).toBeUndefined();
          expect(check(edit((s) => addCell(s, map, '7,0', { x: 7, y: 0 })))).toBeUndefined();
          const offBoard: Array<[string, Pos]> = [
            ['8,0', { x: 8, y: 0 }],
            ['0,8', { x: 0, y: 8 }],
            ['-1,0', { x: -1, y: 0 }],
            ['0,-1', { x: 0, y: -1 }],
          ];
          for (const [key, position] of offBoard) {
            expect(check(edit((s) => addCell(s, map, key, position)))).toBe(MSG);
          }
        }
      );
      test('square19 marker: 18,18 accepted, 19,0 refused', () => {
        expect(
          check(
            edit((s) => addCell(s, 'markers', '18,18', { x: 18, y: 18 }), square19Base),
            'square19'
          )
        ).toBeUndefined();
        expect(
          check(
            edit((s) => addCell(s, 'markers', '19,0', { x: 19, y: 0 }), square19Base),
            'square19'
          )
        ).toBe(MSG);
      });
      test.each(MAPS)('hex8 %s: edge 4,-4,0 accepted; 5,-5,0 (beyond radius) refused', (map) => {
        expect(
          check(
            edit((s) => addCell(s, map, '4,-4,0', { x: 4, y: -4, z: 0 }), hex8Base),
            'hex8'
          )
        ).toBeUndefined();
        expect(
          check(
            edit((s) => addCell(s, map, '5,-5,0', { x: 5, y: -5, z: 0 }), hex8Base),
            'hex8'
          )
        ).toBe(MSG);
        expect(
          check(
            edit((s) => addCell(s, map, '0,-5,5', { x: 0, y: -5, z: 5 }), hex8Base),
            'hex8'
          )
        ).toBe(MSG);
      });
      test('hex8 marker with x+y+z != 0 (1,1,1) is refused; 0,1,-1 is accepted', () => {
        expect(
          check(
            edit((s) => addCell(s, 'markers', '0,1,-1', { x: 0, y: 1, z: -1 }), hex8Base),
            'hex8'
          )
        ).toBeUndefined();
        expect(
          check(
            edit((s) => addCell(s, 'markers', '1,1,1', { x: 1, y: 1, z: 1 }), hex8Base),
            'hex8'
          )
        ).toBe(MSG);
        expect(
          check(
            edit((s) => addCell(s, 'markers', '1,1,-3', { x: 1, y: 1, z: -3 }), hex8Base),
            'hex8'
          )
        ).toBe(MSG);
      });
      test('hexagonal marker: 12,-12,0 accepted, 13,-13,0 refused', () => {
        expect(
          check(
            edit((s) => addCell(s, 'markers', '12,-12,0', { x: 12, y: -12, z: 0 }), hexagonalBase),
            'hexagonal'
          )
        ).toBeUndefined();
        expect(
          check(
            edit((s) => addCell(s, 'markers', '13,-13,0', { x: 13, y: -13, z: 0 }), hexagonalBase),
            'hexagonal'
          )
        ).toBe(MSG);
      });
    });
  });

  describe("'Stack data is inconsistent with its cell.'", () => {
    const MSG = 'Stack data is inconsistent with its cell.';
    const stackAt23 = (s: Scenario): StackLit => s.board.stacks['2,3'];

    test('control: the unchanged base stack 2,3 [1,1,2] is accepted', () => {
      expect(check(square8Base())).toBeUndefined();
    });

    test('position.x differs from the key', () => {
      expect(check(edit((s) => (stackAt23(s).position = { x: 3, y: 3 })))).toBe(MSG);
    });
    test('position.y differs from the key', () => {
      expect(check(edit((s) => (stackAt23(s).position = { x: 2, y: 4 })))).toBe(MSG);
    });
    test('square position carries a stray z (2,3,0 for key 2,3)', () => {
      expect(check(edit((s) => (stackAt23(s).position = { x: 2, y: 3, z: 0 })))).toBe(MSG);
    });
    test('hex8: position.z differs from the key', () => {
      expect(check(hex8Base(), 'hex8')).toBeUndefined(); // control
      const s = edit((x) => (x.board.stacks['1,-1,0'].position = { x: 1, y: -1, z: 1 }), hex8Base);
      expect(check(s, 'hex8')).toBe(MSG);
    });
    test('hex8: position.x differs from the key', () => {
      const s = edit((x) => (x.board.stacks['1,-1,0'].position = { x: 2, y: -1, z: 0 }), hex8Base);
      expect(check(s, 'hex8')).toBe(MSG);
    });
    test('hex8: position.y differs from the key', () => {
      const s = edit((x) => (x.board.stacks['1,-1,0'].position = { x: 1, y: 0, z: 0 }), hex8Base);
      expect(check(s, 'hex8')).toBe(MSG);
    });
    test('hex8: position lacks z', () => {
      const s = edit((x) => (x.board.stacks['1,-1,0'].position = { x: 1, y: -1 }), hex8Base);
      expect(check(s, 'hex8')).toBe(MSG);
    });

    test('stackHeight 2, one below rings.length 3', () => {
      expect(check(edit((s) => (stackAt23(s).stackHeight = 2)))).toBe(MSG);
    });
    test('stackHeight 4, one above rings.length 3', () => {
      expect(check(edit((s) => (stackAt23(s).stackHeight = 4)))).toBe(MSG);
    });

    // With rings [] the parser accepts the stack (validators.ts:84 allows an empty
    // array, :85 allows height 0). The gate's clauses that fire: height 0 equals
    // length 0 (no refusal), !rings.length (refuses), controllingPlayer !==
    // rings[0] (refuses: controllingPlayer is >= 1 by validators.ts:87 and rings[0]
    // is undefined). So a second clause necessarily fires for an empty stack and
    // this test cannot show the emptiness clause is the one doing the work.
    test('empty rings with stackHeight 0 and capHeight 0', () => {
      const s = edit((x) => {
        x.board.stacks['2,3'].rings = [];
        x.board.stacks['2,3'].stackHeight = 0;
        x.board.stacks['2,3'].capHeight = 0;
      });
      expect(check(s)).toBe(MSG);
    });

    test('controllingPlayer 2 while rings[0] is 1', () => {
      expect(check(edit((s) => (stackAt23(s).controllingPlayer = 2)))).toBe(MSG);
    });

    test('capHeight 1, one below the real cap height 2 of [1,1,2]', () => {
      expect(check(edit((s) => (stackAt23(s).capHeight = 1)))).toBe(MSG);
    });
    test('capHeight 3, one above the real cap height 2 of [1,1,2]', () => {
      expect(check(edit((s) => (stackAt23(s).capHeight = 3)))).toBe(MSG);
    });

    test('a ring owned by player 3 with playerCount 2 is refused; with playerCount 3 the same ring is accepted', () => {
      const withRing3 = edit((s) => (stackAt23(s).rings = [1, 1, 3]));
      const threePlayers = edit((s) => {
        s.players.push(player(3));
        stackAt23(s).rings = [1, 1, 3];
      });
      expect(check(threePlayers, 'square8', 3)).toBeUndefined();
      expect(check(withRing3)).toBe(MSG);
    });
    test('a ring owned by player 2 at playerCount 2 (equal to the count) is accepted', () => {
      // stack 2,3 holds a 2 in the base state; this one holds only 2s.
      const s = edit((x) => {
        x.board.stacks['2,3'] = {
          position: { x: 2, y: 3 },
          rings: [2, 2],
          stackHeight: 2,
          capHeight: 2,
          controllingPlayer: 2,
        };
      });
      expect(check(s)).toBeUndefined();
    });

    describe('which end of rings is the top', () => {
      const stack12 = (controllingPlayer: number, rings: number[]) =>
        edit((s) => {
          s.board.stacks['2,3'] = {
            position: { x: 2, y: 3 },
            rings,
            stackHeight: rings.length,
            capHeight: 1,
            controllingPlayer,
          };
        });
      test('[1,2] controlled by 1 passes (rings[0] is the top)', () => {
        expect(check(stack12(1, [1, 2]))).toBeUndefined();
      });
      test('[1,2] controlled by 2 is refused', () => {
        expect(check(stack12(2, [1, 2]))).toBe(MSG);
      });
      test('[2,1] controlled by 2 passes', () => {
        expect(check(stack12(2, [2, 1]))).toBeUndefined();
      });
      test('[2,1] controlled by 1 is refused', () => {
        expect(check(stack12(1, [2, 1]))).toBe(MSG);
      });
    });

    // NOTE(owner): ran it: a 40-ring single-owner stack on square8 is accepted
    // (test below). The stack clauses at scenarioValidation.ts:50-60 contain no
    // height limit, and 40 exceeds 2 x BOARD_CONFIGS.square8.ringsPerPlayer
    // (18, game.ts:1022). Whether teaching positions should be allowed more rings
    // than the players hold: cause not established.
    test('a 40-ring single-owner stack is accepted (no height limit, see NOTE(owner))', () => {
      const rings = Array.from({ length: 40 }, () => 1);
      const s = edit((x) => {
        x.board.stacks['2,3'] = {
          position: { x: 2, y: 3 },
          rings,
          stackHeight: 40,
          capHeight: 40,
          controllingPlayer: 1,
        };
      });
      expect(check(s)).toBeUndefined();
    });
  });

  describe("'Marker data is inconsistent with its cell.' and 'Invalid territory owner.'", () => {
    const MARKER = 'Marker data is inconsistent with its cell.';
    const OWNER = 'Invalid territory owner.';

    test('marker position.x differs from the key', () => {
      expect(check(edit((s) => (s.board.markers['3,3'].position = { x: 4, y: 3 })))).toBe(MARKER);
    });
    test('marker position.y differs from the key', () => {
      expect(check(edit((s) => (s.board.markers['3,3'].position = { x: 3, y: 4 })))).toBe(MARKER);
    });
    test('square marker position carries a stray z', () => {
      expect(check(edit((s) => (s.board.markers['3,3'].position = { x: 3, y: 3, z: 0 })))).toBe(
        MARKER
      );
    });
    test('hex8 marker position.z differs from the key', () => {
      expect(check(hex8Base(), 'hex8')).toBeUndefined(); // control
      const s = edit((x) => (x.board.markers['0,2,-2'].position = { x: 0, y: 2, z: -1 }), hex8Base);
      expect(check(s, 'hex8')).toBe(MARKER);
    });
    test('marker player 3 with playerCount 2 is refused; player 2 (equal to the count) is accepted', () => {
      expect(check(edit((s) => (s.board.markers['3,3'].player = 2)))).toBeUndefined();
      expect(check(edit((s) => (s.board.markers['3,3'].player = 3)))).toBe(MARKER);
    });
    test('marker player 0 is refused by the parser before the gate (validators.ts:112)', () => {
      expectParserRefusal(
        check(edit((s) => (s.board.markers['3,3'].player = 0))),
        'board.markers.3,3.player'
      );
    });

    // Ran it: the gate relates a marker's owner only to playerCount, not to the stacks.
    test('a marker owned by a player who owns no stack is accepted', () => {
      // Three-player state in which player 3 owns no stack; the marker belongs to player 3.
      const s = edit((x) => {
        x.players.push(player(3));
        x.board.markers['3,3'].player = 3;
      });
      expect(check(s, 'square8', 3)).toBeUndefined();
    });

    test('collapsed space owned by player 3 with playerCount 2 is refused; player 2 is accepted', () => {
      expect(check(edit((s) => (s.board.collapsedSpaces['0,0'] = 1)))).toBeUndefined();
      expect(check(edit((s) => (s.board.collapsedSpaces['0,0'] = 2)))).toBeUndefined();
      expect(check(edit((s) => (s.board.collapsedSpaces['0,0'] = 3)))).toBe(OWNER);
    });
    test('hex8 collapsed space owned by player 3 is refused', () => {
      expect(
        check(
          edit((s) => (s.board.collapsedSpaces['3,-3,0'] = 3), hex8Base),
          'hex8'
        )
      ).toBe(OWNER);
    });
    test('collapsed owner 0 and -1 are refused by the parser before the gate (validators.ts:276)', () => {
      expectParserRefusal(
        check(edit((s) => (s.board.collapsedSpaces['0,0'] = 0))),
        'board.collapsedSpaces.0,0'
      );
      expectParserRefusal(
        check(edit((s) => (s.board.collapsedSpaces['0,0'] = -1))),
        'board.collapsedSpaces.0,0'
      );
    });
  });

  describe("'Invalid move history.'", () => {
    const MSG = 'Invalid move history.';
    const withMoves = (...moves: MoveLit[]) => edit((s) => (s.moveHistory = moves));

    test('control: one move by player 1 with an ISO timestamp is accepted', () => {
      expect(check(withMoves(move()))).toBeUndefined();
    });
    test('a Date timestamp is accepted by the parser (validators.ts:216) and the gate', () => {
      expect(
        check(withMoves(move({ timestamp: new Date('2026-01-01T00:00:00.000Z') })))
      ).toBeUndefined();
    });
    test('move player 2 (equal to the count) is accepted; player 3 is refused', () => {
      expect(check(withMoves(move({ player: 2 })))).toBeUndefined();
      expect(check(withMoves(move({ player: 3 })))).toBe(MSG);
    });
    test('only the second of two moves has a bad player', () => {
      expect(check(withMoves(move(), move({ id: 'm2', player: 3, moveNumber: 2 })))).toBe(MSG);
    });
    test("timestamp 'not a date' is refused", () => {
      expect(check(withMoves(move({ timestamp: 'not a date' })))).toBe(MSG);
    });
    test("timestamp '' is refused", () => {
      expect(check(withMoves(move({ timestamp: '' })))).toBe(MSG);
    });
    test('only the second of two moves has a bad timestamp', () => {
      expect(check(withMoves(move(), move({ id: 'm2', moveNumber: 2, timestamp: 'x' })))).toBe(MSG);
    });
    // The parser's own union is Date | string (validators.ts:216): null, a number
    // and an invalid Date object never reach the gate.
    test.each<[string, unknown]>([
      ['null', null],
      ['a number', 5],
      ['an invalid Date', new Date(NaN)],
    ])('timestamp %s is refused by the parser, before the gate', (_n, timestamp) => {
      expectParserRefusal(check(withMoves(move({ timestamp }))), 'moveHistory.0.timestamp');
    });
    test('move player 0 is refused by the parser before the gate (validators.ts:164)', () => {
      expectParserRefusal(check(withMoves(move({ player: 0 }))), 'moveHistory.0.player');
    });
  });

  describe('order of checks (a state that breaks two rules reports the earlier one)', () => {
    const BOARD = 'Board type or size does not match the scenario.';
    const PLAYERS = 'Player numbers do not match the scenario.';
    const CELLS = 'Invalid or overlapping board cells.';
    const STACK = 'Stack data is inconsistent with its cell.';
    const MARKER = 'Marker data is inconsistent with its cell.';
    const OWNER = 'Invalid territory owner.';

    test('board mismatch + player mismatch -> board message', () => {
      const s = square8Base(); // two players
      expect(check(s, 'hex8', 2)).toBe(BOARD); // board mismatch alone
      expect(check(s, 'square8', 3)).toBe(PLAYERS); // player mismatch alone
      expect(check(s, 'hex8', 3)).toBe(BOARD); // both
    });

    const orderCase = (
      name: string,
      first: (s: Scenario) => void,
      firstMsg: string,
      second: (s: Scenario) => void,
      secondMsg: string
    ) =>
      test(name, () => {
        expect(check(edit(first))).toBe(firstMsg);
        expect(check(edit(second))).toBe(secondMsg);
        expect(
          check(
            edit((s) => {
              first(s);
              second(s);
            })
          )
        ).toBe(firstMsg);
      });

    orderCase(
      'player mismatch (currentPlayer 3) + bad cell (marker at 8,0) -> player message',
      (s) => (s.currentPlayer = 3),
      PLAYERS,
      (s) => addCell(s, 'markers', '8,0', { x: 8, y: 0 }),
      CELLS
    );
    orderCase(
      'bad cell (marker at 8,0) + inconsistent stack (stackHeight 4) -> cell message',
      (s) => addCell(s, 'markers', '8,0', { x: 8, y: 0 }),
      CELLS,
      (s) => (s.board.stacks['2,3'].stackHeight = 4),
      STACK
    );
    orderCase(
      'inconsistent stack (stackHeight 4) + bad marker (position x 4) -> stack message',
      (s) => (s.board.stacks['2,3'].stackHeight = 4),
      STACK,
      (s) => (s.board.markers['3,3'].position = { x: 4, y: 3 }),
      MARKER
    );
    orderCase(
      'bad marker (player 3) + bad territory owner (3) -> marker message',
      (s) => (s.board.markers['3,3'].player = 3),
      MARKER,
      (s) => (s.board.collapsedSpaces['0,0'] = 3),
      OWNER
    );
    orderCase(
      'bad territory owner (3) + bad history (move by player 3) -> territory message',
      (s) => (s.board.collapsedSpaces['0,0'] = 3),
      OWNER,
      (s) => (s.moveHistory = [move({ player: 3 })]),
      'Invalid move history.'
    );
  });

  describe('purity', () => {
    const snapshot = (s: unknown) => JSON.parse(JSON.stringify(s));

    test('an accepted state is not modified', () => {
      const s = edit((x) => (x.moveHistory = [move()]));
      const before = snapshot(s);
      expect(check(s)).toBeUndefined();
      expect(s).toEqual(before);
    });
    test('a refused state is not modified', () => {
      const s = edit((x) => (x.board.stacks['2,3'].stackHeight = 4));
      const before = snapshot(s);
      expect(check(s)).toBe('Stack data is inconsistent with its cell.');
      expect(s).toEqual(before);
    });
  });
});
