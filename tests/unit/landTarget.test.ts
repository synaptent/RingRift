/**
 * The land target (RR-CANON-R064) and the claim rule for three and four players
 * (RR-CANON-R147), an option for each game. See docs/rules/STANDARD_RULES.md.
 */
import {
  canProcessTerritoryRegion,
  checkScoreThreshold,
  computeTerritoryVictoryMinimum,
  evaluateVictory,
} from '../../src/shared/engine';
import { claimLimits } from '../../src/shared/engine/claimLimits';
import { ZodSerializedGameStateSchema } from '../../src/shared/engine/contracts/validators';
import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import {
  canLeaveRings,
  hasTrialRules,
  rulesForNewGame,
} from '../../src/shared/engine/standardRules';
import {
  BOARD_CONFIGS,
  type BoardType,
  type GameState,
  type Player,
  type RulesOptions,
} from '../../src/shared/types/game';

const BOARDS: BoardType[] = ['square8', 'hex8', 'square19', 'hexagonal'];
const LAND: RulesOptions = { landTarget: 'alone' };
const CLAIMS: RulesOptions = { claimStacks: 'one-player' };
/** The older name for both rules together, as saved games may have it. */
const OLD: RulesOptions = { territoryRules: 'land-target' };
const at = (x: number, y: number) => `${x},${y}`;

function start(board: BoardType, count: number, rules?: RulesOptions): GameState {
  const players = Array.from(
    { length: count },
    (_, i) =>
      ({ id: `p${i + 1}`, username: `P${i + 1}`, type: 'human', playerNumber: i + 1 }) as Player
  );
  const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
  const state = createInitialGameState('g', board, players, time, false, 1, rules);
  return { ...state, gameStatus: 'active' };
}

/** A square board on which each player owns this many spaces. */
function withLand(spaces: number[], rules?: RulesOptions, board: BoardType = 'square8'): GameState {
  const state = start(board, spaces.length, rules);
  let next = 0;
  const { size } = BOARD_CONFIGS[board];
  spaces.forEach((count, i) => {
    for (let n = 0; n < count; n++, next++) {
      state.board.collapsedSpaces.set(at(next % size, Math.floor(next / size)), i + 1);
    }
  });
  return state;
}

function addStack(state: GameState, x: number, y: number, ...rings: number[]) {
  const other = rings.findIndex((ring) => ring !== rings[0]);
  state.board.stacks.set(at(x, y), {
    position: { x, y },
    rings,
    stackHeight: rings.length,
    capHeight: other < 0 ? rings.length : other,
    controllingPlayer: rings[0],
  });
}

describe('the land target', () => {
  it('is more than 2 / (players + 2) of the board, and the usual number with two players', () => {
    const table = (rules?: RulesOptions) =>
      BOARDS.map((board) =>
        [2, 3, 4].map((n) =>
          computeTerritoryVictoryMinimum(BOARD_CONFIGS[board].totalSpaces, n, rules)
        )
      );
    expect(table(LAND)).toEqual([
      [33, 26, 22],
      [31, 25, 21],
      [181, 145, 121],
      [235, 188, 157],
    ]);
    expect(table()).toEqual([
      [33, 22, 17],
      [31, 21, 16],
      [181, 121, 91],
      [235, 157, 118],
    ]);
    const own = (rules: RulesOptions) => computeTerritoryVictoryMinimum(61, 3, rules);
    expect(own({ ...LAND, landSpaces: 21 })).toBe(21);
    expect(own({ ...OLD, landSpaces: 21 })).toBe(21);
    expect(own({ landSpaces: 5 })).toBe(21); // the classic number: not without the land target
    for (const board of BOARDS) {
      expect(start(board, 3, LAND).territoryVictoryMinimum).toBe(
        computeTerritoryVictoryMinimum(BOARD_CONFIGS[board].totalSpaces, 3, LAND)
      );
    }
  });

  it('on hex8 is 23 spaces with three players and 19 with four, in new games only', () => {
    for (const [count, spaces] of [
      [3, 23],
      [4, 19],
    ]) {
      const rules = rulesForNewGame('hex8', count);
      expect(rules.landSpaces).toBe(spaces);
      const { landSpaces: _, ...before } = rules;
      expect(start('hex8', count, before).territoryVictoryMinimum).toBe(count === 3 ? 25 : 21);
      for (const own of [spaces - 1, spaces]) {
        const state = start('hex8', count, rules);
        expect(state.territoryVictoryMinimum).toBe(spaces);
        const cells = [];
        for (let x = -4; x <= 4; x++) {
          for (let y = Math.max(-4, -4 - x); y <= Math.min(4, 4 - x); y++)
            cells.push(`${x},${y},${-x - y}`);
        }
        // Player 2 owns the spaces, and the others together own more.
        cells.slice(0, own).forEach((cell) => state.board.collapsedSpaces.set(cell, 2));
        cells.slice(own, own + 14).forEach((cell) => state.board.collapsedSpaces.set(cell, 1));
        cells.slice(own + 14, own + 24).forEach((c) => state.board.collapsedSpaces.set(c, 3));
        expect(checkScoreThreshold(state)?.winner).toBe(own === spaces ? 2 : undefined);
      }
    }
    for (const board of BOARDS) {
      for (const count of [2, 3, 4]) {
        const has = board !== 'square8' && count > 2;
        expect('landSpaces' in rulesForNewGame(board, count)).toBe(has);
        expect('landSpaces' in rulesForNewGame(board, count, { classic: true })).toBe(false);
      }
    }
  });

  it.each([
    [[26, 20, 10], 1],
    [[25, 0, 0], undefined],
    [[10, 28, 26], 2],
    [[21, 20, 1, 21], undefined],
    [[21, 1, 20, 22], 4],
    [[33, 31], 1],
    [[32, 0], undefined],
  ])('with spaces %j is won by %s', (spaces, winner) => {
    const state = withLand(spaces, LAND);
    if (!winner) addStack(state, 7, 7, 1); // the game goes on
    expect(checkScoreThreshold(state)?.winner).toBe(winner);
    const result = evaluateVictory(state);
    expect(result.reason === 'territory_control' ? result.winner : undefined).toBe(winner);
  });

  it('is found without the saved number too', () => {
    const { territoryVictoryMinimum: _saved, ...state } = withLand([25, 0, 0], LAND);
    expect(checkScoreThreshold(state)).toBeNull();
    state.board.collapsedSpaces.set(at(7, 7), 1);
    expect(checkScoreThreshold(state)?.winner).toBe(1);
  });

  it('is not in a game without the option', () => {
    // The minimum is 22 there, with more than both others together.
    expect(checkScoreThreshold(withLand([26, 20, 10]))).toBeNull();
    expect(checkScoreThreshold(withLand([22, 11, 10]))?.winner).toBe(1);
    expect(checkScoreThreshold(withLand([22, 11, 10], LAND))).toBeNull();
  });
});

describe('claims with three or four players', () => {
  /** Player 1's markers cut the spaces a1, b1, a2 off; player 1 pays with a stack elsewhere. */
  const claims = (inside: number[][], rules?: RulesOptions, count = 4) => {
    const state = start('square8', count, rules);
    for (const [x, y] of [
      [0, 2],
      [1, 1],
      [2, 0],
    ]) {
      state.board.markers.set(at(x, y), { player: 1, position: { x, y }, type: 'regular' });
    }
    inside.forEach((rings, i) => addStack(state, i === 2 ? 1 : 0, i === 1 ? 1 : 0, ...rings));
    addStack(state, 5, 5, 1, 1);
    addStack(state, 7, 5, 1);
    for (let player = 2; player <= count; player++) addStack(state, 7, player - 2, player);
    const moves = getValidMoves({ ...state, currentPhase: 'territory_processing' });
    return moves.filter((m) => m.type === 'choose_territory_option').length;
  };

  it('need a region with stacks of one player at most', () => {
    for (const count of [3, 4]) {
      expect(claims([], CLAIMS, count)).toBe(claims([], undefined, count));
      expect(claims([[2]], CLAIMS, count)).toBe(1);
      expect(claims([[2], [2, 2]], CLAIMS, count)).toBe(1);
      expect(claims([[2], [3]], undefined, count)).toBe(1);
      expect(claims([[2], [3]], CLAIMS, count)).toBe(0);
      expect(claims([[2], [1]], undefined, count)).toBe(1);
      expect(claims([[2], [1]], CLAIMS, count)).toBe(0);
    }
  });

  it('count who controls a stack, not the rings buried in it', () => {
    expect(claims([[2, 3, 1], [2]], CLAIMS)).toBe(1);
    expect(
      claims(
        [
          [2, 3],
          [3, 2],
        ],
        CLAIMS
      )
    ).toBe(0);
  });

  it('follow the same rule after a recovery slide', () => {
    const { board, ...rest } = start('square8', 3, CLAIMS);
    const state = { ...rest, board };
    addStack(state, 0, 0, 2);
    addStack(state, 0, 1, 3);
    addStack(state, 5, 5, 2, 1);
    const spaces = [
      { x: 0, y: 0 },
      { x: 0, y: 1 },
    ];
    const region = { spaces, controllingPlayer: 1, isDisconnected: true };
    const can = (limits: object) =>
      canProcessTerritoryRegion(board, region, {
        player: 1,
        eliminationContext: 'recovery',
        ...limits,
      });
    expect(can({})).toBe(true);
    expect(can(claimLimits(state))).toBe(false);
    board.stacks.delete(at(0, 1));
    expect(can(claimLimits(state))).toBe(true);
  });

  it.each([
    [{}, false, false],
    [LAND, true, false],
    [CLAIMS, false, true],
    [{ ...LAND, ...CLAIMS }, true, true],
    [OLD, true, true],
  ])('and the land target are separate rules: %j', (rules, land, limited) => {
    for (const count of [3, 4]) {
      const spaces = [26, 20, 10, 0].slice(0, count);
      expect(checkScoreThreshold(withLand(spaces, rules))?.winner).toBe(land ? 1 : undefined);
      expect(claims([[2], [3]], rules, count)).toBe(limited ? 0 : 1);
    }
  });

  it('are limited only in a game with the option', () => {
    expect(claimLimits({ rulesOptions: CLAIMS })).toEqual({ oneOwner: true });
    expect(claimLimits({ rulesOptions: { ...CLAIMS, territoryClaim: 'keep-a-stack' } })).toEqual({
      keepsStack: true,
      oneOwner: true,
    });
    expect(claimLimits({})).toEqual({});
  });
});

describe('a new game', () => {
  it('has these rules with three or four players, except in classic games', () => {
    for (const board of BOARDS) {
      for (const count of [2, 3, 4]) {
        for (const claim of ['keep-a-stack', 'last-stack'] as const) {
          const rules = rulesForNewGame(board, count, { claim });
          expect(rules.landTarget).toBe(count > 2 ? 'alone' : undefined);
          const usual = count > 2 && board !== 'hexagonal';
          expect(rules.claimStacks).toBe(usual ? 'one-player' : undefined);
          const strict = rulesForNewGame(board, count, { claim, claimStacks: true });
          expect(strict).toEqual({ ...rules, ...(count > 2 && CLAIMS) });
          expect(hasTrialRules(board, strict)).toBe(count > 2 && !usual);
          const loose = rulesForNewGame(board, count, { claim, claimStacks: false });
          expect({ ...loose, ...(usual && CLAIMS) }).toEqual(rules);
          expect(loose).not.toHaveProperty('claimStacks');
          expect(hasTrialRules(board, loose)).toBe(usual);
          const counted = count > 2 || claim === 'keep-a-stack' || !canLeaveRings(board, 2);
          expect(rules.realMoves).toBe(counted ? 'played' : undefined);
          expect(hasTrialRules(board, rules)).toBe(false);
        }
        const classic = rulesForNewGame(board, count, { classic: true });
        expect(classic).not.toHaveProperty('landTarget');
        expect(classic).not.toHaveProperty('realMoves');
      }
    }
  });

  it.each([
    [LAND, ['[LandTarget "alone"]'], 22],
    [{ ...LAND, landSpaces: 19 }, ['[LandTarget "alone"]', '[LandSpaces "19"]'], 19],
    [CLAIMS, ['[ClaimStacks "one-player"]'], 17],
    [{ ...LAND, ...CLAIMS }, ['[LandTarget "alone"]', '[ClaimStacks "one-player"]'], 22],
    [OLD, ['[TerritoryRules "land-target"]'], 22],
  ])('keeps %j in its notation and when it is saved', (land, lines, spaces) => {
    const rulesOptions = {
      ...rulesForNewGame('square8', 4),
      landTarget: undefined,
      claimStacks: undefined,
      ...land,
    };
    const text = serializeGameNotation({
      boardType: 'square8',
      numPlayers: 4,
      moves: [],
      rulesOptions,
    });
    expect(text.match(/\[(LandTarget|LandSpaces|ClaimStacks|TerritoryRules) .*/g)).toEqual(lines);
    const { finalState } = replayGameNotation(text);
    expect(finalState.rulesOptions).toEqual(rulesOptions);
    expect(finalState.territoryVictoryMinimum).toBe(spaces);
    for (const line of lines) {
      const [name] = line.slice(1).split(' ');
      expect(() => replayGameNotation(text.replace(line, `[${name} "other"]`))).toThrow(name);
    }

    const saved = JSON.parse(JSON.stringify(serializeGameState(start('square8', 4, rulesOptions))));
    expect(ZodSerializedGameStateSchema.safeParse(saved).success).toBe(true);
    const loaded = deserializeGameState(saved);
    expect(loaded.rulesOptions).toEqual(rulesOptions);
    expect(loaded.territoryVictoryMinimum).toBe(spaces);
    for (const name of Object.keys(land)) {
      const other = { ...saved, rulesOptions: { ...saved.rulesOptions, [name]: 'other' } };
      expect(ZodSerializedGameStateSchema.safeParse(other).success).toBe(false);
    }
  });

  it('refuses a number of spaces without the land target in its notation', () => {
    const text = serializeGameNotation({
      boardType: 'hex8',
      numPlayers: 3,
      moves: [],
      rulesOptions: rulesForNewGame('hex8', 3),
    });
    expect(text).toContain('[LandSpaces "23"]');
    expect(() => replayGameNotation(text.replace('[LandTarget "alone"]\n', ''))).toThrow(
      'LandSpaces needs LandTarget'
    );
  });
});
