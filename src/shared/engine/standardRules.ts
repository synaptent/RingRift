import { BOARD_CONFIGS, type BoardType, type RulesOptions } from '../types/game';
import { computeTerritoryVictoryMinimum } from './core';
import { departureRulesForNewGame } from './departures';

/**
 * The three rulesets of the small boards, from the simplest to the one with the most choices. What a
 * player may do is the same on every board and with every number of players: `LEVEL_RULES`.
 */
export const RULES_LEVELS = ['simple', 'skilled', 'expert'] as const;
export type RulesLevel = (typeof RULES_LEVELS)[number];

/** The ruleset of a new game for which nobody chose one. The guided game has `simple`. */
export const DEFAULT_LEVEL: RulesLevel = 'skilled';

/**
 * The rules a new game gets. A game carries its rules in `rulesOptions`, so a
 * change here never changes a game that exists: one without `scoring` has the
 * rules from before 28 December 2026 (eliminated rings win, and a claim may use
 * the last stack). See docs/rules/STANDARD_RULES.md.
 */
export interface RulesChoice {
  /** The rules from before 28 December 2026. */
  classic?: boolean | undefined;
  /** On the boards with levels (`hasLevels`). The other boards have one standard set. */
  level?: RulesLevel | undefined;
  /** Square8, two players: joined edges, with territory over the sides or over corners too. */
  edges?: 'sides' | 'corners' | undefined;
  /**
   * What a claim may cost on a board without levels: `keep-a-stack` is the standard, `last-stack` is
   * "sudden death".
   */
  claim?: 'keep-a-stack' | 'last-stack' | undefined;
  /**
   * Three or four players: a claim only where at most one player has stacks (RR-CANON-R147). Left
   * out, the board decides: `claimsNeedOneOwner`. Changing it is not offered to players yet.
   */
  claimStacks?: boolean | undefined;
  /**
   * Joined sides: a stack may leave its top or bottom ring instead of a marker. `false` gives the
   * starter rules there: stacks leave only markers.
   */
  leaveRing?: boolean | undefined;
}

/** One number for each number of players. */
type Players = readonly [two: number, three: number, four: number];

/** The boards on which the levels have tested points. */
type LevelBoard = 'square8' | 'hex8';

const RINGS: Record<BoardType, Players> = {
  square8: [24, 24, 24],
  square10: [36, 36, 36], // A tested option: isPracticeOnlyBoard
  square19: [72, 72, 72],
  hex8: [24, 15, 15],
  hexagonal: [120, 96, 96],
};

/**
 * The points that win at each level. Decided on 2 January 2027; some may still go up, and this is the
 * only place for that (and `_LEVEL_POINTS` in ai-service/app/rules/standard_rules.py). No simple formula gives
 * these numbers, or those of the other boards. They come from test games with several kinds of
 * computer player: STANDARD_RULES.md.
 */
const LEVEL_POINTS: Record<LevelBoard, Record<RulesLevel, Players>> = {
  square8: { simple: [36, 30, 24], skilled: [60, 42, 36], expert: [72, 54, 48] },
  hex8: { simple: [60, 27, 30], skilled: [96, 48, 48], expert: [120, 60, 60] },
};

const STANDARD_POINTS: Record<Exclude<BoardType, LevelBoard>, Players> = {
  square10: [66, 48, 39],
  square19: [192, 144, 108],
  hexagonal: [720, 360, 240],
};

const JOINED_POINTS = { sides: 54, sidesWithMarkersOnly: 40, corners: 60 } as const;

/** What a player may do at each level. */
const LEVEL_RULES: Record<RulesLevel, RulesOptions> = {
  simple: { territoryClaim: 'keep-a-stack', recovery: 'no-placement' },
  skilled: {
    territoryClaim: 'stack-at-start',
    recovery: 'empty-hand',
    leaveRing: 'jumps',
    leftRings: 'safe',
  },
  expert: {
    territoryClaim: 'any-when-ahead',
    recovery: 'empty-hand-or-no-stack',
    leaveRing: 'either',
    leftRings: 'safe',
  },
};

/** The part of the board that wins, rounded up to whole spaces (RR-CANON-R064). */
const LAND_SHARES: Players = [1 / 2, 3 / 8, 3 / 10];

/** Where test games chose another number of spaces. */
const OTHER_SPACES: Partial<Record<BoardType, Partial<Record<number, number>>>> = {
  square10: { 4: 31 },
  hexagonal: { 3: 149, 4: 141 },
};

/** Boards on which three and four players have the claim rule R147. Hexagonal tested best without it. */
export const claimsNeedOneOwner = (boardType: BoardType, numPlayers: number): boolean =>
  numPlayers > 2 && boardType !== 'hexagonal';

/** Joined edges exist for two players on the small square board. */
export const canJoinEdges = (boardType: BoardType, numPlayers: number): boolean =>
  boardType === 'square8' && numPlayers === 2;

/** Whether new games on this board have a level: `simple`, `skilled` or `expert`. Joined ones do not. */
export const hasLevels = (boardType: BoardType): boardType is LevelBoard =>
  boardType in LEVEL_POINTS;

/** What is special to joined edges. */
function joinedRules(
  edges: 'sides' | 'corners',
  { claim, leaveRing = true }: RulesChoice
): RulesOptions {
  // With a ring left behind, sudden death ended too many test games within 15 turns. On joined
  // corners no points target for it passed the tests.
  const leaves = edges === 'sides' && leaveRing && claim !== 'last-stack';
  return {
    pointsTarget: JOINED_POINTS[edges === 'sides' && !leaves ? 'sidesWithMarkersOnly' : edges],
    ...(edges === 'sides' && { realMoves: 'played' }),
    ...(leaves && { leaveRing: 'either', leftRings: 'safe' }),
    boardEdges: 'joined',
    ...(edges === 'corners' && { territoryJoins: 'corners' }),
  };
}

/** What the server is asked for: only the parts of the choice that online games on this board have. */
export const onlineRulesChoice = (
  boardType: BoardType,
  { classic, level, claim }: RulesChoice
): Pick<RulesChoice, 'classic' | 'level' | 'claim'> =>
  classic ? { classic } : hasLevels(boardType) ? { level } : { claim };

/** The full rules of a new game, with everything that differs from the old ones written out. */
export function rulesForNewGame(
  boardType: BoardType,
  numPlayers: number,
  choice: RulesChoice = {}
): RulesOptions {
  const base: RulesOptions =
    numPlayers === 2 ? { swapRuleEnabled: false } : { ...departureRulesForNewGame(numPlayers) };
  if (choice.classic) return base;
  const edges = canJoinEdges(boardType, numPlayers) ? choice.edges : undefined;
  const level = choice.level ?? DEFAULT_LEVEL;
  const several = numPlayers > 2;
  const seats = numPlayers - 2;
  const actions: RulesOptions =
    !edges && hasLevels(boardType)
      ? {
          ...LEVEL_RULES[level],
          pointsTarget: LEVEL_POINTS[boardType][level][seats],
          realMoves: 'played',
        }
      : {
          ...(choice.claim !== 'last-stack' && { territoryClaim: 'keep-a-stack' }),
          ...(edges
            ? joinedRules(edges, choice)
            : {
                pointsTarget: STANDARD_POINTS[boardType as keyof typeof STANDARD_POINTS][seats],
                realMoves: 'played',
              }),
        };
  const land: RulesOptions = several ? { landTarget: 'alone' } : {};
  const { totalSpaces } = BOARD_CONFIGS[boardType];
  const spaces =
    OTHER_SPACES[boardType]?.[numPlayers] ?? Math.ceil(totalSpaces * LAND_SHARES[seats]);
  const oneOwner = choice.claimStacks ?? claimsNeedOneOwner(boardType, numPlayers);
  return {
    ...base,
    ringsPerPlayer: RINGS[boardType][seats],
    scoring: 'multiplier',
    ...actions,
    ...land,
    ...(spaces !== computeTerritoryVictoryMinimum(totalSpaces, numPlayers, land) && {
      landSpaces: spaces,
    }),
    ...(several && oneOwner && { claimStacks: 'one-player' }),
  };
}

/**
 * The level of a game with points, by what a player may do in it. A game from before the levels has
 * the nearest one: stacks left only markers, as at `simple`, or also rings.
 */
export const levelOf = ({ recovery, leaveRing }: RulesOptions): RulesLevel =>
  RULES_LEVELS.find((level) => LEVEL_RULES[level].recovery === recovery) ??
  (leaveRing ? 'skilled' : 'simple');

/** Joined edges are known only to the practice board: not to saved games, notation or the AI service. */
export const hasJoinedEdges = (rules: RulesOptions | undefined): boolean =>
  Boolean(rules?.boardEdges || rules?.territoryJoins);

/** Rules that games from before the year 2027 do not have online. */
const LATER_RULES = [
  'landTarget',
  'claimStacks',
  'realMoves',
  'recovery',
  'leaveRing',
  'leftRings',
] as const;

/** Whether a game mixes these rules in a way that no new game on a board with ordinary edges does. */
export const hasTrialRules = (
  boardType: BoardType | undefined,
  rules: RulesOptions | undefined
): boolean => {
  if (!rules) return false;
  if (rules.territoryRules) return true;
  if (!LATER_RULES.some((name) => rules[name])) return false;
  if (!boardType) return true;
  const choices: RulesChoice[] = hasLevels(boardType)
    ? RULES_LEVELS.map((level) => ({ level }))
    : [{}, { claim: 'last-stack' }];
  return !choices.some((choice) => {
    // Three and four players differ only in their numbers, and only they have the land target.
    const offered = rulesForNewGame(boardType, rules.landTarget ? 3 : 2, choice);
    return ([...LATER_RULES, 'scoring', 'territoryClaim'] as const).every(
      (name) => offered[name] === rules[name]
    );
  });
};

/** Boards for the practice board only: the database, online games and the AI service lack them. */
export const isPracticeOnlyBoard = (boardType: BoardType | undefined): boolean =>
  boardType === 'square10';

/** Games whose board or edges a saved game cannot hold. */
export const isKeptOutOfSaves = (
  boardType: BoardType | undefined,
  rules: RulesOptions | undefined
): boolean => isPracticeOnlyBoard(boardType) || hasJoinedEdges(rules);

/** Games that stay on this device, against its own computer player. */
export const staysOnDevice = (
  boardType: BoardType | undefined,
  rules: RulesOptions | undefined
): boolean => isKeptOutOfSaves(boardType, rules) || hasTrialRules(boardType, rules);
