/**
 * RingRift Game Notation (RGN v1) — Canonical Serializer, Parser & Lossless Replayer.
 *
 * Implements docs/rules/RINGRIFT_NOTATION_SPEC.md (Issue #107 / §E8).
 * Supports all canonical board types (hex8, hexagonal, square8, square19)
 * and player counts (2, 3, 4), prioritizing two-player Hex8 first.
 */

import {
  BOARD_CONFIGS,
  positionToString,
  stringToPosition,
  type BoardType,
  type GameState,
  type Move,
  type MoveType,
  type Player,
  type Position,
  type RulesOptions,
} from '../types/game';
import { countsRealMoves } from './realMoves';
import { mayLeaveRings, type LeftRing } from './leaveRing';
import { createInitialGameState } from './initialState';
import { isDeparture, playsOnAfterDeparture } from './departures';
import { createLpsTrackingState, LPS_DEFAULT_REQUIRED_ROUNDS } from './lpsTracking';
import { formatPosition } from './notation';
import { getValidMoves, processTurn } from './orchestration/turnOrchestrator';
import { normalizeLegacyMoveType } from './legacy/legacyMoveTypes';
import { pointsTarget } from './multiplierScoring';
import { getEffectiveRingsPerPlayer } from './rulesConfig';
import { startsNextTurn, trackTurnStartLps } from './turnStartLps';

type EliminationContext = NonNullable<Move['eliminationContext']>;
type RecoveryMode = NonNullable<Move['recoveryMode']>;

export const RGN_FORMAT_VERSION = 'RGN/1';

/** Maximum accepted RGN import size (1 MiB) to protect browser memory and responsiveness. */
export const MAX_RGN_IMPORT_BYTES = 1024 * 1024;

export interface NotationHeaders {
  format: string;
  boardType: BoardType;
  numPlayers: number;
  swapRuleEnabled?: boolean;
  /** Three or four players: the others play on when someone leaves (RR-CANON-R185). */
  playOnAfterDeparture?: boolean;
  /** Set only when the game did not use the board's standard number of rings. */
  ringsPerPlayer?: number;
  /** Points for rings times stacks win at `pointsTarget`. */
  multiplierScoring?: boolean;
  pointsTarget?: number;
  /** When territory may be claimed, and when a marker may slide to recover. */
  territoryClaim?: NonNullable<RulesOptions['territoryClaim']>;
  recovery?: NonNullable<RulesOptions['recovery']>;
  /** The land target wins alone (RR-CANON-R064). */
  landTarget?: boolean;
  /** The spaces that win by territory, where the game stores another number than the board gives. */
  landSpaces?: number;
  /** Only a region with at most one player's stacks can be claimed (RR-CANON-R147). */
  claimStacks?: boolean;
  /** The older header for both of these rules. */
  landTargetAndClaims?: boolean;
  /** Rounds are counted by the real moves that players made. */
  realMoves?: boolean;
  /** A stack may leave its top or bottom ring instead of a marker. */
  leaveRing?: NonNullable<RulesOptions['leaveRing']>;
  /** A ring just left cannot be jumped again in the same turn. */
  leftRings?: boolean;
  /** Set only when last player standing did not take the standard number of rounds. */
  lpsRoundsRequired?: number;
  /** The game was given up without a result. */
  abandoned?: boolean;
  result?: string;
  winner?: number;
  event?: string;
  date?: string;
  playerNames?: Record<number, string>;
  extra?: Record<string, string>;
}

export interface ParsedNotationMove {
  index: number;
  player: number;
  type: MoveType;
  from?: Position;
  to?: Position;
  captureTarget?: Position;
  /** The ring that stays behind instead of a marker. */
  leaves?: LeftRing;
  placementCount?: number;
  recoveryOption?: 1 | 2;
  recoveryMode?: RecoveryMode;
  extractionStacks?: string[];
  collapsedMarkers?: Position[];
  eliminationCount?: number;
  eliminationContext?: EliminationContext;
  rawToken: string;
  line: number;
}

export interface ParsedGameNotation {
  headers: NotationHeaders;
  moves: ParsedNotationMove[];
  resultToken?: string;
}

export interface SerializeGameNotationInput {
  boardType: BoardType;
  numPlayers: number;
  moves: readonly Move[];
  rulesOptions?: RulesOptions;
  winner?: number | null;
  gameStatus?: GameState['gameStatus'];
  result?: string;
  event?: string;
  date?: string;
  playerNames?: Record<number, string>;
}

/** What an imported file says about its game beyond the moves. */
export interface NotationSource {
  headers: NotationHeaders;
  declaredOutcome?: number | 'draw';
}

export interface ReplayedNotationGame {
  headers: NotationHeaders;
  initialState: GameState;
  finalState: GameState;
  /** Length = moves.length + 1 (index 0 is opening position, index N is final position). */
  states: GameState[];
  moves: Move[];
  /**
   * The winning seat, or a draw, that the file declares. In two-player games a
   * resignation or timeout is not a move, so the moves alone can leave
   * `finalState` active after a game that has ended.
   */
  declaredOutcome?: number | 'draw';
  /** The game is over, by its moves or by what the file declares. Review it, never resume it. */
  finished: boolean;
}

const MAX_ERROR_LENGTH = 240;

export class NotationParseError extends Error {
  public readonly line: number;

  constructor(message: string, line: number) {
    // A message quotes the file, whose lines can be very long. Keep both ends.
    const shown =
      message.length > MAX_ERROR_LENGTH
        ? `${message.slice(0, MAX_ERROR_LENGTH / 2)}…${message.slice(-MAX_ERROR_LENGTH / 2)}`
        : message;
    super(`Line ${line}: ${shown}`);
    this.name = 'NotationParseError';
    this.line = line;
  }
}

const VALID_BOARD_TYPES = new Set<BoardType>([
  'square8',
  'square10',
  'square19',
  'hex8',
  'hexagonal',
]);

/** Recorded actions that the engine accepts but does not offer as a choice. */
const UNLISTED_TYPES = new Set<MoveType>([
  'no_placement_action',
  'no_movement_action',
  'no_line_action',
  'no_territory_action',
  // Older games record a skip where today's engine records no_placement_action.
  'skip_placement',
  'skip_capture',
  'skip_recovery',
  'skip_territory_processing',
  'swap_sides',
]);

const TYPE_TO_OPCODE: Partial<Record<MoveType, string>> = {
  place_ring: 'R',
  move_stack: 'M',
  overtaking_capture: 'C',
  continue_capture_segment: 'CC',
  skip_placement: 'S',
  skip_capture: 'SC',
  skip_recovery: 'SR',
  skip_territory_processing: 'ST',
  swap_sides: 'SWAP',
  recovery_slide: 'RV',
  process_line: 'PL',
  choose_line_option: 'CL',
  choose_territory_option: 'CT',
  eliminate_rings_from_stack: 'EL',
  forced_elimination: 'FE',
  no_placement_action: 'NP',
  no_movement_action: 'NM',
  no_line_action: 'NL',
  no_territory_action: 'NT',
  resign: 'RESIGN',
  timeout: 'TIMEOUT',
};

const OPCODE_TO_TYPE: Record<string, MoveType> = Object.fromEntries(
  Object.entries(TYPE_TO_OPCODE).map(([moveType, op]) => [op!, moveType as MoveType])
);

const VALID_ELIM_CONTEXTS = new Set<EliminationContext>([
  'line',
  'territory',
  'forced',
  'recovery',
]);

const VALID_RECOVERY_MODES = new Set<RecoveryMode>(['line', 'fallback', 'stack_strike']);

function byteLengthUtf8(text: string): number {
  if (typeof TextEncoder !== 'undefined') {
    return new TextEncoder().encode(text).length;
  }
  return Buffer.byteLength(text, 'utf8');
}

function samePos(a?: Position, b?: Position): boolean {
  if (!a || !b) return false;
  if (a.x !== b.x || a.y !== b.y) return false;
  if (a.z !== undefined && b.z !== undefined) return a.z === b.z;
  return true;
}

function sameStringSet(a?: readonly string[], b?: readonly string[]): boolean {
  const listA = a ?? [];
  const listB = b ?? [];
  if (listA.length !== listB.length) return false;
  const sortedA = [...listA].sort();
  const sortedB = [...listB].sort();
  return sortedA.every((v, idx) => v === sortedB[idx]);
}

/** The cells a move's token lists. Import compares exactly the same cells. */
function listedCells(move: Move): readonly Position[] | undefined {
  const filled = (cells?: readonly Position[]) => (cells?.length ? cells : undefined);
  switch (normalizeLegacyMoveType(move.type)) {
    case 'recovery_slide':
      return filled(move.collapsePositions) ?? filled(move.collapsedMarkers);
    case 'process_line':
    case 'choose_line_option':
      return filled(move.collapsedMarkers) ?? filled(move.formedLines?.[0]?.positions);
    case 'choose_territory_option':
      return filled(move.disconnectedRegions?.[0]?.spaces);
    default:
      return undefined;
  }
}

function sameCells(a: readonly Position[] | undefined, b: readonly Position[]): boolean {
  return sameStringSet(a?.map(positionToString), b.map(positionToString));
}

function formatRgnPosition(pos: Position, boardType: BoardType): string {
  // Align square ranks with BoardView & GameReviewDialog (bottom row = rank 1)
  return formatPosition(pos, { boardType, squareRankFromBottom: true });
}

/**
 * Check whether a parsed coordinate is within the canonical bounds of `boardType`.
 */
export function isPositionOnBoard(pos: Position, boardType: BoardType): boolean {
  const cfg = BOARD_CONFIGS[boardType];
  if (cfg.type === 'square') {
    return (
      Number.isInteger(pos.x) &&
      Number.isInteger(pos.y) &&
      pos.x >= 0 &&
      pos.x < cfg.size &&
      pos.y >= 0 &&
      pos.y < cfg.size
    );
  }
  const radius = (cfg.size - 1) / 2;
  const z = pos.z ?? -pos.x - pos.y;
  return (
    Number.isInteger(pos.x) &&
    Number.isInteger(pos.y) &&
    Number.isInteger(z) &&
    pos.x + pos.y + z === 0 &&
    Math.abs(pos.x) <= radius &&
    Math.abs(pos.y) <= radius &&
    Math.abs(z) <= radius
  );
}

/**
 * Exact inverse of `formatPosition(pos, { boardType, squareRankFromBottom: true })`
 * for all RingRift board geometries (hex8, hexagonal, square8, square19).
 */
export function parsePosition(token: string, boardType: BoardType): Position {
  const trimmed = token.trim();
  const cfg = BOARD_CONFIGS[boardType];

  // Fallback raw tuple format: (x,y,z) or (x,y)
  const tupleMatch = /^\((-?\d+),(-?\d+)(?:,(-?\d+))?\)$/.exec(trimmed);
  if (tupleMatch) {
    const x = Number.parseInt(tupleMatch[1], 10);
    const y = Number.parseInt(tupleMatch[2], 10);
    const pos: Position =
      cfg.type === 'hexagonal'
        ? { x, y, z: tupleMatch[3] !== undefined ? Number.parseInt(tupleMatch[3], 10) : -x - y }
        : { x, y };
    if (!isPositionOnBoard(pos, boardType)) {
      throw new Error(`Position "${trimmed}" is out of bounds for ${boardType}`);
    }
    return pos;
  }

  // Algebraic format: <file><rank> e.g. e5, h9, s19, y25
  const algMatch = /^([a-z])(\d+)$/.exec(trimmed);
  if (!algMatch) {
    throw new Error(`Invalid coordinate "${trimmed}" for ${boardType}`);
  }
  const fileIdx = algMatch[1].charCodeAt(0) - 'a'.charCodeAt(0);
  const rank = Number.parseInt(algMatch[2], 10);

  let pos: Position;
  if (cfg.type === 'square') {
    // Bottom-based rank matching BoardView & GameReviewDialog (a1 = (0, size-1))
    pos = { x: fileIdx, y: cfg.size - rank };
  } else {
    const radius = (cfg.size - 1) / 2;
    const x = radius - rank + 1;
    const y = fileIdx - radius;
    const z = -x - y;
    pos = { x, y, z };
  }

  if (!isPositionOnBoard(pos, boardType)) {
    throw new Error(`Coordinate "${trimmed}" is out of bounds for ${boardType}`);
  }
  return pos;
}

function escapeHeaderValue(value: string): string {
  // A header is one line, so a line break in a name must not end it.
  return value.replace(/\s+/g, ' ').replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function unescapeHeaderValue(value: string): string {
  return value.replace(/\\(["\\])/g, '$1');
}

function formatPosList(positions: readonly Position[], boardType: BoardType): string {
  return `{${positions.map((p) => formatRgnPosition(p, boardType)).join(',')}}`;
}

function formatExtractionStacks(keys: readonly string[], boardType: BoardType): string {
  const formatted = keys.map((key) => {
    try {
      return formatRgnPosition(stringToPosition(key), boardType);
    } catch {
      return key;
    }
  });
  return `@(${formatted.join(',')})`;
}

/**
 * Serialize a single canonical Move into its lossless RGN token (without move number).
 */
export function serializeMoveToken(move: Move, boardType: BoardType): string {
  const normalizedType = normalizeLegacyMoveType(move.type);
  const opcode = TYPE_TO_OPCODE[normalizedType] ?? normalizedType.toUpperCase();
  const prefix = `P${move.player}:${opcode}`;
  const fmt = (p: Position) => formatRgnPosition(p, boardType);
  const left = move.leaves ? `[${move.leaves}]` : '';

  switch (normalizedType) {
    case 'place_ring': {
      if (!move.to) return prefix;
      const count = move.placementCount && move.placementCount > 1 ? `x${move.placementCount}` : '';
      return `${prefix} ${fmt(move.to)}${count}`;
    }
    case 'move_stack': {
      if (move.from && move.to) return `${prefix} ${fmt(move.from)}-${fmt(move.to)}${left}`;
      if (move.to) return `${prefix} ${fmt(move.to)}`;
      return prefix;
    }
    case 'overtaking_capture':
    case 'continue_capture_segment': {
      if (move.from && move.captureTarget && move.to) {
        return `${prefix} ${fmt(move.from)}x${fmt(move.captureTarget)}-${fmt(move.to)}${left}`;
      }
      if (move.from && move.to) return `${prefix} ${fmt(move.from)}-${fmt(move.to)}`;
      return prefix;
    }
    case 'recovery_slide': {
      const base =
        move.from && move.to ? `${fmt(move.from)}-${fmt(move.to)}` : move.to ? fmt(move.to) : '';
      const opt = move.recoveryOption ? `[opt${move.recoveryOption}]` : '';
      const modePart = move.recoveryMode ? `[mode=${move.recoveryMode}]` : '';
      const extPart =
        Array.isArray(move.extractionStacks) && move.extractionStacks.length > 0
          ? formatExtractionStacks(move.extractionStacks, boardType)
          : '';
      const cells = listedCells(move);
      const markers = cells ? formatPosList(cells, boardType) : '';
      const payload = `${base}${opt}${modePart}${extPart}${markers}`;
      return payload ? `${prefix} ${payload}` : prefix;
    }
    case 'process_line':
    case 'choose_line_option':
    case 'choose_territory_option': {
      const cells = listedCells(move);
      const toPart = move.to ? fmt(move.to) : cells ? fmt(cells[0]) : '';
      const payload = `${toPart}${cells ? formatPosList(cells, boardType) : ''}`;
      return payload ? `${prefix} ${payload}` : prefix;
    }
    case 'eliminate_rings_from_stack': {
      const toPart = move.to ? fmt(move.to) : '';
      const count =
        move.eliminatedRings?.[0]?.count && move.eliminatedRings[0].count > 1
          ? `x${move.eliminatedRings[0].count}`
          : '';
      const ctx = move.eliminationContext ? `[${move.eliminationContext}]` : '';
      const payload = `${toPart}${count}${ctx}`;
      return payload ? `${prefix} ${payload}` : prefix;
    }
    case 'forced_elimination': {
      return move.to ? `${prefix} ${fmt(move.to)}` : prefix;
    }
    default:
      return prefix;
  }
}

/**
 * Serialize a full canonical game move history into lossless RingRift Game Notation (RGN v1).
 */
export function serializeGameNotation(input: SerializeGameNotationInput): string {
  const lines: string[] = [
    `[Format "${RGN_FORMAT_VERSION}"]`,
    `[Board "${input.boardType}"]`,
    `[Players "${input.numPlayers}"]`,
  ];

  const hasSwapMove = input.moves.some((m) => normalizeLegacyMoveType(m.type) === 'swap_sides');
  const swapEnabled =
    input.rulesOptions?.swapRuleEnabled !== undefined
      ? input.rulesOptions.swapRuleEnabled
      : hasSwapMove
        ? true
        : undefined;
  if (swapEnabled !== undefined) {
    lines.push(`[SwapRule "${swapEnabled ? 'true' : 'false'}"]`);
  }
  // Without these rules the same moves can be illegal or end the game elsewhere.
  const rules = input.rulesOptions;
  if (rules?.departureProtocol === 'play-on-v1' && input.numPlayers > 2) {
    lines.push('[Departures "play-on"]');
  }
  const rings = getEffectiveRingsPerPlayer(input.boardType, rules);
  if (rings !== BOARD_CONFIGS[input.boardType].ringsPerPlayer) {
    lines.push(`[RingsPerPlayer "${rings}"]`);
  }
  if (rules?.scoring === 'multiplier') {
    lines.push(
      '[Scoring "multiplier"]',
      `[PointsTarget "${pointsTarget({ rulesOptions: rules })}"]`
    );
  }
  if (rules?.territoryClaim) lines.push(`[TerritoryClaim "${rules.territoryClaim}"]`);
  if (rules?.recovery) lines.push(`[Recovery "${rules.recovery}"]`);
  if (rules?.landTarget === 'alone') lines.push('[LandTarget "alone"]');
  if (rules?.landSpaces !== undefined) lines.push(`[LandSpaces "${rules.landSpaces}"]`);
  if (rules?.claimStacks === 'one-player') lines.push('[ClaimStacks "one-player"]');
  if (rules?.territoryRules === 'land-target') lines.push('[TerritoryRules "land-target"]');
  if (countsRealMoves({ rulesOptions: rules })) lines.push('[RealMoves "played"]');
  if (mayLeaveRings({ rulesOptions: rules })) {
    lines.push(`[LeaveRing "${rules?.leaveRing}"]`);
    if (rules?.leftRings) lines.push('[LeftRings "safe"]');
  }
  const rounds = rules?.lpsRoundsRequired ?? LPS_DEFAULT_REQUIRED_ROUNDS;
  if (rounds !== LPS_DEFAULT_REQUIRED_ROUNDS) {
    lines.push(`[LastPlayerRounds "${rounds}"]`);
  }
  if (input.event) {
    lines.push(`[Event "${escapeHeaderValue(input.event)}"]`);
  }
  if (input.date) {
    lines.push(`[Date "${escapeHeaderValue(input.date)}"]`);
  }
  if (input.playerNames) {
    for (let p = 1; p <= input.numPlayers; p++) {
      const name = input.playerNames[p];
      if (name) {
        lines.push(`[Player${p} "${escapeHeaderValue(name)}"]`);
      }
    }
  }

  let resultToken = input.result;
  if (!resultToken) {
    if (input.winner != null) {
      if (input.numPlayers === 2) {
        resultToken = input.winner === 1 ? '1-0' : input.winner === 2 ? '0-1' : `P${input.winner}`;
      } else {
        resultToken = `P${input.winner}`;
      }
    } else if (input.gameStatus === 'completed' || input.gameStatus === 'finished') {
      // A multiplayer departure can end the replay without establishing a draw.
      const last = input.moves[input.moves.length - 1];
      const unresolvedDeparture =
        input.numPlayers > 2 && (last?.type === 'resign' || last?.type === 'timeout');
      resultToken = unresolvedDeparture ? '*' : '1/2-1/2';
    } else {
      resultToken = '*';
    }
  }
  lines.push(`[Result "${escapeHeaderValue(resultToken)}"]`);
  if (input.winner != null) {
    lines.push(`[Winner "${input.winner}"]`);
  }
  if (input.gameStatus === 'abandoned') {
    lines.push('[Termination "abandoned"]');
  }

  lines.push('');

  input.moves.forEach((move, idx) => {
    lines.push(`${idx + 1}. ${serializeMoveToken(move, input.boardType)}`);
  });

  lines.push(resultToken);
  return lines.join('\n');
}

function splitOuterCommas(inner: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let current = '';
  for (const ch of inner) {
    if (ch === '(') depth++;
    else if (ch === ')') depth--;
    if (ch === ',' && depth === 0) {
      parts.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  if (current.trim()) parts.push(current.trim());
  return parts;
}

function parseCoordinateList(raw: string, boardType: BoardType, line: number): Position[] {
  const inner = raw.slice(1, -1).trim();
  if (!inner) return [];
  return splitOuterCommas(inner).map((tok) => {
    try {
      return parsePosition(tok, boardType);
    } catch (err) {
      throw new NotationParseError(err instanceof Error ? err.message : String(err), line);
    }
  });
}

function parseExtractionStacksList(raw: string, boardType: BoardType, line: number): string[] {
  // raw is "@(pos1,pos2)"
  const inner = raw.slice(2, -1).trim();
  if (!inner) return [];
  return splitOuterCommas(inner).map((tok) => {
    try {
      return positionToString(parsePosition(tok, boardType));
    } catch (err) {
      throw new NotationParseError(err instanceof Error ? err.message : String(err), line);
    }
  });
}

function parseSingleMoveEntry(
  rawEntry: string,
  boardType: BoardType,
  numPlayers: number,
  expectedIndex: number,
  line: number
): ParsedNotationMove {
  const match = /^(?:(\d+)\.\s*)?P(\d+):([A-Za-z_]+)(?:\s+(.+))?$/.exec(rawEntry.trim());
  if (!match) {
    throw new NotationParseError(`Malformed move entry "${rawEntry}"`, line);
  }
  const index = match[1] ? Number.parseInt(match[1], 10) : expectedIndex;
  if (index !== expectedIndex) {
    throw new NotationParseError(
      `Expected move ${expectedIndex} but found move ${index}. A move may be missing`,
      line
    );
  }
  const player = Number.parseInt(match[2], 10);
  if (!Number.isInteger(player) || player < 1 || player > numPlayers) {
    throw new NotationParseError(
      `Player P${player} out of range for ${numPlayers}-player game`,
      line
    );
  }
  const opcode = match[3].toUpperCase();
  const moveType = OPCODE_TO_TYPE[opcode];
  if (!moveType) {
    throw new NotationParseError(`Unknown move opcode "${opcode}"`, line);
  }
  const payload = (match[4] ?? '').trim();

  const parsed: ParsedNotationMove = {
    index,
    player,
    type: moveType,
    rawToken: rawEntry.trim(),
    line,
  };

  const coord = (tok: string) => {
    try {
      return parsePosition(tok, boardType);
    } catch (err) {
      throw new NotationParseError(err instanceof Error ? err.message : String(err), line);
    }
  };

  switch (moveType) {
    case 'place_ring': {
      const m = /^(\([^)]+\)|[a-z]\d+)(?:x(\d+))?$/.exec(payload);
      if (!m) throw new NotationParseError(`Invalid placement payload "${payload}"`, line);
      parsed.to = coord(m[1]);
      if (m[2]) {
        const count = Number.parseInt(m[2], 10);
        if (count < 1 || count > 3) {
          throw new NotationParseError(`Invalid placement count x${count}`, line);
        }
        parsed.placementCount = count;
      }
      return parsed;
    }
    case 'move_stack': {
      const m = /^(\([^)]+\)|[a-z]\d+)-(\([^)]+\)|[a-z]\d+)(?:\[(top|bottom)\])?$/.exec(payload);
      if (!m) throw new NotationParseError(`Invalid move payload "${payload}"`, line);
      parsed.from = coord(m[1]);
      parsed.to = coord(m[2]);
      if (m[3]) parsed.leaves = m[3] as LeftRing;
      return parsed;
    }
    case 'overtaking_capture':
    case 'continue_capture_segment': {
      const m =
        /^(\([^)]+\)|[a-z]\d+)x(\([^)]+\)|[a-z]\d+)-(\([^)]+\)|[a-z]\d+)(?:\[(top|bottom)\])?$/.exec(
          payload
        );
      if (!m) throw new NotationParseError(`Invalid capture payload "${payload}"`, line);
      parsed.from = coord(m[1]);
      parsed.captureTarget = coord(m[2]);
      parsed.to = coord(m[3]);
      if (m[4]) parsed.leaves = m[4] as LeftRing;
      return parsed;
    }
    case 'recovery_slide': {
      // Outside brackets the stack list matches one character at a time. A `+` there
      // would make an unclosed list take exponential time.
      const m =
        /^(\([^)]+\)|[a-z]\d+)-(\([^)]+\)|[a-z]\d+)(?:\[opt([12])\])?(?:\[mode=([a-z_]+)\])?(@\((?:\([^()]+\)|[^()])*\))?(\{[^}]+\})?$/.exec(
          payload
        );
      if (!m) throw new NotationParseError(`Invalid recovery_slide payload "${payload}"`, line);
      parsed.from = coord(m[1]);
      parsed.to = coord(m[2]);
      if (m[3]) parsed.recoveryOption = Number.parseInt(m[3], 10) as 1 | 2;
      if (m[4]) {
        if (!VALID_RECOVERY_MODES.has(m[4] as RecoveryMode)) {
          throw new NotationParseError(`Unknown recovery mode "${m[4]}"`, line);
        }
        parsed.recoveryMode = m[4] as RecoveryMode;
      }
      if (m[5]) parsed.extractionStacks = parseExtractionStacksList(m[5], boardType, line);
      if (m[6]) parsed.collapsedMarkers = parseCoordinateList(m[6], boardType, line);
      return parsed;
    }
    case 'process_line':
    case 'choose_line_option':
    case 'choose_territory_option': {
      if (!payload) return parsed;
      const m = /^(\([^)]+\)|[a-z]\d+)?(\{[^}]+\})?$/.exec(payload);
      if (!m || (!m[1] && !m[2])) {
        throw new NotationParseError(`Invalid ${moveType} payload "${payload}"`, line);
      }
      if (m[1]) parsed.to = coord(m[1]);
      if (m[2]) parsed.collapsedMarkers = parseCoordinateList(m[2], boardType, line);
      return parsed;
    }
    case 'eliminate_rings_from_stack': {
      const m = /^(\([^)]+\)|[a-z]\d+)(?:x(\d+))?(?:\[([a-z]+)\])?$/.exec(payload);
      if (!m) throw new NotationParseError(`Invalid elimination payload "${payload}"`, line);
      parsed.to = coord(m[1]);
      if (m[2]) {
        const count = Number.parseInt(m[2], 10);
        if (count < 1) {
          throw new NotationParseError(`Invalid elimination count x${count}`, line);
        }
        parsed.eliminationCount = count;
      }
      if (m[3]) {
        if (!VALID_ELIM_CONTEXTS.has(m[3] as EliminationContext)) {
          throw new NotationParseError(`Unknown elimination context "${m[3]}"`, line);
        }
        parsed.eliminationContext = m[3] as EliminationContext;
      }
      return parsed;
    }
    case 'forced_elimination': {
      if (!payload) throw new NotationParseError('forced_elimination requires a coordinate', line);
      parsed.to = coord(payload);
      return parsed;
    }
    default: {
      if (payload) {
        throw new NotationParseError(`Unexpected payload "${payload}" for ${opcode}`, line);
      }
      return parsed;
    }
  }
}

/**
 * Strip `; line comments` and standalone PGN `{comments}` from movetext while preserving payload-attached
 * coordinate lists like `e5{c5,d5,e5,f5}` and `[opt1]{d4,e4}` and keeping line numbers intact.
 */
function stripMovetextComments(movetext: string, startLine: number): string {
  let out = '';
  let inComment = false;
  let commentStartLine = startLine;
  let currentLine = startLine;

  for (let i = 0; i < movetext.length; i++) {
    const ch = movetext[i];
    if (inComment) {
      if (ch === '\n') {
        out += '\n';
        currentLine++;
      } else if (ch === '}') {
        inComment = false;
        out += ' ';
      }
      continue;
    }

    // A brace in a line comment cannot start a multi-line comment. Conversely,
    // the block above treats a semicolon inside a brace comment as plain text.
    if (ch === ';') {
      const end = movetext.indexOf('\n', i + 1);
      if (end === -1) break;
      i = end - 1; // Let the next iteration preserve and count the newline.
      continue;
    }

    if (ch === '{') {
      // A `{` immediately preceded by whitespace or start-of-text starts a PGN comment;
      // a `{` attached directly to a coordinate/bracket/paren (e.g. `e5{a1,b1}`) is a coord list.
      const prev = i > 0 ? movetext[i - 1] : '';
      if (i === 0 || /\s/.test(prev)) {
        inComment = true;
        commentStartLine = currentLine;
        continue;
      }
    }

    if (ch === '\n') currentLine++;
    out += ch;
  }

  if (inComment) {
    throw new NotationParseError('Unterminated "{" comment in movetext', commentStartLine);
  }
  return out;
}

const KNOWN_HEADERS = new Set([
  'Format',
  'Board',
  'Players',
  'SwapRule',
  'Departures',
  'RingsPerPlayer',
  'Scoring',
  'PointsTarget',
  'TerritoryClaim',
  'Recovery',
  'LandTarget',
  'LandSpaces',
  'ClaimStacks',
  'TerritoryRules',
  'RealMoves',
  'LeaveRing',
  'LeftRings',
  'LastPlayerRounds',
  'Result',
  'Winner',
  'Event',
  'Date',
]);

const RESULT_TOKEN_RE = /^(?:1-0|0-1|1\/2-1\/2|P[1-4]|\*)$/;

function declaredOutcome(
  headers: NotationHeaders,
  trailer?: string,
  lines?: Record<'result' | 'winner' | 'trailer', number | undefined>
): number | 'draw' | undefined {
  let claim: number | 'draw' | undefined;
  function agree(value: number | 'draw', line: number) {
    if (value !== 'draw' && (!Number.isInteger(value) || value < 1 || value > headers.numPlayers)) {
      throw new NotationParseError('Winner must identify a seat in this game', line);
    }
    if (claim !== undefined && claim !== value) {
      throw new NotationParseError('Result, Winner and trailing result must agree', line);
    }
    claim = value;
  }
  function checkToken(token: string | undefined, line: number) {
    if (token === undefined || token === '*') return;
    if (typeof token !== 'string' || !RESULT_TOKEN_RE.test(token)) {
      throw new NotationParseError('Invalid result token', line);
    }
    if (token === '1-0' || token === '0-1') {
      if (headers.numPlayers !== 2) {
        throw new NotationParseError('Use a seat such as P1 for a multiplayer result', line);
      }
      agree(token === '1-0' ? 1 : 2, line);
    } else {
      agree(token === '1/2-1/2' ? 'draw' : Number(token.slice(1)), line);
    }
  }

  // Report the later of two conflicting headers, in either file order.
  const headerLine = Math.max(lines?.result ?? 1, lines?.winner ?? 1);
  checkToken(headers.result, lines?.result ?? 1);
  if (headers.winner !== undefined) agree(headers.winner, headerLine);
  checkToken(trailer, lines?.trailer ?? 1);
  return claim;
}

/**
 * Parse RingRift Game Notation (RGN v1) text into structured headers & moves.
 * Enforces the 1 MB import size cap and supports PGN `{comments}` and `; line comments`.
 */
export function parseGameNotation(text: string): ParsedGameNotation {
  if (typeof text !== 'string' || !text.trim()) {
    throw new NotationParseError('Notation input is empty', 1);
  }
  if (byteLengthUtf8(text) > MAX_RGN_IMPORT_BYTES) {
    throw new NotationParseError('Notation input exceeds the 1 MB import limit', 1);
  }

  const normalized = text.replace(/\r\n?/g, '\n');
  const rawLines = normalized.split('\n');
  const headerMap = new Map<string, { value: string; line: number }>();
  let movetextStartIdx = rawLines.length;

  for (let i = 0; i < rawLines.length; i++) {
    const lineNum = i + 1;
    const rawLine = rawLines[i].trim();
    if (!rawLine || rawLine.startsWith(';')) continue;
    if (rawLine.startsWith('[')) {
      const hm = /^\[([A-Za-z][A-Za-z0-9_]*)\s+"((?:[^"\\]|\\.)*)"\]$/.exec(rawLine);
      if (!hm) {
        throw new NotationParseError(`Malformed header tag "${rawLine}"`, lineNum);
      }
      const value = unescapeHeaderValue(hm[2]);
      const earlier = headerMap.get(hm[1]);
      if (earlier) {
        if (earlier.value !== value) {
          throw new NotationParseError(`Conflicting ${hm[1]} headers`, lineNum);
        }
        continue;
      }
      headerMap.set(hm[1], { value, line: lineNum });
      continue;
    }
    movetextStartIdx = i;
    break;
  }

  const fmtEntry = headerMap.get('Format');
  if (fmtEntry && fmtEntry.value !== RGN_FORMAT_VERSION) {
    throw new NotationParseError(
      `Unsupported RGN format "${fmtEntry.value}" (expected "${RGN_FORMAT_VERSION}")`,
      fmtEntry.line
    );
  }

  const boardEntry = headerMap.get('Board');
  if (!boardEntry || !VALID_BOARD_TYPES.has(boardEntry.value as BoardType)) {
    throw new NotationParseError(
      `Missing or invalid [Board "..."] header (expected hex8, hexagonal, square8, square10, or square19)`,
      boardEntry?.line ?? 1
    );
  }
  const boardType = boardEntry.value as BoardType;

  const playersEntry = headerMap.get('Players');
  const numPlayers = Number(playersEntry?.value);
  if (!playersEntry || !/^[2-4]$/.test(playersEntry.value)) {
    throw new NotationParseError(
      `Missing or invalid [Players "..."] header (expected 2, 3, or 4)`,
      playersEntry?.line ?? 1
    );
  }

  const moveEntries: { text: string; line: number }[] = [];
  let resultToken: string | undefined;
  let trailerLine: number | undefined;

  if (movetextStartIdx < rawLines.length) {
    const rawMovetext = rawLines.slice(movetextStartIdx).join('\n');
    const cleanMovetext = stripMovetextComments(rawMovetext, movetextStartIdx + 1);
    const moveLines = cleanMovetext.split('\n');

    for (let offset = 0; offset < moveLines.length; offset++) {
      const lineNum = movetextStartIdx + offset + 1;
      const withoutComment = moveLines[offset].trim();
      if (!withoutComment) continue;

      const segments = withoutComment.split(/(?=\b\d+\.\s+P\d+:)/);
      for (const seg of segments) {
        const cleanSeg = seg.trim();
        if (!cleanSeg) continue;
        const parts = cleanSeg.split(/\s+/);
        const last = parts[parts.length - 1];
        if (resultToken !== undefined) {
          throw new NotationParseError('Unexpected text after the trailing result', lineNum);
        }
        if (RESULT_TOKEN_RE.test(last)) {
          resultToken = last;
          trailerLine = lineNum;
          if (parts.length > 1)
            moveEntries.push({ text: parts.slice(0, -1).join(' '), line: lineNum });
        } else {
          moveEntries.push({ text: cleanSeg, line: lineNum });
        }
      }
    }
  }

  const playerNames: Record<number, string> = {};
  const extra: Record<string, string> = {};
  for (const [k, { value }] of headerMap.entries()) {
    const pm = /^Player([1-4])$/.exec(k);
    if (pm) {
      playerNames[Number.parseInt(pm[1], 10)] = value;
    } else if (
      !KNOWN_HEADERS.has(k) &&
      // Only this one value changes how a file is read.
      !(k === 'Termination' && value === 'abandoned')
    ) {
      extra[k] = value;
    }
  }

  /** A tag that must hold one of the values in `pattern` when it is present. */
  const strict = (tag: string, pattern: RegExp, expected: string): string | undefined => {
    const entry = headerMap.get(tag);
    if (entry && !pattern.test(entry.value)) {
      throw new NotationParseError(
        `Invalid [${tag} "..."] header (expected ${expected})`,
        entry.line
      );
    }
    return entry?.value;
  };
  const swapRaw = strict('SwapRule', /^(?:true|false)$/, 'true or false');
  const departures = strict('Departures', /^play-on$/, 'play-on');
  if (departures && numPlayers === 2) {
    throw new NotationParseError(
      'Departures only applies to games of three or four',
      headerMap.get('Departures')?.line ?? 1
    );
  }
  // The same limits as for creating an online game. Larger games could exhaust a phone.
  const rings = strict('RingsPerPlayer', /^(?:[1-9]\d?|1\d\d|200)$/, '1 to 200');
  const scoring = strict('Scoring', /^multiplier$/, 'multiplier');
  const target = strict('PointsTarget', /^(?:[1-9]\d{0,2}|1000)$/, '1 to 1000');
  if (Boolean(scoring) !== Boolean(target)) {
    throw new NotationParseError(
      'Scoring and PointsTarget belong together',
      headerMap.get(scoring ? 'Scoring' : 'PointsTarget')?.line ?? 1
    );
  }
  const claim = strict(
    'TerritoryClaim',
    /^(?:keep-a-stack|stack-at-start|any-when-ahead)$/,
    'keep-a-stack, stack-at-start or any-when-ahead'
  );
  const recovery = strict(
    'Recovery',
    /^(?:no-placement|empty-hand|empty-hand-or-no-stack)$/,
    'no-placement, empty-hand or empty-hand-or-no-stack'
  );
  const landTarget = strict('LandTarget', /^alone$/, 'alone');
  const landSpaces = strict('LandSpaces', /^(?:[1-9]\d{0,2}|1000)$/, '1 to 1000');
  const claimStacks = strict('ClaimStacks', /^one-player$/, 'one-player');
  const territoryRules = strict('TerritoryRules', /^land-target$/, 'land-target');
  const realMoves = strict('RealMoves', /^played$/, 'played');
  const leaveRing = strict('LeaveRing', /^(?:either|jumps)$/, 'either or jumps');
  const leftRings = strict('LeftRings', /^safe$/, 'safe');
  const rounds = strict('LastPlayerRounds', /^(?:[1-9]|10)$/, '1 to 10');
  const winner = headerMap.get('Winner');
  if (winner && !/^[1-4]$/.test(winner.value)) {
    throw new NotationParseError('Winner must be a single seat number', winner.line);
  }

  const headers: NotationHeaders = {
    format: fmtEntry?.value ?? RGN_FORMAT_VERSION,
    boardType,
    numPlayers,
    ...(swapRaw !== undefined ? { swapRuleEnabled: swapRaw === 'true' } : {}),
    ...(departures ? { playOnAfterDeparture: true } : {}),
    ...(rings ? { ringsPerPlayer: Number(rings) } : {}),
    ...(scoring ? { multiplierScoring: true, pointsTarget: Number(target) } : {}),
    ...(claim ? { territoryClaim: claim as NonNullable<RulesOptions['territoryClaim']> } : {}),
    ...(recovery ? { recovery: recovery as NonNullable<RulesOptions['recovery']> } : {}),
    ...(landTarget ? { landTarget: true } : {}),
    ...(landSpaces ? { landSpaces: Number(landSpaces) } : {}),
    ...(claimStacks ? { claimStacks: true } : {}),
    ...(territoryRules ? { landTargetAndClaims: true } : {}),
    ...(realMoves ? { realMoves: true } : {}),
    ...(leaveRing ? { leaveRing: leaveRing as 'either' | 'jumps' } : {}),
    ...(leftRings ? { leftRings: true } : {}),
    ...(rounds ? { lpsRoundsRequired: Number(rounds) } : {}),
    ...(headerMap.get('Termination')?.value === 'abandoned' ? { abandoned: true } : {}),
    ...(headerMap.get('Result') ? { result: headerMap.get('Result')!.value } : {}),
    ...(winner ? { winner: Number(winner.value) } : {}),
    ...(headerMap.get('Event') ? { event: headerMap.get('Event')!.value } : {}),
    ...(headerMap.get('Date') ? { date: headerMap.get('Date')!.value } : {}),
    ...(Object.keys(playerNames).length > 0 ? { playerNames } : {}),
    ...(Object.keys(extra).length > 0 ? { extra } : {}),
  };

  declaredOutcome(headers, resultToken, {
    result: headerMap.get('Result')?.line,
    winner: winner?.line,
    trailer: trailerLine,
  });
  const moves = moveEntries.map((entry, idx) =>
    parseSingleMoveEntry(entry.text, boardType, numPlayers, idx + 1, entry.line)
  );

  return resultToken !== undefined ? { headers, moves, resultToken } : { headers, moves };
}

/**
 * Strictly match a parsed RGN move against the legal move set.
 * NEVER falls back to an unrelated candidate when coordinates, counts, or options disagree.
 */
function matchLegalMove(
  legalMoves: readonly Move[],
  parsed: ParsedNotationMove,
  boardType: BoardType
): Move | null {
  const candidates = legalMoves.filter((m) => {
    const norm = normalizeLegacyMoveType(m.type);
    if (norm !== parsed.type || m.player !== parsed.player) return false;
    if (parsed.from && !samePos(m.from, parsed.from)) return false;
    if (parsed.to && !samePos(m.to, parsed.to)) return false;
    if (parsed.captureTarget && !samePos(m.captureTarget, parsed.captureTarget)) return false;
    if (m.leaves !== parsed.leaves) return false;

    if (parsed.type === 'place_ring') {
      const expectedCount = parsed.placementCount ?? 1;
      if ((m.placementCount ?? 1) !== expectedCount) return false;
    } else if (parsed.placementCount && (m.placementCount ?? 1) !== parsed.placementCount) {
      return false;
    }

    if (parsed.recoveryOption !== undefined && m.recoveryOption !== parsed.recoveryOption) {
      return false;
    }
    if (parsed.recoveryMode !== undefined && m.recoveryMode !== parsed.recoveryMode) {
      return false;
    }
    if (
      parsed.extractionStacks !== undefined &&
      !sameStringSet(m.extractionStacks, parsed.extractionStacks)
    ) {
      return false;
    }
    if (parsed.eliminationContext && m.eliminationContext !== parsed.eliminationContext) {
      return false;
    }
    if (parsed.eliminationCount && m.eliminatedRings?.[0]?.count !== parsed.eliminationCount) {
      return false;
    }

    if (parsed.collapsedMarkers?.length && !sameCells(listedCells(m), parsed.collapsedMarkers)) {
      return false;
    }

    return true;
  });

  if (candidates.length === 0) return null;
  if (candidates.length === 1) return candidates[0];

  // Several legal moves fit. The same token means the same move. Otherwise each
  // changes the board differently, and guessing would import another game.
  const byToken = new Map(candidates.map((m) => [serializeMoveToken(m, boardType), m]));
  if (byToken.size === 1) return candidates[0];
  const written = parsed.rawToken.replace(/^\d+\.\s*/, '').replace(/\s+/g, ' ');
  const exact = byToken.get(written);
  if (exact) return exact;
  if (parsed.type === 'recovery_slide' && namesOlderPaidLine(parsed)) return null;
  const examples = [...byToken.keys()].slice(0, 3).join(' or ');
  throw new NotationParseError(
    parsed.type === 'recovery_slide'
      ? `Ambiguous recovery. Specify the payment, option or segment. Examples: ${examples}.`
      : `Ambiguous move. Examples: ${examples}.`,
    parsed.line
  );
}

/**
 * Games recorded before players could choose between several completed lines say
 * who paid but not which line. The engine still replays those by its older rule.
 */
function namesOlderPaidLine(parsed: ParsedNotationMove): boolean {
  return (
    parsed.recoveryOption === 1 &&
    parsed.recoveryMode === 'line' &&
    parsed.extractionStacks?.length === 1 &&
    !parsed.collapsedMarkers
  );
}

function buildExplicitMoveFromParsed(
  parsed: ParsedNotationMove,
  moveNumber: number,
  boardType: BoardType
): Move {
  const zero: Position =
    BOARD_CONFIGS[boardType].type === 'hexagonal' ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
  return {
    id: `rgn-${moveNumber}`,
    type: parsed.type,
    player: parsed.player,
    ...(parsed.from ? { from: parsed.from } : {}),
    to: parsed.to ?? zero,
    ...(parsed.captureTarget ? { captureTarget: parsed.captureTarget } : {}),
    ...(parsed.placementCount ? { placementCount: parsed.placementCount } : {}),
    ...(parsed.recoveryOption !== undefined ? { recoveryOption: parsed.recoveryOption } : {}),
    ...(parsed.recoveryMode !== undefined ? { recoveryMode: parsed.recoveryMode } : {}),
    ...(parsed.extractionStacks !== undefined ? { extractionStacks: parsed.extractionStacks } : {}),
    ...(parsed.collapsedMarkers ? { collapsedMarkers: parsed.collapsedMarkers } : {}),
    ...(parsed.collapsedMarkers && parsed.type === 'recovery_slide'
      ? { collapsePositions: parsed.collapsedMarkers }
      : {}),
    ...(parsed.eliminationContext ? { eliminationContext: parsed.eliminationContext } : {}),
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber,
  };
}

function rulesFromHeaders(headers: NotationHeaders): RulesOptions | undefined {
  const rules: RulesOptions = {
    ...(headers.swapRuleEnabled !== undefined && { swapRuleEnabled: headers.swapRuleEnabled }),
    ...(headers.playOnAfterDeparture && { departureProtocol: 'play-on-v1' as const }),
    ...(headers.ringsPerPlayer !== undefined && { ringsPerPlayer: headers.ringsPerPlayer }),
    ...(headers.multiplierScoring && {
      scoring: 'multiplier' as const,
      ...(headers.pointsTarget !== undefined && { pointsTarget: headers.pointsTarget }),
    }),
    ...(headers.territoryClaim && { territoryClaim: headers.territoryClaim }),
    ...(headers.recovery && { recovery: headers.recovery }),
    ...(headers.landTarget && { landTarget: 'alone' as const }),
    ...(headers.landSpaces !== undefined && { landSpaces: headers.landSpaces }),
    ...(headers.claimStacks && { claimStacks: 'one-player' as const }),
    ...(headers.landTargetAndClaims && { territoryRules: 'land-target' as const }),
    ...(headers.realMoves && { realMoves: 'played' as const }),
    ...(headers.leaveRing && { leaveRing: headers.leaveRing }),
    ...(headers.leftRings && { leftRings: 'safe' as const }),
    ...(headers.lpsRoundsRequired !== undefined && {
      lpsRoundsRequired: headers.lpsRoundsRequired,
    }),
  };
  return Object.keys(rules).length > 0 ? rules : undefined;
}

/**
 * Notation always starts from the empty board. A game that started from a set-up
 * position, such as a lesson, would replay as a different game.
 */
export function isStandardOpening(state: GameState): boolean {
  const { board, players } = state;
  const rings = getEffectiveRingsPerPlayer(state.boardType, state.rulesOptions);
  return (
    state.currentPlayer === 1 &&
    state.currentPhase === 'ring_placement' &&
    board.stacks.size === 0 &&
    board.markers.size === 0 &&
    board.collapsedSpaces.size === 0 &&
    players.every((p) => p.ringsInHand === rings && !p.eliminatedRings && !p.territorySpaces)
  );
}

/**
 * Replay parsed (or raw) RGN notation from the canonical initial position through
 * `processTurn`, producing the full validated `GameState[]` sequence.
 */
export function replayGameNotation(input: string | ParsedGameNotation): ReplayedNotationGame {
  const parsed = typeof input === 'string' ? parseGameNotation(input) : input;
  const { headers } = parsed;
  const declared = declaredOutcome(headers, parsed.resultToken);

  const players: Player[] = Array.from({ length: headers.numPlayers }, (_, idx) => {
    const pn = idx + 1;
    const cfg = BOARD_CONFIGS[headers.boardType];
    return {
      id: `player-${pn}`,
      username: headers.playerNames?.[pn] ?? `Player ${pn}`,
      type: 'human',
      playerNumber: pn,
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: headers.ringsPerPlayer ?? cfg.ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    };
  });

  const initialState: GameState = {
    ...createInitialGameState(
      `rgn-${headers.boardType}-${headers.numPlayers}p`,
      headers.boardType,
      players,
      { type: 'rapid', initialTime: 600, increment: 5 },
      false,
      undefined,
      rulesFromHeaders(headers)
    ),
    gameStatus: 'active',
  };

  const states: GameState[] = [initialState];
  const appliedMoves: Move[] = [];
  const lps = createLpsTrackingState();
  let current = initialState;

  for (let i = 0; i < parsed.moves.length; i++) {
    const pm = parsed.moves[i];
    if (current.gameStatus !== 'active') {
      const before = parsed.moves[i - 1]?.type;
      const left = before !== undefined && isDeparture(before);
      throw new NotationParseError(
        `Move "${pm.rawToken}" appears after game already ended (${current.gameStatus})` +
          (left && headers.numPlayers > 2 && !playsOnAfterDeparture(current)
            ? '. If the others played on, add [Departures "play-on"]'
            : ''),
        pm.line
      );
    }

    const legal = getValidMoves(current);
    let moveToApply = matchLegalMove(legal, pm, headers.boardType);

    if (!moveToApply) {
      if (
        isDeparture(pm.type) ||
        (pm.player === current.currentPlayer &&
          (UNLISTED_TYPES.has(pm.type) || (pm.type === 'recovery_slide' && namesOlderPaidLine(pm))))
      ) {
        // The engine decides whether the action is allowed here.
        moveToApply = buildExplicitMoveFromParsed(pm, i + 1, headers.boardType);
      } else if (
        pm.type === 'recovery_slide' &&
        pm.extractionStacks?.length === 1 &&
        pm.collapsedMarkers
      ) {
        // A paid line may also list its cells. The legal move omits that redundant
        // list, but must still match the payment. Never pass an empty payment to
        // processTurn, which can select a buried ring on the player's behalf.
        const { collapsedMarkers, ...paid } = pm;
        const line = matchLegalMove(legal, paid, headers.boardType);
        if (line?.recoveryMode !== 'line' || line.recoveryOption !== 1) {
          throw new NotationParseError(
            `Illegal move "${pm.rawToken}" in phase "${current.currentPhase}" for Player ${current.currentPlayer}`,
            pm.line
          );
        }
        moveToApply = { ...line, collapsePositions: collapsedMarkers };
      } else {
        throw new NotationParseError(
          `Illegal move "${pm.rawToken}" in phase "${current.currentPhase}" for Player ${current.currentPlayer}`,
          pm.line
        );
      }
    }

    const canonicalMove: Move = { ...moveToApply, moveNumber: i + 1 };

    let nextState: GameState;
    let hasTerminalVictory = false;
    try {
      const result = processTurn(current, canonicalMove, {
        recordedReplay: true,
        skipAutoLineProcessing: true,
        skipSingleTerritoryAutoProcess: true,
      });
      hasTerminalVictory = !!result.victoryResult?.reason;
      nextState =
        result.nextState.moveHistory.length > current.moveHistory.length
          ? result.nextState
          : { ...result.nextState, moveHistory: [...current.moveHistory, canonicalMove] };
      if (startsNextTurn(nextState, canonicalMove) && !hasTerminalVictory) {
        const lpsWinner = trackTurnStartLps(nextState, lps);
        // An older finished game may have counted a round more, so its moves run
        // on past this point. The replay of saved games allows the same.
        const runsOn = declared !== undefined && i + 1 < parsed.moves.length;
        if (lpsWinner !== undefined && !runsOn) {
          nextState = {
            ...nextState,
            winner: lpsWinner,
            gameStatus: 'completed',
            currentPhase: 'game_over',
          };
        }
      }
    } catch (err) {
      throw new NotationParseError(
        `Failed to apply "${pm.rawToken}": ${err instanceof Error ? err.message : String(err)}`,
        pm.line
      );
    }

    if (pm.type === 'recovery_slide' && pm.collapsedMarkers?.length) {
      const before = current.board.collapsedSpaces;
      const now = [...nextState.board.collapsedSpaces.keys()].filter((key) => !before.has(key));
      if (!sameStringSet(now, pm.collapsedMarkers.map(positionToString))) {
        throw new NotationParseError(
          `"${pm.rawToken}" lists other cells than the line it collapses`,
          pm.line
        );
      }
    }
    appliedMoves.push(canonicalMove);
    states.push(nextState);
    current = nextState;
  }

  // Declarations can describe an external ending. Only compare a proven
  // result, and never write the file's claim into the replayed position.
  if (
    declared !== undefined &&
    (current.gameStatus === 'completed' || current.gameStatus === 'finished')
  ) {
    const last = parsed.moves[parsed.moves.length - 1];
    const unresolvedDeparture =
      headers.numPlayers > 2 && current.winner == null && last && isDeparture(last.type);
    if (!unresolvedDeparture && declared !== (current.winner ?? 'draw')) {
      throw new NotationParseError(
        'Declared result contradicts the replayed outcome',
        last?.line ?? 1
      );
    }
  }
  return {
    headers,
    initialState,
    finalState: current,
    states,
    moves: appliedMoves,
    ...(declared !== undefined && { declaredOutcome: declared }),
    finished: current.gameStatus !== 'active' || declared !== undefined || !!headers.abandoned,
  };
}
