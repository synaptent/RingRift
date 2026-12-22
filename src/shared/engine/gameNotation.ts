/**
 * RingRift Game Notation (RGN v1) — Canonical Serializer, Parser & Lossless Replayer.
 *
 * Implements docs/rules/RINGRIFT_NOTATION_SPEC.md (Issue #107 / §E8).
 * Supports all canonical board types (hex8, hexagonal, square8, square19)
 * and player counts (2, 3, 4), prioritizing two-player Hex8 first.
 */

import {
  BOARD_CONFIGS,
  type BoardType,
  type GameState,
  type Move,
  type MoveType,
  type Player,
  type Position,
  type RulesOptions,
} from '../types/game';

type EliminationContext = NonNullable<Move['eliminationContext']>;
import { createInitialGameState } from './initialState';
import { createLpsTrackingState } from './lpsTracking';
import { formatPosition } from './notation';
import { getValidMoves, processTurn } from './orchestration/turnOrchestrator';
import { normalizeLegacyMoveType } from './legacy/legacyMoveTypes';
import { startsNextTurn, trackTurnStartLps } from './turnStartLps';

export const RGN_FORMAT_VERSION = 'RGN/1';

export type NotationMode = 'canonical' | 'display';

export interface NotationHeaders {
  format: string;
  boardType: BoardType;
  numPlayers: number;
  swapRuleEnabled?: boolean;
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
  placementCount?: number;
  recoveryOption?: 1 | 2;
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
  result?: string;
  event?: string;
  date?: string;
  playerNames?: Record<number, string>;
}

export interface SerializeGameNotationOptions {
  mode?: NotationMode;
}

export interface ReplayedNotationGame {
  headers: NotationHeaders;
  initialState: GameState;
  finalState: GameState;
  /** Length = moves.length + 1 (index 0 is opening position, index N is final position). */
  states: GameState[];
  moves: Move[];
}

export class NotationParseError extends Error {
  public readonly line: number;

  constructor(message: string, line: number) {
    super(`Line ${line}: ${message}`);
    this.name = 'NotationParseError';
    this.line = line;
  }
}

const VALID_BOARD_TYPES = new Set<BoardType>(['square8', 'square19', 'hex8', 'hexagonal']);

const BOOKKEEPING_TYPES = new Set<MoveType>([
  'no_placement_action',
  'no_movement_action',
  'no_line_action',
  'no_territory_action',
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

function samePos(a?: Position, b?: Position): boolean {
  if (!a || !b) return false;
  if (a.x !== b.x || a.y !== b.y) return false;
  if (a.z !== undefined && b.z !== undefined) return a.z === b.z;
  return true;
}

function samePosList(a?: readonly Position[], b?: readonly Position[]): boolean {
  if (!a || !b) return !a && !b;
  if (a.length !== b.length) return false;
  return a.every((pos, idx) => samePos(pos, b[idx]));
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
 * Exact inverse of `formatPosition(pos, { boardType })` for all RingRift board geometries.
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
    pos = { x: fileIdx, y: rank - 1 };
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
  return value.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function unescapeHeaderValue(value: string): string {
  return value.replace(/\\(["\\])/g, '$1');
}

function formatPosList(positions: readonly Position[], boardType: BoardType): string {
  return `{${positions.map((p) => formatPosition(p, { boardType })).join(',')}}`;
}

/**
 * Serialize a single canonical Move into its RGN token (without move number).
 */
export function serializeMoveToken(move: Move, boardType: BoardType): string {
  const normalizedType = normalizeLegacyMoveType(move.type);
  const opcode = TYPE_TO_OPCODE[normalizedType] ?? normalizedType.toUpperCase();
  const prefix = `P${move.player}:${opcode}`;
  const fmt = (p: Position) => formatPosition(p, { boardType });

  switch (normalizedType) {
    case 'place_ring': {
      if (!move.to) return prefix;
      const count =
        move.placementCount && move.placementCount > 1 ? `x${move.placementCount}` : '';
      return `${prefix} ${fmt(move.to)}${count}`;
    }
    case 'move_stack': {
      if (move.from && move.to) return `${prefix} ${fmt(move.from)}-${fmt(move.to)}`;
      if (move.to) return `${prefix} ${fmt(move.to)}`;
      return prefix;
    }
    case 'overtaking_capture':
    case 'continue_capture_segment': {
      if (move.from && move.captureTarget && move.to) {
        return `${prefix} ${fmt(move.from)}x${fmt(move.captureTarget)}-${fmt(move.to)}`;
      }
      if (move.from && move.to) return `${prefix} ${fmt(move.from)}-${fmt(move.to)}`;
      return prefix;
    }
    case 'recovery_slide': {
      const base =
        move.from && move.to
          ? `${fmt(move.from)}-${fmt(move.to)}`
          : move.to
            ? fmt(move.to)
            : '';
      const opt = move.recoveryOption ? `[opt${move.recoveryOption}]` : '';
      const markers =
        Array.isArray(move.collapsedMarkers) && move.collapsedMarkers.length > 0
          ? formatPosList(move.collapsedMarkers, boardType)
          : '';
      const payload = `${base}${opt}${markers}`;
      return payload ? `${prefix} ${payload}` : prefix;
    }
    case 'process_line':
    case 'choose_line_option': {
      const markers =
        Array.isArray(move.collapsedMarkers) && move.collapsedMarkers.length > 0
          ? move.collapsedMarkers
          : Array.isArray(move.formedLines) && move.formedLines[0]?.positions?.length
            ? move.formedLines[0].positions
            : undefined;
      const toPart = move.to ? fmt(move.to) : markers?.[0] ? fmt(markers[0]) : '';
      const markerPart = markers && markers.length > 0 ? formatPosList(markers, boardType) : '';
      const payload = `${toPart}${markerPart}`;
      return payload ? `${prefix} ${payload}` : prefix;
    }
    case 'choose_territory_option': {
      const spaces =
        Array.isArray(move.disconnectedRegions) && move.disconnectedRegions[0]?.spaces?.length
          ? move.disconnectedRegions[0].spaces
          : undefined;
      const toPart = move.to ? fmt(move.to) : spaces?.[0] ? fmt(spaces[0]) : '';
      const regionPart = spaces && spaces.length > 0 ? formatPosList(spaces, boardType) : '';
      const payload = `${toPart}${regionPart}`;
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
 * Serialize a full game move history into RingRift Game Notation (RGN v1).
 */
export function serializeGameNotation(
  input: SerializeGameNotationInput,
  options: SerializeGameNotationOptions = {}
): string {
  const mode: NotationMode = options.mode ?? 'canonical';
  const lines: string[] = [
    `[Format "${RGN_FORMAT_VERSION}"]`,
    `[Board "${input.boardType}"]`,
    `[Players "${input.numPlayers}"]`,
  ];

  if (input.rulesOptions?.swapRuleEnabled !== undefined) {
    lines.push(`[SwapRule "${input.rulesOptions.swapRuleEnabled ? 'true' : 'false'}"]`);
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
    } else {
      resultToken = '*';
    }
  }
  lines.push(`[Result "${escapeHeaderValue(resultToken)}"]`);
  if (input.winner != null) {
    lines.push(`[Winner "${input.winner}"]`);
  }

  lines.push('');

  const filteredMoves =
    mode === 'display'
      ? input.moves.filter((m) => !BOOKKEEPING_TYPES.has(normalizeLegacyMoveType(m.type)))
      : input.moves;

  filteredMoves.forEach((move, idx) => {
    lines.push(`${idx + 1}. ${serializeMoveToken(move, input.boardType)}`);
  });

  lines.push(resultToken);
  return lines.join('\n');
}

function parseCoordinateList(raw: string, boardType: BoardType, line: number): Position[] {
  const inner = raw.slice(1, -1).trim();
  if (!inner) return [];
  // Split on commas outside parentheses (in case tuple coordinates are used)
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
  return parts.map((tok) => {
    try {
      return parsePosition(tok, boardType);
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
  // Match: [optional "N."] P<player>:<OPCODE> [optional payload]
  const match = /^(?:(\d+)\.\s*)?P(\d+):([A-Za-z_]+)(?:\s+(.+))?$/.exec(rawEntry.trim());
  if (!match) {
    throw new NotationParseError(`Malformed move entry "${rawEntry}"`, line);
  }
  const index = match[1] ? Number.parseInt(match[1], 10) : expectedIndex;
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
      const m = /^(\([^)]+\)|[a-z]\d+)-(\([^)]+\)|[a-z]\d+)$/.exec(payload);
      if (!m) throw new NotationParseError(`Invalid move payload "${payload}"`, line);
      parsed.from = coord(m[1]);
      parsed.to = coord(m[2]);
      return parsed;
    }
    case 'overtaking_capture':
    case 'continue_capture_segment': {
      const m = /^(\([^)]+\)|[a-z]\d+)x(\([^)]+\)|[a-z]\d+)-(\([^)]+\)|[a-z]\d+)$/.exec(payload);
      if (!m) throw new NotationParseError(`Invalid capture payload "${payload}"`, line);
      parsed.from = coord(m[1]);
      parsed.captureTarget = coord(m[2]);
      parsed.to = coord(m[3]);
      return parsed;
    }
    case 'recovery_slide': {
      const m =
        /^(\([^)]+\)|[a-z]\d+)-(\([^)]+\)|[a-z]\d+)(?:\[opt([12])\])?(\{[^}]+\})?$/.exec(payload);
      if (!m) throw new NotationParseError(`Invalid recovery_slide payload "${payload}"`, line);
      parsed.from = coord(m[1]);
      parsed.to = coord(m[2]);
      if (m[3]) parsed.recoveryOption = Number.parseInt(m[3], 10) as 1 | 2;
      if (m[4]) parsed.collapsedMarkers = parseCoordinateList(m[4], boardType, line);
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
      if (m[2]) parsed.eliminationCount = Number.parseInt(m[2], 10);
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

const RESULT_TOKEN_RE = /^(?:1-0|0-1|1\/2-1\/2|P[1-4]|\*)$/;

/**
 * Parse RingRift Game Notation (RGN v1) text into structured headers & moves.
 */
export function parseGameNotation(text: string): ParsedGameNotation {
  if (typeof text !== 'string' || !text.trim()) {
    throw new NotationParseError('Notation input is empty', 1);
  }

  const rawLines = text.replace(/\r\n?/g, '\n').split('\n');
  const headerMap = new Map<string, { value: string; line: number }>();
  const moveEntries: { text: string; line: number }[] = [];
  let inMoves = false;
  let resultToken: string | undefined;

  for (let i = 0; i < rawLines.length; i++) {
    const lineNum = i + 1;
    // Strip semicolon comments (outside header quotes)
    const rawLine = rawLines[i].trim();
    if (!rawLine || rawLine.startsWith(';')) continue;

    if (!inMoves && rawLine.startsWith('[')) {
      const hm = /^\[([A-Za-z][A-Za-z0-9_]*)\s+"((?:[^"\\]|\\.)*)"\]$/.exec(rawLine);
      if (!hm) {
        throw new NotationParseError(`Malformed header tag "${rawLine}"`, lineNum);
      }
      headerMap.set(hm[1], { value: unescapeHeaderValue(hm[2]), line: lineNum });
      continue;
    }

    inMoves = true;
    const withoutComment = rawLine.replace(/;.*$/, '').trim();
    if (!withoutComment) continue;

    if (RESULT_TOKEN_RE.test(withoutComment)) {
      resultToken = withoutComment;
      continue;
    }

    // Split a single line that may contain multiple numbered entries like "1. P1:R e5 2. P1:M e5-f5"
    const segments = withoutComment.split(/(?=\b\d+\.\s+P\d+:)/);
    for (const seg of segments) {
      const cleanSeg = seg.trim();
      if (!cleanSeg) continue;
      // Handle trailing result token on the same line as the last move
      const parts = cleanSeg.split(/\s+/);
      const last = parts[parts.length - 1];
      if (parts.length >= 2 && RESULT_TOKEN_RE.test(last)) {
        resultToken = last;
        moveEntries.push({ text: parts.slice(0, -1).join(' '), line: lineNum });
      } else {
        moveEntries.push({ text: cleanSeg, line: lineNum });
      }
    }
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
      `Missing or invalid [Board "..."] header (expected hex8, hexagonal, square8, or square19)`,
      boardEntry?.line ?? 1
    );
  }
  const boardType = boardEntry.value as BoardType;

  const playersEntry = headerMap.get('Players');
  const numPlayers = playersEntry ? Number.parseInt(playersEntry.value, 10) : NaN;
  if (!Number.isInteger(numPlayers) || numPlayers < 2 || numPlayers > 4) {
    throw new NotationParseError(
      `Missing or invalid [Players "..."] header (expected 2, 3, or 4)`,
      playersEntry?.line ?? 1
    );
  }

  const playerNames: Record<number, string> = {};
  const extra: Record<string, string> = {};
  for (const [k, { value }] of headerMap.entries()) {
    const pm = /^Player([1-4])$/.exec(k);
    if (pm) {
      playerNames[Number.parseInt(pm[1], 10)] = value;
    } else if (!['Format', 'Board', 'Players', 'SwapRule', 'Result', 'Winner', 'Event', 'Date'].includes(k)) {
      extra[k] = value;
    }
  }

  const swapRaw = headerMap.get('SwapRule')?.value;
  const winnerRaw = headerMap.get('Winner')?.value;
  const parsedWinner = winnerRaw !== undefined ? Number.parseInt(winnerRaw, 10) : undefined;

  const headers: NotationHeaders = {
    format: fmtEntry?.value ?? RGN_FORMAT_VERSION,
    boardType,
    numPlayers,
    ...(swapRaw !== undefined ? { swapRuleEnabled: swapRaw === 'true' } : {}),
    ...(headerMap.get('Result') ? { result: headerMap.get('Result')!.value } : {}),
    ...(parsedWinner !== undefined && Number.isInteger(parsedWinner) ? { winner: parsedWinner } : {}),
    ...(headerMap.get('Event') ? { event: headerMap.get('Event')!.value } : {}),
    ...(headerMap.get('Date') ? { date: headerMap.get('Date')!.value } : {}),
    ...(Object.keys(playerNames).length > 0 ? { playerNames } : {}),
    ...(Object.keys(extra).length > 0 ? { extra } : {}),
  };

  const moves = moveEntries.map((entry, idx) =>
    parseSingleMoveEntry(entry.text, boardType, numPlayers, idx + 1, entry.line)
  );

  return { headers, moves, resultToken };
}

function matchLegalMove(legalMoves: readonly Move[], parsed: ParsedNotationMove): Move | null {
  const candidates = legalMoves.filter((m) => {
    const norm = normalizeLegacyMoveType(m.type);
    if (norm !== parsed.type || m.player !== parsed.player) return false;
    if (parsed.from && !samePos(m.from, parsed.from)) return false;
    if (parsed.captureTarget && !samePos(m.captureTarget, parsed.captureTarget)) return false;
    if (parsed.placementCount && (m.placementCount ?? 1) !== parsed.placementCount) return false;
    if (parsed.recoveryOption && m.recoveryOption !== parsed.recoveryOption) return false;
    if (parsed.eliminationContext && m.eliminationContext !== parsed.eliminationContext) return false;
    if (parsed.eliminationCount && m.eliminatedRings?.[0]?.count !== parsed.eliminationCount) {
      return false;
    }
    return true;
  });

  if (candidates.length === 0) return null;

  // Match exact marker/region lists for line/territory/recovery disambiguation
  if (parsed.collapsedMarkers && parsed.collapsedMarkers.length > 0) {
    const byList = candidates.find((m) => {
      if (samePosList(m.collapsedMarkers, parsed.collapsedMarkers)) return true;
      if (
        Array.isArray(m.formedLines) &&
        m.formedLines[0]?.positions &&
        samePosList(m.formedLines[0].positions, parsed.collapsedMarkers)
      ) {
        return true;
      }
      if (
        Array.isArray(m.disconnectedRegions) &&
        m.disconnectedRegions[0]?.spaces &&
        samePosList(m.disconnectedRegions[0].spaces, parsed.collapsedMarkers)
      ) {
        return true;
      }
      return false;
    });
    if (byList) return byList;
  }

  if (parsed.to) {
    const byTo = candidates.find((m) => samePos(m.to, parsed.to));
    if (byTo) return byTo;
  }

  // For placement without explicit placementCount, prefer count === 1
  if (parsed.type === 'place_ring' && parsed.placementCount === undefined) {
    const single = candidates.find((m) => (m.placementCount ?? 1) === 1 && samePos(m.to, parsed.to));
    if (single) return single;
  }

  return candidates[0] ?? null;
}

function buildFallbackBookkeepingMove(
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
    ...(parsed.recoveryOption ? { recoveryOption: parsed.recoveryOption } : {}),
    ...(parsed.collapsedMarkers ? { collapsedMarkers: parsed.collapsedMarkers } : {}),
    ...(parsed.eliminationContext ? { eliminationContext: parsed.eliminationContext } : {}),
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber,
  };
}

/**
 * Replay parsed (or raw) RGN notation from the canonical initial position through
 * `processTurn`, producing the full validated `GameState[]` sequence.
 */
export function replayGameNotation(input: string | ParsedGameNotation): ReplayedNotationGame {
  const parsed = typeof input === 'string' ? parseGameNotation(input) : input;
  const { headers } = parsed;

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
      ringsInHand: cfg.ringsPerPlayer,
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
      headers.swapRuleEnabled !== undefined
        ? { swapRuleEnabled: headers.swapRuleEnabled }
        : undefined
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
      throw new NotationParseError(
        `Move "${pm.rawToken}" appears after game already ended (${current.gameStatus})`,
        pm.line
      );
    }

    const legal = getValidMoves(current);
    let moveToApply = matchLegalMove(legal, pm);

    if (!moveToApply) {
      if (
        BOOKKEEPING_TYPES.has(pm.type) ||
        pm.type === 'skip_capture' ||
        pm.type === 'skip_recovery' ||
        pm.type === 'skip_territory_processing' ||
        pm.type === 'resign' ||
        pm.type === 'timeout'
      ) {
        moveToApply = buildFallbackBookkeepingMove(pm, i + 1, headers.boardType);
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
        if (lpsWinner !== undefined) {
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

    appliedMoves.push(canonicalMove);
    states.push(nextState);
    current = nextState;
  }

  return {
    headers,
    initialState,
    finalState: current,
    states,
    moves: appliedMoves,
  };
}
