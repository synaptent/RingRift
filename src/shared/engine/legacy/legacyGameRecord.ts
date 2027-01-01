/**
 * Legacy RRN parsing/formatting helpers.
 *
 * These functions preserve older move-type aliases (move_ring, build_stack,
 * choose_line_reward, process_territory_region, line_formation, territory_claim)
 * for replay tooling and historical data migration only.
 */

import type { BoardType } from '../../types/game';
import type { MoveRecord, ParsedRRNMove, ParsedRRN, GameRecord } from '../../types/gameRecord';
import {
  moveRecordToRRN as canonicalMoveRecordToRRN,
  parseRRNMove as canonicalParseRRNMove,
  rrnToMoves as canonicalRrnToMoves,
  positionToRRN,
  rrnToPosition,
} from '../../types/gameRecord';

export function legacyMoveRecordToRRN(record: MoveRecord, boardType: BoardType): string {
  switch (record.type) {
    case 'build_stack': {
      const from = record.from ? positionToRRN(record.from, boardType) : '?';
      const to = record.to ? positionToRRN(record.to, boardType) : '?';
      return `${from}>${to}`;
    }
    case 'move_ring':
      return canonicalMoveRecordToRRN({ ...record, type: 'move_stack' }, boardType);
    case 'choose_line_reward':
    case 'line_formation':
      // Both were written with L and the first marker, even for a reward.
      return canonicalMoveRecordToRRN({ ...record, type: 'process_line' }, boardType);
    case 'process_territory_region':
    case 'territory_claim':
      return canonicalMoveRecordToRRN({ ...record, type: 'choose_territory_option' }, boardType);
    default:
      return canonicalMoveRecordToRRN(record, boardType);
  }
}

export function legacyParseRRNMove(notation: string, boardType: BoardType): ParsedRRNMove {
  if (notation.includes('>')) {
    const [from, to, ...extra] = notation.split('>');
    if (!from || !to || extra.length) throw new Error(`Invalid legacy build: ${notation}`);
    return {
      moveType: 'build_stack',
      from: rrnToPosition(from, boardType),
      to: rrnToPosition(to, boardType),
    };
  }

  // Only the names differ. In particular, a minus in a hex coordinate is
  // not a separator, and a recovery slide is not an ordinary movement.
  const parsed = canonicalParseRRNMove(notation, boardType);
  switch (parsed.moveType) {
    case 'move_stack':
      return { ...parsed, moveType: 'move_ring' };
    case 'process_line':
      return { ...parsed, moveType: 'line_formation' };
    case 'choose_line_option':
      return { moveType: 'choose_line_reward' };
    case 'choose_territory_option':
      return { ...parsed, moveType: 'process_territory_region' };
    default:
      return parsed;
  }
}

export function legacyRrnToMoves(rrnString: string): ParsedRRN {
  const parts = rrnString.split(':');
  if (parts.length < 4) {
    throw new Error(`Invalid RRN format: ${rrnString}`);
  }

  const boardType = parts[0] as BoardType;
  const numPlayers = parseInt(parts[1], 10);
  const rngSeedStr = parts[2];
  const movesStr = parts.slice(3).join(':');

  const rngSeed = rngSeedStr === '_' ? undefined : parseInt(rngSeedStr, 10);
  const moves = movesStr
    .split(/\s+/)
    .filter((token) => token.length > 0)
    .map((moveNotation) => legacyParseRRNMove(moveNotation, boardType));

  return {
    boardType,
    numPlayers,
    ...(rngSeed !== undefined && { rngSeed }),
    moves,
  };
}

export function legacyGameRecordToRRN(record: GameRecord): string {
  const headerParts = [record.boardType, String(record.numPlayers)];
  if (record.rngSeed !== undefined) {
    headerParts.push(String(record.rngSeed));
  } else {
    headerParts.push('_');
  }

  const moves = record.moves.map((move) => legacyMoveRecordToRRN(move, record.boardType));
  return `${headerParts.join(':')}:${moves.join(' ')}`;
}

export function legacyRrnToCanonicalMoves(rrnString: string): ParsedRRN {
  return canonicalRrnToMoves(rrnString);
}
