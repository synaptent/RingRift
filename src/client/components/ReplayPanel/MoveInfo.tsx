/**
 * MoveInfo - Display details about the current move in replay.
 */

import { describeRecordedChoice } from '../../adapters/decisionHistory';
import type { ReplayMoveRecord } from '../../types/replay';
import {
  formatPosition as formatBoardPosition,
  type MoveNotationOptions,
} from '../../../shared/engine/notation';
import { hasBoardCoordinates, isValidPosition } from '../../../shared/engine/validators/utils';
import { BOARD_CONFIGS, type Move, type MoveType, type Position } from '../../../shared/types/game';
import { formatMoveTypeLabel, positionlessMoveLabel } from '../../utils/moveTypeLabels';

export interface MoveInfoProps {
  move: ReplayMoveRecord | null;
  /** The decoded action backing the selected row in hosted replays. */
  recordedMove?: Move | undefined;
  moveNumber: number;
  notationOptions?: MoveNotationOptions | undefined;
  className?: string;
}

function formatMoveType({ moveType, move }: ReplayMoveRecord): string {
  const count = move?.placementCount;
  if (moveType === 'place_ring' && (count === 2 || count === 3)) return `Place ${count} rings`;
  return formatMoveTypeLabel(moveType as MoveType);
}

function jumpTarget(
  move: ReplayMoveRecord,
  from: Position,
  to: Position,
  options?: MoveNotationOptions
): Position | undefined {
  if (move.moveType !== 'overtaking_capture' && move.moveType !== 'continue_capture_segment') {
    return undefined;
  }

  // The history payload may omit the target. The endpoints alone cannot identify it.
  const target = move.move?.captureTarget as Position | undefined;
  // The jumped stack must be distinct from both ends. On a hex board
  // x and y identify the cell even when the recording omits z.
  if (!target || [from, to].some((end) => end.x === target.x && end.y === target.y))
    return undefined;
  if (!options) {
    return Number.isInteger(target.x) &&
      Number.isInteger(target.y) &&
      (target.z == null || Number.isInteger(target.z))
      ? target
      : undefined;
  }
  const board = options.boardType ?? 'square8';
  if (!BOARD_CONFIGS[board]) return undefined;
  const size = options.boardSizeOverride ?? BOARD_CONFIGS[board].size;
  return hasBoardCoordinates(target, board) && isValidPosition(target, board, size)
    ? target
    : undefined;
}

function formatPosition(pos: Position, options?: MoveNotationOptions): string {
  if (options) return formatBoardPosition(pos, options);
  if (pos.z !== undefined && pos.z !== null) {
    return `(${pos.x},${pos.y},${pos.z})`;
  }
  return `(${pos.x},${pos.y})`;
}

function formatEval(value: number | undefined | null): string {
  if (value === undefined || value === null || !Number.isFinite(value)) return '—';
  const sign = value >= 0 ? '+' : '';
  return `${sign}${value.toFixed(2)}`;
}

export function MoveInfo({
  move,
  recordedMove,
  moveNumber,
  notationOptions,
  className = '',
}: MoveInfoProps) {
  if (moveNumber === 0) {
    return (
      <div className={`text-xs text-slate-400 ${className}`}>
        Initial position (before any moves)
      </div>
    );
  }

  if (!move) {
    return <div className={`text-xs text-slate-400 ${className}`}>No move data available</div>;
  }

  // The raw payload may be JSON text. Read the choice from the same
  // decoded move as the list, without losing the replay's engine data.
  const choice =
    notationOptions &&
    recordedMove?.moveNumber === moveNumber &&
    move.moveNumber === moveNumber &&
    recordedMove.player === move.player &&
    recordedMove.type === move.moveType
      ? describeRecordedChoice(recordedMove, notationOptions)
      : null;
  const action = positionlessMoveLabel(move.moveType as MoveType);
  // A line or area representative is not a movement destination.
  const showPath =
    !choice &&
    !action &&
    move.moveType !== 'choose_line_option' &&
    move.moveType !== 'process_line' &&
    move.moveType !== 'choose_territory_option';
  const fromPos = move.move?.from as Position | undefined;
  const toPos = move.move?.to as Position | undefined;
  const leaves =
    move.moveType === 'move_stack' ||
    move.moveType === 'overtaking_capture' ||
    move.moveType === 'continue_capture_segment'
      ? move.move?.leaves
      : undefined;
  const target = fromPos && toPos && jumpTarget(move, fromPos, toPos, notationOptions);

  return (
    <div className={`space-y-1 ${className}`}>
      {/* Move header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="px-1.5 py-0.5 rounded bg-slate-700 text-[10px] font-medium">
            Move {moveNumber}
          </span>
          <span className="text-xs text-slate-200">
            {choice
              ? `P${move.player} ${choice}.`
              : `P${move.player}: ${action ?? formatMoveType(move)}`}
          </span>
        </div>
        {typeof move.thinkTimeMs === 'number' &&
          Number.isFinite(move.thinkTimeMs) &&
          move.thinkTimeMs >= 0 && (
            <span className="text-[10px] text-slate-500">{move.thinkTimeMs}ms</span>
          )}
      </div>

      {/* Position info */}
      {showPath && (fromPos || toPos) && (
        <div className="text-[10px] text-slate-400">
          {fromPos && <span>{formatPosition(fromPos, notationOptions)}</span>}
          {target && <span> over {formatPosition(target, notationOptions)}</span>}
          {fromPos && toPos && <span className="mx-1">→</span>}
          {toPos && <span>{formatPosition(toPos, notationOptions)}</span>}
          {fromPos && toPos && (leaves === 'top' || leaves === 'bottom') && (
            <span className="ml-2">Left the {leaves} ring behind</span>
          )}
        </div>
      )}

      {/* Engine evaluation (if available) */}
      {typeof move.engineEval === 'number' && Number.isFinite(move.engineEval) && (
        <div className="flex items-center gap-2 text-[10px]">
          <span className="text-slate-500">Eval:</span>
          <span
            className={`font-mono ${
              move.engineEval > 0
                ? 'text-green-400'
                : move.engineEval < 0
                  ? 'text-red-400'
                  : 'text-slate-300'
            }`}
          >
            {formatEval(move.engineEval)}
          </span>
          {move.engineEvalType && <span className="text-slate-600">({move.engineEvalType})</span>}
          {typeof move.engineDepth === 'number' &&
            Number.isFinite(move.engineDepth) &&
            move.engineDepth >= 0 && <span className="text-slate-600">d{move.engineDepth}</span>}
        </div>
      )}

      {/* Principal variation (if available) */}
      {move.enginePV && move.enginePV.length > 0 && (
        <div className="text-[10px] text-slate-500">
          <span className="text-slate-600">PV:</span>{' '}
          <span className="font-mono">{move.enginePV.slice(0, 5).join(' ')}</span>
          {move.enginePV.length > 5 && <span>...</span>}
        </div>
      )}

      {/* Time remaining (if available) */}
      {typeof move.timeRemainingMs === 'number' && Number.isFinite(move.timeRemainingMs) && (
        <div className="text-[10px] text-slate-500">
          Clock: {Math.floor(Math.max(0, move.timeRemainingMs) / 1000)}s remaining
        </div>
      )}
    </div>
  );
}
