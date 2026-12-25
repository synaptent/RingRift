/**
 * MoveInfo - Display details about the current move in replay.
 */

import type { ReplayMoveRecord } from '../../types/replay';
import {
  formatPosition as formatBoardPosition,
  type MoveNotationOptions,
} from '../../../shared/engine/notation';
import type { MoveType, Position } from '../../../shared/types/game';
import { formatMoveTypeLabel, positionlessMoveLabel } from '../../utils/moveTypeLabels';

export interface MoveInfoProps {
  move: ReplayMoveRecord | null;
  moveNumber: number;
  notationOptions?: MoveNotationOptions | undefined;
  className?: string;
}

function formatMoveType(moveType: string): string {
  return formatMoveTypeLabel(moveType as MoveType);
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

export function MoveInfo({ move, moveNumber, notationOptions, className = '' }: MoveInfoProps) {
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

  const action = positionlessMoveLabel(move.moveType as MoveType);
  const fromPos = move.move?.from as Position | undefined;
  const toPos = move.move?.to as Position | undefined;

  return (
    <div className={`space-y-1 ${className}`}>
      {/* Move header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="px-1.5 py-0.5 rounded bg-slate-700 text-[10px] font-medium">
            Move {moveNumber}
          </span>
          <span className="text-xs text-slate-200">
            P{move.player}: {action ?? formatMoveType(move.moveType)}
          </span>
        </div>
        {typeof move.thinkTimeMs === 'number' &&
          Number.isFinite(move.thinkTimeMs) &&
          move.thinkTimeMs >= 0 && (
            <span className="text-[10px] text-slate-500">{move.thinkTimeMs}ms</span>
          )}
      </div>

      {/* Position info */}
      {!action && (fromPos || toPos) && (
        <div className="text-[10px] text-slate-400">
          {fromPos && <span>{formatPosition(fromPos, notationOptions)}</span>}
          {fromPos && toPos && <span className="mx-1">→</span>}
          {toPos && <span>{formatPosition(toPos, notationOptions)}</span>}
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
