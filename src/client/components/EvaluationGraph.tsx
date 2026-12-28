import { useMemo } from 'react';
import type { PositionEvaluationPayload } from '../../shared/types/websocket';
import type { Player } from '../../shared/types/game';
import { getPlayerColors } from '../adapters/gameViewModels';
import { useAccessibility } from '../contexts/AccessibilityContext';
import { getPlayerIndicatorPatternClass } from '../utils/playerTheme';
import { pieceColors } from './board/pieceShapes';

export interface EvaluationGraphProps {
  evaluationHistory: PositionEvaluationPayload['data'][];
  players: Player[];
  currentMoveIndex?: number;
  onMoveClick?: (moveIndex: number) => void;
  className?: string;
  /** Height of the graph in pixels */
  height?: number;
}

/**
 * Visual graph showing evaluation history over the course of a game.
 * Displays per-player advantage lines that can be clicked to jump to moves.
 */
export function EvaluationGraph({
  evaluationHistory,
  players,
  currentMoveIndex,
  onMoveClick,
  className = '',
  height = 120,
}: EvaluationGraphProps) {
  const { colorVisionMode } = useAccessibility();
  const { points, minEval, maxEval, playerNumbers } = useMemo(() => {
    if (!evaluationHistory || evaluationHistory.length === 0) {
      return { points: [], minEval: -10, maxEval: 10, playerNumbers: [] };
    }

    // Get all unique player numbers
    const allPlayerNumbers = new Set<number>();
    for (const entry of evaluationHistory) {
      if (!entry?.perPlayer || typeof entry.perPlayer !== 'object') continue;
      for (const pn of Object.keys(entry.perPlayer)) {
        const parsed = Number(pn);
        if (Number.isSafeInteger(parsed) && parsed >= 0 && String(parsed) === pn) {
          allPlayerNumbers.add(parsed);
        }
      }
    }
    const sortedPlayerNumbers = Array.from(allPlayerNumbers).sort((a, b) => a - b);

    // Calculate min/max for scaling
    let min = 0;
    let max = 0;
    for (const entry of evaluationHistory) {
      if (!entry?.perPlayer || typeof entry.perPlayer !== 'object') continue;
      for (const ev of Object.values(entry.perPlayer)) {
        const total = ev?.totalEval;
        if (typeof total !== 'number' || !Number.isFinite(total)) continue;
        if (total < min) min = total;
        if (total > max) max = total;
      }
    }

    // Add padding and ensure symmetric around zero
    const absMax = Math.max(Math.abs(min), Math.abs(max), 5);
    const paddedMax = absMax * 1.2;

    return {
      points: evaluationHistory.filter((entry) => entry && Number.isFinite(entry.moveNumber)),
      minEval: -paddedMax,
      maxEval: paddedMax,
      playerNumbers: sortedPlayerNumbers,
    };
  }, [evaluationHistory]);

  const width = 100; // percentage
  const safeHeight = typeof height === 'number' && Number.isFinite(height) ? height : 120;
  const graphHeight = Math.max(20, safeHeight - 40); // Leave room for labels
  const padding = 4;
  const totalMoves = points.reduce(
    (last, p) => (Number.isFinite(p.moveNumber) ? Math.max(last, p.moveNumber) : last),
    1
  );

  const scaleX = (moveNumber: number) => {
    const safeMove = Number.isFinite(moveNumber) ? moveNumber : 1;
    return padding + ((safeMove - 1) / Math.max(totalMoves - 1, 1)) * (width - 2 * padding);
  };

  const scaleY = (evalValue: number) => {
    const safeEval = Number.isFinite(evalValue) ? evalValue : 0;
    const range = maxEval - minEval || 1;
    const normalized = (safeEval - minEval) / range;
    return graphHeight - normalized * graphHeight;
  };

  // Generate SVG path for each player (called unconditionally before early return)
  const playerPaths = useMemo(() => {
    if (points.length === 0) return [];
    const range = maxEval - minEval || 1;
    const denom = Math.max(totalMoves - 1, 1);

    return playerNumbers
      .map((pn) => {
        const pathPoints = points
          .filter((p) => {
            const ev = p.perPlayer?.[pn];
            return ev != null && typeof ev.totalEval === 'number' && Number.isFinite(ev.totalEval);
          })
          .map((p) => {
            const safeMove =
              typeof p.moveNumber === 'number' && Number.isFinite(p.moveNumber) ? p.moveNumber : 1;
            const x = padding + ((safeMove - 1) / denom) * (width - 2 * padding);
            const val = p.perPlayer?.[pn]?.totalEval ?? 0;
            const y = graphHeight - ((val - minEval) / range) * graphHeight;
            return `${x},${y}`;
          });

        if (pathPoints.length < 2) return null;

        return {
          playerNumber: pn,
          path: `M ${pathPoints.join(' L ')}`,
          color: pieceColors(pn, colorVisionMode).face,
        };
      })
      .filter(Boolean);
  }, [playerNumbers, points, totalMoves, maxEval, minEval, graphHeight, colorVisionMode]);

  if (points.length === 0) {
    return (
      <div
        className={`border border-slate-700 rounded bg-slate-900/70 p-3 ${className}`}
        data-testid="evaluation-graph"
      >
        <h3 className="text-xs font-semibold text-slate-400 mb-2">Evaluation Timeline</h3>
        <div className="text-[11px] text-slate-500">No evaluation data available yet.</div>
      </div>
    );
  }

  // Get player name
  const getPlayerName = (pn: number) => {
    const player = players.find((p) => p.playerNumber === pn);
    return player?.username || `P${pn}`;
  };

  return (
    <div
      className={`border border-slate-700 rounded bg-slate-900/70 p-3 ${className}`}
      data-testid="evaluation-graph"
    >
      <div className="flex items-center justify-between mb-2">
        <h3 className="text-xs font-semibold text-slate-400">Evaluation Timeline</h3>
        <div className="flex items-center gap-3">
          {playerNumbers.map((pn) => {
            const colors = getPlayerColors(pn, colorVisionMode);
            const patternClasses =
              colorVisionMode === 'normal'
                ? ''
                : `${getPlayerIndicatorPatternClass(pn)} text-black/30`;
            return (
              <div key={pn} className="flex items-center gap-1 text-[10px] text-slate-400">
                <span
                  className={`w-2 h-2 rounded-full shadow-[0_0_0_1px_var(--color-rim)] ${colors.ring} ${patternClasses}`}
                  aria-hidden="true"
                />
                <span>{getPlayerName(pn)}</span>
              </div>
            );
          })}
        </div>
      </div>

      <div className="relative" style={{ height: graphHeight }}>
        {/* Zero line */}
        <div
          className="absolute left-0 right-0 border-t border-slate-600 border-dashed"
          style={{ top: `${scaleY(0)}px` }}
        />

        {/* SVG Graph */}
        <svg
          viewBox={`0 0 ${width} ${graphHeight}`}
          preserveAspectRatio="none"
          className="w-full h-full"
          style={{ overflow: 'visible' }}
        >
          {/* Player evaluation lines */}
          {playerPaths.map(
            (pp) =>
              pp && (
                <path
                  key={pp.playerNumber}
                  d={pp.path}
                  fill="none"
                  stroke={pp.color}
                  strokeWidth="1.5"
                  style={{ filter: 'drop-shadow(0 0 1px var(--color-rim))' }}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              )
          )}

          {/* Clickable points */}
          {onMoveClick &&
            points.map((p) => (
              <rect
                key={p.moveNumber}
                x={scaleX(p.moveNumber) - 2}
                y={0}
                width={4}
                height={graphHeight}
                fill="transparent"
                className="cursor-pointer hover:fill-slate-700/30"
                onClick={() => onMoveClick(p.moveNumber)}
              />
            ))}

          {/* Current move indicator */}
          {currentMoveIndex !== undefined && (
            <line
              x1={scaleX(currentMoveIndex + 1)}
              y1={0}
              x2={scaleX(currentMoveIndex + 1)}
              y2={graphHeight}
              stroke="#3b82f6"
              strokeWidth="2"
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>

        {/* Y-axis labels */}
        <div className="absolute left-0 top-0 text-[9px] text-slate-500 -translate-x-1">
          +{maxEval.toFixed(0)}
        </div>
        <div
          className="absolute left-0 text-[9px] text-slate-500 -translate-x-1"
          style={{ top: `${scaleY(0)}px`, transform: 'translateY(-50%)' }}
        >
          0
        </div>
        <div className="absolute left-0 bottom-0 text-[9px] text-slate-500 -translate-x-1">
          {minEval.toFixed(0)}
        </div>
      </div>

      {/* X-axis labels */}
      <div className="flex justify-between mt-1 text-[9px] text-slate-500">
        <span>Move 1</span>
        <span>Move {points[points.length - 1]?.moveNumber || 1}</span>
      </div>
    </div>
  );
}
