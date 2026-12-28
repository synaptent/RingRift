import React from 'react';
import type { PositionEvaluationPayload } from '../../shared/types/websocket';
import type { Player } from '../../shared/types/game';
import { getPlayerColors } from '../adapters/gameViewModels';
import { useAccessibility } from '../contexts/AccessibilityContext';
import { pieceColors } from './board/pieceShapes';

function signedMargin(value: number) {
  const shown = Number(value.toFixed(1));
  return (shown > 0 ? '+' : '') + shown.toFixed(1);
}

// Network snapshots can be incomplete. Use the same valid scores for the
// summary, leader and chart, keeping empty samples in their original time slots.
function readSnapshot(snapshot: PositionEvaluationPayload['data'], players: Player[]) {
  const scores = snapshot?.perPlayer;
  const perPlayer: PositionEvaluationPayload['data']['perPlayer'] = {};
  let dropped = false;
  if (scores && typeof scores === 'object' && !Array.isArray(scores)) {
    for (const [key, score] of Object.entries(scores)) {
      const seat = Number(key);
      if (
        Number.isSafeInteger(seat) &&
        seat > 0 &&
        String(seat) === key &&
        (players.length === 0 || players.some((p) => p.playerNumber === seat)) &&
        Number.isFinite(score?.totalEval)
      ) {
        perPlayer[seat] = score;
      } else {
        dropped = true;
      }
    }
  }
  return { ...snapshot, perPlayer, dropped };
}

export interface EvaluationPanelProps {
  evaluationHistory: PositionEvaluationPayload['data'][];
  players: Player[];
  className?: string;
}

export function EvaluationPanel({
  evaluationHistory: history,
  players,
  className = '',
}: EvaluationPanelProps) {
  const { colorVisionMode } = useAccessibility();
  const evaluationHistory = React.useMemo(
    () => (history ?? []).map((sample) => readSnapshot(sample, players)),
    [history, players]
  );
  const current = evaluationHistory[evaluationHistory.length - 1];
  const latest = current && Object.keys(current.perPlayer).length ? current : null;
  const partial =
    latest && (latest.dropped || players.some((p) => !latest.perPlayer[p.playerNumber]));
  const heading =
    latest &&
    [
      Number.isSafeInteger(latest.moveNumber) && latest.moveNumber >= 0
        ? `Move ${latest.moveNumber}`
        : null,
      typeof latest.engineProfile === 'string' ? latest.engineProfile.trim() : null,
    ]
      .filter(Boolean)
      .join(' • ');

  // Build a simple per-player sparkline over the evaluation history.
  const sparkline = React.useMemo(() => {
    if (evaluationHistory.length === 0) {
      return null;
    }

    // Collect all player numbers that appear in any snapshot.
    const playerNumbers = new Set<number>();
    for (const snapshot of evaluationHistory) {
      for (const key of Object.keys(snapshot.perPlayer)) {
        playerNumbers.add(Number(key));
      }
    }

    if (playerNumbers.size === 0) {
      return null;
    }

    // Determine vertical scale from all totalEval values.
    let maxAbs = 0;
    for (const snapshot of evaluationHistory) {
      for (const pn of playerNumbers) {
        const ev = snapshot.perPlayer[pn];
        if (!ev || !Number.isFinite(ev.totalEval)) continue;
        const abs = Math.abs(ev.totalEval);
        if (abs > maxAbs) {
          maxAbs = abs;
        }
      }
    }

    if (maxAbs === 0) {
      maxAbs = 1;
    }

    const width = 220;
    const height = 60;
    const verticalMargin = 4;
    const midY = height / 2;
    const count = evaluationHistory.length;
    const step = count > 1 ? width / (count - 1) : 0;

    const playerByNumber = new Map<number, Player>();
    for (const p of players) {
      playerByNumber.set(p.playerNumber, p);
    }

    const series = Array.from(playerNumbers)
      .sort((a, b) => a - b)
      .map((playerNumber) => {
        // Do not imply a continuous estimate through a missing sample.
        type Point = { index: number; x: string; y: string };
        const segments: Point[][] = [];
        let points: Point[] = [];
        evaluationHistory.forEach((snapshot, index) => {
          const ev = snapshot.perPlayer[playerNumber];
          if (!ev || !Number.isFinite(ev.totalEval)) {
            points = [];
            return;
          }
          if (points.length === 0) segments.push(points);
          const value = ev.totalEval;
          const normalized = value / maxAbs;
          const x = count > 1 ? index * step : width / 2;
          const y = midY - normalized * (midY - verticalMargin);
          points.push({ index, x: x.toFixed(1), y: y.toFixed(1) });
        });

        if (segments.length === 0) {
          return null;
        }

        const player = playerByNumber.get(playerNumber);
        const label = player?.username || `P${playerNumber}`;

        return {
          playerNumber,
          label,
          stroke: pieceColors(playerNumber, colorVisionMode).face,
          segments,
        };
      })
      .filter((entry) => entry !== null);

    if (series.length === 0) {
      return null;
    }

    return { width, height, series };
  }, [evaluationHistory, players, colorVisionMode]);

  return (
    <div
      className={`border border-slate-700 rounded bg-slate-900/70 p-3 ${className}`}
      data-testid="evaluation-panel"
    >
      <div className="flex items-center justify-between mb-2">
        <h2 className="text-sm font-semibold text-slate-100">AI Evaluation</h2>
        {heading && <span className="text-[11px] text-slate-400">{heading}</span>}
        {!current && <span className="text-[11px] text-slate-500">No evaluation data</span>}
      </div>

      {latest ? (
        <>
          {partial && (
            <p className="text-[11px] text-slate-400">
              Partial evaluation. Some scores are missing or invalid.
            </p>
          )}
          <div className="space-y-1 mb-2">
            {(() => {
              const playerByNumber = new Map<number, Player>();
              for (const p of players) {
                playerByNumber.set(p.playerNumber, p);
              }

              const playerNumbers = Object.keys(latest.perPlayer)
                .map(Number)
                .sort((a, b) => a - b);

              // Label only an unambiguous leader at the precision we display.
              const ranked = playerNumbers
                .map((player) => latest.perPlayer[player]?.totalEval)
                .filter(
                  (value): value is number => typeof value === 'number' && Number.isFinite(value)
                )
                .map((value) => Number(value.toFixed(1)))
                .sort((a, b) => b - a);
              const leader =
                !partial && ranked.length >= 2 && ranked[0] > ranked[1] ? ranked[0] : null;

              return playerNumbers.map((playerNumber) => {
                const ev = latest.perPlayer[playerNumber];
                if (!ev || !Number.isFinite(ev.totalEval)) return null;

                const player = playerByNumber.get(playerNumber);
                const name = player?.username || `P${playerNumber}`;
                const colors = getPlayerColors(playerNumber, colorVisionMode);

                const total = Number(ev.totalEval.toFixed(1));
                const isBest = leader === total;
                const parts: string[] = [];
                if (typeof ev.territoryEval === 'number' && Number.isFinite(ev.territoryEval)) {
                  parts.push('T ' + signedMargin(ev.territoryEval));
                }
                if (typeof ev.ringEval === 'number' && Number.isFinite(ev.ringEval)) {
                  parts.push('R ' + signedMargin(ev.ringEval));
                }
                const totalClass =
                  total > 0 ? 'text-green-300' : total < 0 ? 'text-rose-300' : 'text-slate-200';

                return (
                  <div key={playerNumber} className="flex items-center justify-between text-xs">
                    <div className="flex items-center gap-2">
                      <span
                        className={`inline-block w-2 h-2 rounded-full shadow-[0_0_0_1px_var(--color-rim)] ${colors.ring}`}
                        aria-hidden="true"
                      />
                      <span className="font-medium text-slate-200">
                        {name}
                        {isBest && (
                          <span className="text-[10px] text-emerald-400 ml-1">
                            (highest estimate)
                          </span>
                        )}
                      </span>
                    </div>
                    <div className={`font-mono ${totalClass}`}>
                      {signedMargin(total)}
                      {parts.length > 0 && (
                        <span className="text-[10px] text-slate-400"> ({parts.join(', ')})</span>
                      )}
                    </div>
                  </div>
                );
              });
            })()}
          </div>

          {latest.evaluationScale === 'zero_sum_margin' && (
            <div className="text-[11px] text-slate-400">
              Positive scores are above the player average. Territory (T) and eliminated rings (R)
              are two parts of the estimate. The heuristic also weighs stack control and mobility.
            </div>
          )}

          {sparkline && (
            <div className="mt-3">
              <svg
                width={sparkline.width}
                height={sparkline.height}
                viewBox={`0 0 ${sparkline.width} ${sparkline.height}`}
                className="w-full h-16 text-slate-500"
                aria-hidden="true"
                data-testid="evaluation-sparkline"
              >
                <rect
                  x="0"
                  y="0"
                  width={sparkline.width}
                  height={sparkline.height}
                  className="fill-slate-900/0"
                />
                {/* Zero line */}
                <line
                  x1={0}
                  x2={sparkline.width}
                  y1={sparkline.height / 2}
                  y2={sparkline.height / 2}
                  className="stroke-slate-700"
                  strokeWidth={0.5}
                  strokeDasharray="2 2"
                />
                {sparkline.series.map((s) => (
                  <g key={s.playerNumber} className="opacity-80">
                    {s.segments.map((segment) => {
                      const first = segment[0];
                      return segment.length === 1 ? (
                        <circle key={first.index} cx={first.x} cy={first.y} r={2} fill={s.stroke} />
                      ) : (
                        <polyline
                          key={first.index}
                          fill="none"
                          stroke={s.stroke}
                          strokeWidth={1.5}
                          style={{ filter: 'drop-shadow(0 0 1px var(--color-rim))' }}
                          points={segment.map((p) => `${p.x},${p.y}`).join(' ')}
                        />
                      );
                    })}
                  </g>
                ))}
              </svg>
              <div className="mt-1 flex flex-wrap gap-2 text-[10px] text-slate-400">
                {sparkline.series.map((s) => (
                  <span key={s.playerNumber} className="inline-flex items-center gap-1">
                    <span
                      className="inline-block w-2 h-2 rounded-full"
                      style={{ backgroundColor: s.stroke }}
                    />
                    <span>{s.label}</span>
                  </span>
                ))}
              </div>
            </div>
          )}
        </>
      ) : current ? (
        <div className="text-[11px] text-slate-400">Evaluation unavailable for this move.</div>
      ) : (
        <div className="text-[11px] text-slate-500">
          No evaluation data has been received yet. When analysis is enabled, this panel will show
          per-player advantage for each move.
        </div>
      )}
    </div>
  );
}
