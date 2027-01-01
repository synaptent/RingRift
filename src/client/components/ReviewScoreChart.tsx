import { useMemo } from 'react';
import { pointsOf, usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import type { GameReview } from '../services/gameReview';
import { isTerminalReplayStatus } from '../utils/replayRead';

function scoreHistory({ moves, stateAt, clockEnding, resignationWinner }: GameReview) {
  if (!stateAt || !moves.length) return null;
  const end = stateAt(moves.length);
  if (!end || !(isTerminalReplayStatus(end.gameStatus) || clockEnding || resignationWinner)) {
    return null;
  }

  // Follow the board colours, not people: a swap must not invent a score change.
  const points = usesMultiplierScoring(end);
  const lines = end.players.map(() => [] as number[]);
  const gains: { step: number; colour: number; amount: number }[] = [];
  let peak = 1;
  for (let step = 0; step <= moves.length; step++) {
    const frame = stateAt(step);
    if (!frame || usesMultiplierScoring(frame) !== points || frame.players.length !== lines.length) {
      return null;
    }
    const scores = points ? pointsOf(frame) : frame.players.map((p) => p.eliminatedRings);
    if (scores.length !== lines.length) return null;
    for (const [i, player] of frame.players.entries()) {
      const colour = player.playerNumber;
      const line = lines[colour - 1];
      const value = scores[i];
      if (!line || line.length !== step || !Number.isSafeInteger(value) || value < 0) return null;
      if (step > 0 && value > line[step - 1]) {
        gains.push({ step, colour, amount: value - line[step - 1] });
      }
      peak = Math.max(peak, value);
      line.push(value);
    }
  }
  const top = gains.sort((a, b) => b.amount - a.amount || a.step - b.step).slice(0, 3);
  const x = (step: number) => (step / moves.length) * 300;
  const paths = lines.map((line) =>
    line.map((value, step) => `${x(step)},${80 - (value / peak) * 80}`).join(' ')
  );
  return { points, lines, paths, top, x };
}

export function ReviewScoreChart({
  review,
  step,
  onSeek,
}: {
  review: GameReview;
  step: number;
  onSeek: (step: number) => void;
}) {
  const data = useMemo(() => scoreHistory(review), [review]);
  if (!data) return null;
  const unit = data.points ? 'Points' : 'Rings eliminated';

  return (
    <details className="rounded-xl bg-raised p-3 text-sm">
      <summary className="cursor-pointer font-semibold">{unit} over time</summary>
      <p className="my-2 text-soft">
        Recorded totals by board colour, not a prediction. The marker follows the replay.
      </p>
      {data.lines.map((line, i) => (
        <div key={i} className="flex items-center gap-2">
          <span className="w-24 shrink-0 tabular-nums">
            Colour {i + 1}: {line[step]}
          </span>
          <svg
            role="img"
            aria-label={`Colour ${i + 1}: ${unit} from ${line[0]} to ${line[line.length - 1]}`}
            viewBox="-3 -3 306 86"
            preserveAspectRatio="none"
            className="h-14 min-w-0 flex-1"
          >
            <polyline points={data.paths[i]} stroke="currentColor" strokeWidth="3" fill="none" />
            <path
              d={`M${data.x(step)} 0v80`}
              stroke="currentColor"
              strokeDasharray="4 2"
              strokeWidth="2"
            />
          </svg>
        </div>
      ))}
      {data.top.length > 0 && (
        <>
          <p className="mt-2">Jump to the biggest gains</p>
          {data.top.map(({ step: at, colour, amount }) => (
            <button
              key={`${at}-${colour}`}
              type="button"
              className="block min-h-11 text-left underline underline-offset-4"
              onClick={(event) => {
                // A tap can leave the scoring position above the viewport. Keep
                // keyboard users with the focused gain instead.
                if (event.detail > 0) {
                  const dialog = event.currentTarget.closest<HTMLElement>('[role="dialog"]');
                  if (dialog) dialog.scrollTop = 0;
                }
                onSeek(at);
              }}
            >
              Step {at} · Colour {colour} +{amount}
            </button>
          ))}
        </>
      )}
    </details>
  );
}
