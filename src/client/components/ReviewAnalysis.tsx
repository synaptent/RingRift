import { useRef, useState } from 'react';
import type { GameReview } from '../services/gameReview';
import { analysisRequest, canReadAnalysis, readAnalysis } from '../services/reviewAnalysis';

export function ReviewAnalysis({
  review,
  step,
  onSeek,
}: {
  review: GameReview;
  step: number;
  onSeek: (step: number) => void;
}) {
  const [result, setResult] = useState<{
    review: GameReview;
    trace?: ReturnType<typeof readAnalysis>;
  }>();
  const read = useRef(0);
  const [downloadError, setDownloadError] = useState<GameReview>();
  if (!canReadAnalysis(review)) return null;
  const current = result?.review === review ? result : undefined;
  const trace = current?.trace;

  function downloadRequest() {
    try {
      const request = analysisRequest(review);
      const blob = new Blob([JSON.stringify(request)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      try {
        const link = document.createElement('a');
        link.href = url;
        link.download = `ringrift-${request.board}-review-request.json`;
        link.click();
        setDownloadError(undefined);
      } finally {
        URL.revokeObjectURL(url);
      }
    } catch {
      setDownloadError(review);
    }
  }

  async function open(file: File) {
    const id = ++read.current;
    setResult(undefined);
    try {
      if (file.size > 1024 * 1024) throw new Error('File too large');
      const text = await file.text();
      if (id === read.current) setResult({ review, trace: readAnalysis(review, text) });
    } catch {
      if (id === read.current) setResult({ review });
    }
  }

  const x = (i: number) => (300 * i) / review.moves.length;
  return (
    <details className="rounded-xl bg-raised p-3 text-sm">
      <summary className="cursor-pointer font-semibold">Import analysis</summary>
      <p className="mt-2 text-soft">
        Need a review? Save the moves without names or times for a RingRift AI service operator.
        Nothing is uploaded.
      </p>
      <button
        type="button"
        className="min-h-11 font-medium underline underline-offset-4"
        onClick={downloadRequest}
      >
        Download analysis request
      </button>
      {downloadError === review && <p role="alert">Could not save this request.</p>}
      <p className="my-2 text-soft">
        Choose the reply JSON, not the request (up to 1 MiB). It stays on this device.
        The file’s source is not verified.
      </p>
      <input
        type="file"
        aria-label="Analysis file"
        accept=".json"
        className="max-w-full"
        onChange={(e) => {
          const file = e.currentTarget.files?.[0];
          e.currentTarget.value = '';
          if (file) void open(file);
        }}
      />
      {current && !trace && (
        <p role="alert">Cannot read this analysis. Check the file and game.</p>
      )}
      {trace && (
        <>
          <p className="mt-3">Imported values: −1 to +1. The last step is the result.</p>
          {[0, 1].map((seat) => (
            <div key={seat} className="flex items-center gap-2">
              <span className="w-28 shrink-0 tabular-nums">
                Player {seat + 1}: {trace.values[step][seat].toFixed(2)}
              </span>
              <svg
                viewBox="-2 -2 304 84"
                role="img"
                aria-label={`Player ${seat + 1} value over time`}
                className="h-16 min-w-0 flex-1"
                preserveAspectRatio="none"
              >
                <path d={`M0 40h300 M${x(step)} 0v80`} stroke="currentColor" strokeDasharray="4 2" />
                <polyline
                  points={trace.values.map((v, i) => `${x(i)},${40 - v[seat] * 40}`).join(' ')}
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="3"
                />
              </svg>
            </div>
          ))}
          <p className="mt-2">
            {trace.choices.length
              ? 'Review the position before each drop. Suggestions are not proven wins.'
              : 'No alternatives in this file.'}
          </p>
          {trace.choices.map((choice) => (
            <button
              key={choice.step}
              type="button"
              className="block min-h-11 text-left underline underline-offset-4"
              onClick={() => onSeek(choice.step - 1)}
            >
              Step {choice.step} · Player {choice.player} −{choice.drop.toPrecision(2)} · Preferred:{' '}
              {choice.token}
            </button>
          ))}
        </>
      )}
    </details>
  );
}
