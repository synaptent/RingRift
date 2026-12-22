import { useEffect, useMemo, useRef, useState } from 'react';
import type { GameReview, GameReviewLoader } from '../services/gameReview';
import type { Move, BoardType } from '../../shared/types/game';
import { formatPosition } from '../../shared/engine/notation';
import { serializeGameNotation, type NotationMode } from '../../shared/engine/gameNotation';
import { formatMoveTypeLabel } from '../utils/moveTypeLabels';
import { Dialog } from './ui/Dialog';
import { Button } from './ui/Button';
import { BoardView } from './BoardView';
import { HistoryPlaybackPanel } from './HistoryPlaybackPanel';

// Allow time for large recordings. A stalled read must still leave a way to retry.
const REVIEW_TIMEOUT_MS = 30_000;

function describeMove(move: Move, boardType: BoardType) {
  const name = formatMoveTypeLabel(move.type);
  const prefix = 'Player ' + move.player + ' · ';
  if (move.type.startsWith('no_')) return prefix + 'No ' + move.type.split('_')[1] + ' action';
  if (move.type.startsWith('skip_') || move.type === 'swap_sides') return prefix + name;
  const notation = { boardType, squareRankFromBottom: true };
  const path = [move.from, move.captureTarget, move.to]
    .filter((p) => !!p)
    .map((p) => formatPosition(p, notation))
    .join(' → ');
  const count =
    move.type === 'place_ring' && (move.placementCount ?? 1) > 1 ? ' × ' + move.placementCount : '';
  return path ? prefix + name + count + ' · ' + path : prefix + name + count;
}

export function GameReviewDialog({
  load,
  onBack,
  backLabel = 'Back to result',
  offline = false,
}: {
  load: GameReviewLoader;
  onBack: () => void;
  backLabel?: string;
  offline?: boolean;
}) {
  const [review, setReview] = useState<GameReview | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [step, setStep] = useState(0);
  const [showExport, setShowExport] = useState(false);
  const [exportMode, setExportMode] = useState<NotationMode>('canonical');
  const [copyFeedback, setCopyFeedback] = useState('');
  const header = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    let current = true;
    const controller = new AbortController();
    setError('');
    setReview(null);
    setStep(0);
    const timer = window.setTimeout(() => {
      current = false;
      controller.abort();
      setError('Checking the recorded game took too long. Please try again.');
    }, REVIEW_TIMEOUT_MS);

    async function checkRecording() {
      try {
        const value = await load(controller.signal);
        if (current) setReview(value);
      } catch (reason) {
        if (!current) return;
        const message = reason instanceof Error ? reason.message : '';
        setError(
          /^(Cannot replay move |No complete|The recorded |Missing move |Invalid replay )/.test(
            message
          )
            ? message
            : offline
              ? 'Could not read this browser save. The original is unchanged.'
              : 'Could not load this game. Check your connection and try again.'
        );
      } finally {
        window.clearTimeout(timer);
      }
    }

    void checkRecording();
    return () => {
      current = false;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [load, attempt, offline]);
  const board = review?.boardAt(step);
  const last = review?.moves[step - 1];
  const issue = error || (review && !board ? 'The board for this step is unavailable.' : '');
  const exportedNotation = useMemo(() => {
    if (!showExport || !review || !board) return '';
    const maxPlayer = review.moves.reduce(
      (max, m) => (Number.isInteger(m.player) ? Math.max(max, m.player) : max),
      2
    );
    return serializeGameNotation(
      {
        boardType: board.type,
        numPlayers: Math.max(2, Math.min(4, maxPlayer)),
        moves: review.moves,
      },
      { mode: exportMode }
    );
  }, [showExport, review, board, exportMode]);

  const handleCopyNotation = async () => {
    if (!exportedNotation) return;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(exportedNotation);
        setCopyFeedback('Copied');
        return;
      }
    } catch {
      // Fallback below
    }
    setCopyFeedback('Select & copy below');
  };

  const handleDownloadNotation = () => {
    if (!exportedNotation || !board) return;
    const blob = new Blob([exportedNotation], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ringrift-${board.type}.rgn`;
    a.click();
    URL.revokeObjectURL(url);
  };
  return (
    <Dialog
      isOpen
      onClose={onBack}
      initialFocusRef={header}
      labelledBy="review-title"
      className="w-full max-w-xl max-h-[94dvh] mx-2 overflow-auto rounded-2xl border border-slate-700 bg-slate-950 text-slate-100 shadow-2xl"
    >
      <div className="sticky top-0 z-10 px-4 py-3 bg-slate-950 flex justify-between items-center gap-2">
        <h2
          ref={header}
          id="review-title"
          tabIndex={-1}
          className="font-semibold text-lg focus:outline-none"
        >
          Game review
        </h2>
        <div className="flex items-center gap-2">
          {review && board && (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                setShowExport((v) => !v);
                setCopyFeedback('');
              }}
            >
              {showExport ? 'Hide notation' : 'Export notation'}
            </Button>
          )}
          <Button variant="secondary" size="sm" onClick={onBack}>
            {backLabel}
          </Button>
        </div>
      </div>
      <div className="px-3 pb-4 space-y-2">
        {issue ? (
          <div className="space-y-4 p-3">
            <p role="alert">{issue}</p>
            <Button onClick={() => setAttempt((n) => n + 1)}>Try again</Button>
          </div>
        ) : !review || !board ? (
          <p role="status" className="p-4">
            Checking the recorded game…
          </p>
        ) : (
          <>
            <div className="mx-auto flex justify-center w-full max-w-[min(48dvh,27rem)] overflow-clip">
              <BoardView
                fitParent
                boardType={board.type}
                board={board}
                squareRankFromBottom
                showCoordinateLabels
                showMovementGrid={false}
                showLineOverlays={false}
                showTerritoryRegionOverlays={false}
              />
            </div>
            <div
              role="status"
              aria-live="polite"
              aria-atomic="true"
              data-testid="review-step"
              className="text-center text-sm text-slate-200"
            >
              {last ? (
                <>
                  <span className="text-slate-400">
                    Step {step} of {review.moves.length} ·{' '}
                  </span>
                  {describeMove(last, board.type)}
                </>
              ) : (
                'Starting position'
              )}
            </div>
            <HistoryPlaybackPanel
              reviewOnly
              isViewingHistory
              totalMoves={review.moves.length}
              currentMoveIndex={step}
              onMoveIndexChange={setStep}
              onEnterHistoryView={() => {}}
              onExitHistoryView={onBack}
            />
            {showExport && exportedNotation && (
              <section
                aria-label="Export game notation"
                data-testid="review-notation-export"
                className="space-y-2 rounded-xl border border-slate-700 bg-slate-900/80 p-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs">
                    <span className="font-semibold text-slate-200">RGN Notation</span>
                    <button
                      type="button"
                      aria-pressed={exportMode === 'canonical'}
                      onClick={() => setExportMode('canonical')}
                      className={`rounded px-2 py-0.5 text-[11px] ${
                        exportMode === 'canonical'
                          ? 'bg-emerald-700 text-white'
                          : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                      }`}
                    >
                      Canonical
                    </button>
                    <button
                      type="button"
                      aria-pressed={exportMode === 'display'}
                      onClick={() => setExportMode('display')}
                      className={`rounded px-2 py-0.5 text-[11px] ${
                        exportMode === 'display'
                          ? 'bg-emerald-700 text-white'
                          : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                      }`}
                    >
                      Compact
                    </button>
                  </div>
                  <div className="flex items-center gap-2">
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={() => void handleCopyNotation()}
                    >
                      {copyFeedback === 'Copied' ? 'Copied RGN' : 'Copy RGN'}
                    </Button>
                    <Button size="sm" variant="secondary" onClick={handleDownloadNotation}>
                      Download .rgn
                    </Button>
                  </div>
                </div>
                <textarea
                  readOnly
                  aria-label="Exported RingRift Game Notation"
                  data-testid="review-notation-text"
                  rows={6}
                  value={exportedNotation}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2 font-mono text-xs text-slate-200"
                />
              </section>
            )}
          </>
        )}
      </div>
    </Dialog>
  );
}
