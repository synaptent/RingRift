import { useEffect, useMemo, useRef, useState } from 'react';
import type { GameReview, GameReviewLoader } from '../services/gameReview';
import { type BoardState, type Move, type Position } from '../../shared/types/game';
import { formatPosition } from '../../shared/engine/notation';
import { scorePosition } from '../../shared/engine/finalScore';
import { playsOnAfterDeparture } from '../../shared/engine/departures';
import { describeGameResult } from '../utils/gameResultText';
import {
  describeRecordedChoice,
  reviewPath,
  reviewStepHighlights,
  viaCell,
} from '../adapters/decisionHistory';
import { getValidMoves } from '../../shared/engine/orchestration/turnOrchestrator';
import { isStandardOpening, serializeGameNotation } from '../../shared/engine/gameNotation';
import { applySwapSidesIdentitySwap } from '../../shared/engine/swapSidesHelpers';
import { hasJoinedEdges } from '../../shared/engine/standardRules';
import { replayMoveMessage } from '../utils/replayMoveMessage';
import { formatMoveTypeLabel } from '../utils/moveTypeLabels';
import { Dialog, isInTopDialog } from './ui/Dialog';
import { Button } from './ui/Button';
import { ReviewAnalysis } from './ReviewAnalysis';
import { BoardView } from './BoardView';
import { HistoryPlaybackPanel } from './HistoryPlaybackPanel';
import { ReviewScoreChart } from './ReviewScoreChart';
import { turnGain, winningTurnText } from './sandbox/lastTurnScore';

// Allow time for large recordings. A stalled read must still leave a way to retry.
const REVIEW_TIMEOUT_MS = 30_000;

/** One recorded step as a sentence, such as "Ada moved a stack from c4 to e4." */
function describeStep(move: Move, board: BoardState, nameOf: (player: number) => string) {
  const notation = { boardType: board.type, squareRankFromBottom: true };
  const actor = nameOf(move.player);
  const choice = describeRecordedChoice(
    move,
    notation,
    actor === 'You' ? 'second-person' : 'sentence'
  );
  if (choice) return `${actor} ${choice}.`;

  const at = (position: Position) => formatPosition(position, notation);
  const { start, end, crossed } = reviewPath(move, notation);
  const to = end ? at(end) : '';
  const via = viaCell(move, board.edges === 'joined');
  const path = start && to ? ` from ${at(start)}${via ? ' via ' + at(via) : ''} to ${to}` : '';
  const rings = move.placementCount ?? 1;
  const left = move.leaves ? ` and left its ${move.leaves} ring behind` : '';

  const did = (): string => {
    switch (move.type) {
      case 'place_ring':
        return `placed ${rings === 1 ? 'a ring' : `${rings} rings`}${to ? ' on ' + to : ''}`;
      case 'move_stack':
        return `moved a stack${path}${left}`;
      case 'overtaking_capture':
      case 'continue_capture_segment':
        return crossed
          ? `jumped the stack on ${at(crossed)}${path && `, going${path}`}${left}`
          : `jumped a stack${path}${left}`;
      case 'process_line':
        return 'made a line';
      case 'choose_line_option':
        return 'chose what to do with a line';
      case 'choose_territory_option':
        return 'claimed an area';
      case 'swap_sides':
        return 'swapped colours';
      case 'skip_placement':
        return 'chose not to place a ring';
      case 'skip_capture':
        return 'chose not to jump';
      case 'skip_territory_processing':
        return 'chose not to claim an area';
      case 'skip_recovery':
        return 'chose not to slide a marker';
      case 'no_placement_action':
        return 'could not place a ring';
      case 'no_movement_action':
        return 'could not move';
      case 'no_line_action':
        return 'had no line to settle';
      case 'no_territory_action':
        return 'had no area to claim';
      case 'resign':
        return 'left the game';
      case 'timeout':
        return 'ran out of time';
      default:
        return `played: ${formatMoveTypeLabel(move.type)}`;
    }
  };
  return `${actor} ${did()}.`;
}

// Points can post on an automatic step, well after the move that cost the rings.
// Leave the final frame to the result explanation, including clock endings.
function reviewTurnScore(review: GameReview, step: number) {
  if (!review.stateAt || !step || step >= review.moves.length || review.source) return null;
  const move = review.moves[step - 1];
  const after = review.stateAt(step);
  if (
    !move ||
    !after ||
    after.gameStatus !== 'active' ||
    after.players.length !== 2 ||
    after.currentPlayer === move.player ||
    after.moveHistory?.length !== step ||
    after.moveHistory[step - 1]?.type !== move.type
  )
    return null;
  const before = review.stateAt(step - 1);
  return before?.moveHistory ? turnGain(before, after, move.player)?.text : null;
}

/** Give one legal example, not a ranking or a prediction of the outcome. */
function skippedJump(review: GameReview, step: number): string {
  const skipped = review.moves[step - 1];
  if (skipped?.type !== 'skip_capture') return '';
  const before = review.stateAt?.(step - 1);
  if (
    !before ||
    before.gameStatus !== 'active' ||
    before.currentPhase !== 'capture' ||
    before.currentPlayer !== skipped.player ||
    hasJoinedEdges(before.rulesOptions)
  ) {
    return '';
  }

  // A sandbox snapshot can predate its own move record. The last landing
  // determines which stack could jump, so use the recording up to this point.
  const moves = getValidMoves({ ...before, moveHistory: review.moves.slice(0, step - 1) });
  const jump = moves.find((move) => move.type === 'overtaking_capture');
  if (!jump?.from || !jump.captureTarget || !jump.to) return '';
  const at = (pos: Position) =>
    formatPosition(pos, { boardType: before.boardType, squareRankFromBottom: true });
  return `One option was to jump from ${at(jump.from)} over ${at(jump.captureTarget)} to ${at(jump.to)}.`;
}

/** Explain the result at the last step without changing the recorded moves. */
function describeEnding(
  review: GameReview,
  step: number,
  nameOf?: (seat: number) => string
): string {
  if (step !== review.moves.length) return '';
  const before = step === 0 ? ' before the first move' : '';
  const { clockEnding, resignationWinner } = review;
  if (clockEnding) {
    return `Player ${clockEnding.expiredSeat} ran out of time${before}. Player ${clockEnding.winner} won.`;
  }
  if (resignationWinner !== undefined) {
    return `Player ${resignationWinner} won by resignation${before}.`;
  }
  if (review.source) return describeFileResult(review.source);
  const reason = review.localReason;
  if (!reason || reason === 'abandonment') return '';
  const gameState = review.stateAt?.(step);
  if (!gameState || gameState.gameStatus !== 'completed') return '';
  const { winner } = gameState;
  if (reason === 'draw') return winner === undefined ? 'The game ended in a draw.' : '';
  if (winner === undefined) return '';

  // R185 records each departure as a move. The last one describes who
  // left, but only the completed game tells us who stayed and won.
  if (reason === 'timeout' || reason === 'resignation') {
    const departure = reason === 'timeout' ? 'timeout' : 'resign';
    if (!playsOnAfterDeparture(gameState) || review.moves[step - 1]?.type !== departure) return '';
    return `${nameOf?.(winner) ?? `Player ${winner}`} won.`;
  }

  // Use the final seats, even if a swap changed who made the opening moves.
  const players = gameState.players.map(({ playerNumber }) => ({
    playerNumber,
    username: nameOf?.(playerNumber) ?? `Player ${playerNumber}`,
  }));
  const text = describeGameResult({
    result: { winner, reason, finalScore: scorePosition(gameState) },
    players,
    you: players.some((p) => p.playerNumber === winner && p.username === 'You')
      ? winner
      : undefined,
    gameState,
    lpsRoundsRequired: gameState.lpsRoundsRequired ?? gameState.rulesOptions?.lpsRoundsRequired,
  });
  const result = `${text.title}. ${text.reason}`;
  if (!text.decidedBy || !review.stateAt || !step) return result;
  if (gameState.moveHistory?.length !== step) return result;
  const last = review.moves[step - 1];
  const recorded = gameState.moveHistory[step - 1];
  if (recorded?.player !== last.player || recorded.type !== last.type) return result;
  const turn = winningTurnText(gameState, review.stateAt, text.decidedBy);
  return turn ? `${result} ${turn}` : result;
}

// A resignation or timeout may have no corresponding action in the file.
// Attribute the declaration instead of guessing the reason from the last move.
function describeFileResult(source: GameReview['source']): string {
  if (!source) return '';
  const { declaredOutcome, headers } = source;
  const labels: string[] = [];
  if (headers.abandoned) labels.push('The file marks the game as abandoned.');
  if (declaredOutcome === 'draw') labels.push('The file records a draw.');
  else if (declaredOutcome !== undefined)
    labels.push(`The file records a win for Player ${declaredOutcome}.`);
  return labels.join(' ');
}

export function GameReviewDialog({
  load,
  onBack,
  sandboxResult = false,
  onRetry,
  backLabel = 'Back to result',
  offline = false,
  nameOf,
}: {
  /** A corrected result invalidates the old recording until the reader retries. */
  load: GameReviewLoader | null;
  onBack: () => void;
  /** Back can uncover Play again directly under a fingertip. */
  sandboxResult?: boolean;
  /** Let the result screen supply the latest board for this attempt. */
  onRetry?: () => void;
  backLabel?: string;
  offline?: boolean;
  /** Look up a person by their seat at the end of the game. */
  nameOf?: (player: number) => string;
}) {
  const [response, setResponse] = useState<{
    load: GameReviewLoader;
    offline: boolean;
    attempt: number;
    review?: GameReview;
    error?: string;
  } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [step, setStep] = useState(0);
  const pausePlayback = useRef<(() => void) | null>(null);
  function seekFromReview(index: number) {
    // A preferred move can point to the position already on screen.
    pausePlayback.current?.();
    setStep(index);
  }

  const [showExport, setShowExport] = useState(false);
  const [copyFeedback, setCopyFeedback] = useState('');
  const copyAttempt = useRef(0);
  const [downloadFailed, setDownloadFailed] = useState(false);
  const header = useRef<HTMLHeadingElement>(null);
  const position = useRef<HTMLDivElement>(null);

  function revealPosition() {
    const frame = position.current;
    const bar = header.current?.parentElement;
    const dialog = frame?.closest<HTMLElement>('[role="dialog"]');
    if (!frame || !bar || !dialog || !isInTopDialog(frame)) return;

    // At large text sizes the title scrolls away. Leave it above the board.
    const sticky = getComputedStyle(bar).position === 'sticky';
    const top = frame.getBoundingClientRect().top - dialog.getBoundingClientRect().top;
    if (top < (sticky ? bar.offsetHeight : 0)) {
      dialog.scrollTop = sticky ? 0 : dialog.scrollTop + top;
    }
  }

  useEffect(() => {
    if (!load) {
      setResponse(null);
      return;
    }
    let current = true;
    const controller = new AbortController();
    const request = { load, offline, attempt };
    const setError = (error: string) => setResponse({ ...request, error });
    setResponse(null);
    setShowExport(false);
    setCopyFeedback('');
    setDownloadFailed(false);
    setStep(0);
    const timer = window.setTimeout(() => {
      current = false;
      controller.abort();
      setError('Opening the game took too long. Try again.');
    }, REVIEW_TIMEOUT_MS);

    async function checkRecording() {
      try {
        const value = await request.load(controller.signal);
        if (current) setResponse({ ...request, review: value });
      } catch (reason) {
        if (!current) return;
        const message = reason instanceof Error ? reason.message : '';
        setError(
          replayMoveMessage(reason) ??
            (/^(No complete|The recorded |Missing move |Invalid replay )/.test(message)
              ? message
              : offline
                ? 'This saved game cannot be opened. The save itself has not changed.'
                : 'The game did not load. Check your connection and try again.')
        );
      } finally {
        window.clearTimeout(timer);
      }
    }

    void checkRecording();
    return () => {
      current = false;
      copyAttempt.current++;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [load, attempt, offline]);
  // Props can change before the previous effect cleans up. Do not read
  // a board or show an error from a different recording or retry.
  const { review, error } =
    response?.load === load && response.offline === offline && response.attempt === attempt
      ? response
      : {};
  const board = review?.boardAt(step);
  const last = review?.moves[step - 1];
  const swapIndex = useMemo(
    () => review?.moves.findIndex((move) => move.type === 'swap_sides') ?? -1,
    [review]
  );
  function nameAtStep(seat: number) {
    if (!nameOf) return `Player ${seat}`;
    // R180 exchanges people after the chooser acts. The swap itself still
    // belongs to the opening occupant of seat 2.
    return nameOf(step - 1 <= swapIndex ? 3 - seat : seat);
  }
  const decisionHighlights = reviewStepHighlights(last, board?.type, board?.edges === 'joined');
  const alternative = useMemo(() => (review ? skippedJump(review, step) : ''), [review, step]);
  const gain = review && reviewTurnScore(review, step);
  const ending = review ? describeEnding(review, step, nameOf) : '';
  const issue = !load
    ? 'The game result changed. Try again to review the updated game.'
    : error || (review && !board ? 'There is no picture of the board for this move.' : '');

  // A refresh can remove the focused control, as can pressing Try again.
  // Keep a surviving control or a newer dialog in charge of the keyboard.
  useEffect(() => {
    const title = header.current;
    if (
      (!review || issue) &&
      title &&
      document.activeElement === document.body &&
      isInTopDialog(title)
    ) {
      title.focus();
    }
  }, [issue, review]);

  const joinedEdges = hasJoinedEdges(
    (review?.stateAt?.(review.moves.length) ?? review?.stateAt?.(0))?.rulesOptions
  );
  const exportedNotation = useMemo(() => {
    // The notation has no words for joined edges: an import would play a normal board.
    if (!showExport || !review || !board || joinedEdges) return '';
    const finalState = review.stateAt?.(review.moves.length) ?? null;
    const initialState = review.stateAt?.(0) ?? null;
    // Notation starts from the empty board. Lessons and set-up positions do not.
    if (initialState) {
      // With zero actions the only frame is already terminal. Check the
      // opening layout without changing the saved phase or the exported result.
      const endedBeforePlay =
        review.moves.length === 0 &&
        initialState.currentPhase === 'game_over' &&
        initialState.gameStatus === 'completed' &&
        initialState.winner !== undefined &&
        initialState.winner === (review.clockEnding?.winner ?? review.resignationWinner);
      const opening = endedBeforePlay
        ? { ...initialState, currentPhase: 'ring_placement' as const }
        : initialState;
      if (!isStandardOpening(opening)) return '';
    }
    const maxPlayer = review.moves.reduce(
      (max, m) => (Number.isInteger(m.player) ? Math.max(max, m.player) : max),
      2
    );
    const numPlayers = finalState?.players.length ?? Math.max(2, Math.min(4, maxPlayer));
    // RGN names seed the opening seats. Replay will apply the recorded swap again.
    // Keep the result and move numbers in the seats where they occurred.
    const players =
      finalState?.players.length === 2 && swapIndex !== -1
        ? applySwapSidesIdentitySwap(finalState.players)
        : finalState?.players;
    const playerNames: Record<number, string> | undefined = players?.length
      ? Object.fromEntries(
          players.filter((p) => p.username?.trim()).map((p) => [p.playerNumber, p.username.trim()])
        )
      : undefined;
    const rulesOptions = finalState?.rulesOptions ?? initialState?.rulesOptions;
    // An imported file can declare an ending that its moves do not show.
    const { headers, declaredOutcome } = review.source ?? {};
    const winner =
      finalState?.winner ?? (typeof declaredOutcome === 'number' ? declaredOutcome : undefined);
    return serializeGameNotation({
      boardType: board.type,
      numPlayers,
      moves: review.moves,
      ...(rulesOptions && { rulesOptions }),
      ...(winner !== undefined && { winner }),
      ...(declaredOutcome === 'draw' && { result: '1/2-1/2' }),
      ...(headers?.event && { event: headers.event }),
      ...(headers?.date && { date: headers.date }),
      ...(headers?.abandoned
        ? { gameStatus: 'abandoned' as const }
        : finalState && { gameStatus: finalState.gameStatus }),
      ...(playerNames && Object.keys(playerNames).length > 0 && { playerNames }),
    });
  }, [showExport, review, board, swapIndex, joinedEdges]);

  const handleCopyNotation = async () => {
    if (!exportedNotation) return;
    // Permission prompts may resolve after a retry or even a different review.
    const attempt = ++copyAttempt.current;
    setCopyFeedback('');
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(exportedNotation);
        if (attempt === copyAttempt.current) setCopyFeedback('Copied');
        return;
      }
    } catch {
      // Fallback below
    }
    if (attempt === copyAttempt.current) setCopyFeedback('Select & copy below');
  };

  const handleDownloadNotation = () => {
    if (!exportedNotation || !board) return;
    try {
      const blob = new Blob([exportedNotation], { type: 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      try {
        const a = document.createElement('a');
        a.href = url;
        a.download = `ringrift-${board.type}.rgn`;
        a.click();
        setDownloadFailed(false);
      } finally {
        URL.revokeObjectURL(url);
      }
    } catch {
      setDownloadFailed(true);
    }
  };
  return (
    <Dialog
      isOpen
      onClose={onBack}
      initialFocusRef={header}
      labelledBy="review-title"
      onKeyDown={(event) => {
        // A held Enter can repeat a download or close a section just opened.
        if (
          event.key === 'Enter' &&
          event.repeat &&
          event.target instanceof Element &&
          event.target.matches('button, summary')
        ) {
          event.preventDefault();
        }
      }}
      // Use the final height immediately on rotation so Tab scrolls to the right position.
      className="@container group/review mx-2 max-h-[94dvh] w-full max-w-xl overflow-auto rounded-2xl bg-ground text-ink shadow-2xl transition-none"
    >
      {/* Let the browser scroll keyboard focus into view without the header covering it. */}
      <div className="sticky top-0 z-10 flex items-center justify-between gap-2 bg-ground px-4 py-3 group-has-focus-visible/review:static @max-[23rem]:gap-1 @max-[23rem]:px-2 @max-[23rem]:py-1 @max-[19rem]:static @max-[19rem]:flex-col @max-[19rem]:items-stretch">
        <h2
          ref={header}
          id="review-title"
          tabIndex={-1}
          className="text-2xl wrap-anywhere focus:outline-none @max-[23rem]:text-xl"
        >
          Game review
        </h2>
        <div className="flex flex-wrap items-center gap-2 wrap-anywhere @min-[19rem]:flex-nowrap @max-[23rem]:gap-1 @max-[23rem]:[&>button]:px-2">
          {review && board && (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                copyAttempt.current++;
                setShowExport((v) => !v);
                setDownloadFailed(false);
                setCopyFeedback('');
              }}
            >
              {showExport ? 'Hide notation' : 'Export notation'}
            </Button>
          )}
          <Button
            variant="secondary"
            size="sm"
            data-rematch-choice={sandboxResult ? '' : undefined}
            onClick={onBack}
          >
            {backLabel}
          </Button>
        </div>
      </div>
      <div className="grid grid-cols-1 gap-3 px-3 pb-4 @max-[19rem]:px-[8px]">
        {issue ? (
          <div className="space-y-4 p-3">
            <p role="alert">{issue}</p>
            <Button
              onClick={() => {
                onRetry?.();
                setAttempt((n) => n + 1);
              }}
            >
              Try again
            </Button>
          </div>
        ) : !review || !board ? (
          <p role="status" className="p-4">
            Opening the game…
          </p>
        ) : (
          <>
            <div
              className="grid grid-cols-1 gap-3"
              role="presentation"
              onClick={(event) => {
                // Play can bring the board or caption under the player's finger.
                // A second tap here should still pause, even between cells.
                if (event.detail > 0) pausePlayback.current?.();
              }}
            >
              <div
                ref={position}
                className="mx-auto flex justify-center w-full max-w-[min(43dvh,27rem)] overflow-clip"
              >
                <BoardView
                  traceMode="history"
                  boardType={board.type}
                  board={board}
                  squareRankFromBottom
                  showCoordinateLabels
                  showMovementGrid={false}
                  showLineOverlays={false}
                  showTerritoryRegionOverlays={false}
                  {...(decisionHighlights && { decisionHighlights })}
                />
              </div>
              <p
                role="status"
                aria-atomic="true"
                data-testid="review-step"
                className="min-h-12 text-center text-base wrap-anywhere"
              >
                {last && describeStep(last, board, nameAtStep)}
                {alternative && ` ${alternative}`}
                {gain && ` Turn score: ${gain}`}
                {ending
                  ? `${last ? ' ' : ''}${ending}`
                  : !last && 'The board before the first move.'}
              </p>
            </div>
            <HistoryPlaybackPanel
              pauseRef={pausePlayback}
              onPointerJump={revealPosition}
              reviewOnly
              isViewingHistory
              totalMoves={review.moves.length}
              currentMoveIndex={step}
              onMoveIndexChange={setStep}
              onEnterHistoryView={() => {}}
              onExitHistoryView={onBack}
            />
            <ReviewScoreChart review={review} step={step} onSeek={seekFromReview} />
            {showExport && !exportedNotation && (
              <p role="status" className="rounded-xl bg-raised p-3">
                {joinedEdges
                  ? 'This game was played with joined edges, so it cannot be written as notation.'
                  : 'This game started from a set-up position, so it cannot be written as notation.'}
              </p>
            )}
            <ReviewAnalysis review={review} step={step} onSeek={seekFromReview} />
            {showExport && exportedNotation && (
              <section
                aria-label="Export game notation"
                data-testid="review-notation-export"
                className="space-y-2 rounded-xl bg-raised p-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold">Game notation (RGN)</span>
                  <div className="flex flex-wrap items-center gap-2 wrap-anywhere">
                    <Button size="sm" variant="secondary" onClick={() => void handleCopyNotation()}>
                      {copyFeedback === 'Copied' ? 'Copied RGN' : 'Copy RGN'}
                    </Button>
                    <Button size="sm" variant="secondary" onClick={handleDownloadNotation}>
                      Download .rgn
                    </Button>
                  </div>
                </div>
                {downloadFailed && (
                  <p role="alert" className="text-sm text-soft">
                    The download could not start. Try again or copy the notation below.
                  </p>
                )}
                {copyFeedback && copyFeedback !== 'Copied' && (
                  <p
                    role="status"
                    data-testid="review-notation-copy-feedback"
                    className="text-sm text-soft"
                  >
                    {copyFeedback}
                  </p>
                )}
                <textarea
                  readOnly
                  aria-label="Exported RingRift Game Notation"
                  data-testid="review-notation-text"
                  rows={6}
                  value={exportedNotation}
                  className="w-full rounded-lg border border-line bg-ground p-2 font-mono text-xs text-ink"
                />
              </section>
            )}
          </>
        )}
      </div>
    </Dialog>
  );
}
