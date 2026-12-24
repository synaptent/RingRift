import { useEffect, useRef, useState } from 'react';
import type { GameReview, GameReviewLoader } from '../services/gameReview';
import type { BoardDecisionHighlightsViewModel } from '../adapters/gameViewModels';
import {
  positionToString,
  type BoardType,
  type Move,
  type Position,
} from '../../shared/types/game';
import { formatPosition } from '../../shared/engine/notation';
import { formatMoveTypeLabel } from '../utils/moveTypeLabels';
import { Dialog } from './ui/Dialog';
import { Button } from './ui/Button';
import { BoardView } from './BoardView';
import { HistoryPlaybackPanel } from './HistoryPlaybackPanel';

// Allow time for large recordings. A stalled read must still leave a way to retry.
const REVIEW_TIMEOUT_MS = 30_000;

/** One recorded step as a sentence, such as "Ada moved a stack from c4 to e4." */
function describeStep(move: Move, boardType: BoardType, nameOf: (player: number) => string) {
  const at = (position: Position) =>
    formatPosition(position, { boardType, squareRankFromBottom: true });
  const to = move.to ? at(move.to) : '';
  const path = move.from && to ? ` from ${at(move.from)} to ${to}` : '';
  const rings = move.placementCount ?? 1;

  const did = (): string => {
    switch (move.type) {
      case 'place_ring':
        return `placed ${rings === 1 ? 'a ring' : `${rings} rings`} on ${to}`;
      case 'move_stack':
        return `moved a stack${path}`;
      case 'overtaking_capture':
      case 'continue_capture_segment':
        return move.captureTarget
          ? `jumped the stack on ${at(move.captureTarget)}${path && `, going${path}`}`
          : `jumped a stack${path}`;
      case 'recovery_slide':
        return `slid a marker${path}`;
      case 'process_line':
        return 'made a line';
      case 'choose_line_option':
        return 'chose what to do with a line';
      case 'choose_territory_option':
        return 'claimed an area';
      case 'eliminate_rings_from_stack':
        return `gave up rings${to && ` from the stack on ${to}`}`;
      case 'forced_elimination':
        return `was stuck and lost rings${to && ` from the stack on ${to}`}`;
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
  return `${nameOf(move.player)} ${did()}.`;
}

/** Mark where the step happened, so it can be found on a full board. */
function markStep(move: Move | undefined): BoardDecisionHighlightsViewModel | undefined {
  if (!move || move.type.startsWith('no_') || move.type.startsWith('skip_')) return undefined;
  const marks: BoardDecisionHighlightsViewModel['highlights'] = [];
  if (move.from) marks.push({ positionKey: positionToString(move.from), intensity: 'secondary' });
  if (move.to) marks.push({ positionKey: positionToString(move.to), intensity: 'primary' });
  return marks.length ? { choiceKind: 'capture_direction', highlights: marks } : undefined;
}

export function GameReviewDialog({
  load,
  onBack,
  backLabel = 'Back to result',
  offline = false,
  nameOf = (player) => `Player ${player}`,
}: {
  load: GameReviewLoader;
  onBack: () => void;
  backLabel?: string;
  offline?: boolean;
  nameOf?: (player: number) => string;
}) {
  const [review, setReview] = useState<GameReview | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [step, setStep] = useState(0);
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
      setError('Opening the game took too long. Try again.');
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
              ? 'This saved game cannot be opened. The save itself has not changed.'
              : 'The game did not load. Check your connection and try again.'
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
  const issue =
    error || (review && !board ? 'There is no picture of the board for this move.' : '');
  return (
    <Dialog
      isOpen
      onClose={onBack}
      initialFocusRef={header}
      labelledBy="review-title"
      className="mx-2 max-h-[94dvh] w-full max-w-xl overflow-auto rounded-2xl bg-ground text-ink shadow-2xl"
    >
      <div className="sticky top-0 z-10 flex items-center justify-between gap-2 bg-ground px-4 py-3">
        <h2 ref={header} id="review-title" tabIndex={-1} className="text-2xl focus:outline-none">
          Game review
        </h2>
        <Button variant="secondary" size="sm" onClick={onBack}>
          {backLabel}
        </Button>
      </div>
      <div className="grid gap-3 px-3 pb-4">
        {issue ? (
          <div className="space-y-4 p-3">
            <p role="alert">{issue}</p>
            <Button onClick={() => setAttempt((n) => n + 1)}>Try again</Button>
          </div>
        ) : !review || !board ? (
          <p role="status" className="p-4">
            Opening the game…
          </p>
        ) : (
          <>
            <div className="mx-auto flex justify-center w-full max-w-[min(43dvh,27rem)] overflow-clip">
              <BoardView
                boardType={board.type}
                board={board}
                squareRankFromBottom
                showCoordinateLabels
                showMovementGrid={false}
                showLineOverlays={false}
                showTerritoryRegionOverlays={false}
                decisionHighlights={markStep(last)}
              />
            </div>
            <p
              role="status"
              aria-atomic="true"
              data-testid="review-step"
              className="min-h-12 text-center text-base wrap-anywhere"
            >
              {last ? describeStep(last, board.type, nameOf) : 'The board before the first move.'}
            </p>
            <HistoryPlaybackPanel
              reviewOnly
              isViewingHistory
              totalMoves={review.moves.length}
              currentMoveIndex={step}
              onMoveIndexChange={setStep}
              onEnterHistoryView={() => {}}
              onExitHistoryView={onBack}
            />
          </>
        )}
      </div>
    </Dialog>
  );
}
