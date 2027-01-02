import clsx from 'clsx';
import { CHALLENGE_PATH, useLinkCopy } from '../hooks/useLinkCopy';
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { GameResult, Player, GameState } from '../../shared/types/game';
import {
  toVictoryViewModel,
  type VictoryViewModel,
  type PlayerFinalStatsViewModel,
} from '../adapters/gameViewModels';
import {
  TeachingOverlay,
  useTeachingOverlay,
  type TeachingTopic,
  type WeirdStateOverlayContext,
} from './TeachingOverlay';
import {
  getWeirdStateReasonForGameResult,
  getRulesContextForReason,
  getWeirdStateTypeForReason,
  getTeachingTopicForReason,
  isSurfaceableWeirdStateReason,
  isSurfaceableWeirdStateType,
} from '../../shared/engine/weirdStateReasons';
import { logRulesUxEvent, newOverlaySessionId } from '../utils/rulesUxTelemetry';
import type { GameEndExplanation } from '../../shared/engine/gameEndExplanation';
import { useAccessibility } from '../contexts/AccessibilityContext';
import { useLook, useStackView } from '../contexts/ThemeContext';
import {
  announcedReviewScore,
  sameReviewPosition,
  type GameReviewLoader,
} from '../services/gameReview';
import { msToDisplaySeconds } from '../utils/countdown';
import { GameReviewDialog } from './GameReviewDialog';
import { Dialog } from './ui/Dialog';
import { preventRepeatedChoice } from '../hooks/useChoiceRevision';
import { useRematchFocus } from '../hooks/useRematchFocus';
import { Button } from './ui/Button';
import { StatusBanner } from './ui/StatusBanner';
import type { RematchRequestPayload } from '../../shared/types/websocket';
import { MarkerArt, RingArt, StackArt } from './board/pieces';
import { BOARD_CHOICES } from './BoardPicker';
import type { ColorVisionMode } from '../utils/playerTheme';

const replyText = {
  accept: 'Accepting the rematch…',
  waiting: 'You accepted. Waiting for the other players…',
  decline: 'Declining the rematch…',
};

/**
 * Status of a pending rematch request.
 */
export interface RematchStatus {
  /** Whether a rematch request is currently pending */
  isPending: boolean;
  /** Local reply in flight or a recorded vote awaiting the other players. */
  reply?: keyof typeof replyText;
  /** ID of the pending rematch request */
  requestId?: string;
  /** Identity of the player who made the offer. */
  requesterId?: string;
  /** Username of the player who requested the rematch */
  requesterUsername?: string;
  /** Whether the current user initiated the request */
  isRequester?: boolean;
  /** Expiration timestamp (ISO-8601) */
  expiresAt?: string;
  /** Current status */
  status?: 'requesting' | 'unconfirmed' | 'pending' | 'accepted' | 'declined' | 'expired';
}

/**
 * State of sharing a finished game as a replay. Shared games stay out of AI training.
 */
export interface TrainingSubmissionState {
  /** Whether this game can be shared */
  isAvailable: boolean;
  /** Whether submission is in progress */
  isSubmitting: boolean;
  /** Whether submission was successful */
  wasSubmitted: boolean;
  /** Error message if submission failed */
  error?: string | null;
  /** Informational note when submission is intentionally unavailable */
  availabilityNote?: string | null;
}

export interface VictoryModalSessionRecord {
  wins: number;
  losses: number;
}

export type VictoryModalAiAverageThinkTimeByPlayer = Record<number, number>;

interface VictoryModalProps {
  isOpen: boolean;
  gameResult?: GameResult | null;
  players?: Player[];
  gameState?: GameState;
  /**
   * Optional pre-transformed view model. When provided, this is used as the
   * primary source of truth; legacy props (gameResult/players/gameState) are
   * only used as a fallback to construct a VictoryViewModel.
   */
  viewModel?: VictoryViewModel | null;
  /**
   * Optional canonical GameEndExplanation derived from the shared engine view.
   * This is currently advisory; VictoryModal still derives its copy from
   * GameResult, but callers may progressively migrate rules-UX and teaching
   * behaviour to rely on this explanation structure.
   */
  gameEndExplanation?: GameEndExplanation | null;
  onClose: () => void;
  /** Restore the final position before closing via See the board. Escape keeps the current view. */
  onShowBoard?: React.MouseEventHandler<HTMLButtonElement> | undefined;
  canKeepReviewing?: boolean;
  onReturnToLobby: () => void;
  onReview?: GameReviewLoader | undefined;
  /** Only supplied for a failed guest recording of this game. */
  onRetryGuestSave?: (() => void) | undefined;
  /** Final position used to verify the recording, independent of the result summary. */
  reviewPosition?: GameState | undefined;
  /** Called when user requests a rematch (for local/sandbox games) */
  onRematch?: React.MouseEventHandler<HTMLButtonElement>;
  /** Present while a sandbox rematch is checking opponent availability. */
  onCancelRematchCheck?: (() => void) | undefined;
  /** Called when user requests a rematch in backend games */
  onRequestRematch?: () => void;
  /** Open a new multiplayer game without sending a second rematch request. */
  availableRematch?: { gameId: string; open: () => void };
  /** Called when user accepts a rematch request */
  onAcceptRematch?: (requestId: string) => void;
  /** Called when user declines a rematch request */
  onDeclineRematch?: (requestId: string) => void;
  /** Current rematch status for backend games */
  rematchStatus?: RematchStatus;
  currentUserId?: string;
  /**
   * Optional flag indicating that this VictoryModal is being shown from a
   * sandbox / local game context. Used for low-cardinality rules-UX telemetry
   * labels (is_sandbox).
   */
  isSandbox?: boolean;
  /**
   * Called when user wants to share their winning game as a replay.
   * Only shown when human wins against AI in sandbox mode.
   * Despite the name, human games stay out of AI training.
   */
  onSubmitForTraining?: () => Promise<void>;
  /**
   * Current state of sharing the replay (managed by parent component).
   */
  trainingSubmission?: TrainingSubmissionState;
  /** Optional total wall-clock duration for sandbox games, in milliseconds. */
  gameDurationMs?: number | null;
  /** Optional average AI think time summary for sandbox games, keyed by player number. */
  aiAverageThinkTimeMsByPlayer?: VictoryModalAiAverageThinkTimeByPlayer;
  /** Optional session win/loss record for sandbox games. */
  sessionRecord?: VictoryModalSessionRecord | null;
}

/** The winner's rings. For a win on this screen they drop into place, one by one. */
function WinnersStack({
  rings,
  drop,
  mode,
}: {
  rings: readonly number[];
  drop: boolean;
  mode: ColorVisionMode;
}) {
  const look = useLook();
  const fromAbove = useStackView() === 'above';
  if (look !== 'tabletop' || fromAbove) {
    const box = fromAbove ? '-50 -50 100 100' : '-53 -55 106 106';
    return (
      <svg viewBox={box} className="w-24 shrink-0 sm:w-28" aria-hidden="true">
        <g className={drop ? 'result-ring-drop' : undefined}>
          <StackArt rings={rings} mode={mode} showHeight={false} />
        </g>
      </svg>
    );
  }
  return (
    <svg viewBox="-48 -42 96 96" className="w-24 shrink-0 sm:w-28" aria-hidden="true">
      <ellipse cx={4} cy={35} rx={40} ry={9} fill="#000" opacity={0.22} />
      {[...rings].reverse().map((player, i) => (
        <g
          key={i}
          className={drop ? 'result-ring-drop' : undefined}
          style={drop ? { animationDelay: `${i * 140}ms` } : undefined}
        >
          <RingArt y={18 - i * 19} player={player} mode={mode} />
        </g>
      ))}
    </svg>
  );
}

const PLACE_NAMES = ['', '1st', '2nd', '3rd', '4th'];

/** The two scores that can win a game, one row per player, with the places when there are any. */
function FinalScores({
  stats,
  decidedBy,
  ringTarget,
  pointsGoal,
  showPoints,
  territoryTarget,
}: {
  stats: PlayerFinalStatsViewModel[];
  decidedBy: VictoryViewModel['decidedBy'];
  ringTarget: number | undefined;
  /** Set under the optional scoring rules: the column then shows points. */
  pointsGoal: number | undefined;
  showPoints: boolean;
  territoryTarget: number | undefined;
}) {
  const { colorVisionMode } = useAccessibility();
  if (stats.length === 0) return null;
  const rows = [...stats].sort((a, b) =>
    a.place !== undefined && b.place !== undefined
      ? a.place - b.place
      : Number(b.isWinner) - Number(a.isWinner)
  );
  const showPlaces = stats.length > 0 && stats.every((stat) => stat.place !== undefined);
  const number = (deciding: boolean) =>
    `py-2 text-right font-display text-xl tabular-nums ${
      deciding ? 'font-bold text-slate-100' : 'text-slate-300'
    }`;
  // At large text sizes, let the columns share the space. A one-pixel
  // width combined with wrapping anywhere would put one digit per line.
  const scoreHeader =
    'w-24 py-2 pl-2 text-right font-medium @max-[24rem]:w-px @max-[18rem]:pl-1 @max-[12rem]:w-auto @max-[12rem]:text-balance';
  const target = (n: number | undefined) =>
    n === undefined ? null : (
      <span className="block text-sm font-normal text-slate-400 @max-[18rem]:text-xs">
        {n} wins
      </span>
    );

  return (
    <table className="w-full text-base @max-[18rem]:text-sm @max-[12rem]:text-xs @max-[12rem]:[overflow-wrap:anywhere]">
      <caption className="sr-only">Final scores</caption>
      <thead>
        <tr className="border-b border-slate-600 align-bottom text-slate-300">
          {showPlaces && (
            <th scope="col" className="w-14 py-2 text-left font-medium @max-[12rem]:w-auto">
              Place
            </th>
          )}
          <th scope="col" className="py-2 text-left font-medium">
            Player
          </th>
          <th scope="col" className={scoreHeader}>
            {showPoints ? 'Points' : 'Rings out'}
            {target(showPoints ? pointsGoal : ringTarget)}
          </th>
          <th
            scope="col"
            className={clsx(scoreHeader, !showPlaces && '@max-[12rem]:[overflow-wrap:normal]')}
          >
            Territory
            {target(territoryTarget)}
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((stat) => (
          <tr key={stat.player.playerNumber} className="border-b border-slate-700 last:border-0">
            {showPlaces && <td className="py-2 text-slate-300">{PLACE_NAMES[stat.place ?? 0]}</td>}
            <th scope="row" className="py-2 text-left font-medium text-slate-100">
              <span className="flex items-center gap-2">
                <svg
                  viewBox="-18 -18 36 36"
                  className="w-6 shrink-0 @max-[18rem]:hidden"
                  aria-hidden="true"
                >
                  <MarkerArt player={stat.player.playerNumber} mode={colorVisionMode} />
                </svg>
                <span className="min-w-0 [overflow-wrap:anywhere]">
                  {stat.player.username || `Player ${stat.player.playerNumber}`}
                  {stat.isWinner && <span className="sr-only"> (winner)</span>}
                  {showPlaces && stat.placeNote && (
                    <span className="block text-sm font-normal text-slate-400">
                      {stat.placeNote}
                    </span>
                  )}
                </span>
              </span>
            </th>
            <td
              className={number(stat.isWinner && (decidedBy === 'rings' || decidedBy === 'points'))}
            >
              {showPoints
                ? (stat.player.points ?? <span className="text-sm">Unavailable</span>)
                : stat.ringsEliminated}
            </td>
            <td className={number(stat.isWinner && decidedBy === 'territory')}>
              {stat.territorySpaces}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function formatSummaryDuration(durationMs: number): string {
  const totalSeconds = Math.max(0, Math.round(durationMs / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;

  if (hours > 0) {
    return `${hours} h ${minutes} min`;
  }
  if (minutes > 0) {
    return `${minutes} min ${seconds} s`;
  }
  return `${seconds} s`;
}

function formatThinkTime(durationMs: number): string {
  return durationMs < 100 ? 'under 0.1 s' : `${(durationMs / 1000).toFixed(1)} s`;
}

/** Everything that is nice to know but decided nothing. */
function GameFacts({
  summary,
  stats,
  gameDurationMs,
  aiAverageThinkTimeMsByPlayer,
  sessionRecord,
}: {
  summary: VictoryViewModel['gameSummary'];
  stats: PlayerFinalStatsViewModel[];
  gameDurationMs?: number | null;
  aiAverageThinkTimeMsByPlayer: VictoryModalProps['aiAverageThinkTimeMsByPlayer'];
  sessionRecord?: VictoryModalSessionRecord | null;
}) {
  const board =
    BOARD_CHOICES.find(({ value }) => value === summary.boardType)?.name ?? summary.boardType;
  const facts: [string, string][] = [
    ['Board', board],
    ['Turns', String(summary.totalTurns)],
  ];
  if (summary.isRated) facts.push(['Rated', 'Yes']);
  if (gameDurationMs !== null && gameDurationMs !== undefined) {
    facts.push(['Length', formatSummaryDuration(gameDurationMs)]);
  }
  for (const { player } of stats) {
    const average = aiAverageThinkTimeMsByPlayer?.[player.playerNumber];
    if (average === undefined || !Number.isFinite(average)) continue;
    const label =
      player.username === 'Computer'
        ? 'Computer’s average think'
        : `${player.username || `Player ${player.playerNumber}`}, average think`;
    facts.push([label, formatThinkTime(average)]);
  }
  if (sessionRecord) {
    facts.push(['Your games so far', `${sessionRecord.wins} won, ${sessionRecord.losses} lost`]);
  }

  return (
    <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1">
      {facts.map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-slate-300">{label}</dt>
          <dd className="text-right font-medium text-slate-100">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Seconds left until a deadline. */
function useCountdown(deadline: number): number {
  const [tick, refresh] = useReducer((value: number) => value + 1, 0);
  const seconds = msToDisplaySeconds(deadline - Date.now()) ?? 0;

  useEffect(() => {
    if (!seconds) return;
    // Align updates with the offer deadline, including a partial last second.
    const nextChange = deadline - (seconds - 1) * 1000;
    // A tick also reschedules an early callback that did not change the displayed second.
    const timer = setTimeout(refresh, Math.max(0, nextChange - Date.now()));
    return () => clearTimeout(timer);
  }, [deadline, seconds, tick]);

  return seconds;
}

/** Leave the board visible until the player chooses to review the invitation. */
export function RematchNotice({
  offer,
  reply,
  onReview,
  buttonRef,
}: {
  offer: RematchRequestPayload;
  reply?: RematchStatus['reply'] | null;
  onReview: () => void;
  buttonRef?: React.RefCallback<HTMLButtonElement>;
}) {
  const deadline = Date.parse(offer.expiresAt);
  const seconds = useCountdown(deadline);
  // Removing the focused button sends keyboard users back to the start
  // of the page. Keep it inert until they move on.
  const [focused, setFocused] = useState(false);
  if (!seconds && !focused) return null;

  return (
    <StatusBanner
      actions={
        <Button
          ref={buttonRef}
          type="button"
          size="sm"
          className="min-h-11 aria-disabled:cursor-not-allowed"
          aria-disabled={!seconds}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onClick={() => {
            if (seconds && Date.now() < deadline) onReview();
          }}
        >
          {seconds ? (
            <>
              Review rematch
              <span aria-hidden="true" className="ml-2 tabular-nums">
                {seconds}s
              </span>
            </>
          ) : (
            'Invitation expired'
          )}
        </Button>
      }
    >
      <span className="break-words">
        {reply && seconds
          ? replyText[reply]
          : `${offer.requesterUsername || 'Your opponent'} invited you to a rematch.`}
      </span>
    </StatusBanner>
  );
}

function RematchSection({
  trackRematch,
  rematchStatus,
  onCancelRematchCheck,
  onRematch,
  onRequestRematch,
  onAcceptRematch,
  onDeclineRematch,
}: {
  trackRematch: React.RefCallback<HTMLElement>;
  rematchStatus?: RematchStatus | undefined;
  onRematch?: React.MouseEventHandler<HTMLButtonElement> | undefined;
  onCancelRematchCheck?: (() => void) | undefined;
  onRequestRematch?: (() => void) | undefined;
  onAcceptRematch?: ((requestId: string) => void) | undefined;
  onDeclineRematch?: ((requestId: string) => void) | undefined;
}) {
  const deadline = Date.parse(rematchStatus?.expiresAt ?? '');
  const countdown = useCountdown(deadline);

  // A press on Stop must never become Play again when the check finishes.
  // Replace the button on an action change, transferring only its keyboard focus.
  const restoreFocus = useRef(false);
  const spaceDown = useRef(false);
  const trackButton = useCallback((button: HTMLButtonElement | null) => {
    if (!button) return;
    if (restoreFocus.current) button.focus();
    return () => {
      restoreFocus.current = document.activeElement === button;
      spaceDown.current = false;
    };
  }, []);

  if (onRematch && !onRequestRematch) {
    return (
      <div className="space-y-2">
        {onCancelRematchCheck && <p role="status">Checking the computer players…</p>}
        <Button
          key={onCancelRematchCheck ? 'stop' : 'play'}
          data-rematch-choice=""
          ref={trackButton}
          onKeyDown={(event) => {
            if (event.key === ' ' && !event.repeat) spaceDown.current = true;
          }}
          onKeyUp={(event) => {
            if (event.key !== ' ') return;
            if (!spaceDown.current) event.preventDefault();
            spaceDown.current = false;
          }}
          type="button"
          size="lg"
          fullWidth
          className="max-sm:px-2!"
          onClick={onCancelRematchCheck ?? onRematch}
        >
          {onCancelRematchCheck ? 'Stop' : 'Play again'}
        </Button>
      </div>
    );
  }

  // A room can still have a live invitation even if it cannot create a new one.
  if (
    !onRequestRematch &&
    !(rematchStatus?.isPending && rematchStatus.requestId && countdown > 0)
  ) {
    return null;
  }

  if (rematchStatus?.status === 'requesting') {
    return <p role="status">Requesting a rematch…</p>;
  }

  const ask = (
    <Button type="button" size="lg" ref={trackRematch} fullWidth onClick={onRequestRematch}>
      Ask for a rematch
    </Button>
  );

  if (rematchStatus?.status === 'accepted') {
    return <p role="status">Rematch on. Joining the new game…</p>;
  }

  if (rematchStatus?.status === 'declined') {
    return <p role="status">The rematch was declined.</p>;
  }

  const unconfirmed = rematchStatus?.status === 'unconfirmed';
  if (
    unconfirmed ||
    rematchStatus?.status === 'expired' ||
    (rematchStatus?.isPending && countdown <= 0)
  ) {
    return (
      <div className="space-y-2">
        <p role="status">
          {unconfirmed
            ? 'No confirmation from the server. You can try again.'
            : 'The rematch offer ran out.'}
        </p>
        {ask}
      </div>
    );
  }

  // An offer from another player
  if (rematchStatus?.isPending && !rematchStatus.isRequester && rematchStatus.requestId) {
    if (rematchStatus.reply) {
      return <p role="status">{replyText[rematchStatus.reply]}</p>;
    }
    const requestId = rematchStatus.requestId;
    // A press must only answer the invitation it began on. Keep the same
    // controls for countdown ticks and deadline updates from the same player.
    const answerKey = JSON.stringify([
      requestId,
      rematchStatus.requesterId,
      rematchStatus.requesterUsername,
    ]);
    return (
      <div className="space-y-2">
        <p role="status">{rematchStatus.requesterUsername || 'Your opponent'} wants a rematch.</p>
        <div key={answerKey} ref={trackRematch} className="grid grid-cols-2 gap-3">
          <Button
            type="button"
            size="lg"
            onClick={() => {
              if (Date.now() < deadline) onAcceptRematch?.(requestId);
            }}
          >
            Accept
          </Button>
          <Button
            type="button"
            size="lg"
            variant="secondary"
            onClick={() => {
              if (Date.now() < deadline) onDeclineRematch?.(requestId);
            }}
          >
            Decline
          </Button>
        </div>
        <p className="text-sm text-slate-400">{countdown} s left to answer</p>
      </div>
    );
  }

  if (rematchStatus?.isPending && rematchStatus.isRequester) {
    return (
      <div>
        <p role="status">Rematch offered. Waiting for an answer…</p>
        <p className="text-sm text-slate-400">{countdown} s left</p>
      </div>
    );
  }

  return ask;
}

/** A player's own win against the computer can be saved for others to replay. */
function ShareReplay({
  onSubmit,
  state,
}: {
  onSubmit: () => Promise<void>;
  state: TrainingSubmissionState;
}) {
  if (state.wasSubmitted) {
    return (
      <p role="status">
        Replay saved.{' '}
        {state.availabilityNote ?? 'Others can replay it. It stays out of AI training.'}
      </p>
    );
  }

  if (!state.error && !state.isAvailable) {
    return <p>{state.availabilityNote}</p>;
  }

  return (
    <div className="space-y-2">
      {state.error ? (
        <p role="alert">The replay was not saved. {state.error}</p>
      ) : (
        <p>Save the moves and result so others can replay them. They stay out of AI training.</p>
      )}
      <Button
        type="button"
        size="sm"
        variant="secondary"
        onClick={onSubmit}
        disabled={state.isSubmitting}
      >
        {state.isSubmitting ? 'Saving…' : state.error ? 'Try again' : 'Save the replay'}
      </Button>
    </div>
  );
}

const SITE_URL = 'https://ringrift.ai';

function ShareGame() {
  const { copy, copied, manualLink } = useLinkCopy(CHALLENGE_PATH, {
    share: { title: 'Play RingRift', text: 'Try a game of RingRift against the computer.' },
  });
  const text = 'I just played RingRift, a strategy board game with rings.';
  const link = 'font-bold underline underline-offset-4';

  return (
    <div className="space-y-2">
      <p>Tell a friend. The link opens a game against the computer, with no account needed.</p>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <Button type="button" size="sm" variant="secondary" onClick={copy}>
          {copied ? 'Link copied' : 'Share a link'}
        </Button>
        <a
          className={link}
          target="_blank"
          rel="noopener noreferrer"
          href={`https://x.com/intent/tweet?text=${encodeURIComponent(text)}&url=${encodeURIComponent(SITE_URL)}`}
        >
          Post on X
        </a>
        <a
          className={link}
          target="_blank"
          rel="noopener noreferrer"
          href={`https://www.reddit.com/submit?title=${encodeURIComponent(text)}&url=${encodeURIComponent(SITE_URL)}`}
        >
          Post on Reddit
        </a>
      </div>
      {manualLink && (
        <label role="status" className="block">
          Select and copy this link
          <input
            className="mt-1 w-full min-w-0 rounded-lg border border-slate-500 bg-slate-900 p-2"
            value={manualLink}
            readOnly
            onFocus={(event) => event.currentTarget.select()}
          />
        </label>
      )}
    </div>
  );
}

/** Who won, why, the final scores, and what to do next. */
export function VictoryModal({
  isOpen,
  gameResult,
  players,
  gameState,
  viewModel,
  gameEndExplanation,
  onClose,
  onShowBoard,
  canKeepReviewing,
  onReturnToLobby,
  onReview,
  onRetryGuestSave,
  reviewPosition,
  availableRematch,
  onRematch,
  onCancelRematchCheck,
  onRequestRematch,
  onAcceptRematch,
  onDeclineRematch,
  rematchStatus,
  currentUserId,
  isSandbox,
  onSubmitForTraining,
  trainingSubmission,
  gameDurationMs = null,
  aiAverageThinkTimeMsByPlayer,
  sessionRecord = null,
}: VictoryModalProps) {
  // Hosts normally supply a model alone. Teaching and display must use the
  // same ending and match context, including when raw props are absent.
  const effectiveGameResult = gameResult ?? viewModel?.ending?.result ?? null;
  const isRanked = gameState?.isRated ?? viewModel?.gameSummary.isRated ?? false;
  const overlaySessionIdRef = useRef<string | null>(null);
  const loggedLessonRef = useRef<string | undefined>(undefined);
  const { colorVisionMode, effectiveReducedMotion } = useAccessibility();

  // Repeated room snapshots should leave the reader at the same move.
  // A different winner or ending invalidates the original recording, even
  // if another update later restores that result. Only retry on a click.
  const [review, setReview] = useState<
    | {
        load: GameReviewLoader;
        position: GameState | undefined;
        winner: number | undefined;
        reason: GameResult['reason'] | undefined;
        score: string | undefined;
      }
    | 'changed'
    | null
  >(null);
  const reviewWinner = gameResult ? gameResult.winner : viewModel?.winner?.playerNumber;
  const reviewReason = effectiveGameResult?.reason;
  // Hosted scores can change without a new board. Compare complete counters
  // in seat order so that a duplicate announcement preserves the scrubber.
  const reviewScore =
    reviewPosition &&
    JSON.stringify(
      announcedReviewScore(effectiveGameResult?.finalScore, reviewPosition.players.length)
    );
  const positionChanged = useMemo(
    () =>
      review &&
      review !== 'changed' &&
      !sameReviewPosition(review.position, reviewPosition, review.reason),
    [review, reviewPosition]
  );
  if (
    review &&
    review !== 'changed' &&
    (review.winner !== reviewWinner ||
      review.reason !== reviewReason ||
      review.score !== reviewScore ||
      positionChanged)
  ) {
    setReview('changed');
  }
  const openReview = () => {
    if (onReview)
      setReview({
        load: onReview,
        position: reviewPosition,
        winner: reviewWinner,
        reason: reviewReason,
        score: reviewScore,
      });
  };
  const backToResult = useCallback(() => setReview(null), []);
  const { titleRef, trackRematch } = useRematchFocus();

  // Losing the recording or result closes the review. If it returns after a
  // resync, wait for another click instead of reopening the previous snapshot.
  const reviewAvailable = !!onReview && (viewModel?.isVisible ?? !!gameResult);
  useEffect(() => {
    if (!isOpen || !reviewAvailable) setReview(null);
  }, [isOpen, reviewAvailable]);

  const effectiveViewModel: VictoryViewModel | null = !isOpen
    ? null
    : (viewModel ??
      toVictoryViewModel(effectiveGameResult, players ?? [], gameState, {
        currentUserId,
        isDismissed: false,
        colorVisionMode,
      }));

  const context = gameEndExplanation?.weirdStateContext;
  const reasonCode =
    context?.primaryReasonCode ??
    context?.reasonCodes?.[0] ??
    getWeirdStateReasonForGameResult(effectiveGameResult)?.reasonCode;
  const weirdStateType = reasonCode && getWeirdStateTypeForReason(reasonCode);
  const rulesContext =
    reasonCode && (context?.rulesContextTags?.[0] ?? getRulesContextForReason(reasonCode));
  const surfaceableWeirdStateInfo =
    reasonCode &&
    weirdStateType &&
    rulesContext &&
    isSurfaceableWeirdStateReason(reasonCode) &&
    isSurfaceableWeirdStateType(weirdStateType)
      ? { reasonCode, rulesContext, weirdStateType }
      : null;

  // Stable across repeated snapshots. Even two endings with the same
  // teaching topic (stalemate and last player standing) are distinct results.
  const summary = effectiveViewModel?.gameSummary;
  const lessonKey =
    effectiveViewModel?.isVisible && surfaceableWeirdStateInfo
      ? JSON.stringify([
          gameState?.id ?? reviewPosition?.id,
          reviewWinner,
          reviewReason,
          reasonCode,
          rulesContext,
          summary?.boardType,
          summary?.playerCount,
          isRanked,
          !!isSandbox,
        ])
      : undefined;
  const {
    currentTopic,
    isOpen: isTeachingOpen,
    showTopic,
    hideTopic,
  } = useTeachingOverlay(review && onReview ? undefined : lessonKey);

  // Attribute the banner and the requested details to the same result.
  useEffect(() => {
    if (loggedLessonRef.current === lessonKey) return;
    loggedLessonRef.current = lessonKey;
    if (!lessonKey || !summary || !reasonCode || !weirdStateType || !rulesContext) {
      overlaySessionIdRef.current = null;
      return;
    }
    const overlaySessionId = newOverlaySessionId();
    overlaySessionIdRef.current = overlaySessionId;
    void logRulesUxEvent({
      type: 'weird_state_banner_impression',
      boardType: summary.boardType,
      numPlayers: summary.playerCount,
      rulesContext,
      source: 'victory_modal',
      weirdStateType,
      reasonCode,
      isRanked,
      isSandbox: isSandbox ?? false,
      overlaySessionId,
    });
  }, [lessonKey, summary, rulesContext, reasonCode, weirdStateType, isRanked, isSandbox]);

  if (!effectiveViewModel || !effectiveViewModel.isVisible) {
    return null;
  }

  if (review && onReview)
    return (
      <GameReviewDialog
        load={review === 'changed' ? null : review.load}
        onBack={backToResult}
        sandboxResult={!!isSandbox}
        onRetry={openReview}
        nameOf={(seat) =>
          effectiveViewModel.finalStats.find(({ player }) => player.playerNumber === seat)?.player
            .username || `Player ${seat}`
        }
      />
    );

  let weirdStateTeachingTopic: TeachingTopic | null = null;
  if (surfaceableWeirdStateInfo) {
    const teachingId = getTeachingTopicForReason(surfaceableWeirdStateInfo.reasonCode);
    switch (teachingId) {
      case 'teaching.active_no_moves':
        weirdStateTeachingTopic = 'active_no_moves';
        break;
      case 'teaching.forced_elimination':
        weirdStateTeachingTopic = 'forced_elimination';
        break;
      case 'teaching.line_bonus':
        weirdStateTeachingTopic = 'line_bonus';
        break;
      case 'teaching.territory':
        weirdStateTeachingTopic = 'territory';
        break;
      case 'teaching.victory_stalemate':
        weirdStateTeachingTopic = 'victory_stalemate';
        break;
      default:
        weirdStateTeachingTopic = null;
        break;
    }
  }

  const {
    title,
    description,
    decidedBy,
    finalStats,
    winner,
    gameSummary,
    userWon,
    isDraw,
    ending,
  } = effectiveViewModel;

  const teachingWeirdStateContext: WeirdStateOverlayContext | null =
    surfaceableWeirdStateInfo &&
    overlaySessionIdRef.current &&
    surfaceableWeirdStateInfo.rulesContext
      ? {
          reasonCode: surfaceableWeirdStateInfo.reasonCode,
          rulesContext: surfaceableWeirdStateInfo.rulesContext,
          weirdStateType: surfaceableWeirdStateInfo.weirdStateType,
          boardType: gameSummary.boardType,
          numPlayers: gameSummary.playerCount,
          isRanked,
          isSandbox: isSandbox ?? false,
          overlaySessionId: overlaySessionIdRef.current,
        }
      : null;

  const handleWeirdStateHelpClick = () => {
    if (
      !surfaceableWeirdStateInfo ||
      !weirdStateTeachingTopic ||
      !surfaceableWeirdStateInfo.rulesContext
    ) {
      return;
    }

    showTopic(weirdStateTeachingTopic);

    let overlaySessionId = overlaySessionIdRef.current;
    if (!overlaySessionId) {
      overlaySessionId = newOverlaySessionId();
      overlaySessionIdRef.current = overlaySessionId;
    }

    void logRulesUxEvent({
      type: 'weird_state_details_open',
      boardType: gameSummary.boardType,
      numPlayers: gameSummary.playerCount,
      rulesContext: surfaceableWeirdStateInfo.rulesContext,
      source: 'victory_modal',
      weirdStateType: surfaceableWeirdStateInfo.weirdStateType,
      reasonCode: surfaceableWeirdStateInfo.reasonCode,
      isRanked,
      isSandbox: isSandbox ?? false,
      overlaySessionId,
      topic: weirdStateTeachingTopic,
    });
  };

  const stack = winner
    ? Array<number>(3).fill(winner.playerNumber)
    : isDraw
      ? finalStats.map(({ player }) => player.playerNumber).slice(0, 3)
      : [];
  const showShareReplay =
    onSubmitForTraining &&
    trainingSubmission &&
    (trainingSubmission.isAvailable ||
      trainingSubmission.wasSubmitted ||
      !!trainingSubmission.error ||
      !!trainingSubmission.availabilityNote);

  return (
    <>
      <Dialog
        isOpen={isOpen}
        onClose={onClose}
        labelledBy="victory-title"
        describedBy="victory-description"
        onKeyDown={(event) => {
          // Tab can carry a held Space or Enter onto a rematch or replay sharing button.
          if (event.target instanceof HTMLButtonElement) preventRepeatedChoice(event);
        }}
        initialFocusRef={titleRef}
        closeOnBackdropClick={false}
        backdropClassName="bg-black/60"
        className="mx-[min(0.75rem,12px)] w-full min-w-0 max-w-xl"
      >
        <div
          className={clsx(
            'flex max-h-[94dvh] flex-col overflow-hidden rounded-3xl bg-slate-800 text-slate-200 shadow-2xl',
            isSandbox &&
              onRematch &&
              onReview &&
              !onCancelRematchCheck &&
              'sandbox-result-with-review'
          )}
          data-testid="victory-modal"
        >
          <div className="@container min-h-0 space-y-5 overflow-y-auto p-[12px] min-[22rem]:px-[20px] lg:px-7 lg:pt-7 lg:pb-4">
            {/* Keep the reason above the rematch controls when enlarged text
                leaves no room for the decorative stack. */}
            <div className="flex items-center gap-3 sm:gap-5 [&>svg]:max-w-[20%] @max-[17rem]:[&>svg]:hidden">
              {stack.length > 0 && (
                <WinnersStack
                  rings={stack}
                  drop={userWon && !effectiveReducedMotion}
                  mode={colorVisionMode}
                />
              )}
              <div className="min-w-0 space-y-1">
                <h1
                  id="victory-title"
                  ref={titleRef}
                  tabIndex={-1}
                  className="font-display text-2xl font-bold break-words text-slate-100 outline-none min-[22rem]:text-3xl lg:text-5xl @max-[17rem]:text-xl/none"
                >
                  {title}
                </h1>
                <p
                  id="victory-description"
                  className="text-lg leading-snug [overflow-wrap:anywhere] @max-[17rem]:text-base/tight"
                >
                  {description}
                </p>
                {surfaceableWeirdStateInfo && weirdStateTeachingTopic && (
                  <button
                    type="button"
                    onClick={handleWeirdStateHelpClick}
                    className="min-h-9 font-bold underline underline-offset-4"
                  >
                    What happened?
                  </button>
                )}
              </div>
            </div>

            {isSandbox && onRetryGuestSave && (
              <div className="space-y-2">
                <p role="alert">This game was not saved on this device.</p>
                <Button
                  type="button"
                  variant="secondary"
                  ref={trackRematch}
                  data-rematch-choice=""
                  onClick={onRetryGuestSave}
                >
                  Try saving this game again
                </Button>
              </div>
            )}

            <FinalScores
              stats={finalStats}
              decidedBy={decidedBy}
              ringTarget={gameState?.victoryThreshold ?? ending?.ringThreshold}
              pointsGoal={ending?.pointsGoal}
              showPoints={ending?.showPoints ?? ending?.pointsGoal !== undefined}
              territoryTarget={gameState?.territoryVictoryMinimum ?? ending?.territoryMinimum}
            />

            <details className="group">
              <summary className="min-h-9 cursor-pointer py-1 font-display font-bold hover:underline">
                More about this game
              </summary>
              <div className="space-y-5 pt-2">
                <GameFacts
                  summary={gameSummary}
                  stats={finalStats}
                  gameDurationMs={gameDurationMs}
                  aiAverageThinkTimeMsByPlayer={aiAverageThinkTimeMsByPlayer}
                  sessionRecord={sessionRecord}
                />
                {showShareReplay && (
                  <ShareReplay onSubmit={onSubmitForTraining} state={trainingSubmission} />
                )}
                <ShareGame />
              </div>
            </details>
          </div>

          {/* Wrapped actions must leave room to read why the game ended. */}
          <div className="result-actions max-h-[54dvh] shrink-0 space-y-2 overflow-y-auto border-t border-slate-700 px-3 py-2 min-[22rem]:px-5 lg:space-y-3 lg:px-7 lg:py-4">
            {availableRematch && (
              <Button
                key={availableRematch.gameId}
                ref={trackRematch}
                type="button"
                size="lg"
                onClick={availableRematch.open}
              >
                {rematchStatus?.isPending ? 'Open previous rematch' : 'Open rematch'}
              </Button>
            )}
            {(onRematch ||
              onRequestRematch ||
              (rematchStatus?.isPending && onAcceptRematch && onDeclineRematch)) && (
              <RematchSection
                trackRematch={trackRematch}
                rematchStatus={rematchStatus}
                onRematch={onRematch}
                onCancelRematchCheck={onCancelRematchCheck}
                onRequestRematch={availableRematch ? undefined : onRequestRematch}
                onAcceptRematch={onAcceptRematch}
                onDeclineRematch={onDeclineRematch}
              />
            )}
            <div className="flex flex-wrap gap-2 *:flex-[1_0_7rem] *:px-2">
              {onReview && (
                <Button
                  type="button"
                  variant="secondary"
                  data-rematch-choice={isSandbox ? '' : undefined}
                  onClick={() => {
                    onCancelRematchCheck?.();
                    openReview();
                  }}
                >
                  Review game
                </Button>
              )}
              <Button
                type="button"
                variant="secondary"
                data-rematch-choice={isSandbox ? '' : undefined}
                onClick={(event) => {
                  onShowBoard?.(event);
                  onClose();
                }}
              >
                See the board
              </Button>
              {canKeepReviewing && (
                <Button type="button" variant="secondary" onClick={onClose}>
                  Keep reviewing
                </Button>
              )}
              <Button
                type="button"
                variant="secondary"
                data-rematch-choice={isSandbox ? '' : undefined}
                onClick={onReturnToLobby}
              >
                {isSandbox ? 'Change the game' : 'Back to lobby'}
              </Button>
            </div>
          </div>
        </div>
      </Dialog>

      {currentTopic && (
        <TeachingOverlay
          topic={currentTopic}
          isOpen={isTeachingOpen}
          onClose={hideTopic}
          position="center"
          weirdStateOverlayContext={teachingWeirdStateContext}
        />
      )}
    </>
  );
}
