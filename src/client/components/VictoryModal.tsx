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
import { useRematchFocus } from '../hooks/useRematchFocus';
import { Button } from './ui/Button';
import { StatusBanner } from './ui/StatusBanner';
import type { RematchRequestPayload } from '../../shared/types/websocket';
import { MarkerArt, RingArt, StackArt } from './board/pieces';
import { BOARD_CHOICES } from './BoardPicker';
import type { ColorVisionMode } from '../utils/playerTheme';

const replyText = {
  accept: 'Accepting the rematch…',
  decline: 'Declining the rematch…',
};

/**
 * Status of a pending rematch request.
 */
export interface RematchStatus {
  /** Whether a rematch request is currently pending */
  isPending: boolean;
  /** Local answer awaiting confirmation from the server. */
  reply?: 'accept' | 'decline';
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
  onReturnToLobby: () => void;
  onReview?: GameReviewLoader | undefined;
  /** Final position used to verify the recording, independent of the result summary. */
  reviewPosition?: GameState | undefined;
  /** Called when user requests a rematch (for local/sandbox games) */
  onRematch?: () => void;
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
  const target = (n: number | undefined) =>
    n === undefined ? null : (
      <span className="block text-sm font-normal text-slate-400">{n} wins</span>
    );

  return (
    <table className="w-full text-base">
      <caption className="sr-only">Final scores</caption>
      <thead>
        <tr className="border-b border-slate-600 align-bottom text-slate-300">
          {showPlaces && (
            <th scope="col" className="w-14 py-2 text-left font-medium">
              Place
            </th>
          )}
          <th scope="col" className="py-2 text-left font-medium">
            Player
          </th>
          <th scope="col" className="w-24 py-2 text-right font-medium">
            {showPoints ? 'Points' : 'Rings out'}
            {target(showPoints ? pointsGoal : ringTarget)}
          </th>
          <th scope="col" className="w-24 py-2 text-right font-medium">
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
                <svg viewBox="-18 -18 36 36" className="w-6 shrink-0" aria-hidden="true">
                  <MarkerArt player={stat.player.playerNumber} mode={colorVisionMode} />
                </svg>
                <span className="min-w-0 break-words">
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
  onRematch?: (() => void) | undefined;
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
          ref={trackButton}
          onKeyDown={(event) => {
            if (event.key !== 'Enter' && event.key !== ' ') return;
            if (event.repeat) event.preventDefault();
            else if (event.key === ' ') spaceDown.current = true;
          }}
          onKeyUp={(event) => {
            if (event.key !== ' ') return;
            if (!spaceDown.current) event.preventDefault();
            spaceDown.current = false;
          }}
          type="button"
          size="lg"
          fullWidth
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

  function preventHeldEnter(event: React.KeyboardEvent<HTMLButtonElement>) {
    if (event.key === 'Enter' && event.repeat) event.preventDefault();
  }

  const ask = (
    <Button
      type="button"
      size="lg"
      ref={trackRematch}
      fullWidth
      onKeyDown={preventHeldEnter}
      onClick={onRequestRematch}
    >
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
            onKeyDown={preventHeldEnter}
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
            onKeyDown={preventHeldEnter}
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
  onReturnToLobby,
  onReview,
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
  const weirdStateImpressionLoggedRef = useRef<string | null>(null);
  const { currentTopic, isOpen: isTeachingOpen, showTopic, hideTopic } = useTeachingOverlay();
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
    if (!isOpen) weirdStateImpressionLoggedRef.current = null;
  }, [isOpen, reviewAvailable]);

  // Rules-UX telemetry: emit weird_state_banner_impression for weird-state victories
  // when the VictoryModal first becomes visible for a given result.
  useEffect(() => {
    if (!isOpen) return;

    const effectivePlayersLocal = players ?? [];

    const vm =
      viewModel ??
      toVictoryViewModel(effectiveGameResult, effectivePlayersLocal, gameState, {
        currentUserId,
        isDismissed: false,
        colorVisionMode,
      });

    if (!vm || !vm.isVisible) {
      return;
    }

    const effectiveExplanation = gameEndExplanation ?? null;
    const fallbackWeirdInfo = getWeirdStateReasonForGameResult(effectiveGameResult);

    const reasonCode =
      effectiveExplanation?.weirdStateContext?.primaryReasonCode ??
      effectiveExplanation?.weirdStateContext?.reasonCodes?.[0] ??
      fallbackWeirdInfo?.reasonCode;

    if (!reasonCode) {
      return;
    }

    const rulesContext =
      (effectiveExplanation?.weirdStateContext?.rulesContextTags &&
      effectiveExplanation.weirdStateContext.rulesContextTags.length > 0
        ? effectiveExplanation.weirdStateContext.rulesContextTags[0]
        : undefined) ?? getRulesContextForReason(reasonCode);

    const weirdStateType = getWeirdStateTypeForReason(reasonCode);

    if (
      !isSurfaceableWeirdStateReason(reasonCode) ||
      !isSurfaceableWeirdStateType(weirdStateType)
    ) {
      return;
    }

    let overlaySessionId = overlaySessionIdRef.current;
    if (!overlaySessionId) {
      overlaySessionId = newOverlaySessionId();
      overlaySessionIdRef.current = overlaySessionId;
    }

    if (weirdStateImpressionLoggedRef.current === overlaySessionId) {
      return;
    }

    void logRulesUxEvent({
      type: 'weird_state_banner_impression',
      boardType: vm.gameSummary.boardType,
      numPlayers: vm.gameSummary.playerCount,
      rulesContext,
      source: 'victory_modal',
      weirdStateType,
      reasonCode,
      isRanked,
      isSandbox: isSandbox ?? false,
      overlaySessionId,
    });
    weirdStateImpressionLoggedRef.current = overlaySessionId;
  }, [
    isOpen,
    effectiveGameResult,
    isRanked,
    players,
    gameState,
    viewModel,
    gameEndExplanation,
    currentUserId,
    colorVisionMode,
    isSandbox,
  ]);

  if (!isOpen) return null;

  const effectivePlayers = players ?? [];

  const effectiveViewModel: VictoryViewModel | null =
    viewModel ??
    toVictoryViewModel(effectiveGameResult, effectivePlayers, gameState, {
      currentUserId,
      isDismissed: false,
      colorVisionMode,
    });

  if (!effectiveViewModel || !effectiveViewModel.isVisible) {
    return null;
  }

  if (review && onReview)
    return (
      <GameReviewDialog
        load={review === 'changed' ? null : review.load}
        onBack={backToResult}
        onRetry={openReview}
        nameOf={(seat) =>
          effectiveViewModel.finalStats.find(({ player }) => player.playerNumber === seat)?.player
            .username || `Player ${seat}`
        }
      />
    );

  const effectiveExplanation = gameEndExplanation ?? null;

  // Prefer weird-state reason codes / rules contexts from GameEndExplanation when
  // available; otherwise fall back to GameResult-based mapping.
  const fallbackWeirdInfo = getWeirdStateReasonForGameResult(effectiveGameResult);
  const reasonCode =
    effectiveExplanation?.weirdStateContext?.primaryReasonCode ??
    effectiveExplanation?.weirdStateContext?.reasonCodes?.[0] ??
    fallbackWeirdInfo?.reasonCode;

  const weirdStateInfo = reasonCode
    ? {
        reasonCode,
        rulesContext:
          (effectiveExplanation?.weirdStateContext?.rulesContextTags &&
          effectiveExplanation.weirdStateContext.rulesContextTags.length > 0
            ? effectiveExplanation.weirdStateContext.rulesContextTags[0]
            : undefined) ?? getRulesContextForReason(reasonCode),
        weirdStateType: getWeirdStateTypeForReason(reasonCode),
      }
    : null;

  const surfaceableWeirdStateInfo =
    weirdStateInfo &&
    isSurfaceableWeirdStateReason(weirdStateInfo.reasonCode) &&
    isSurfaceableWeirdStateType(weirdStateInfo.weirdStateType)
      ? weirdStateInfo
      : null;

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
        initialFocusRef={titleRef}
        closeOnBackdropClick={false}
        backdropClassName="bg-black/60"
        className="mx-3 w-full max-w-xl"
      >
        <div
          className="flex max-h-[94dvh] flex-col overflow-hidden rounded-3xl bg-slate-800 text-slate-200 shadow-2xl"
          data-testid="victory-modal"
        >
          <div className="min-h-0 space-y-5 overflow-y-auto px-5 pt-5 pb-4 sm:px-7 sm:pt-7">
            <div className="flex items-center gap-4 sm:gap-6">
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
                  className="font-display text-4xl font-bold break-words text-slate-100 outline-none sm:text-5xl"
                >
                  {title}
                </h1>
                <p id="victory-description" className="text-lg leading-snug">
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

          <div className="space-y-3 border-t border-slate-700 px-5 py-4 sm:px-7">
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
                onRequestRematch={onRequestRematch}
                onAcceptRematch={onAcceptRematch}
                onDeclineRematch={onDeclineRematch}
              />
            )}
            <div className="flex flex-wrap gap-2 *:flex-auto">
              {onReview && (
                <Button
                  type="button"
                  variant="secondary"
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
                onClick={(event) => {
                  onShowBoard?.(event);
                  onClose();
                }}
              >
                See the board
              </Button>
              {onShowBoard && (
                <Button type="button" variant="secondary" onClick={onClose}>
                  Keep reviewing
                </Button>
              )}
              <Button type="button" variant="secondary" onClick={onReturnToLobby}>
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
