import {
  type KeyboardEvent,
  type MouseEvent,
  useState,
  useCallback,
  useId,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useRef,
} from 'react';
import { z } from 'zod';
import {
  checkReviewRounds,
  reviewOpening,
  reviewRounds,
  isTerminalReplayStatus,
  readWithDeadline,
  replayReadMessage,
} from '../utils/replayRead';
import { replayScoreLabel } from '../utils/scoreEnding';
import { gameApi, type GameHistoryResponse, type GameHistoryMove } from '../services/api';
import { Badge } from './ui/Badge';
import { captureFocusReturn } from './ui/Dialog';
import { normalizeLegacyMoveType } from '../../shared/engine/legacy/legacyMoveTypes';
import { readStoredMove } from '../../shared/replay/storedMove';
import {
  describeRecordedPayment,
  recordedRingCost,
  recordedMoveCell,
  recordedArea,
  recordedLineCells,
  viaCell,
  reviewStepHighlights,
  type PaymentMove,
} from '../adapters/decisionHistory';
import { formatVictoryReason } from '../adapters/gameViewModels';
import { BoardView } from './BoardView';
import { MoveHistory } from './MoveHistory';
import { HistoryPlaybackPanel } from './HistoryPlaybackPanel';
import { recordsDepartures } from '../../shared/engine/departures';
import { ZodMoveSchema, ZodMoveTypeSchema } from '../../shared/engine/contracts/validators';
import {
  reviewBoardError,
  reviewPlayerError,
  reviewScoreError,
  reviewClock,
  reviewActionRevision,
  checkReviewActions,
  reconstructReviewPosition,
} from '../services/gameReview';
import { adaptHistoryToGameRecord } from '../services/ReplayService';
import type { GameRecord } from '../../shared/types/gameRecord';
import {
  type BoardType,
  type GameResult,
  type GameState,
  type Move,
} from '../../shared/types/game';
import { formatMoveTypeLabel, positionlessMoveLabel } from '../utils/moveTypeLabels';

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

export interface GameHistoryPanelProps {
  /** Game ID to fetch history for */
  gameId: string;
  viewerId?: string | undefined;
  /** Use the same cell names as the live board when known. */
  boardType?: BoardType | undefined;
  /** Changes when a live move or the game result changes. */
  historyRevision?: string;
  /** Compare hosted replays with the latest room, including the seat whose clock expired. */
  roomState?: GameState;
  roomScore?: GameResult['finalScore'] | undefined;
  /** An announcement may correct the last board without replacing it. */
  roomReason?: NonNullable<GameHistoryResponse['result']>['reason'] | undefined;
  /** The final seat, null for a winnerless result, undefined when unknown. */
  roomWinner?: number | null | undefined;
  /** Whether the panel is initially collapsed */
  defaultCollapsed?: boolean;
  /** Optional class name for additional styling */
  className?: string;
  /** Called when an error occurs while fetching history */
  onError?: (error: Error) => void;
}

// ═══════════════════════════════════════════════════════════════════════════
// Helper Functions
// ═══════════════════════════════════════════════════════════════════════════

// The history endpoint also uses draw for older game_completed results.
// A tiebreak winner still needs to match independently of this label.
function endingCategory(reason: string) {
  return reason === 'game_completed' ? 'draw' : reason;
}

// A held Enter must not start another read or toggle the replacement control.
function preventHeldEnter(event: KeyboardEvent<HTMLButtonElement>) {
  if (event.key === 'Enter' && event.repeat) event.preventDefault();
}

// The clock can be corrected without changing a single move. Check the
// room against the final frame even while the user is viewing an earlier one.
function matchesRoomClock(
  room: GameState,
  final: Pick<GameState, 'winner' | 'currentPlayer'>,
  announcedWinner?: number | null
): boolean {
  if (room.gameStatus !== 'completed' && room.gameStatus !== 'finished') return false;
  try {
    // As in BackendGameHost's review, the announcement can correct the
    // winner without replacing the final board or shifting the clock.
    if (announcedWinner === null) return false;
    const game = announcedWinner === undefined ? room : { ...room, winner: announcedWinner };
    reviewClock(game, final.winner, final.currentPlayer);
    return true;
  } catch {
    return false;
  }
}

function readReplayPosition(replayRecord: GameRecord, index: number, roomMoves?: readonly Move[]) {
  const finalTimeout = index === replayRecord.moves.length && replayRecord.outcome === 'timeout';
  try {
    const state = reconstructReviewPosition(replayRecord, index, roomMoves);
    if (finalTimeout) reviewClock(state, replayRecord.winner);
    return { state };
  } catch (error) {
    return {
      error,
      message:
        error instanceof Error && error.message.startsWith('Cannot replay move')
          ? error.message
          : finalTimeout
            ? 'Could not verify the timeout against the last position.'
            : 'Failed to reconstruct game state for replay.',
    };
  }
}

/**
 * Format a move type for display
 */
function formatMoveType(moveType: string): string {
  return formatMoveTypeLabel(moveType as Move['type']);
}

// Check only the fields the panel renders. Keep the original payload for
// strict replay, including legacy fields and actions unknown to this client.
const displayPosition = z
  .object({
    x: z.number().int(),
    y: z.number().int(),
    z: z.number().int().nullish(),
  })
  .nullish();
const displayHistory = z.object({
  totalMoves: z.number().int().nonnegative(),
  moves: z.array(
    z.object({
      moveNumber: z.number().int().positive(),
      playerId: z.string(),
      playerName: z.string(),
      moveType: z
        .string()
        .min(1)
        .refine((type) => typeof formatMoveType(type) === 'string'),
      moveData: z.object({ from: displayPosition, to: displayPosition }),
      timestamp: z.string(),
      autoResolved: z
        .object({
          reason: z.string(),
          choiceKind: z.string().nullish(),
          choiceType: z.string().nullish(),
        })
        .nullish(),
    })
  ),
  result: z
    .object({
      reason: z.string(),
      winner: z.number().int().min(1).max(4).nullish(),
    })
    .nullish(),
});

/**
 * Format timestamp for display
 */
function formatTimestamp(timestamp: string): string {
  const date = new Date(timestamp);
  if (!Number.isFinite(date.getTime())) {
    return '—';
  }
  return date.toLocaleTimeString(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function cellName(value: unknown, boardType: BoardType | undefined): string | undefined {
  const parsed = displayPosition.safeParse(value);
  if (!parsed.success || !parsed.data) return undefined;
  const { x, y, z } = parsed.data;
  if (!boardType) return z == null ? `(${x},${y})` : `(${x},${y},${z})`;

  const pos = z == null ? { x, y } : { x, y, z };
  return recordedMoveCell(pos, { boardType, squareRankFromBottom: true }) || undefined;
}

function getPositionDescription(
  moveData: GameHistoryMove['moveData'],
  type: string,
  boardType: BoardType | undefined,
  joined: boolean
): string {
  const from = cellName(moveData.from, boardType);
  const to = cellName(moveData.to, boardType);
  if (boardType && type === 'eliminate_rings_from_stack') return to ? `at ${to}` : '';
  const jump = type === 'overtaking_capture' || type === 'continue_capture_segment';
  if (boardType && from && to && (jump || type === 'move_stack')) {
    const jumped = jump && cellName(moveData.captureTarget, boardType);
    const over = jumped && jumped !== from && jumped !== to ? ` over ${jumped}` : '';
    const via = joined && boardType === 'square8' && viaCell({ ...moveData, type }, joined);
    const middle = via ? ' via ' + cellName(via, boardType) : over;
    const route = `from ${from}${middle} to ${to}`;
    const { leaves } = moveData;
    return from !== to && (leaves === 'top' || leaves === 'bottom')
      ? `${route} · Left the ${leaves} ring behind`
      : route;
  }
  return [from && `from ${from}`, to && `to ${to}`].filter(Boolean).join(boardType ? ' ' : ' → ');
}

function describeAction(
  type: string,
  data: GameHistoryMove['moveData'],
  boardType?: BoardType
): string {
  const count = data.placementCount;
  if (type === 'place_ring' && (count === 2 || count === 3)) return `Place ${count} rings`;
  if (type !== 'eliminate_rings_from_stack') return formatMoveType(type);
  const payment = readPayment(type, data);
  const amount = payment && recordedRingCost(payment, boardType ? { boardType } : undefined);
  return amount ? `Remove ${amount} ${amount === 1 ? 'ring' : 'rings'}` : 'Remove rings';
}

// ═══════════════════════════════════════════════════════════════════════════
// Sub-Components
// ═══════════════════════════════════════════════════════════════════════════

function Chevron({ open }: { open: boolean }) {
  return (
    <svg
      viewBox="0 0 20 20"
      className={`h-4 w-4 shrink-0 transition-transform ${open ? 'rotate-90' : ''}`}
      fill="none"
      stroke="currentColor"
      strokeWidth="2.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="m7 4 6 6-6 6" />
    </svg>
  );
}

// The list can open before strict replay. Check only the payment fields
// here and keep the original payload intact for details and playback.
const paymentFields = ZodMoveSchema.pick({
  type: true,
  from: true,
  to: true,
  recoveryMode: true,
  recoveryOption: true,
  extractionStacks: true,
  eliminatedRings: true,
  eliminationFromStack: true,
  eliminationContext: true,
}).extend({ player: z.number().int().min(1).max(4) });

function legacySelection(type: string) {
  return type === 'choose_line_reward' || type === 'process_territory_region'
    ? normalizeLegacyMoveType(type)
    : undefined;
}

function roomChoice(type: string, move: GameHistoryMove, boardType?: GameState['boardType']) {
  const alias = legacySelection(type);
  const choice = alias ?? type;
  if (
    choice === 'process_line' ||
    choice === 'choose_line_option' ||
    choice === 'choose_territory_option'
  ) {
    const label = formatMoveType(type);
    if (!boardType) return label;
    // Decode nested cells on a display copy only. Keep the legacy tag and
    // original payload for the detail view and strict replay validation.
    if (alias && 'type' in move.moveData && move.moveData.type !== type) return label;
    try {
      const row = alias ? { ...move, moveData: { ...move.moveData, type: alias } } : move;
      const record = readStoredMove(row, move.moveNumber, 4);
      const options = { boardType, squareRankFromBottom: true };
      const suffix = alias ? ' (legacy)' : '';
      if (choice === 'choose_territory_option') {
        const area = recordedArea(record, options, 'compact');
        return area ? area + suffix : label;
      }
      const cells = recordedLineCells(record, options);
      return cells ? 'Line ' + cells + suffix : label;
    } catch {
      return label;
    }
  }
  if (!boardType || (type !== 'forced_elimination' && type !== 'recovery_slide')) return null;
  const payment = readPayment(type, move.moveData);
  return payment
    ? describeRecordedPayment(payment, { boardType, squareRankFromBottom: true }, 'compact')
    : null;
}

function readPayment(type: string, data: GameHistoryMove['moveData']): PaymentMove | null {
  // Python records can have null optional fields and z: null on square boards.
  const fields = Object.fromEntries(Object.entries(data).filter(([, value]) => value != null));
  const source = fields.eliminationFromStack;
  if (source && typeof source === 'object' && 'position' in source) {
    fields.eliminationFromStack = { ...source, position: paymentCell(source.position) };
  }
  // A bad or missing line should not hide a confirmed payment.
  const cells = fields.collapsePositions;
  const line =
    type === 'recovery_slide' && Array.isArray(cells)
      ? ZodMoveSchema.shape.collapsePositions.safeParse(cells.map(paymentCell))
      : undefined;
  const parsed = paymentFields.safeParse({
    ...fields,
    type,
    from: paymentCell(fields.from),
    to: paymentCell(fields.to),
  });
  if (!parsed.success) return null;
  // The schema allows explicit undefined on optional fields, unlike Move.
  return { ...parsed.data, ...(line?.success && { collapsePositions: line.data }) } as PaymentMove;
}

function paymentCell(pos: unknown) {
  if (pos && typeof pos === 'object' && 'z' in pos && pos.z === null) {
    const { z: _z, ...xy } = pos;
    return xy;
  }
  return pos;
}

interface MoveItemProps {
  joined: boolean;
  move: GameHistoryMove;
  playerName: string;
  boardType: BoardType | undefined;
}

function MoveItem({ playerName, move, boardType, joined }: MoveItemProps) {
  const [expanded, setExpanded] = useState(false);

  // As in readStoredMove, older imports may group several actions under one row type.
  const stored = move.moveData.type;
  const moveType =
    typeof stored === 'string' &&
    stored !== move.moveType &&
    (legacySelection(stored) || ZodMoveTypeSchema.safeParse(stored).success)
      ? stored
      : move.moveType;
  const action = positionlessMoveLabel(moveType as Move['type']);
  const choice = roomChoice(moveType, move, boardType);
  const positionDesc =
    action || choice ? '' : getPositionDescription(move.moveData, moveType, boardType, joined);
  const hasDetails =
    Object.keys(move.moveData).length > 0 &&
    Object.keys(move.moveData).some((k) => !['id', 'type', 'player', 'from', 'to'].includes(k));

  const isAutoResolved = !!move.autoResolved;
  let autoResolvedText: string | null = null;
  let autoResolvedAriaLabel: string | null = null;

  if (isAutoResolved && move.autoResolved) {
    const reason = move.autoResolved.reason;

    const baseLabel =
      reason === 'timeout'
        ? 'Chosen by the game: time ran out'
        : reason === 'disconnected'
          ? 'Chosen by the game: connection lost'
          : 'Chosen by the game';
    autoResolvedText = baseLabel;

    const detailParts: string[] = [];
    if (move.autoResolved.choiceKind) {
      detailParts.push(String(move.autoResolved.choiceKind));
    }
    if (move.autoResolved.choiceType) {
      detailParts.push(String(move.autoResolved.choiceType));
    }

    if (detailParts.length > 0) {
      autoResolvedAriaLabel = `${baseLabel} (${detailParts.join(' ')})`;
    } else {
      autoResolvedAriaLabel = baseLabel;
    }
  }

  return (
    <div className="border-b border-line/50 last:border-b-0">
      <div
        className={`flex min-h-11 flex-wrap items-center gap-x-3 px-3 py-1.5 ${hasDetails ? 'cursor-pointer hover:bg-raised' : ''}`}
        onClick={() => hasDetails && setExpanded((prev) => !prev)}
        role={hasDetails ? 'button' : undefined}
        aria-expanded={hasDetails ? expanded : undefined}
        tabIndex={hasDetails ? 0 : undefined}
        onKeyDown={(e) => {
          if (hasDetails && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            if (!e.repeat) setExpanded((prev) => !prev);
          }
        }}
      >
        {/* Move Number */}
        <span className="w-7 text-right text-soft tabular-nums">{move.moveNumber}.</span>

        {/* Player */}
        <span className="max-w-32 truncate font-bold" title={playerName}>
          {playerName}
        </span>

        {/* Move Type + Auto-resolve badge (if present) */}
        <div className="flex min-w-0 flex-auto flex-wrap items-center gap-2">
          <span className={choice ? 'min-w-0 whitespace-normal break-words' : 'truncate'}>
            {choice ?? action ?? describeAction(moveType, move.moveData, boardType)}
          </span>
          {autoResolvedText && (
            <Badge
              variant="warning"
              className="shrink-0"
              data-testid="auto-resolved-badge"
              aria-label={autoResolvedAriaLabel ?? autoResolvedText}
            >
              {autoResolvedText}
            </Badge>
          )}
        </div>

        {/* Position (if available) */}
        {positionDesc && <span className="text-sm text-soft">{positionDesc}</span>}

        {/* Timestamp */}
        <span className="text-sm text-soft tabular-nums">{formatTimestamp(move.timestamp)}</span>

        {/* Expand indicator */}
        {hasDetails && <Chevron open={expanded} />}
      </div>

      {/* Expanded details */}
      {expanded && hasDetails && (
        <div className="bg-raised px-3 py-2 text-sm">
          {action && (move.moveData.from != null || move.moveData.to != null) && (
            <p className="mb-1">Stored coordinates are placeholders for this action.</p>
          )}
          <pre className="overflow-x-auto whitespace-pre-wrap text-soft">
            {JSON.stringify(move.moveData, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// Main Component
// ═══════════════════════════════════════════════════════════════════════════

/**
 * GameHistoryPanel Component
 *
 * A collapsible panel that displays the complete move history for a game.
 * Fetches data from the API and displays moves in a scrollable list with
 * expandable details for each move.
 *
 * @example
 * ```tsx
 * <GameHistoryPanel
 *   gameId="abc123"
 *   defaultCollapsed={false}
 *   onError={(err) => console.error('Failed to load history:', err)}
 * />
 * ```
 */
export function GameHistoryPanel({
  gameId,
  viewerId,
  boardType,
  historyRevision: revision,
  roomState,
  roomScore,
  roomReason,
  roomWinner,
  defaultCollapsed = false,
  className = '',
  onError,
}: GameHistoryPanelProps) {
  const [collapsed, setCollapsed] = useState(defaultCollapsed);
  const [loading, setLoading] = useState(false);
  const roomStatus = roomState?.gameStatus;
  const roomMoves = roomState?.moveHistory;
  const roomBoard = roomState?.boardType;
  const roomPlayerCount = roomState?.players.length;
  const roomRounds = roomState && reviewRounds(roomState);
  const opening = roomState && reviewOpening(roomState.boardType, roomState.rulesOptions);
  const requiresDeparture = roomState && recordsDepartures(roomState);
  const terminalRoom = roomStatus !== undefined && isTerminalReplayStatus(roomStatus);
  // As in loadOnlineReview, only a final board with a supplied timeline
  // can disprove a saved count. An announcement may precede that board.
  const finalMoves = terminalRoom && roomMoves?.length ? roomMoves : undefined;
  const finalMoveCount = finalMoves?.length;
  const actions = useMemo(() => finalMoves && reviewActionRevision(finalMoves), [finalMoves]);
  // A recovered replay can change seats even when the saved JSON and
  // caller's move revision are identical. Retire its details as well.
  const historyRevision = useMemo(
    () => ({
      revision,
      viewerId,
      roomStatus,
      roomRounds,
      roomBoard,
      roomPlayerCount,
      opening,
      actions,
      roomReason,
      roomWinner,
    }),
    [
      revision,
      viewerId,
      roomStatus,
      roomRounds,
      roomBoard,
      roomPlayerCount,
      opening,
      actions,
      roomReason,
      roomWinner,
    ]
  );
  // A new turn or room renders before the previous request's effects are
  // cleaned up. Neither its recording nor its error belongs to that render.
  const [response, setResponse] = useState<{
    gameId: string;
    revision: typeof historyRevision;
    history: GameHistoryResponse | null;
    error: string | null;
  } | null>(null);
  const current =
    response?.gameId === gameId && response.revision === historyRevision ? response : null;
  const error = current?.error ?? null;
  const history = error ? null : (current?.history ?? null);
  const [reloadVersion, setReloadVersion] = useState(0);

  // Backend replay state (single-game, backend-history based).
  const [replayOpen, setReplayOpen] = useState(false);
  const [replayLoading, setReplayLoading] = useState(false);
  const [replay, setReplay] = useState<{
    record: GameRecord;
    moves: Move[];
    roomMoves: readonly Move[] | undefined;
  } | null>(null);
  const cachedRecord = replay?.record ?? null;
  const replayMoves = replay?.moves ?? [];
  // A legal prefix can fit several boards. Check the current room even if
  // its board became known after the replay request or a cached review.
  const wrongBoard =
    cachedRecord && boardType !== undefined && cachedRecord.boardType !== boardType;
  const replayRecord = wrongBoard ? null : cachedRecord;
  const [metadataError, setMetadataError] = useState<{
    message: string;
    disputed: boolean;
  } | null>(null);
  const [currentMoveIndex, setCurrentMoveIndex] = useState(0);
  const pausePlayback = useRef<(() => void) | null>(null);
  const [isViewingHistory, setIsViewingHistory] = useState(false);

  // A fresh read removes Retry or Reload history, and browsers can blur
  // Replay while it is disabled. Only restore focus for the original read.
  const historyToggle = useRef<HTMLButtonElement>(null);
  const retryOrReplay = useRef<HTMLButtonElement>(null);
  const restoreFocus = useRef<ReturnType<typeof captureFocusReturn>>(null);
  useLayoutEffect(() => {
    restoreFocus.current = null;
  }, [collapsed, gameId, historyRevision]);
  useLayoutEffect(() => {
    if (loading || replayLoading) return;
    const restore = restoreFocus.current;
    restoreFocus.current = null;
    const target = retryOrReplay.current ?? historyToggle.current;
    if (restore && target && !target.closest('details:not([open])')) restore(target);
  }, [loading, replayLoading]);

  // A board correction swaps just the timeline for a retry. A new revision
  // removes the entire entry, including its toggle, while fetching history.
  const replayErrorId = useId();
  const historyContent = useRef<HTMLDivElement>(null);
  const reloadReplay = useRef<HTMLButtonElement>(null);
  const replayFocus = useRef<ReturnType<typeof captureFocusReturn>>(null);
  const trackReplayPanel = useCallback((panel: HTMLDivElement | null) => {
    if (!panel) return;
    return () => {
      replayFocus.current ??= captureFocusReturn(panel);
    };
  }, []);
  useLayoutEffect(() => {
    // Only transfer within one commit, never to a later reopening or another room.
    const restore = replayFocus.current;
    replayFocus.current = null;
    if (!restore || collapsed || response?.gameId !== gameId) return;
    const target = !current
      ? historyToggle.current
      : replayOpen && !loading && !replayLoading
        ? (reloadReplay.current ??
          historyContent.current?.querySelector<HTMLInputElement>('input[type="range"]') ??
          retryOrReplay.current)
        : null;
    if (target && !target.closest('details:not([open])')) restore(target);
  });

  // A new parent error handler should receive pending failures without
  // invalidating the history request on every host render.
  const latestOnError = useRef(onError);
  useLayoutEffect(() => {
    latestOnError.current = onError;
  }, [onError]);

  const replayRequest = useRef<AbortController | null>(null);
  const resetReplay = useEffectEvent(() => {
    setReplayOpen(false);
    setReplayLoading(false);
    setMetadataError(null);
    setReplay(null);
    setCurrentMoveIndex(0);
    setIsViewingHistory(false);
  });

  useEffect(() => {
    setResponse(null);
    resetReplay();
  }, [gameId, historyRevision]);

  const reconcileReplay = useEffectEvent((data: GameHistoryResponse) => {
    // Reopening refetches the JSON even without a new live revision. Retain a
    // scrubbed replay only for an identical response, including rules and result.
    if (
      (cachedRecord || metadataError) &&
      JSON.stringify(current?.history) !== JSON.stringify(data)
    ) {
      resetReplay();
    }
  });

  // Refresh the expanded panel on a live update, game change or explicit retry.
  useEffect(() => {
    if (collapsed || !gameId) return;

    let cancelled = false;
    const controller = new AbortController();
    setReplayLoading(false);

    async function fetchHistory() {
      setLoading(true);

      try {
        const data = await readWithDeadline(
          controller,
          'The move history request timed out.',
          (signal) => gameApi.getGameHistory(gameId, signal, viewerId)
        );
        if (cancelled) return;
        if (data?.gameId !== gameId) {
          throw new Error('The move history does not match this game.');
        }
        if (!displayHistory.safeParse(data).success || data.moves.length !== data.totalMoves) {
          throw new Error('The move history is incomplete or invalid.');
        }
        // Even a fresh request can return the previous ending after a rejoin.
        const saved = data.result;
        if (saved && roomRounds !== undefined) {
          checkReviewRounds(roomRounds, data.rulesOptions?.lpsRoundsRequired);
        }
        if (
          saved &&
          roomBoard !== undefined &&
          (opening === null || opening !== reviewOpening(roomBoard, data.rulesOptions))
        ) {
          throw new Error('The recorded opening rules differ from this game.');
        }
        if (saved && finalMoveCount !== undefined && data.totalMoves !== finalMoveCount) {
          throw new Error('This recording has a different number of moves than the finished game.');
        }
        if (
          saved &&
          roomReason !== undefined &&
          endingCategory(saved.reason) !== endingCategory(roomReason)
        ) {
          throw new Error('The recorded ending does not match this game.');
        }
        // The winner is visible before the replay opens. Check zero-action
        // endings here, while the panel can still withhold a stale result.
        if (
          data.totalMoves === 0 &&
          roomStatus !== undefined &&
          (saved?.reason === 'timeout' || saved?.reason === 'resignation')
        ) {
          if (requiresDeparture) {
            throw new Error('This game is missing the recorded departure.');
          }
          // A legacy clock can be checked against the board. A resignation
          // needs the room announcement as well, as in loadOnlineReview.
          const finished = roomStatus === 'completed' || roomStatus === 'finished';
          if (!finished || (saved.reason === 'resignation' && roomReason !== 'resignation')) {
            throw new Error(`The room has not confirmed a ${saved.reason} before the first move.`);
          }
        }
        if (
          roomWinner !== undefined &&
          saved?.winner !== undefined &&
          saved.winner !== roomWinner
        ) {
          throw new Error('The recorded winner does not match this game.');
        }
        reconcileReplay(data);
        setResponse({ gameId, revision: historyRevision, history: data, error: null });
      } catch (err) {
        if (!cancelled) {
          const errorMessage = replayReadMessage(err, 'Failed to load history');
          // Keep the last list only for comparison after Retry. Never display
          // it while the refresh is in error.
          setResponse((previous) =>
            previous?.gameId === gameId && previous.revision === historyRevision
              ? { ...previous, error: errorMessage }
              : { gameId, revision: historyRevision, history: null, error: errorMessage }
          );
          latestOnError.current?.(err instanceof Error ? err : new Error(errorMessage));
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchHistory();

    return () => {
      cancelled = true;
      controller.abort();
      // Pending metadata belongs to this particular expanded history.
      replayRequest.current?.abort();
      replayRequest.current = null;
    };
  }, [
    gameId,
    viewerId,
    collapsed,
    historyRevision,
    reloadVersion,
    finalMoveCount,
    requiresDeparture,
    roomStatus,
    roomRounds,
    roomBoard,
    opening,
    roomReason,
    roomWinner,
  ]);

  // A result describes the entire game, even while viewing an earlier move.
  // Reuse the checked final board on return instead of rebuilding it on every seek.
  const finalPosition = useMemo(
    () =>
      replayRecord &&
      readReplayPosition(replayRecord, replayRecord.moves.length, replay?.roomMoves),
    [replayRecord, replay?.roomMoves]
  );
  const position = useMemo(() => {
    if (
      !replayRecord ||
      !finalPosition?.state ||
      !isViewingHistory ||
      currentMoveIndex === replayRecord.moves.length
    )
      return finalPosition;
    return readReplayPosition(replayRecord, currentMoveIndex);
  }, [replayRecord, finalPosition, currentMoveIndex, isViewingHistory]);

  useEffect(() => {
    if (position?.message) {
      console.error('Failed to reconstruct replay state from backend history', position.error);
    }
  }, [position]);

  // Before the first move the opening seat is known (createInitialGameState).
  // Even before Replay is opened, a room correction can invalidate the winner.
  const openingClock =
    history?.totalMoves === 0 &&
    history.result?.reason === 'timeout' &&
    typeof history.result.winner === 'number'
      ? { currentPlayer: 1, winner: history.result.winner }
      : undefined;
  const clock = replayRecord?.outcome === 'timeout' ? finalPosition?.state : openingClock;
  const wrongClock =
    roomState &&
    clock &&
    !matchesRoomClock(roomState, clock, roomReason === 'timeout' ? roomWinner : undefined);
  // An announcement can precede the last board. Once it arrives, compare
  // the room with the cached final frame, never the selected earlier move.
  const boardError =
    terminalRoom && roomState && finalPosition?.state
      ? reviewBoardError(roomState, finalPosition.state)
      : undefined;
  const scoreError = finalPosition?.state && reviewScoreError(finalPosition.state, roomScore);
  const playerError =
    terminalRoom && roomState && finalPosition?.state
      ? reviewPlayerError(roomState, finalPosition.state)
      : undefined;
  const playbackError = wrongClock
    ? 'The recorded timeout does not match this game.'
    : (boardError ?? scoreError ?? playerError ?? position?.message);
  const replayGameState = playbackError ? undefined : position?.state;
  const failure = wrongBoard
    ? { message: 'The replay board does not match this game.', disputed: true }
    : (metadataError ?? (playbackError ? { message: playbackError, disputed: true } : null));
  const replayError = failure?.message;
  // Older histories can omit the seat. Only a replay that opens successfully
  // can recover it from the winning account, including after a swap.
  const result = history?.result;
  // A rejoin can replace a player before the saved result arrives. Keep
  // the action, but only name accounts still present in the final roster.
  const actorLabel = (move: GameHistoryMove) => {
    if (!playerError && (!terminalRoom || roomState?.players.some((p) => p.id === move.playerId)))
      return move.playerName;
    const seat = move.moveData.player;
    if (typeof seat !== 'number' || !Number.isInteger(seat) || seat < 1 || seat > 4)
      return 'Player';
    return roomState?.players.some((p) => p.playerNumber === seat) ? `Player ${seat}` : 'Player';
  };
  // These external endings can have a final board without a first action.
  const canReplay =
    history?.result &&
    (history.moves.length > 0 ||
      history.result.reason === 'timeout' ||
      history.result.reason === 'resignation');

  // After rejoining, either the moves or the result may arrive first.
  // A game can be abandoned without a move. For a win earned through
  // play, only name the winner if the room independently agrees.
  const roomEnded = roomReason !== undefined || roomWinner !== undefined || terminalRoom;
  let historyGap: string | null = null;
  if (roomEnded && history && !result) {
    historyGap = history.moves.length
      ? 'This recording has no final result.'
      : 'This recording has no moves or final result.';
  } else if (result && !canReplay && result.reason !== 'abandonment') {
    historyGap =
      roomWinner != null && result.winner === roomWinner
        ? `Player ${roomWinner} won. The recording has no moves.`
        : 'This recording has no moves.';
  }
  const unconfirmed =
    failure?.disputed ||
    (result?.reason === 'draw' && result.winner === undefined && !replayGameState);
  const winner = unconfirmed
    ? undefined
    : result?.winner === undefined && replayGameState
      ? replayRecord?.winner
      : result?.winner;
  // Fetch the moves again when the recording is incomplete or cannot be replayed.
  // Retrying metadata alone would keep rejecting the same recording.
  const reloadHistory = (event: MouseEvent<HTMLButtonElement>) => {
    restoreFocus.current = captureFocusReturn(event.currentTarget);
    // As on reopening the panel, keep the last response for comparison.
    // An identical list cannot clear a dispute, but new details might.
    setLoading(true);
    setReplayOpen(false);
    setReplay(null);
    setMetadataError(failure);
    setReloadVersion((v) => v + 1);
  };

  const retryMetadata = replayOpen && !replayRecord && !!replayError;
  const handleToggleReplay = async () => {
    if (!history || !canReplay) {
      return;
    }

    // Simple toggle when already initialized
    if (replayOpen && !retryMetadata) {
      setReplayOpen(false);
      return;
    }

    // If we already have a record, just reopen.
    if (replayRecord) {
      setReplayOpen(true);
      return;
    }

    const request = new AbortController();
    replayRequest.current?.abort();
    replayRequest.current = request;
    setReplayOpen(false);
    restoreFocus.current = captureFocusReturn(retryOrReplay.current);
    setReplayLoading(true);
    setReplay(null);
    // Keep the disputed result unconfirmed until the retry succeeds.
    setMetadataError(failure);

    // An unavailable server neither challenges the reported result nor
    // settles an earlier mismatch. Only inspect replies for this request.
    let receivedDetails = false;
    try {
      const details = await readWithDeadline(request, 'The replay request timed out.', (signal) =>
        gameApi.getGameDetails(gameId, signal, viewerId)
      );
      if (request !== replayRequest.current) return;
      receivedDetails = true;
      if (history.moves.length === 0 && !['completed', 'finished'].includes(details.status)) {
        throw new Error('The recorded game does not confirm an ending before the first move.');
      }
      // A live read can have a valid but incomplete sequence of moves.
      if (!isTerminalReplayStatus(details.status)) {
        throw new Error('Game details do not confirm that the game ended. Please retry.');
      }
      const { record, movesForDisplay } = adaptHistoryToGameRecord(history, details);
      // As in loadOnlineReview, count all seats. The accounts in details
      // can omit bots, and a short game may never reach their turns.
      if (roomPlayerCount !== undefined && record.numPlayers !== roomPlayerCount) {
        throw new Error('The recorded player count differs from this game.');
      }
      // A legacy recording can omit the winner. Only the adapter knows
      // which seat the winning account owned after a swap.
      if (roomWinner !== undefined && (record.winner ?? null) !== roomWinner) {
        throw new Error('The recorded winner does not match this game.');
      }
      if (actions === null) throw new Error('Could not verify the final moves in this room.');
      if (finalMoves) checkReviewActions(finalMoves, movesForDisplay);
      setMetadataError(null);
      setReplay({ record, moves: movesForDisplay, roomMoves: finalMoves });
      setCurrentMoveIndex(record.moves.length);
      setIsViewingHistory(false);
      setReplayOpen(true);
    } catch (err) {
      if (request !== replayRequest.current) return;
      setReplayOpen(true);
      const message = replayReadMessage(err, 'Failed to load replay metadata for this game');
      setMetadataError({ message, disputed: receivedDetails || !!failure?.disputed });
      latestOnError.current?.(err instanceof Error ? err : new Error(message));
    } finally {
      if (request === replayRequest.current) {
        replayRequest.current = null;
        setReplayLoading(false);
      }
    }
  };

  const handleMoveIndexChange = (index: number) => {
    if (!replayRecord || !Number.isFinite(index)) return;
    const clamped = Math.max(0, Math.min(Math.round(index), replayRecord.moves.length));
    setCurrentMoveIndex(clamped);
  };

  const handleEnterHistoryView = () => {
    if (!replayRecord) return;
    setIsViewingHistory(true);
  };

  const handleExitHistoryView = () => {
    if (!replayRecord) return;
    setIsViewingHistory(false);
    setCurrentMoveIndex(replayRecord.moves.length);
  };

  const handleMoveClick = (index: number) => {
    if (!replayRecord || !Number.isFinite(index)) return;
    pausePlayback.current?.();
    setIsViewingHistory(true);
    setCurrentMoveIndex(Math.max(0, Math.min(Math.round(index) + 1, replayRecord.moves.length)));
  };

  const hasReplaySnapshots = !!replayRecord && !!replayGameState;

  // At step zero no move has been played. MoveHistory reserves undefined
  // for following the most recent move, so the opening uses index -1.
  const activeMoveIndex = isViewingHistory ? currentMoveIndex - 1 : undefined;
  const decisionHighlights = reviewStepHighlights(
    replayMoves[activeMoveIndex ?? replayMoves.length - 1],
    replayGameState?.boardType
  );

  return (
    <div
      className={`overflow-hidden rounded-xl bg-deep ${className}`}
      data-testid="game-history-panel"
    >
      {/* Header */}
      <button
        className="flex min-h-11 w-full items-center justify-between gap-2 px-3 py-2 font-display font-bold hover:bg-raised"
        onClick={() => {
          // Keep the previous board off screen until the refresh is accepted.
          if (collapsed && gameId) setLoading(true);
          setCollapsed(!collapsed);
        }}
        ref={historyToggle}
        onKeyDown={preventHeldEnter}
        aria-expanded={!collapsed}
        aria-controls="game-history-content"
      >
        <span>
          Every move, with times
          {history && (
            <span className="ml-2 font-sans font-normal text-soft">
              {history.totalMoves} {history.totalMoves === 1 ? 'move' : 'moves'}
            </span>
          )}
        </span>
        <Chevron open={!collapsed} />
      </button>

      {/* Content */}
      {!collapsed && (
        <div
          ref={historyContent}
          id="game-history-content"
          className="max-h-80 overflow-y-auto"
          role="region"
          aria-label="Move history"
        >
          {/* Terminal result summary, when available */}
          {result && !historyGap && !loading && !error && (
            <div className="flex flex-wrap items-center justify-between gap-x-3 border-b border-line/50 px-3 py-2">
              {/* Older saves can group a decided game under draw without the tiebreak reason. */}
              {(result.reason !== 'draw' || winner == null) && (
                <span className="font-bold">
                  Result:{' '}
                  {unconfirmed
                    ? 'Unconfirmed'
                    : (replayScoreLabel(
                        result.reason,
                        history?.rulesOptions,
                        finalPosition?.state
                      ) ?? formatVictoryReason(result.reason))}
                </span>
              )}
              {winner != null && <span className="text-soft">Won by player {winner}</span>}
            </div>
          )}

          {/* Backend replay entry point for finished games */}
          {canReplay && !loading && !error && (
            <div ref={trackReplayPanel} className="grid gap-2 border-b border-line/50 px-3 py-3">
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold">Replay this game</span>
                <button
                  type="button"
                  className="min-h-11 rounded-xl bg-raised px-4 font-display font-bold hover:bg-line disabled:cursor-not-allowed disabled:opacity-55"
                  ref={retryOrReplay}
                  onKeyDown={preventHeldEnter}
                  onClick={handleToggleReplay}
                  disabled={replayLoading}
                  data-testid="open-replay-button"
                >
                  {retryMetadata ? 'Retry replay' : replayOpen ? 'Hide replay' : 'Replay'}
                </button>
              </div>

              {(replayOpen || replayLoading) && (
                <div
                  key={replayError ? 'unavailable' : 'playback'}
                  ref={trackReplayPanel}
                  className="mt-2 space-y-3"
                  data-testid="backend-replay-panel"
                >
                  {replayLoading && (
                    <div role="status" className="text-soft">
                      Preparing replay…
                    </div>
                  )}

                  {replayError && !replayLoading && (
                    <div className="text-red-300">
                      <p id={replayErrorId}>Replay unavailable: {replayError}</p>
                      <button
                        ref={reloadReplay}
                        aria-describedby={replayErrorId}
                        type="button"
                        className="min-h-11 font-bold underline underline-offset-4"
                        onKeyDown={preventHeldEnter}
                        onClick={reloadHistory}
                      >
                        Reload history
                      </button>
                    </div>
                  )}

                  {!replayLoading && !replayError && replayRecord && (
                    <>
                      <HistoryPlaybackPanel
                        reviewOnly
                        shortcutScope="sidebar"
                        pauseRef={pausePlayback}
                        totalMoves={replayRecord.moves.length}
                        currentMoveIndex={currentMoveIndex}
                        isViewingHistory={isViewingHistory}
                        onMoveIndexChange={handleMoveIndexChange}
                        onExitHistoryView={handleExitHistoryView}
                        onEnterHistoryView={handleEnterHistoryView}
                        visible={true}
                        hasSnapshots={hasReplaySnapshots}
                      />

                      {replayGameState && (
                        <div className="flex flex-col md:flex-row gap-3">
                          <div className="flex flex-1 justify-center items-start min-w-0 overflow-clip pt-3">
                            <BoardView
                              traceMode="history"
                              boardType={replayGameState.boardType}
                              board={replayGameState.board}
                              squareRankFromBottom
                              showCoordinateLabels={replayGameState.boardType === 'square8'}
                              showMovementGrid={false}
                              showLineOverlays={false}
                              showTerritoryRegionOverlays={false}
                              {...(decisionHighlights && { decisionHighlights })}
                            />
                          </div>
                          <div className="w-full md:w-56">
                            {replayMoves.length === 0 ? (
                              <p>The game ended before the first move.</p>
                            ) : (
                              <MoveHistory
                                moves={replayMoves}
                                boardType={replayRecord.boardType}
                                notationOptions={{
                                  boardType: replayRecord.boardType,
                                  squareRankFromBottom: true,
                                }}
                                currentMoveIndex={activeMoveIndex}
                                onMoveClick={handleMoveClick}
                                maxHeight="max-h-48"
                              />
                            )}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Loading state */}
          {loading && (
            <p role="status" className="px-3 py-4 text-soft">
              Loading the moves…
            </p>
          )}

          {/* History recovery */}
          {!loading && (error || historyGap) && (
            <div className="grid justify-items-start gap-1 px-3 py-3">
              {error ? (
                <p className="text-red-300">{error}</p>
              ) : (
                <p role="status" className="text-soft">
                  {historyGap}
                </p>
              )}
              <button
                type="button"
                className="min-h-11 font-bold underline underline-offset-4"
                ref={retryOrReplay}
                onKeyDown={preventHeldEnter}
                onClick={reloadHistory}
              >
                {error ? 'Retry' : 'Reload history'}
              </button>
            </div>
          )}

          {/* Empty state */}
          {!loading && !historyGap && history && history.moves.length === 0 && !canReplay && (
            <div className="px-3 py-4 text-soft">
              {history.result ? 'No moves were recorded.' : 'No moves recorded yet.'}
            </div>
          )}

          {/* Move list */}
          {!loading && !error && history && history.moves.length > 0 && (
            <div>
              {history.moves.map((move) => (
                <MoveItem
                  key={`${move.moveNumber}-${move.playerId}`}
                  joined={history.rulesOptions?.boardEdges === 'joined'}
                  playerName={actorLabel(move)}
                  move={move}
                  boardType={boardType}
                />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default GameHistoryPanel;
