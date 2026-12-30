import {
  useState,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useImperativeHandle,
  useCallback,
  useId,
  useMemo,
  useRef,
} from 'react';
import { replayMoveMessage } from '../utils/replayMoveMessage';
import { countIdPrefixes, isReplayPage, recordedReason } from '../utils/completedGames';
import { isTerminalReplayStatus, readWithDeadline, replayReadMessage } from '../utils/replayRead';
import { replayScoreLabel } from '../utils/scoreEnding';
import {
  isSidebarPlaybackBlocked,
  preventHeldEnter,
  shouldHandlePlaybackKey,
} from '../utils/playbackShortcuts';
import { activeHumanGame, playedSince } from '../utils/playedSince';
import { splitStack } from '../../shared/engine/leaveRing';
import { usePositionAction } from '../hooks/usePositionAction';
import { schedulePlaybackStep } from '../utils/playbackTimer';
import {
  positionToString,
  type GameState,
  type Move,
  type BoardType,
} from '../../shared/types/game';
import type { MoveAnimationData } from './BoardView';
import { MoveHistory } from './MoveHistory';
import { positionlessMoveLabel } from '../utils/moveTypeLabels';
import { GameFilters, formatReplaySource } from './ReplayPanel/GameFilters';
import { GameList } from './ReplayPanel/GameList';
import { PlaybackControls } from './ReplayPanel/PlaybackControls';
import { MoveInfo } from './ReplayPanel/MoveInfo';
import { useAuth } from '../contexts/AuthContext';
import { InlineAlert } from './ui/InlineAlert';
import { Button } from './ui/Button';
import { captureFocusReturn } from './ui/Dialog';
import {
  gameApi,
  type GameSummary,
  type GameHistoryResponse,
  type GameDetailsResponse,
} from '../services/api';
import { adaptHistoryToGameRecord } from '../services/ReplayService';
import { reviewClock } from '../services/gameReview';
import {
  reconstructStateAtMove,
  reconstructStateAtMoveWithOptions,
} from '../../shared/engine/replayHelpers';
import type { GameRecord } from '../../shared/types/gameRecord';
import type {
  ReplayGameQueryParams,
  ReplayGameMetadata,
  ReplayMoveRecord,
  PlaybackSpeed,
} from '../types/replay';

// ═════════════════════════════════════════════════════════════════════════════
// Types
// ═════════════════════════════════════════════════════════════════════════════

export interface ReplayPanelProps {
  /** Callback when replay state changes (pass null when exiting replay) */
  onStateChange: (state: GameState | null) => void;
  /** Retire an older position load on deliberate replay navigation, never on a playback tick. */
  onManualNavigation?: ((action?: 'play') => void) | undefined;
  /** Callback when entering/exiting replay mode */
  onReplayModeChange: (inReplayMode: boolean) => void;
  /** The sandbox can also end replay after a successful fork or scenario load. */
  hostInReplayMode?: boolean;
  /** Stable identity of the live sandbox, even when a scenario reuses a game ID. */
  hostSession?: { getGameState(): GameState } | null;
  /** The live position, even when the board is showing a history frame. */
  hostGame?: GameState | null;
  /** Opening Save or Load supersedes an older replay request. */
  positionDialogOpen?: boolean;
  /** A local history seek, including returning to live, supersedes a pending replay. */
  hostHistoryIndex?: number | undefined;
  /** Callback when forking from current position */
  onForkFromPosition: (state: GameState) => void;
  forkRef?: React.Ref<HTMLButtonElement> | undefined;
  /** A sibling Save button can hold the displayed position before click. */
  pauseRef?: React.Ref<() => void>;
  /** Callback for move animations */
  onAnimationChange?: (animation: MoveAnimationData | null) => void;
  /** Start collapsed */
  defaultCollapsed?: boolean;
  /** Optional className */
  className?: string;
}

// Number of games to show per page in the list
const DEFAULT_PAGE_SIZE = 10;
const REPLAY_BATCH_SIZE = 100;

// Base delay between moves (ms) - divided by playback speed
const BASE_DELAY_MS = 1000;
// Minimum delay to keep animations readable at high speeds
const MIN_DELAY_MS = 200;

// ═════════════════════════════════════════════════════════════════════════════
// Helpers
// ═════════════════════════════════════════════════════════════════════════════

// The history route can fall back to game_completed when the draw category
// wasn't stored. A stalemate won on tiebreaks still has a winner.
function replayEnding(game: GameSummary) {
  const reason = recordedReason(game);
  const isReplayDraw =
    (reason === 'draw' || reason === 'game_completed') &&
    game.outcomeAvailable !== false &&
    !game.winnerId &&
    game.winnerSeat == null;
  return {
    terminationReason: reason === 'draw' && !isReplayDraw ? null : reason,
    isReplayDraw,
  };
}

function replaySource(game: GameSummary) {
  return game.sourceAvailable === false ? undefined : game.source?.trim() || undefined;
}

/**
 * Map a backend GameSummary into the generic ReplayGameMetadata shape expected by
 * the shared GameList component.
 *
 * Only a subset of fields are populated; others are left null/undefined.
 */
function mapSummaryToReplayMetadata(summary: GameSummary): ReplayGameMetadata {
  const numPlayers = summary.numPlayers ?? summary.playerCount;
  const { terminationReason } = replayEnding(summary);

  return {
    gameId: summary.id,
    boardType: summary.boardType as BoardType,
    numPlayers,
    winner: summary.winnerSeat ?? null,
    terminationReason,
    totalMoves: summary.moveCount,
    totalTurns: summary.moveCount,
    createdAt: summary.createdAt,
    completedAt: summary.endedAt ?? null,
    durationMs: null,
    source: replaySource(summary) ?? null,
    // v2 fields (time control, detailed players) are omitted for backend summaries
  };
}

// An overlapping page can correct the recording while its history and
// details are in flight. Ignore presentation-only changes such as a rename.
function recordingChanged(before: GameSummary, after: GameSummary): boolean {
  return (
    before.boardType !== after.boardType ||
    before.maxPlayers !== after.maxPlayers ||
    before.playerCount !== after.playerCount ||
    before.moveCount !== after.moveCount ||
    before.winnerSeat !== after.winnerSeat ||
    before.winnerId !== after.winnerId ||
    before.outcomeAvailable !== after.outcomeAvailable ||
    before.outcome !== after.outcome ||
    before.resultReason !== after.resultReason ||
    replaySource(before) !== replaySource(after)
  );
}

function winnerConflict(
  selected: GameSummary,
  details: GameDetailsResponse,
  history: GameHistoryResponse,
  record: GameRecord
): boolean {
  if (selected.winnerId && details.winner && selected.winnerId !== details.winner.id) return true;
  // A missing result is still playable as unavailable. Compare only final
  // seats resolved by the adapter, since a swap changes their owners.
  if (!history.result) return false;
  if (selected.winnerSeat != null && selected.winnerSeat !== record.winner) return true;
  if (selected.winnerId == null) return false;
  if (record.winner == null) return true;
  if (details.winner) return false; // The adapter already verified this account against the seat.

  // Older replies can omit the profile. The roster uses starting seats,
  // while history names the winner after swap_sides.
  const originalSeat = record.moves.some((move) => move.type === 'swap_sides')
    ? 3 - record.winner
    : record.winner;
  const owner = record.players[originalSeat - 1];
  if (owner?.playerType === 'human') return owner.id !== selected.winnerId;
  // A missing profile alone cannot establish that a seat was a bot.
  return record.players.some((p) => p.playerType === 'human' && p.id === selected.winnerId);
}

function replayResultLabel(
  record: GameRecord,
  result: GameHistoryResponse['result'],
  final: GameState
): string {
  if (record.metadata?.tags?.includes('result_unavailable')) return 'Result unavailable';

  const winner = record.winner ? `P${record.winner} won` : '';
  // The replay adapter groups structural stalemates under draw, even with a winner.
  if (result?.reason === 'game_completed') return winner ? `${winner} · Stalemate` : 'Stalemate';
  if (winner && record.outcome === 'draw') return winner;
  return (
    [
      winner,
      replayScoreLabel(record.outcome, record.rulesOptions, final) ??
        record.outcome?.replace(/_/g, ' '),
    ]
      .filter(Boolean)
      .join(' · ') || 'Result unavailable'
  );
}

// Normalize only for matching. The saved outcome stays intact for replay.
function outcomeFilter(reason: string | null) {
  if (reason === 'territory_control') return 'territory';
  if (reason === 'game_completed') return 'stalemate';
  if (reason === 'lps') return 'last_player_standing';
  return reason;
}

// The list can include both the stored category and a detailed reason.
// Compare each known value with the adapter's outcome. A structural
// stalemate is stored as a draw even when its tiebreak has a winner.
function endingConflict(selected: GameSummary, record: GameRecord): boolean {
  const outcome = outcomeFilter(record.outcome);
  return [selected.outcome, selected.resultReason].some((reason) => {
    const listed = outcomeFilter(reason ?? null);
    switch (listed) {
      case 'stalemate':
        return outcome !== 'draw';
      case 'draw':
      case 'ring_elimination':
      case 'territory':
      case 'last_player_standing':
      case 'timeout':
      case 'resignation':
      case 'abandonment':
        return listed !== outcome;
      default:
        // Absent or unfamiliar labels cannot establish a contradiction.
        return false;
    }
  });
}

/**
 * Apply simple client-side filters over the user's games. This keeps the backend
 * route cheap (status + pagination only) while giving a useful browsing UX.
 */
function applyFilters(games: GameSummary[], filters: ReplayGameQueryParams): GameSummary[] {
  return games.filter((game) => {
    if (filters.board_type && game.boardType !== filters.board_type) {
      return false;
    }

    const numPlayers = game.numPlayers ?? game.playerCount;
    if (filters.num_players && numPlayers !== filters.num_players) {
      return false;
    }

    if (filters.termination_reason) {
      const filter = outcomeFilter(filters.termination_reason);
      const { terminationReason, isReplayDraw } = replayEnding(game);
      if (filter === 'draw' ? !isReplayDraw : outcomeFilter(terminationReason) !== filter) {
        return false;
      }
    }

    if (filters.source && replaySource(game) !== filters.source) {
      return false;
    }

    return true;
  });
}

function gamePage(userGames: GameSummary[], filters: ReplayGameQueryParams) {
  const filteredGames = applyFilters(userGames, filters);
  const totalFiltered = filteredGames.length;
  const pageLimit = filters.limit ?? DEFAULT_PAGE_SIZE;
  const pageOffset = filters.offset ?? 0;
  const pageGames = filteredGames.slice(pageOffset, pageOffset + pageLimit);
  const hasMore = pageOffset + pageLimit < totalFiltered;
  return { totalFiltered, pageLimit, pageOffset, pageGames, hasMore };
}

/**
 * Build lightweight ReplayMoveRecord entries for MoveInfo from the canonical
 * GameRecord + backend GameHistoryResponse.
 *
 * We rely on the canonical seat mapping from GameRecord.moves[*].player rather
 * than re-deriving it from history/details a second time.
 */
function buildReplayMoveRecords(
  record: GameRecord,
  history: GameHistoryResponse
): ReplayMoveRecord[] {
  const length = Math.min(record.moves.length, history.moves.length);
  const result: ReplayMoveRecord[] = [];

  for (let i = 0; i < length; i += 1) {
    const rec = record.moves[i];
    const hist = history.moves[i];

    // readStoredMove already validated the action, but fills missing times
    // with zero. Show 0ms only when the original payload recorded zero.
    const data: Record<string, unknown> =
      typeof hist.moveData === 'string' ? JSON.parse(hist.moveData) : hist.moveData;
    const time = data?.thinkTimeMs ?? data?.thinkTime;
    const thinkTimeMs =
      typeof time === 'number' && Number.isFinite(time) && time >= 0 ? time : null;
    const phase = typeof data?.phase === 'string' ? data.phase : 'main';

    result.push({
      moveNumber: hist.moveNumber,
      turnNumber: hist.moveNumber,
      player: rec.player ?? 0,
      phase,
      moveType: rec.type,
      // Older histories store JSON text. Use the validated record, not the
      // display move, which supplies a placeholder destination for skips.
      move: typeof hist.moveData === 'string' ? { ...rec } : hist.moveData,
      timestamp: hist.timestamp ?? null,
      thinkTimeMs,
    });
  }

  return result;
}

interface ReplayFrame {
  state: GameState;
  rings?: readonly number[];
}

// A capture adds a bottom ring and landing on a marker can remove the top
// one. Read the moving stack before the last action in the same strict pass.
function replayFrame(record: GameRecord, count: number): ReplayFrame {
  const move = record.moves[count - 1];
  if (
    !move?.from ||
    (move.type !== 'move_stack' &&
      move.type !== 'overtaking_capture' &&
      move.type !== 'continue_capture_segment')
  ) {
    return { state: reconstructStateAtMove(record, count) };
  }
  const source = positionToString(move.from);
  let rings: readonly number[] | undefined;
  const state = reconstructStateAtMoveWithOptions(record, count, {
    skipAutoLineProcessing: true,
    skipSingleTerritoryAutoProcess: true,
    onBeforeMove: (before, index) => {
      if (index !== count - 1) return;
      const stack = before.board.stacks.get(source);
      // A ring left at the source never joins the moving stack.
      if (stack)
        rings = move.leaves ? splitStack(stack, move.leaves).goes.rings : stack.rings.slice();
    },
  });
  return { state, ...(rings && { rings }) };
}

/**
 * Determine animation type from a canonical Move.
 */
function getAnimationTypeFromMove(move: Move): MoveAnimationData['type'] {
  switch (move.type) {
    case 'place_ring':
      return 'place';
    case 'overtaking_capture':
      return 'capture';
    case 'continue_capture_segment':
      return 'chain_capture';
    default:
      return 'move';
  }
}

// ═════════════════════════════════════════════════════════════════════════════
// Main Component
// ═════════════════════════════════════════════════════════════════════════════

/**
 * ReplayPanel Component (backend multi-game replay browser)
 *
 * This panel lets the logged-in user:
 * - Browse their completed backend games (including imported self-play)
 * - Filter by board, players, outcome, and source
 * - Select a game and replay it using canonical GameRecord + reconstructStateAtMove
 *
 * The panel is read-only: it never submits moves, only drives the board via
 * onStateChange callbacks as the user scrubs through recorded moves.
 */
export function ReplayPanel(props: ReplayPanelProps) {
  const userId = useAuth().user?.id;
  const previousViewer = useRef(userId);
  const { onAnimationChange } = props;
  // The host keeps the last animated move outside the keyed replay browser.
  // A profile refresh for the same viewer must leave playback alone.
  useLayoutEffect(() => {
    if (previousViewer.current === userId) return;
    previousViewer.current = userId;
    onAnimationChange?.(null);
  }, [userId, onAnimationChange]);

  return <AccountReplayPanel key={userId} {...props} userId={userId} />;
}

function AccountReplayPanel({
  userId,
  onManualNavigation,
  onStateChange,
  onReplayModeChange,
  hostInReplayMode,
  hostSession,
  hostGame,
  positionDialogOpen,
  hostHistoryIndex,
  onForkFromPosition,
  forkRef,
  pauseRef,
  onAnimationChange,
  defaultCollapsed = true,
  className = '',
}: ReplayPanelProps & { userId: string | undefined }) {
  // UI state
  const [isCollapsed, setIsCollapsed] = useState(defaultCollapsed);

  // Game browser state (backend /api/games/user/:id)
  const [filters, setFilters] = useState<ReplayGameQueryParams>({
    limit: DEFAULT_PAGE_SIZE,
    offset: 0,
  });
  const [userGames, setUserGames] = useState<GameSummary[]>([]);
  // A playback step or filter change should not rescan every loaded ID.
  const idPrefixCounts = useMemo(
    () => countIdPrefixes(userGames.map((game) => game.id)),
    [userGames]
  );
  const [isLoadingGames, setIsLoadingGames] = useState(true);
  const [gamesError, setGamesError] = useState<{ offset: number; message: string } | null>(null);
  // Retrying one row cannot confirm the rest of the list.
  const [staleRecordings, setStaleRecordings] = useState<ReadonlySet<string>>(() => new Set());
  const [listRetry, setListRetry] = useState(0);

  const [batchInfo, setBatchInfo] = useState<{
    nextOffset: number | null;
    totalChanged: boolean;
    total: number;
  } | null>(null);
  const [requestedBatch, setRequestedBatch] = useState<number | null>(null);

  // Selected game for replay
  const [selectedGameId, setSelectedGameId] = useState<string | null>(null);
  const [selectedGameSource, setSelectedGameSource] = useState<string | undefined>(undefined);

  // Backend replay state (canonical record + local reconstruction)
  const [replay, setReplay] = useState<{ record: GameRecord; resultLabel: string } | null>(null);
  const record = replay?.record ?? null;
  const [movesForDisplay, setMovesForDisplay] = useState<Move[]>([]);
  const [replayMoves, setReplayMoves] = useState<ReplayMoveRecord[]>([]);
  const [currentMoveIndex, setCurrentMoveIndex] = useState(0);
  const [frame, setFrame] = useState<ReplayFrame | null>(null);
  const currentState = frame?.state ?? null;
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1);
  const [isLoadingReplay, setIsLoadingReplay] = useState(false);
  const [replayError, setReplayError] = useState<string | null>(null);

  // The board remembers completed animation IDs across seeks and panel remounts.
  const panelId = useId();
  const animationSequence = useRef(0);

  // Timer for auto-play
  const cancelStepRef = useRef<(() => void) | null>(null);

  // Derived state
  const inReplayMode = record !== null;
  const contentRef = useRef<HTMLDivElement>(null);
  const headerRef = useRef<HTMLButtonElement>(null);
  const selectedGameRef = useRef<HTMLButtonElement>(null);
  const summaryRef = useRef<HTMLDivElement>(null);
  const scrubber = useRef<HTMLInputElement>(null);
  const restoreFocus = useRef<ReturnType<typeof captureFocusReturn>>(null);

  // Only move focus if the control disappeared or became disabled.
  useLayoutEffect(() => {
    const restore = restoreFocus.current;
    restoreFocus.current = null;
    // A corrected recording may no longer match the current filters.
    const target = inReplayMode
      ? summaryRef.current
      : (selectedGameRef.current ?? headerRef.current);
    if (target) restore?.(target);
  }, [inReplayMode, isLoadingReplay, currentMoveIndex, userGames]);

  // Keep the selected row through playback. A page can finish after the
  // recording opens, even before React commits the first board.
  const activeReplay = useRef<{
    request: AbortController | null;
    selected: GameSummary;
    before?: GameState | null;
  } | null>(null);
  const clearActiveReplay = useCallback(() => {
    const active = activeReplay.current;
    activeReplay.current = null;
    active?.request?.abort();
  }, []);
  const totalMoves = record?.moves.length ?? 0;
  const canStepBack = currentMoveIndex > 0;
  const canStepForward = currentMoveIndex < totalMoves;

  const listBusy = requestedBatch !== null || (isLoadingGames && userGames.length === 0);
  const resultsRef = useRef<HTMLDivElement>(null);
  const listActionRef = useRef<HTMLButtonElement>(null);
  const loadingOlder = useRef(false);

  function prepareListAction(button: HTMLButtonElement, older = false) {
    // Retry disappears and the other buttons disable during the read. Keep
    // a stable place to tab into results or return to after closing Help.
    loadingOlder.current = older;
    if (document.activeElement === button) resultsRef.current?.focus();
  }

  useLayoutEffect(() => {
    if (listBusy) return;
    // Allow repeated loads or retries without tabbing through every row.
    // If focus moved elsewhere while waiting, leave it there.
    if ((gamesError || loadingOlder.current) && document.activeElement === resultsRef.current) {
      listActionRef.current?.focus();
    }
    loadingOlder.current = false;
  }, [gamesError, listBusy]);

  // ═══════════════════════════════════════════════════════════════════════════
  // Data loading
  // ═══════════════════════════════════════════════════════════════════════════

  const cancelReplayLoad = useCallback(() => {
    clearActiveReplay();
    setIsLoadingReplay(false);
    setSelectedGameId(null);
    setSelectedGameSource(undefined);
  }, [clearActiveReplay]);

  const finishReplayLoad = useCallback(
    (opened?: GameSummary) => {
      restoreFocus.current = captureFocusReturn(contentRef.current);
      if (opened) activeReplay.current = { selected: opened, request: null };
      else clearActiveReplay(); // A failed read may leave its sibling running.
      setIsLoadingReplay(false);
    },
    [clearActiveReplay]
  );

  // Read the current filters and selection without restarting the page request.
  const appendOlderGames = useEffectEvent((games: GameSummary[]) => {
    const byId = new Map(userGames.map((game) => [game.id, game]));
    // Replacing a value keeps its original position in the list.
    for (const game of games) byId.set(game.id, game);
    const merged = [...byId.values()];
    // A different row changing filters can shift the focused button off this page.
    restoreFocus.current = captureFocusReturn(contentRef.current);
    setUserGames(merged);

    const selected = activeReplay.current?.selected;
    const latest = selected && byId.get(selected.id);
    if (selected && latest && recordingChanged(selected, latest)) {
      if (activeReplay.current?.request) finishReplayLoad();
      else returnToGames();
      setSelectedGameSource(replaySource(latest));
      setReplayError('The recording changed. Select the game again to load the updated replay.');
    }

    // A corrected board, result or source can remove the last filtered page.
    if (filters.offset && filters.offset >= applyFilters(merged, filters).length) {
      setFilters({ ...filters, offset: 0 });
    }
  });

  // Loading is an output of this effect. Depending on it cancels the request
  // as soon as the spinner appears. Retry empty or failed reads on reopen.
  const hasGames = userGames.length > 0;
  const batchOffset = hasGames ? requestedBatch : 0;
  useEffect(() => {
    if (isCollapsed) {
      setRequestedBatch(null);
      return;
    }
    if (!userId || batchOffset === null) return;
    const account = userId;
    const offset = batchOffset;
    let cancelled = false;
    const controller = new AbortController();

    async function loadUserGames() {
      try {
        setIsLoadingGames(offset === 0);
        setGamesError(null);

        const response = await readWithDeadline(
          controller,
          'The completed games request timed out.',
          (signal) =>
            gameApi.getUserGames(
              account,
              {
                limit: REPLAY_BATCH_SIZE,
                offset,
                status: 'completed',
                signal,
              },
              account
            )
        );

        if (cancelled) return;
        if (!isReplayPage(response, REPLAY_BATCH_SIZE, offset)) {
          throw new Error('The game list changed. Please try again.');
        }
        const { games, pagination } = response;

        // New results can shift the server offsets between requests. Use
        // the raw page boundary for the next read, but show each game once.
        setBatchInfo((previous) => ({
          nextOffset: pagination.hasMore ? offset + games.length : null,
          total: pagination.total,
          // A removal can shift an unseen game into a page we already loaded.
          // The final row count can still match, so remember changes until refresh.
          totalChanged:
            offset > 0 && (previous?.total !== pagination.total || previous.totalChanged),
        }));
        if (offset === 0) {
          // Replace the old list only after the new first page passes validation.
          setUserGames(games);
          setStaleRecordings(new Set());
          setFilters((current) => (current.offset ? { ...current, offset: 0 } : current));
          return;
        }
        appendOlderGames(games);
      } catch (err) {
        if (!cancelled) {
          // A replay selection can change the next action after this read fails.
          setGamesError({
            offset,
            message: replayReadMessage(err, 'Failed to load your completed games'),
          });
        }
      } finally {
        if (!cancelled) {
          setIsLoadingGames(false);
          setRequestedBatch(null);
        }
      }
    }

    loadUserGames();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [isCollapsed, userId, batchOffset, listRetry]);

  // The host draws the board. Publish the new viewer's empty position and
  // mode before the browser can paint the previous viewer's recording.
  useLayoutEffect(() => {
    onStateChange(currentState);
  }, [currentState, onStateChange]);

  useLayoutEffect(() => {
    onReplayModeChange(inReplayMode);
  }, [inReplayMode, onReplayModeChange]);

  // ═══════════════════════════════════════════════════════════════════════════
  // Replay helpers
  // ═══════════════════════════════════════════════════════════════════════════

  const clearPlaybackTimer = useCallback(() => {
    cancelStepRef.current?.();
    cancelStepRef.current = null;
  }, []);

  useLayoutEffect(() => {
    return () => {
      clearActiveReplay();
      clearPlaybackTimer();
    };
  }, [clearActiveReplay, clearPlaybackTimer]);

  const exitReplay = useCallback(() => {
    clearActiveReplay();
    clearPlaybackTimer();

    setReplay(null);
    setMovesForDisplay([]);
    setReplayMoves([]);
    setCurrentMoveIndex(0);
    setFrame(null);
    setIsPlaying(false);
    setPlaybackSpeed(1);
    setIsLoadingReplay(false);
    setReplayError(null);

    onStateChange(null);
    onReplayModeChange(false);
    onAnimationChange?.(null);
  }, [clearActiveReplay, clearPlaybackTimer, onStateChange, onReplayModeChange, onAnimationChange]);

  const returnToGames = useCallback(() => {
    restoreFocus.current = captureFocusReturn(contentRef.current);
    exitReplay();
  }, [exitReplay]);

  // A failed read can also return to the list. Only an explicit exit wins over a pending load.
  const leaveReplay = useCallback(() => {
    onManualNavigation?.();
    returnToGames();
  }, [onManualNavigation, returnToGames]);

  // The sidebar can stay mounted when the host takes the board back. Only
  // react to an actual exit, not the initial render while a replay opens.
  const previousHostMode = useRef(hostInReplayMode);
  useEffect(() => {
    const hostExited = previousHostMode.current && hostInReplayMode === false;
    previousHostMode.current = hostInReplayMode;
    if (hostExited && inReplayMode) exitReplay();
  }, [hostInReplayMode, inReplayMode, exitReplay]);

  /**
   * Recompute GameState for a given move index using canonical replay helper.
   */
  const updateStateForIndex = useCallback(
    (nextRecord: GameRecord, targetIndex: number) => {
      const clamped = Math.max(0, Math.min(targetIndex, nextRecord.moves.length));
      const finalTimeout = clamped === nextRecord.moves.length && nextRecord.outcome === 'timeout';
      try {
        const next = replayFrame(nextRecord, clamped);
        // Only the final frame has the running clock at expiry. Earlier
        // positions can have a different player or precede a seat swap.
        if (finalTimeout) reviewClock(next.state, nextRecord.winner);
        setFrame(next);
        setReplayError(null);
        return next;
      } catch (err) {
        // A missing board cannot be played or forked. Release replay mode and
        // keep the error visible alongside the list so the player can retry.
        console.error('ReplayPanel: failed to reconstruct state from GameRecord', err);
        returnToGames();
        setReplayError(
          replayMoveMessage(err) ??
            (finalTimeout
              ? 'Could not verify the timeout against the last position. Select the game to retry.'
              : 'Failed to reconstruct game state for this replay.')
        );
        return null;
      }
    },
    [returnToGames]
  );

  /**
   * Trigger a simple move animation based on the canonical Move[] used for
   * MoveHistory. This keeps replay animations consistent with sandbox board
   * animations without depending on the AI replay database.
   */
  const triggerAnimationForIndex = useCallback(
    (
      moves: readonly Move[],
      targetIndex: number,
      rings: readonly number[] | undefined,
      hopMs?: number
    ) => {
      if (!onAnimationChange) return;

      // Recorded passes can have placeholder coordinates. Keep the latest
      // real target in the displayed prefix without replaying its flight.
      for (let i = targetIndex - 1; i >= 0; i--) {
        const move = moves[i];
        if (!move?.to || positionlessMoveLabel(move.type)) continue;

        onAnimationChange({
          type: getAnimationTypeFromMove(move),
          ...(move.type === 'recovery_slide' && { asMarker: true }),
          ...(rings && { rings }),
          ...(move.from ? { from: move.from } : {}),
          to: move.to,
          playerNumber: move.player,
          id: `backend-replay-${targetIndex}-${panelId}-${++animationSequence.current}`,
          ...(i < targetIndex - 1 ? { settled: true } : {}),
          ...(hopMs !== undefined && i === targetIndex - 1 && move.from ? { hopMs } : {}),
        });
        return;
      }
      onAnimationChange(null);
    },
    [onAnimationChange, panelId]
  );

  /**
   * Jump to a specific move index (0..totalMoves) and recompute state/animation.
   */
  const showMove = useCallback(
    (target: number, hopMs?: number) => {
      if (!record) return false;

      const clamped = Math.max(0, Math.min(target, record.moves.length));
      const next = updateStateForIndex(record, clamped);
      if (!next) return false;
      // At either end, the browser can drop focus when the seek button disables.
      if (clamped === 0 || clamped === record.moves.length) {
        restoreFocus.current = captureFocusReturn(contentRef.current);
      }
      setCurrentMoveIndex(clamped);
      triggerAnimationForIndex(movesForDisplay, clamped, next.rings, hopMs);
      return true;
    },
    [record, movesForDisplay, updateStateForIndex, triggerAnimationForIndex]
  );

  // A manual seek holds the chosen position, even if the same row was selected.
  const jumpToMove = useCallback(
    (target: number) => {
      onManualNavigation?.();
      clearPlaybackTimer();
      setIsPlaying(false);
      // Clicking the highlighted row can replay its animation, but must not
      // replace the snapshot that owns an outstanding fork check.
      if (frame && target === currentMoveIndex) {
        triggerAnimationForIndex(movesForDisplay, target, frame.rings);
        return;
      }
      showMove(target);
    },
    [
      onManualNavigation,
      clearPlaybackTimer,
      currentMoveIndex,
      frame,
      movesForDisplay,
      showMove,
      triggerAnimationForIndex,
    ]
  );

  const stepBack = useCallback(() => {
    if (!record) return;
    if (currentMoveIndex <= 0) return;
    jumpToMove(currentMoveIndex - 1);
  }, [record, currentMoveIndex, jumpToMove]);

  const stepForward = useCallback(() => {
    if (!record) return;
    if (currentMoveIndex >= record.moves.length) return;
    jumpToMove(currentMoveIndex + 1);
  }, [record, currentMoveIndex, jumpToMove]);

  const goToStart = useCallback(() => {
    if (!record || currentMoveIndex <= 0) return;
    jumpToMove(0);
  }, [record, currentMoveIndex, jumpToMove]);

  const goToEnd = useCallback(() => {
    if (!record || currentMoveIndex >= record.moves.length) return;
    jumpToMove(record.moves.length);
  }, [record, currentMoveIndex, jumpToMove]);

  const changeSpeed = useCallback((speed: PlaybackSpeed) => {
    setPlaybackSpeed(speed);
  }, []);

  const togglePlay = useCallback(() => {
    if (!record || record.moves.length === 0) return;
    onManualNavigation?.(isPlaying ? undefined : 'play');
    if (isPlaying) {
      clearPlaybackTimer();
      setIsPlaying(false);
      return;
    }
    if (currentMoveIndex >= record.moves.length && !showMove(0)) return;
    setIsPlaying(true);
  }, [record, isPlaying, currentMoveIndex, clearPlaybackTimer, showMove, onManualNavigation]);

  // Auto-play timer
  useEffect(() => {
    if (!isPlaying || !record) {
      return;
    }

    if (currentMoveIndex >= record.moves.length) {
      setIsPlaying(false);
      return;
    }

    const delay = Math.max(MIN_DELAY_MS, BASE_DELAY_MS / playbackSpeed);

    // The enclosing More disclosure can close without unmounting this panel.
    const disclosure = contentRef.current?.closest('details');
    const pauseIfClosed = () => {
      if (disclosure && !disclosure.open) {
        clearPlaybackTimer();
        setIsPlaying(false);
        return true;
      }
      return false;
    };
    disclosure?.addEventListener('toggle', pauseIfClosed);
    const advance = () => {
      if (isSidebarPlaybackBlocked()) {
        setIsPlaying(false);
        return;
      }
      // Native toggle events are queued, so the final tick can race the close.
      if (pauseIfClosed()) return;

      const nextIndex = Math.min(currentMoveIndex + 1, record.moves.length);
      // At 4x the next step replaces the carrier after 250 ms. Leave 50 ms
      // for the first and last animation frames of this recorded slide.
      if (!showMove(nextIndex, playbackSpeed === 4 ? delay - 50 : undefined)) return;

      if (nextIndex >= record.moves.length) {
        setIsPlaying(false);
      }
    };

    const cancel = schedulePlaybackStep(delay, advance, () => setIsPlaying(false));
    cancelStepRef.current = cancel;

    return () => {
      disclosure?.removeEventListener('toggle', pauseIfClosed);
      cancel();
      if (cancelStepRef.current === cancel) {
        cancelStepRef.current = null;
      }
    };
  }, [isPlaying, playbackSpeed, currentMoveIndex, record, showMove, clearPlaybackTimer]);

  // Keyboard shortcuts (only when a replay is active)
  useEffect(() => {
    if (!inReplayMode) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      // The replay still owns the board, but hidden controls must not trap page navigation.
      if (
        e.key !== 'Escape' &&
        (!contentRef.current || contentRef.current.closest('details:not([open])'))
      )
        return;
      if (!shouldHandlePlaybackKey(e, 'sidebar', scrubber.current)) return;

      switch (e.key) {
        case 'ArrowLeft':
          e.preventDefault();
          stepBack();
          break;
        case 'ArrowRight':
          e.preventDefault();
          stepForward();
          break;
        case ' ':
          e.preventDefault();
          togglePlay();
          break;
        case 'Home':
          e.preventDefault();
          goToStart();
          break;
        case 'End':
          e.preventDefault();
          goToEnd();
          break;
        case 'Escape':
          e.preventDefault();
          leaveReplay();
          break;
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [inReplayMode, stepBack, stepForward, togglePlay, goToStart, goToEnd, leaveReplay]);

  /**
   * Load a specific game for replay by fetching history + details and projecting
   * them into the canonical GameRecord + Move[] that the shared replay engine
   * understands.
   */
  const loadReplayForGame = useCallback(
    async (selected: GameSummary) => {
      const gameId = selected.id;
      const markStale = () => setStaleRecordings((ids) => new Set(ids).add(gameId));
      clearPlaybackTimer();

      clearActiveReplay();
      const request = new AbortController();
      const before = activeHumanGame(hostGame);
      activeReplay.current = { request, selected, before };
      let opened = false;
      setIsLoadingReplay(true);
      setReplayError(null);

      // More closes immediately, but its queued toggle hasn't necessarily
      // unmounted us yet. Neither a late recording nor an error owns the board.
      const stillSelected = () => {
        if (request !== activeReplay.current?.request) return false;
        // The engine can accept a move before the host has rendered it.
        if (
          contentRef.current?.closest('details')?.open === false ||
          (before && hostSession && playedSince(before, hostSession.getGameState()))
        ) {
          cancelReplayLoad();
          return false;
        }
        return true;
      };

      try {
        const [history, details]: [GameHistoryResponse, GameDetailsResponse] =
          await readWithDeadline(
            request,
            'The replay request timed out. Select the game to try again.',
            // The list can outlive a change of sign-in in another tab.
            // Keep both reads with the player who opened it.
            (signal) =>
              Promise.all([
                gameApi.getGameHistory(gameId, signal, userId),
                gameApi.getGameDetails(gameId, signal, userId),
              ])
          );

        if (!stillSelected()) return;
        // A live or unrelated read tells us nothing about the selected row.
        if (
          history.gameId !== gameId ||
          details.id !== gameId ||
          !isTerminalReplayStatus(details.status)
        ) {
          throw new Error('The recording does not match the selected game. Please try again.');
        }
        // The same moves may be legal on several boards. Compare configured
        // seats, including AI, even when the list only knows one account.
        const boardChanged = details.boardType !== selected.boardType;
        if (boardChanged || details.maxPlayers !== selected.maxPlayers) {
          markStale();
          const field = boardChanged ? 'board' : 'number of seats';
          throw new Error(
            `The ${field} does not match the selected game. Retry or refresh the list.`
          );
        }
        const { record: nextRecord, movesForDisplay: nextMoves } = adaptHistoryToGameRecord(
          history,
          details
        );
        // History and details can agree on an older, legal prefix. Do not
        // publish that position as the end of the selected recording.
        if (details.moveCount !== selected.moveCount) {
          markStale();
          throw new Error('The move count differs from the game list. Retry or refresh the list.');
        }
        if (winnerConflict(selected, details, history, nextRecord)) {
          markStale();
          throw new Error('The winner differs from the game list. Retry or refresh the list.');
        }
        if (history.result && endingConflict(selected, nextRecord)) {
          markStale();
          throw new Error('The ending differs from the game list. Retry or refresh the list.');
        }
        const replayMoveRecords = buildReplayMoveRecords(nextRecord, history);

        const initialIndex = nextRecord.moves.length;
        const final = updateStateForIndex(nextRecord, initialIndex);
        if (!final) return;
        setStaleRecordings((ids) => {
          if (!ids.has(gameId)) return ids;
          const remaining = new Set(ids);
          remaining.delete(gameId);
          return remaining;
        });

        setReplay({
          record: nextRecord,
          resultLabel: replayResultLabel(nextRecord, history.result, final.state),
        });
        setMovesForDisplay(nextMoves);
        setReplayMoves(replayMoveRecords);

        setCurrentMoveIndex(initialIndex);
        // The new move list is not in React state until the next render.
        triggerAnimationForIndex(nextMoves, initialIndex, final.rings);
        setIsPlaying(false);

        onReplayModeChange(true);
        opened = true;
      } catch (err) {
        if (!stillSelected()) return;
        setReplayError(replayReadMessage(err, 'Failed to load replay data for this game.'));
        setReplay(null);
        setMovesForDisplay([]);
        setReplayMoves([]);
        setFrame(null);
        onStateChange(null);
        onReplayModeChange(false);
      } finally {
        if (request === activeReplay.current?.request)
          finishReplayLoad(opened ? selected : undefined);
      }
    },
    [
      userId,
      hostSession,
      hostGame,
      cancelReplayLoad,
      clearPlaybackTimer,
      finishReplayLoad,
      clearActiveReplay,
      updateStateForIndex,
      triggerAnimationForIndex,
      onReplayModeChange,
      onStateChange,
    ]
  );

  // A player who continued the game should not have to wait for the old download.
  useLayoutEffect(() => {
    const before = activeReplay.current?.before;
    if (before && hostGame && playedSince(before, hostGame)) cancelReplayLoad();
  }, [hostGame, cancelReplayLoad]);

  // Retire the pending request when the player changes boards, seeks or opens Save or Load.
  // They can still open a new recording from the same history position.
  useLayoutEffect(() => {
    if (activeReplay.current?.request) cancelReplayLoad();
  }, [hostSession, hostHistoryIndex, positionDialogOpen, cancelReplayLoad]);

  // Select a game from the list
  const handleSelectGame = useCallback(
    (gameId: string) => {
      const selected = userGames.find((g) => g.id === gameId);
      if (!selected) return;
      onManualNavigation?.();
      setSelectedGameId(gameId);
      setSelectedGameSource(replaySource(selected));
      void loadReplayForGame(selected);
    },
    [userGames, loadReplayForGame, onManualNavigation]
  );

  function browseGames(next: ReplayGameQueryParams) {
    // Only retire a selection when navigating away from its row. A late
    // history or details response must not take over the new page.
    if (
      selectedGameId &&
      !gamePage(userGames, next).pageGames.some((g) => g.id === selectedGameId)
    ) {
      cancelReplayLoad();
      setReplayError(null);
    }
    setFilters(next);
  }

  const pause = useCallback(() => {
    clearPlaybackTimer();
    setIsPlaying(false);
  }, [clearPlaybackTimer]);
  useImperativeHandle(pauseRef, () => pause, [pause]);

  const forkAction = usePositionAction(currentState, pause, () => {
    if (currentState?.gameStatus === 'active' && currentState.currentPhase !== 'game_over') {
      // Keep the chosen position available if the opponent check is declined.
      pause();
      onManualNavigation?.();
      onForkFromPosition(currentState);
    }
  });

  // ═══════════════════════════════════════════════════════════════════════════
  // Derived collections for GameList & MoveInfo
  // ═══════════════════════════════════════════════════════════════════════════

  const { totalFiltered, pageLimit, pageOffset, pageGames, hasMore } = gamePage(userGames, filters);
  const listGames: ReplayGameMetadata[] = pageGames.map(mapSummaryToReplayMetadata);
  const refreshing = requestedBatch === 0;
  const listChanged =
    staleRecordings.size > 0 ||
    (batchInfo?.nextOffset === null &&
      (batchInfo.totalChanged || userGames.length !== batchInfo.total));

  const currentReplayMove: ReplayMoveRecord | null =
    currentMoveIndex > 0 && replayMoves.length >= currentMoveIndex
      ? replayMoves[currentMoveIndex - 1]
      : null;

  // Convert canonical Move list into the compact MoveHistory surface.
  const movesForHistory: Move[] = movesForDisplay;
  // Match SandboxBoardSection using the recording's board, even when the live board differs.
  const notationOptions = record
    ? { boardType: record.boardType, squareRankFromBottom: true }
    : undefined;

  // ═══════════════════════════════════════════════════════════════════════════
  // Render
  // ═══════════════════════════════════════════════════════════════════════════

  return (
    <div
      className={`border border-slate-700 rounded-2xl bg-slate-900/60 overflow-hidden ${className}`}
      data-testid="replay-panel"
    >
      {/* Header - always visible */}
      <button
        onKeyDown={preventHeldEnter}
        ref={headerRef}
        type="button"
        aria-expanded={!isCollapsed}
        onClick={() => {
          if (isLoadingReplay) cancelReplayLoad();
          if (isPlaying) {
            clearPlaybackTimer();
            setIsPlaying(false);
          }
          setIsCollapsed(!isCollapsed);
        }}
        className="w-full flex items-center justify-between p-3 hover:bg-slate-800/50 transition-colors"
      >
        <h2 className="font-semibold text-sm flex items-center gap-2">
          <svg className="w-4 h-4 text-emerald-400" fill="currentColor" viewBox="0 0 20 20">
            <path
              fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM9.555 7.168A1 1 0 008 8v4a1 1 0 001.555.832l3-2a1 1 0 000-1.664l-3-2z"
              clipRule="evenodd"
            />
          </svg>
          Game Replay
          {inReplayMode && (
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-900/50 text-emerald-300">
              Active
            </span>
          )}
        </h2>
        <svg
          className={`w-4 h-4 transition-transform ${isCollapsed ? '' : 'rotate-180'}`}
          fill="currentColor"
          viewBox="0 0 20 20"
        >
          <path
            fillRule="evenodd"
            d="M5.293 7.293a1 1 0 011.414 0L10 10.586l3.293-3.293a1 1 0 111.414 1.414l-4 4a1 1 0 01-1.414 0l-4-4a1 1 0 010-1.414z"
            clipRule="evenodd"
          />
        </svg>
      </button>

      {/* Content - collapsible */}
      {!isCollapsed && (
        <div ref={contentRef} className="px-3 pb-3 space-y-3">
          {isLoadingReplay && (
            <div className="flex items-center justify-between gap-2 text-xs text-slate-400">
              <span role="status">Preparing replay…</span>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => {
                  (selectedGameRef.current ?? headerRef.current)?.focus();
                  cancelReplayLoad();
                }}
                onKeyDown={preventHeldEnter}
                aria-label="Cancel loading replay"
              >
                Cancel
              </Button>
            </div>
          )}
          {replayError && !isLoadingReplay && (
            <InlineAlert
              variant="error"
              title="Replay unavailable"
              className="text-xs"
              role="alert"
            >
              {replayError}
            </InlineAlert>
          )}

          {/* Playback controls */}
          {!inReplayMode ? (
            // Browse mode - user game list
            <>
              <p className="text-xs text-slate-400">
                Browse and replay your completed backend games, including imported self-play
                records.
              </p>

              {!userId ? (
                <div className="text-xs text-slate-400 bg-slate-800/60 rounded px-2 py-2">
                  Log in to view and replay your completed games.
                </div>
              ) : (
                <>
                  {/* Filters */}
                  <GameFilters
                    filters={filters}
                    sources={userGames.map(replaySource)}
                    onFilterChange={browseGames}
                    className="mt-1"
                  />

                  {/* Game list */}
                  <div
                    ref={resultsRef}
                    role="region"
                    aria-label="Replay results"
                    aria-busy={listBusy}
                    tabIndex={-1}
                    className="rounded-lg focus-visible:ring-2 focus-visible:ring-emerald-400"
                  >
                    <GameList
                      games={refreshing ? [] : listGames}
                      idPrefixCounts={idPrefixCounts}
                      selectedGameId={selectedGameId}
                      selectedGameRef={selectedGameRef}
                      onSelectGame={handleSelectGame}
                      isLoading={refreshing || (!hasGames && isLoadingGames)}
                      error={hasGames || !gamesError ? null : gamesError.message}
                      total={totalFiltered}
                      offset={pageOffset}
                      limit={pageLimit}
                      hasMore={hasMore}
                      onPageChange={(offset) =>
                        browseGames({ ...filters, offset: Math.max(0, offset) })
                      }
                    />
                  </div>
                  {!hasGames && gamesError && (
                    <Button
                      type="button"
                      size="sm"
                      variant="secondary"
                      onKeyDown={preventHeldEnter}
                      ref={listActionRef}
                      onClick={(event) => {
                        prepareListAction(event.currentTarget);
                        setListRetry((n) => n + 1);
                      }}
                    >
                      Retry
                    </Button>
                  )}
                  {batchInfo && (listChanged || batchInfo.nextOffset !== null) && (
                    <div className="space-y-2 text-xs text-slate-400">
                      {listChanged ? (
                        <p role="status">The game list changed. Refresh to see the latest games.</p>
                      ) : (
                        <p>
                          Filters cover {userGames.length} of {batchInfo.total} completed games.
                        </p>
                      )}
                      {gamesError && (
                        <p role="alert" className="text-red-400">
                          {gamesError.offset === 0
                            ? 'Could not refresh games. Please try again.'
                            : 'Could not load older games. Please try again.'}
                        </p>
                      )}
                      <Button
                        type="button"
                        size="sm"
                        variant="secondary"
                        disabled={requestedBatch !== null}
                        aria-busy={requestedBatch !== null}
                        onKeyDown={preventHeldEnter}
                        ref={listActionRef}
                        onClick={(event) => {
                          prepareListAction(event.currentTarget, !listChanged);
                          if (listChanged) {
                            cancelReplayLoad();
                            setReplayError(null);
                          }
                          setRequestedBatch(listChanged ? 0 : batchInfo.nextOffset);
                        }}
                      >
                        {listChanged ? 'Refresh games' : 'Load older games'}
                      </Button>
                    </div>
                  )}
                </>
              )}
            </>
          ) : (
            // Replay mode - playback controls
            <>
              {/* Game info */}
              {record && (
                <div
                  ref={summaryRef}
                  role="group"
                  aria-label="Replay details"
                  tabIndex={-1}
                  className="text-xs text-slate-400 bg-slate-800/50 rounded px-2 py-1.5"
                >
                  <span className="font-medium text-slate-200">
                    {record.boardType} • {record.numPlayers}p
                  </span>
                  <span className="mx-2">|</span>
                  <span>{replay?.resultLabel}</span>
                  <span className="mx-2">|</span>
                  <span className="break-words">{formatReplaySource(selectedGameSource)}</span>
                </div>
              )}

              {record && !isLoadingReplay && !replayError && (
                <>
                  <PlaybackControls
                    scrubberRef={scrubber}
                    currentMove={currentMoveIndex}
                    totalMoves={totalMoves}
                    isPlaying={isPlaying}
                    playbackSpeed={playbackSpeed}
                    isLoading={false}
                    canStepForward={canStepForward}
                    canRestart={totalMoves > 0 && currentMoveIndex === totalMoves}
                    canStepBackward={canStepBack}
                    onStepForward={stepForward}
                    onStepBackward={stepBack}
                    onJumpToStart={goToStart}
                    onJumpToEnd={goToEnd}
                    onJumpToMove={jumpToMove}
                    onTogglePlay={togglePlay}
                    onSetSpeed={changeSpeed}
                    className="mt-1"
                  />

                  {/* Current move info */}
                  <div className="p-2 rounded-lg bg-slate-800/60 border border-slate-700">
                    <MoveInfo
                      move={currentReplayMove}
                      recordedMove={movesForHistory[currentMoveIndex - 1]}
                      joined={record.rulesOptions?.boardEdges === 'joined'}
                      moveNumber={currentMoveIndex}
                      notationOptions={notationOptions}
                    />
                  </div>

                  {/* Move history */}
                  {movesForHistory.length > 0 && (
                    <MoveHistory
                      moves={movesForHistory}
                      boardType={record.boardType}
                      notationOptions={notationOptions}
                      currentMoveIndex={currentMoveIndex - 1}
                      onMoveClick={(index) => jumpToMove(index + 1)}
                      maxHeight="max-h-32"
                    />
                  )}

                  {/* Action buttons */}
                  <div className="flex gap-2">
                    <Button
                      type="button"
                      {...forkAction}
                      ref={forkRef}
                      disabled={
                        currentState?.gameStatus !== 'active' ||
                        currentState.currentPhase === 'game_over'
                      }
                      size="sm"
                      className="flex-1 gap-1"
                      title={
                        currentState?.gameStatus === 'active'
                          ? 'Start playing from this position'
                          : 'Choose an earlier position to play from'
                      }
                    >
                      <svg className="w-3.5 h-3.5" fill="currentColor" viewBox="0 0 20 20">
                        <path
                          fillRule="evenodd"
                          d="M7.707 3.293a1 1 0 010 1.414L5.414 7H11a7 7 0 017 7v2a1 1 0 11-2 0v-2a5 5 0 00-5-5H5.414l2.293 2.293a1 1 0 11-1.414 1.414l-4-4a1 1 0 010-1.414l4-4a1 1 0 011.414 0z"
                          clipRule="evenodd"
                        />
                      </svg>
                      Fork
                    </Button>
                    <Button
                      type="button"
                      onKeyDown={preventHeldEnter}
                      onClick={leaveReplay}
                      variant="secondary"
                      size="sm"
                      className="flex-1"
                    >
                      Exit Replay
                    </Button>
                  </div>

                  {/* Keyboard hints */}
                  <div className="text-[10px] text-slate-500 text-center">
                    <kbd className="px-1 py-0.5 bg-slate-800 rounded">Space</kbd> play/pause
                    <span className="mx-1">|</span>
                    <kbd className="px-1 py-0.5 bg-slate-800 rounded">←</kbd>{' '}
                    <kbd className="px-1 py-0.5 bg-slate-800 rounded">→</kbd> step
                    <span className="mx-1">|</span>
                    <kbd className="px-1 py-0.5 bg-slate-800 rounded">Home</kbd> start
                    <span className="mx-1">|</span>
                    <kbd className="px-1 py-0.5 bg-slate-800 rounded">End</kbd> end
                    <span className="mx-1">|</span>
                    <kbd className="px-1 py-0.5 bg-slate-800 rounded">Esc</kbd> exit
                  </div>
                </>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}

export default ReplayPanel;
