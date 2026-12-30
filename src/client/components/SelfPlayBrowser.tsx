/**
 * Browser for viewing and loading recorded self-play games.
 *
 * Displays games from SQLite databases recorded during CMA-ES training,
 * self-play soaks, and other AI training activities.
 */

import { apiPath } from '../utils/apiBase';
import { preventHeldEnter } from '../utils/playbackShortcuts';
import React, { useState, useEffect, useLayoutEffect, useRef, useCallback } from 'react';
import type { LoadableScenario } from '../sandbox/scenarioTypes';
import type { BoardType, Move, Position } from '../../shared/types/game';
import { captureFocusReturn, Dialog } from './ui/Dialog';
import { StatusBanner } from './ui/StatusBanner';
import { Button } from './ui/Button';

// API response types matching the backend service
interface SelfPlayGameSummary {
  gameId: string;
  boardType: string;
  numPlayers: number;
  winner: number | null;
  totalMoves: number;
  totalTurns: number;
  createdAt: string;
  completedAt: string | null;
  /** Null means neither status nor timestamp is available in this archive. */
  completed?: boolean | null;
  source: string | null;
  terminationReason: string | null;
  durationMs: number | null;
}

interface DatabaseInfo {
  path: string;
  name: string;
  gameCount: number;
  createdAt: string | null;
}

interface SelfPlayGameDetail extends SelfPlayGameSummary {
  initialState: unknown;
  moves: Array<{
    moveNumber: number;
    turnNumber: number;
    player: number;
    phase: string;
    moveType: string;
    move: Move;
    thinkTimeMs: number | null;
    engineEval: number | null;
  }>;
  players: Array<{
    playerNumber: number;
    playerType: string;
    aiType: string | null;
    aiDifficulty: number | null;
    aiProfileId: string | null;
    finalEliminatedRings: number | null;
    finalTerritorySpaces: number | null;
  }>;
}

export interface SelfPlayBrowserProps {
  isOpen: boolean;
  onClose: () => void;
  /** The sandbox can reject a downloaded timeline before replacing the current game. */
  onSelectGame: (
    scenario: LoadableScenario,
    signal: AbortSignal
  ) => void | Promise<void | { error: string }>;
}

/**
 * Normalize a recorded move from the self-play database into the canonical
 * Move surface expected by the sandbox engine.
 *
 * Preserve forced_elimination as its own action. Its cost and phase
 * differ from a territory payment.
 */
interface RawRecordedMove {
  type?: string;
  timestamp?: Date | string;
  from?: unknown;
  to?: unknown;
  player?: number;
  moveNumber?: number;
  thinkTime?: number;
  thinkTimeMs?: number;
  [key: string]: unknown;
}

function normalizeRecordedMove(rawMove: Move): Move {
  // Cast to a raw format that allows loose property access for normalization
  const recordedMove = rawMove as unknown as RawRecordedMove;

  const type = rawMove.type;

  const timestampRaw = recordedMove.timestamp;
  const parsedTimestamp =
    timestampRaw instanceof Date
      ? timestampRaw
      : typeof timestampRaw === 'string'
        ? new Date(timestampRaw)
        : null;
  const timestamp: Date =
    parsedTimestamp && !Number.isNaN(parsedTimestamp.getTime()) ? parsedTimestamp : new Date(0);

  const from: Position | undefined =
    recordedMove.from && typeof recordedMove.from === 'object'
      ? (recordedMove.from as Position)
      : undefined;

  const moveNumber = recordedMove.moveNumber;
  const thinkTime =
    typeof recordedMove.thinkTime === 'number' &&
    Number.isFinite(recordedMove.thinkTime) &&
    recordedMove.thinkTime >= 0
      ? recordedMove.thinkTime
      : typeof recordedMove.thinkTimeMs === 'number' &&
          Number.isFinite(recordedMove.thinkTimeMs) &&
          recordedMove.thinkTimeMs >= 0
        ? recordedMove.thinkTimeMs
        : 0;

  return {
    ...recordedMove,
    type,
    from,
    timestamp,
    thinkTime,
    moveNumber,
  } as Move;
}

// No recorded games are on the 10x10 board: only the practice board has it.
const BOARD_FILTER_LABELS: Record<Exclude<BoardType, 'square10'>, string> = {
  square8: 'Square 8x8',
  square19: 'Square 19x19',
  hex8: 'Hex 8 (small)',
  hexagonal: 'Hexagonal',
};

const PAGE_SIZE = 100;
const MAX_OFFSET = 100_000; // Matches GET /selfplay/games.
const ARCHIVE_TIMEOUT_MS = 30_000;
type ArchiveResult<T> = ({ success: true } & T) | { success: false; error?: string };
type ArchiveError = { message: string; retry: 'databases' | 'games' | SelfPlayGameSummary };

async function readArchive<T>(
  path: `/${string}`,
  label: string,
  owner: AbortSignal
): Promise<ArchiveResult<T>> {
  // Leave the owner's signal intact on timeout so the current request can
  // report the failure. A superseded owner ignores the result as usual.
  const transport = new AbortController();
  const cancel = () => {
    clearTimeout(timer);
    transport.abort();
  };
  owner.addEventListener('abort', cancel, { once: true });
  const timer = setTimeout(cancel, ARCHIVE_TIMEOUT_MS);
  const interrupted = new Promise<ArchiveResult<T>>((resolve) => {
    transport.signal.addEventListener(
      'abort',
      () =>
        resolve({
          success: false,
          error: `Loading ${label} timed out.`,
        }),
      { once: true }
    );
  });
  try {
    // Include JSON decoding even if the transport ignores abort.
    return await Promise.race([downloadArchive<T>(path, label, transport.signal), interrupted]);
  } finally {
    clearTimeout(timer);
    owner.removeEventListener('abort', cancel);
  }
}

async function downloadArchive<T>(
  path: `/${string}`,
  label: string,
  signal: AbortSignal
): Promise<ArchiveResult<T>> {
  const response = await fetch(apiPath(path), { signal });
  if (response.ok) {
    const data: ArchiveResult<T> = await response.json();
    if (data?.success === true) return data;
    return typeof data?.error === 'string'
      ? { success: false, error: data.error }
      : { success: false };
  }
  let error = `Failed to load ${label} (HTTP ${response.status})`;
  try {
    const data: Record<string, unknown> = await response.json();
    if (typeof data?.error === 'string' && data.error) error = data.error;
  } catch {
    // Preserve the status message for non-JSON error bodies.
  }
  return { success: false, error };
}

// Check fields used to identify or display an entry in both responses.
// The recording itself is checked separately when the player chooses Load.
function readableDatabase(db: DatabaseInfo): boolean {
  return (
    typeof db?.path === 'string' &&
    db.path.trim() !== '' &&
    typeof db.name === 'string' &&
    Number.isSafeInteger(db.gameCount) &&
    db.gameCount >= 0
  );
}

function readableGame(game: SelfPlayGameSummary): boolean {
  return (
    typeof game?.gameId === 'string' &&
    game.gameId.trim() !== '' &&
    typeof game.boardType === 'string' &&
    Object.prototype.hasOwnProperty.call(BOARD_FILTER_LABELS, game.boardType) &&
    [2, 3, 4].includes(game.numPlayers) &&
    Number.isSafeInteger(game.totalMoves) &&
    game.totalMoves >= 0 &&
    (game.winner == null ||
      (Number.isInteger(game.winner) && game.winner >= 1 && game.winner <= game.numPlayers)) &&
    (game.source == null || typeof game.source === 'string') &&
    (game.createdAt == null || typeof game.createdAt === 'string') &&
    (game.completedAt == null || typeof game.completedAt === 'string') &&
    (game.completed == null || typeof game.completed === 'boolean')
  );
}

export const SelfPlayBrowser: React.FC<SelfPlayBrowserProps> = ({
  isOpen,
  onClose,
  onSelectGame,
}) => {
  const [catalog, setCatalog] = useState<DatabaseInfo[]>([]);
  const databases = catalog.filter(readableDatabase);
  const [preferredDb, setPreferredDb] = useState<string | null>(null);
  const selectedDb = databases.find((db) => db.path === preferredDb)?.path ?? databases[0]?.path;
  const detailRequest = useRef<AbortController | null>(null);
  const [offset, setOffset] = useState(0);
  const [rows, setRows] = useState<SelfPlayGameSummary[]>([]);
  // Offsets count server rows. Never pull the lookahead game onto the
  // current page to fill a gap left by an unreadable entry.
  const page = rows.slice(0, PAGE_SIZE);
  const games = page.filter(readableGame);
  const partialPage = games.length !== page.length;
  const hasMore = rows.length > PAGE_SIZE;
  const atOffsetLimit = offset + PAGE_SIZE > MAX_OFFSET;
  const [loading, setLoading] = useState(false);
  const [loadingGame, setLoadingGame] = useState<string | null>(null);
  const [error, setError] = useState<ArchiveError | null>(null);
  const [databaseAttempt, retryDatabases] = React.useReducer((n) => n + 1, 0);
  const [gamesAttempt, retryGames] = React.useReducer((n) => n + 1, 0);

  // Filters
  const [boardTypeFilter, setBoardTypeFilter] = useState<BoardType | 'all'>('all');
  const [playerCountFilter, setPlayerCountFilter] = useState<number | 'all'>('all');
  // The archive treats an empty source as unfiltered. 'all' is a valid source name.
  const [sourceFilter, setSourceFilter] = useState('');
  const [hasWinnerFilter, setHasWinnerFilter] = useState<boolean | 'all'>('all');

  const fieldId = React.useId();
  const titleRef = useRef<HTMLHeadingElement | null>(null);
  const resultsRef = useRef<HTMLDivElement>(null);
  const retryRef = useRef<HTMLButtonElement>(null);
  const failedLoadRef = useRef<HTMLButtonElement>(null);
  const afterError = useRef<(() => void) | null>(null);

  // Dismiss returns to the recording. Retry can disable that row or
  // replace the whole list, so use the stable heading during a retry.
  function rememberErrorFocus(action: HTMLButtonElement, load?: HTMLButtonElement | null) {
    const restore = captureFocusReturn(action);
    afterError.current = () => {
      const target = load?.isConnected && !load.disabled ? load : titleRef.current;
      if (target) restore?.(target);
    };
  }

  useLayoutEffect(() => {
    // A list or recording request failed. Offer Retry only if the player is still waiting here.
    if (error && document.activeElement === resultsRef.current) retryRef.current?.focus();
    const restore = afterError.current;
    afterError.current = null;
    restore?.();
  }, [error]);

  // Load available databases
  useEffect(() => {
    if (!isOpen) {
      setCatalog([]);
      setOffset(0);
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;

    const loadDatabases = async () => {
      setLoading(true);
      setError(null);
      try {
        const data = await readArchive<{ databases: DatabaseInfo[] }>(
          '/selfplay/databases',
          'databases',
          signal
        );
        if (signal.aborted) return;
        if (
          data.success &&
          Array.isArray(data.databases) &&
          (!data.databases.length || data.databases.some(readableDatabase))
        ) {
          setCatalog(data.databases);
        } else {
          setError({
            message: (!data.success && data.error) || 'Failed to load databases',
            retry: 'databases',
          });
        }
      } catch (err) {
        if (signal.aborted) return;
        setError({ message: 'Failed to connect to server', retry: 'databases' });
        console.error('Failed to load databases:', err);
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    };

    loadDatabases();
    return () => controller.abort();
  }, [isOpen, databaseAttempt]);

  // Load games when database selection or filters change
  useEffect(() => {
    setRows([]);
    if (!isOpen || !selectedDb) return;
    const controller = new AbortController();
    const { signal } = controller;

    const loadGames = async () => {
      setLoading(true);
      setError(null);
      try {
        // The endpoint returns no total. Look ahead one row so an exact
        // multiple of the page size does not lead to a phantom next page.
        const params = new URLSearchParams({
          db: selectedDb,
          limit: String(PAGE_SIZE + 1),
          offset: String(offset),
        });
        if (boardTypeFilter !== 'all') params.set('boardType', boardTypeFilter);
        if (playerCountFilter !== 'all') params.set('numPlayers', String(playerCountFilter));
        if (sourceFilter) params.set('source', sourceFilter);
        if (hasWinnerFilter !== 'all') params.set('hasWinner', String(hasWinnerFilter));

        const data = await readArchive<{ games: SelfPlayGameSummary[] }>(
          `/selfplay/games?${params}`,
          'games',
          signal
        );
        if (signal.aborted) return;
        if (
          data.success &&
          Array.isArray(data.games) &&
          (!data.games.length || data.games.length > PAGE_SIZE || data.games.some(readableGame))
        ) {
          setRows(data.games);
        } else {
          setError({
            message: (!data.success && data.error) || 'Failed to load games',
            retry: 'games',
          });
        }
      } catch (err) {
        if (signal.aborted) return;
        setError({ message: 'Failed to load games', retry: 'games' });
        console.error('Failed to load games:', err);
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    };

    loadGames();
    return () => controller.abort();
  }, [
    isOpen,
    gamesAttempt,
    offset,
    selectedDb,
    boardTypeFilter,
    playerCountFilter,
    sourceFilter,
    hasWinnerFilter,
  ]);

  // A recording belongs only to the open browser and the result set it came from.
  useLayoutEffect(() => {
    setLoadingGame(null);
    return () => {
      detailRequest.current?.abort();
      detailRequest.current = null;
    };
  }, [
    isOpen,
    offset,
    selectedDb,
    boardTypeFilter,
    playerCountFilter,
    sourceFilter,
    hasWinnerFilter,
  ]);

  const handleLoadGame = useCallback(
    async (game: SelfPlayGameSummary, trigger?: HTMLButtonElement) => {
      if (!selectedDb) return;
      // The focused Load button will be disabled for the duration of this request.
      if (trigger === document.activeElement) resultsRef.current?.focus();

      detailRequest.current?.abort();
      const controller = new AbortController();
      detailRequest.current = controller;
      const { signal } = controller;
      setLoadingGame(game.gameId);
      setError(null);

      try {
        const data = await readArchive<{ game: SelfPlayGameDetail }>(
          `/selfplay/games/${encodeURIComponent(game.gameId)}?db=${encodeURIComponent(selectedDb)}`,
          'game',
          signal
        );
        if (signal.aborted) return;

        if (!data.success) {
          setError({ message: data.error || 'Failed to load game', retry: game });
          return;
        }

        const detail: SelfPlayGameDetail = data.game;
        if (
          !detail ||
          detail.gameId !== game.gameId ||
          detail.boardType !== game.boardType ||
          detail.numPlayers !== game.numPlayers
        ) {
          setError({ message: 'The recording does not match the selected game.', retry: game });
          return;
        }
        if (!readableGame(detail)) {
          setError({ message: 'Could not read the recording details.', retry: game });
          return;
        }

        // A recording can advance between list and detail reads. It cannot
        // lose actions or silently replace an already reported result.
        const completion = recordedCompletion(game);
        const updatedCompletion = recordedCompletion(detail);
        if (
          // A replacement archive can reuse an ID. Finalizing a game can
          // change its source, so compare that only when filtered.
          (game.createdAt && detail.createdAt !== game.createdAt) ||
          (sourceFilter && detail.source !== sourceFilter) ||
          detail.totalMoves < game.totalMoves ||
          (completion === true && updatedCompletion !== true) ||
          (completion === null && updatedCompletion === false) ||
          ((completion === true || game.winner != null) &&
            (detail.totalMoves !== game.totalMoves || detail.winner !== game.winner))
        ) {
          setError({
            message: 'The recording has changed. Retry to refresh the list.',
            retry: 'games',
          });
          return;
        }

        // Legacy zero-action snapshots can omit the array. Check the suffix
        // before closing the browser. The sandbox still verifies each move.
        const detailMoves = detail.moves ?? [];
        if (
          !Array.isArray(detailMoves) ||
          detailMoves.length !== detail.totalMoves ||
          detailMoves.some((row) => typeof row?.move?.type !== 'string' || !row.move.type.trim())
        ) {
          setError({ message: 'This recording has missing or extra actions.', retry: game });
          return;
        }

        const rawState = detail.initialState;
        if (!rawState || typeof rawState !== 'object' || Array.isArray(rawState)) {
          setError({ message: 'This recording has no readable starting position.', retry: game });
          return;
        }

        // Sanitize the initial state for sandbox consumption. Some self-play
        // databases (especially CMA-ES iterative runs) record initial_state_json
        // as a mid-game snapshot that already includes a non-empty moveHistory,
        // while the game_moves table only contains the suffix of moves from
        // that point onward. For /sandbox replay we want:
        // - move index 0 to represent "this snapshot as-is", and
        // - the recorded moves list to be the full canonical sequence from
        //   that snapshot forward.
        //
        // To avoid double-counting earlier moves, we drop any pre-populated
        // moveHistory/history from the serialized state here and treat the
        // DB's moves array as the complete canonical sequence for replay.
        interface RawStateData {
          moveHistory?: unknown[];
          history?: unknown[];
          [key: string]: unknown;
        }
        const sanitizedState: RawStateData = { ...rawState };
        if (Array.isArray(sanitizedState.moveHistory)) {
          sanitizedState.moveHistory = [];
        }
        if (Array.isArray(sanitizedState.history)) {
          sanitizedState.history = [];
        }

        const moveCount = `${detail.totalMoves} ${detail.totalMoves === 1 ? 'move' : 'moves'}`;
        const outcome = hasCompletedWin(detail) ? `Winner: P${detail.winner}` : outcomeNote(detail);

        // Convert to LoadableScenario format. We attach selfPlayMeta so hosts
        // can distinguish recorded self-play scenarios from other vectors and
        // optionally wire them into the ReplayPanel / history playback.
        const scenario: LoadableScenario = {
          id: `selfplay-${detail.gameId}`,
          name: `${detail.source || 'Self-Play'} Game (${detail.boardType}, ${detail.numPlayers}P)`,
          description: `Recorded ${formatDate(detail.createdAt)}. ${moveCount}, ${formatDuration(detail.durationMs)}. ${outcome}`,
          category: 'custom',
          tags: [
            detail.source || 'selfplay',
            typeof detail.terminationReason === 'string' && detail.terminationReason
              ? detail.terminationReason
              : 'unknown',
          ],
          boardType: detail.boardType as BoardType,
          playerCount: detail.numPlayers,
          createdAt: detail.createdAt,
          source: 'custom',
          state: sanitizedState as unknown as LoadableScenario['state'],
          selfPlayMeta: {
            dbPath: selectedDb,
            gameId: detail.gameId,
            totalMoves: detail.totalMoves,
            rows: detailMoves.map(({ moveNumber, phase, player, moveType }) => ({
              moveNumber,
              phase,
              player,
              moveType,
            })),
            // With unknown completion require the strict terminal check.
            completed: updatedCompletion !== false,
            winner: detail.winner,
            moves: detailMoves.map((m) => normalizeRecordedMove(m.move)),
          },
        };

        const result = await onSelectGame(scenario, signal);
        if (signal.aborted) return;
        if (result) {
          setError({ message: result.error, retry: game });
          return;
        }
        onClose();
      } catch (err) {
        if (signal.aborted) return;
        setError({ message: 'Failed to load game details', retry: game });
        console.error('Failed to load game:', err);
      } finally {
        if (!signal.aborted) {
          detailRequest.current = null;
          setLoadingGame(null);
        }
      }
    },
    [selectedDb, sourceFilter, onSelectGame, onClose]
  );

  function changePage(button: HTMLButtonElement, nextOffset: number) {
    // The pager can disappear or become disabled. Keep Tab one step from the new rows.
    if (document.activeElement === button) resultsRef.current?.focus();
    setOffset(nextOffset);
  }

  function retryFailedRequest(event: React.MouseEvent<HTMLButtonElement>) {
    if (!error) return;
    rememberErrorFocus(event.currentTarget);
    if (error.retry === 'databases') retryDatabases();
    else if (error.retry === 'games') retryGames();
    else void handleLoadGame(error.retry);
  }

  if (!isOpen) return null;

  // Extract unique sources from games for filter dropdown
  const uniqueSources = Array.from(
    new Set([...games.map((g) => g.source), sourceFilter].filter((s): s is string => Boolean(s)))
  );

  return (
    <Dialog
      isOpen={isOpen}
      onClose={onClose}
      labelledBy={`${fieldId}-title`}
      initialFocusRef={titleRef}
      className="bg-slate-900 rounded-2xl border border-slate-700 w-full max-w-4xl max-h-[85vh] flex flex-col shadow-2xl"
    >
      {/* Header */}
      <div className="p-4 border-b border-slate-700 flex justify-between items-center">
        <h2
          ref={titleRef}
          tabIndex={-1}
          id={`${fieldId}-title`}
          className="text-xl font-bold text-ink"
        >
          Self-Play Game Browser
        </h2>
        <button
          type="button"
          onClick={onClose}
          className="text-slate-400 hover:text-ink transition-colors p-1"
          aria-label="Close"
        >
          <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M6 18L18 6M6 6l12 12"
            />
          </svg>
        </button>
      </div>

      {/* Database Selector */}
      <div className="p-3 border-b border-slate-700">
        <label htmlFor={`${fieldId}-database`} className="block text-sm text-slate-400 mb-1">
          Database
        </label>
        <select
          id={`${fieldId}-database`}
          value={selectedDb || ''}
          onChange={(e) => {
            setOffset(0);
            setPreferredDb(e.target.value || null);
          }}
          className="w-full px-3 py-2 rounded-lg bg-slate-800 border border-slate-600 text-sm text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
          disabled={databases.length === 0}
        >
          {databases.length === 0 ? (
            <option value="">
              {loading
                ? 'Loading databases...'
                : error
                  ? 'Database list unavailable'
                  : 'No databases found'}
            </option>
          ) : (
            databases.map((db) => (
              <option key={db.path} value={db.path}>
                {db.name} ({db.gameCount} games)
              </option>
            ))
          )}
        </select>
      </div>

      {/* Filters */}
      <div className="p-3 border-b border-slate-700 flex gap-3 flex-wrap">
        <div>
          <label htmlFor={`${fieldId}-board`} className="block text-xs text-slate-400 mb-1">
            Board Type
          </label>
          <select
            id={`${fieldId}-board`}
            value={boardTypeFilter}
            onChange={(e) => {
              setOffset(0);
              setBoardTypeFilter(e.target.value as BoardType | 'all');
            }}
            className="px-3 py-1.5 rounded-lg bg-slate-800 border border-slate-600 text-sm text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
          >
            <option value="all">All</option>
            {Object.entries(BOARD_FILTER_LABELS).map(([type, label]) => (
              <option value={type} key={type}>
                {label}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label htmlFor={`${fieldId}-players`} className="block text-xs text-slate-400 mb-1">
            Players
          </label>
          <select
            id={`${fieldId}-players`}
            value={playerCountFilter}
            onChange={(e) => {
              setOffset(0);
              setPlayerCountFilter(e.target.value === 'all' ? 'all' : Number(e.target.value));
            }}
            className="px-3 py-1.5 rounded-lg bg-slate-800 border border-slate-600 text-sm text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
          >
            <option value="all">All</option>
            <option value="2">2P</option>
            <option value="3">3P</option>
            <option value="4">4P</option>
          </select>
        </div>
        <div>
          <label htmlFor={`${fieldId}-source`} className="block text-xs text-slate-400 mb-1">
            Source
          </label>
          <select
            id={`${fieldId}-source`}
            value={sourceFilter}
            onChange={(e) => {
              setOffset(0);
              setSourceFilter(e.target.value);
            }}
            className="px-3 py-1.5 rounded-lg bg-slate-800 border border-slate-600 text-sm text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
          >
            <option value="">All sources</option>
            {uniqueSources.map((src) => (
              <option key={src} value={src}>
                {src}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label htmlFor={`${fieldId}-outcome`} className="block text-xs text-slate-400 mb-1">
            Outcome
          </label>
          <select
            id={`${fieldId}-outcome`}
            value={String(hasWinnerFilter)}
            onChange={(e) => {
              setOffset(0);
              setHasWinnerFilter(e.target.value === 'all' ? 'all' : e.target.value === 'true');
            }}
            className="px-3 py-1.5 rounded-lg bg-slate-800 border border-slate-600 text-sm text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
          >
            <option value="all">All</option>
            <option value="true">Has Winner</option>
            <option value="false">No recorded winner</option>
          </select>
        </div>
      </div>

      {databases.length < catalog.length && (
        <StatusBanner variant="warning">Some databases could not be displayed.</StatusBanner>
      )}
      {partialPage && (
        <StatusBanner variant="warning">
          Some games could not be displayed on this page.
        </StatusBanner>
      )}

      {/* Error Message */}
      {error && (
        <div className="mx-4 mt-3">
          <StatusBanner
            variant="error"
            title="Error"
            actions={
              <>
                <Button
                  ref={retryRef}
                  onKeyDown={preventHeldEnter}
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={retryFailedRequest}
                >
                  Retry
                </Button>
                {typeof error.retry !== 'string' && (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={(event) => {
                      rememberErrorFocus(event.currentTarget, failedLoadRef.current);
                      setError(null);
                    }}
                  >
                    Dismiss
                  </Button>
                )}
              </>
            }
          >
            {error.message}
          </StatusBanner>
        </div>
      )}

      {(offset > 0 || page.length === PAGE_SIZE) && (
        <nav
          aria-label="Recording pages"
          className="px-4 pt-3 flex flex-wrap items-center justify-between gap-2 text-sm text-slate-400"
        >
          <Button
            type="button"
            size="sm"
            variant="secondary"
            disabled={loading || offset === 0}
            onClick={(event) => changePage(event.currentTarget, offset - PAGE_SIZE)}
          >
            Previous
          </Button>
          {!partialPage && games.length > 0 && (
            <span>
              {games.length === 1
                ? `Showing game ${offset + 1}`
                : `Showing ${offset + 1}–${offset + games.length}`}
            </span>
          )}
          <Button
            type="button"
            size="sm"
            variant="secondary"
            disabled={loading || !hasMore || atOffsetLimit}
            onClick={(event) => changePage(event.currentTarget, offset + PAGE_SIZE)}
          >
            Next
          </Button>
          {hasMore && atOffsetLimit && <span>Use filters to find older games.</span>}
        </nav>
      )}

      {/* Game List */}
      <div
        ref={resultsRef}
        role="region"
        aria-label="Recordings"
        aria-busy={loading}
        tabIndex={-1}
        className="flex-1 overflow-y-auto p-4"
      >
        {loading ? (
          <div className="text-center text-slate-400 py-8">Loading games...</div>
        ) : games.length === 0 && (error || partialPage) ? null : games.length === 0 ? (
          <div className="text-center text-slate-400 py-8">
            {offset > 0
              ? 'No more games on this page.'
              : selectedDb
                ? 'No games match your filters.'
                : 'Select a database to browse games.'}
          </div>
        ) : (
          <div className="space-y-2">
            {offset === 0 && page.length < PAGE_SIZE && (
              <div className="text-sm text-slate-400 mb-3">
                Showing {games.length} game{games.length !== 1 ? 's' : ''}
              </div>
            )}
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-slate-400 border-b border-slate-700">
                  <th className="py-2 px-2">Board</th>
                  <th className="py-2 px-2">Players</th>
                  <th className="py-2 px-2">Moves</th>
                  <th className="py-2 px-2">Result</th>
                  <th className="py-2 px-2">Source</th>
                  <th className="py-2 px-2">Date</th>
                  <th className="py-2 px-2"></th>
                </tr>
              </thead>
              <tbody>
                {games.map((game, index) => (
                  <tr key={game.gameId} className="border-b border-slate-800 hover:bg-slate-800/50">
                    <td className="py-2 px-2 text-ink">{game.boardType}</td>
                    <td className="py-2 px-2 text-ink">{game.numPlayers}P</td>
                    <td className="py-2 px-2 text-slate-300">{game.totalMoves}</td>
                    <td className="py-2 px-2">
                      {hasCompletedWin(game) ? (
                        <span className="text-emerald-400">P{game.winner}</span>
                      ) : (
                        <span className="text-slate-400">{outcomeNote(game)}</span>
                      )}
                    </td>
                    <td className="py-2 px-2 text-slate-400">{game.source || '-'}</td>
                    <td className="py-2 px-2 text-slate-400">
                      {formatDate(game.createdAt)}
                      <span
                        id={`${fieldId}-recording-${index}`}
                        className="block max-w-56 text-xs [overflow-wrap:anywhere]"
                      >
                        Game ID {game.gameId}
                      </span>
                    </td>
                    <td className="py-2 px-2">
                      <Button
                        type="button"
                        ref={error?.retry === game ? failedLoadRef : null}
                        aria-describedby={`${fieldId}-recording-${index}`}
                        onKeyDown={preventHeldEnter}
                        onClick={(event) => handleLoadGame(game, event.currentTarget)}
                        disabled={loadingGame === game.gameId}
                        size="sm"
                      >
                        {loadingGame === game.gameId ? 'Loading...' : 'Load'}
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </Dialog>
  );
};

function recordedCompletion(game: SelfPlayGameSummary): boolean | null {
  // Older readers expose only the timestamp, which can also be a last move time.
  return game.completed === undefined ? Boolean(game.completedAt) : game.completed;
}

function hasCompletedWin(game: SelfPlayGameSummary): boolean {
  return game.winner != null && recordedCompletion(game) === true;
}

function outcomeNote(game: SelfPlayGameSummary): string {
  // Keep the listed seat for replay verification even when the archive
  // reports it before the game ends or cannot confirm a finish.
  if (game.winner != null) {
    const status = game.completed === false ? 'Unfinished' : 'Completion unknown';
    return `${status} (P${game.winner} listed as winner)`;
  }
  const completed = recordedCompletion(game);
  if (completed === null) return 'Completion unknown';
  if (!completed) return 'Unfinished';
  const reason =
    typeof game.terminationReason === 'string'
      ? game.terminationReason.trim().replace(/_/g, ' ')
      : '';
  return reason ? `Completed without a winner (${reason})` : 'Completed without a winner';
}

function formatDate(isoDate: string): string {
  if (!isoDate) return 'Unknown date';
  try {
    const date = new Date(isoDate);
    if (Number.isNaN(date.getTime())) {
      return isoDate;
    }
    return date.toLocaleDateString('en-US', {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return isoDate;
  }
}

function formatDuration(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms) || ms < 0) return 'unknown duration';
  const seconds = Math.floor(ms / 1000);
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;
  return `${minutes}m ${remainingSeconds}s`;
}

export default SelfPlayBrowser;
