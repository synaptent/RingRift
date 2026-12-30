import {
  gameIdLabels,
  historyDate,
  historyResult,
  isCompletedPage,
  recordedReason,
} from '../utils/completedGames';
import {
  useCallback,
  useState,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  type MouseEvent,
} from 'react';
import { Link, useLocation, useNavigationType } from 'react-router-dom';
import { readWithDeadline } from '../utils/replayRead';
import { storedAccount } from '../utils/tokenAccount';
import { preventHeldEnter } from '../utils/playbackShortcuts';
import { useAuth } from '../contexts/AuthContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { gameApi, type GameSummary } from '../services/api';
import { GameHistorySkeleton } from '../components/Skeleton';
import { formatSummaryVictoryReason } from '../adapters/gameViewModels';
import type { User } from '../../shared/types/user';
import type { BoardType, GameResult } from '../../shared/types/game';

function downloadFile(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const a = document.createElement('a');
  const url = URL.createObjectURL(blob);
  try {
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
  } finally {
    a.remove();
    URL.revokeObjectURL(url);
  }
}

function csvField(value: unknown): string {
  const text = String(value ?? '');
  // CSV quoting preserves delimiters but spreadsheets may still interpret a
  // leading operator. Keep the original text (including spaces) after the prefix.
  const literal = /^[=+@-]/.test(text.trimStart()) ? "'" + text : text;
  return `"${literal.replace(/"/g, '""')}"`;
}

// Room capacity doesn't tell us how many people played. Older summaries can
// omit the count or retain just one account when AI seats couldn't be read.
function recordedPlayers({ playerCount, numPlayers, maxPlayers }: GameSummary): number | null {
  if (playerCount != null && numPlayers != null && playerCount !== numPlayers) return null;
  const count = playerCount ?? numPlayers;
  return count != null && Number.isInteger(count) && count >= 2 && count <= maxPlayers
    ? count
    : null;
}

function exportGames(
  games: GameSummary[],
  userId: string,
  format: 'csv' | 'json',
  filename: string
) {
  const rows = games.map((g) => ({
    date: historyDate(g.createdAt)?.toISOString() ?? '',
    board: BOARD_LABELS[g.boardType] ?? g.boardType,
    players: recordedPlayers(g),
    result: historyResult(g, userId),
    outcome: g.outcome || g.resultReason || '',
    moves: g.moveCount,
    rated: g.isRated == null ? null : g.isRated ? 'Yes' : 'No',
    gameId: g.id,
    // A structural stalemate can have a winner even though its stored outcome is draw.
    resultReason: g.resultReason ?? null,
  }));

  if (format === 'json') {
    downloadFile(JSON.stringify(rows, null, 2), `${filename}.json`, 'application/json');
  } else {
    const headers = Object.keys(rows[0] || {});
    const csv = [
      headers.join(','),
      ...rows.map((row) => Object.values(row).map(csvField).join(',')),
    ].join('\n');
    downloadFile(csv, `${filename}.csv`, 'text/csv');
  }
}

function HistoryDownloads({
  games,
  userId,
  total,
  page,
}: {
  games: GameSummary[];
  userId: string;
  total: number;
  page: number;
}) {
  const scopeId = useId();
  const partial = games.length < total;
  const filename = partial ? `ringrift-games-partial-page-${page}` : 'ringrift-games';
  const [error, setError] = useState<string | null>(null);

  function onDownload(format: 'csv' | 'json') {
    // These rows can outlive a sign-in change until the storage event arrives.
    if (storedAccount() !== userId) {
      setError('Could not confirm your account. Reload your history before downloading.');
      return;
    }
    try {
      exportGames(games, userId, format, filename);
      setError(null);
    } catch {
      setError(`Could not start the ${format.toUpperCase()} download. Try again.`);
    }
  }

  return (
    <div>
      <div className="flex items-center gap-1">
        <button
          type="button"
          aria-describedby={partial ? scopeId : undefined}
          onKeyDown={preventHeldEnter}
          onClick={() => onDownload('csv')}
          className="text-sm text-soft hover:text-slate-200 px-2 py-1 rounded border border-slate-700 hover:border-slate-600 transition-colors"
        >
          CSV
        </button>
        <button
          type="button"
          aria-describedby={partial ? scopeId : undefined}
          onKeyDown={preventHeldEnter}
          onClick={() => onDownload('json')}
          className="text-sm text-soft hover:text-slate-200 px-2 py-1 rounded border border-slate-700 hover:border-slate-600 transition-colors"
        >
          JSON
        </button>
      </div>
      {partial && (
        <p id={scopeId} className="mt-1 text-sm text-ink">
          Downloads include only {games.length} of {total} games.
        </p>
      )}
      {error && (
        <p role="alert" className="mt-1 text-sm text-red-400">
          {error}
        </p>
      )}
    </div>
  );
}

const PAGE_SIZE = 20;

const BOARD_LABELS: Record<string, string> = {
  square8: 'Square 8x8',
  square19: 'Square 19x19',
  hex8: 'Hex Small',
  hexagonal: 'Hex Large',
};

type ResultFilter = 'all' | 'wins' | 'losses' | 'draws' | 'abandoned' | 'unavailable';

const VICTORY_REASONS = new Set<GameResult['reason']>([
  'ring_elimination',
  'territory_control',
  'last_player_standing',
  'timeout',
  'resignation',
  'draw',
  'abandonment',
  'game_completed',
]);

function isVictoryReason(reason: string): reason is GameResult['reason'] {
  return VICTORY_REASONS.has(reason as GameResult['reason']);
}

export default function GameHistoryPage() {
  useDocumentTitle('Game History');
  const { user } = useAuth();
  // A different account must start with fresh rows, filters and pagination
  // before an export can become available.
  return user ? <AccountHistory key={user.id} user={user} /> : <GameHistorySkeleton />;
}

interface HistoryPage {
  games: GameSummary[];
  total: number;
  offset: number;
  adjacentIds: ReadonlySet<string>;
  shifted: boolean;
}

// Remember the last View link in this tab for the same history entry.
// Never restore the rows themselves or carry a position across sign-ins.
interface HistoryReturn extends Omit<HistoryPage, 'games'> {
  entry: string;
  gameId: string;
  boardFilter: BoardType | 'all';
  resultFilter: ResultFilter;
}

let historyReturns = new WeakMap<User, HistoryReturn>();

function AccountHistory({ user }: { user: User }) {
  const userId = user.id;
  const { key } = useLocation();
  const navigation = useNavigationType();
  const [resume] = useState(() => {
    const saved = historyReturns.get(user);
    return navigation === 'POP' && saved?.entry === key ? saved : undefined;
  });
  useLayoutEffect(() => {
    // A visit by another account must also discard the previous position.
    if (!resume) historyReturns = new WeakMap();
  }, [resume]);

  const [page, setPage] = useState<HistoryPage>({
    games: [],
    total: resume?.total ?? 0,
    offset: resume?.offset ?? 0,
    adjacentIds: resume?.adjacentIds ?? new Set(),
    shifted: resume?.shifted ?? false,
  });
  const { games, total, shifted } = page;
  const [offset, setOffset] = useState(page.offset);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [boardFilter, setBoardFilter] = useState<BoardType | 'all'>(resume?.boardFilter ?? 'all');
  const [resultFilter, setResultFilter] = useState<ResultFilter>(resume?.resultFilter ?? 'all');

  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let current = true;
    const controller = new AbortController();
    async function load() {
      setIsLoading(true);
      setError(null);
      try {
        const data = await readWithDeadline(
          controller,
          'Game history request timed out.',
          (signal) =>
            gameApi.getUserGames(
              userId,
              { limit: PAGE_SIZE, offset, status: 'completed', signal },
              userId
            )
        );
        if (!current) return;
        if (!isCompletedPage(data, PAGE_SIZE, offset)) {
          throw new Error('Invalid game history page');
        }
        const { games: rows, pagination } = data;
        // The last page may vanish between reads. Only ever go back to zero.
        if (!rows.length && offset > 0) {
          current = false;
          setOffset(0);
          return;
        }
        // Offset pages aren't a snapshot. A changed count or a repeated game
        // across pages means the player may have skipped a result. Keep the
        // warning until a fresh first page, but only ever export this response.
        setPage((previous) => {
          const total = pagination.total;
          if (offset === 0) {
            return { games: rows, total, offset, adjacentIds: new Set<string>(), shifted: false };
          }
          // Reloading a short page must still compare it with its neighbour.
          const adjacentIds =
            previous.offset === offset
              ? previous.adjacentIds
              : new Set(previous.games.map((game) => game.id));
          const shifted =
            previous.shifted ||
            previous.total !== total ||
            rows.some((row) => adjacentIds.has(row.id));
          return { games: rows, total, offset, adjacentIds, shifted };
        });
      } catch (err) {
        if (!current) return;
        console.error('Failed to fetch game history:', err);
        setError('Failed to load game history');
      } finally {
        if (current) setIsLoading(false);
      }
    }
    void load();
    return () => {
      current = false;
      controller.abort();
    };
  }, [userId, offset, attempt]);

  // Client-side filtering (board type and result) applied on top of server data.
  // For a large game library the backend should support these filters, but for
  // now this is simple and functional.
  const filtered = games.filter((g) => {
    if (boardFilter !== 'all' && g.boardType !== boardFilter) return false;
    if (resultFilter !== 'all') {
      const result = historyResult(g, userId);
      if (resultFilter === 'wins') return result === 'Win';
      if (resultFilter === 'losses') return result === 'Loss';
      if (resultFilter === 'abandoned') return result === 'Abandoned';
      if (resultFilter === 'unavailable') return result === 'Unavailable';
      return result === 'Draw';
    }
    return true;
  });

  const totalPages = Math.ceil(total / PAGE_SIZE);
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
  const incomplete = games.length < Math.min(PAGE_SIZE, total - offset);

  const loading = isLoading || (!error && page.offset !== offset);
  const rowId = useId();
  const container = useRef<HTMLDivElement>(null);
  const results = useRef<HTMLDivElement>(null);
  const returnLink = useRef<HTMLAnchorElement>(null);
  const restoring = useRef(Boolean(resume));

  const savePosition = useCallback(
    (gameId: string) => {
      historyReturns.set(user, {
        entry: key,
        gameId,
        boardFilter,
        resultFilter,
        offset,
        total: page.total,
        shifted: page.shifted,
        adjacentIds: page.adjacentIds,
      });
    },
    [user, key, boardFilter, resultFilter, offset, page]
  );

  // Browser Forward can reopen the game without another click on View.
  useLayoutEffect(() => {
    if (resume && !loading && !error) savePosition(resume.gameId);
  }, [resume, loading, error, savePosition]);

  function rememberGame(event: MouseEvent<HTMLAnchorElement>, gameId: string) {
    // Modified clicks can leave this tab on the history page.
    if (event.defaultPrevented || event.button !== 0) return;
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    savePosition(gameId);
  }

  // The same outer div survives the skeleton. Leave focus alone if the
  // player moved elsewhere while waiting, or a new account took over.
  function requestPage(button: HTMLButtonElement, nextOffset = offset) {
    if (button === document.activeElement) container.current?.focus({ preventScroll: true });
    if (nextOffset === offset) setAttempt((count) => count + 1);
    else {
      restoring.current = false;
      setOffset(nextOffset);
    }
  }

  useLayoutEffect(() => {
    if (loading) return;
    const active = document.activeElement;
    if (active === container.current || (restoring.current && active === document.body)) {
      const target = restoring.current ? returnLink.current : null;
      (target ?? results.current)?.focus();
    }
    // An error focuses the alert. A same-page retry still owes the player
    // their View link once the refreshed list is available.
    if (!error) restoring.current = false;
  }, [loading, error]);

  if (loading) {
    return (
      <div
        ref={container}
        tabIndex={-1}
        aria-busy="true"
        aria-label="Loading game history"
        role="status"
      >
        <GameHistorySkeleton />
      </div>
    );
  }

  // Keep the same identifier when a filter hides another game with the same prefix.
  const idLabels = gameIdLabels(games);

  return (
    <div ref={container} tabIndex={-1} className="mx-auto max-w-4xl pt-2 pb-10">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-6">
        <h1 className="mb-2 text-4xl leading-none font-extrabold break-words sm:text-5xl">
          Game History
        </h1>
        <div className="flex items-center gap-3">
          {!error && filtered.length > 0 && (
            <HistoryDownloads
              key={boardFilter + resultFilter}
              games={filtered}
              userId={userId}
              page={currentPage}
              total={total}
            />
          )}
          <Link
            to="/profile"
            className="text-base text-soft hover:text-slate-200 transition-colors"
          >
            Back to Profile
          </Link>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-3 mb-6">
        <select
          aria-label="Board type"
          value={boardFilter}
          onChange={(e) => setBoardFilter(e.target.value as BoardType | 'all')}
          className="min-h-11 rounded-xl border-2 border-slate-600 bg-slate-900 px-3 py-2 text-base text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
        >
          <option value="all">All Boards</option>
          <option value="square8">Square 8x8</option>
          <option value="square19">Square 19x19</option>
          <option value="hex8">Hex Small</option>
          <option value="hexagonal">Hex Large</option>
        </select>

        <select
          aria-label="Result"
          value={resultFilter}
          onChange={(e) => setResultFilter(e.target.value as ResultFilter)}
          className="min-h-11 rounded-xl border-2 border-slate-600 bg-slate-900 px-3 py-2 text-base text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
        >
          <option value="all">All Results</option>
          <option value="wins">Wins</option>
          <option value="losses">Losses</option>
          <option value="draws">Draws</option>
          <option value="abandoned">Abandoned</option>
          <option value="unavailable">Unavailable</option>
        </select>

        {!error && (
          <span className="ml-auto text-base text-soft self-center">{total} total games</span>
        )}
      </div>

      {error ? (
        <div ref={results} tabIndex={-1} className="text-center py-12" role="alert">
          <p className="text-red-400 mb-4">{error}</p>
          <button
            type="button"
            onClick={(event) => requestPage(event.currentTarget)}
            className="min-h-11 rounded-xl bg-slate-700 px-4 py-2 font-display font-bold text-ink hover:bg-slate-600"
          >
            Try Again
          </button>
          {offset > 0 && (
            <button
              type="button"
              onClick={(event) => requestPage(event.currentTarget, 0)}
              className="ml-3 text-ink underline"
            >
              Back to first page
            </button>
          )}
        </div>
      ) : (
        <div
          ref={results}
          tabIndex={-1}
          role="region"
          aria-label={
            totalPages > 1
              ? `Game history page ${currentPage} of ${totalPages}`
              : 'Game history results'
          }
        >
          {(shifted || incomplete) && (
            <div role="status" className="mb-4 text-base text-soft">
              <p>
                {shifted
                  ? 'Your history changed between pages. Some games may repeat or be missing.'
                  : 'This page returned fewer games than expected.'}
              </p>
              <button
                type="button"
                className="inline-flex min-h-11 items-center text-ink underline"
                onClick={(event) => requestPage(event.currentTarget, shifted ? 0 : offset)}
              >
                {shifted ? 'Refresh from first page' : 'Reload this page'}
              </button>
            </div>
          )}
          {filtered.length === 0 && (
            <div className="text-center py-12 text-soft bg-raised rounded-2xl border-2 border-transparent">
              {games.length === 0
                ? 'No completed games yet'
                : totalPages > 1
                  ? 'No games on this page match your filters. Try another page or change your filters.'
                  : 'No games match the selected filters'}
            </div>
          )}
          <div className="space-y-2">
            {filtered.map((game, index) => {
              const summaryId = `${rowId}-${index}`;
              const players = recordedPlayers(game);
              const result = historyResult(game, userId);
              const isWin = result === 'Win';
              const isLoss = result === 'Loss';
              const reason = recordedReason(game);
              // Draw is already a result, never an explanation for a win or loss.
              const reasonLabel =
                reason && reason !== 'draw' && result !== 'Abandoned'
                  ? isVictoryReason(reason)
                    ? formatSummaryVictoryReason(reason)
                    : reason
                  : null;

              return (
                <div
                  key={game.id}
                  className="p-4 bg-raised rounded-2xl border-2 border-transparent flex items-center justify-between hover:border-line transition-colors"
                >
                  <div id={summaryId} className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 mb-1">
                      <span
                        className={`text-base font-bold ${
                          isWin ? 'text-emerald-400' : isLoss ? 'text-red-400' : 'text-soft'
                        }`}
                      >
                        {isWin ? 'Victory' : isLoss ? 'Defeat' : result}
                      </span>
                      <span className="text-ink text-base">
                        {BOARD_LABELS[game.boardType] ?? game.boardType}
                      </span>
                      <span className="text-soft text-sm">
                        {players == null ? 'Player count unavailable' : `${players}p`}
                      </span>
                      {reasonLabel && (
                        <>
                          <span className="text-soft text-sm">{reasonLabel}</span>
                        </>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-soft">
                      <span>
                        {historyDate(game.createdAt)?.toLocaleDateString() ?? 'Date unavailable'}
                      </span>
                      <span>{game.moveCount} moves</span>
                      {game.isRated && <span className="text-amber-400 font-medium">Rated</span>}
                      <span title={game.id} className="font-mono [overflow-wrap:anywhere]">
                        Game ID {idLabels.get(game.id)}
                      </span>
                    </div>
                  </div>
                  <Link
                    ref={resume?.gameId === game.id ? returnLink : undefined}
                    onClick={(event) => rememberGame(event, game.id)}
                    aria-describedby={summaryId}
                    to={`/game/${game.id}`}
                    className="ml-3 inline-flex min-h-11 shrink-0 items-center rounded-xl bg-slate-700 px-4 font-display font-bold text-ink hover:bg-slate-600"
                  >
                    View
                  </Link>
                </div>
              );
            })}
          </div>

          {/* Filters apply to this page. Other pages may still have matches. */}
          {totalPages > 1 && (
            <div className="flex items-center justify-center gap-2 mt-6">
              <button
                type="button"
                disabled={offset === 0}
                onClick={(event) =>
                  requestPage(event.currentTarget, Math.max(0, offset - PAGE_SIZE))
                }
                className="min-h-11 rounded-xl bg-slate-700 px-4 font-display font-bold text-ink hover:bg-slate-600 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                Previous
              </button>
              <span className="text-base text-soft">
                Page {currentPage} of {totalPages}
              </span>
              <button
                type="button"
                disabled={offset + PAGE_SIZE >= total}
                onClick={(event) => requestPage(event.currentTarget, offset + PAGE_SIZE)}
                className="min-h-11 rounded-xl bg-slate-700 px-4 font-display font-bold text-ink hover:bg-slate-600 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                Next
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
