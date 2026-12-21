import { z } from 'zod';
import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { readWithDeadline } from '../utils/replayRead';
import { useAuth } from '../contexts/AuthContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { gameApi, type GameSummary } from '../services/api';
import { GameHistorySkeleton } from '../components/Skeleton';
import { formatVictoryReason } from '../adapters/gameViewModels';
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

function creationDate(value: GameSummary['createdAt']) {
  if (typeof value !== 'string' || !value) return null;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date : null;
}

function historyResult(game: GameSummary, userId: string) {
  if (game.winnerId === userId) return 'Win';
  return game.winnerId || game.winnerSeat != null ? 'Loss' : 'Draw';
}

function exportGames(games: GameSummary[], userId: string, format: 'csv' | 'json') {
  const rows = games.map((g) => ({
    date: creationDate(g.createdAt)?.toISOString() ?? '',
    board: BOARD_LABELS[g.boardType] ?? g.boardType,
    players: g.playerCount ?? g.maxPlayers,
    result: historyResult(g, userId),
    outcome: g.outcome || g.resultReason || '',
    moves: g.moveCount,
    rated: g.isRated ? 'Yes' : 'No',
    gameId: g.id,
  }));

  if (format === 'json') {
    downloadFile(JSON.stringify(rows, null, 2), 'ringrift-games.json', 'application/json');
  } else {
    const headers = Object.keys(rows[0] || {});
    const csv = [
      headers.join(','),
      ...rows.map((r) =>
        headers
          .map((h) => `"${String((r as Record<string, unknown>)[h] ?? '').replace(/"/g, '""')}"`)
          .join(',')
      ),
    ].join('\n');
    downloadFile(csv, 'ringrift-games.csv', 'text/csv');
  }
}

function HistoryDownloads({ games, userId }: { games: GameSummary[]; userId: string }) {
  const [error, setError] = useState<string | null>(null);

  function onDownload(format: 'csv' | 'json') {
    try {
      exportGames(games, userId, format);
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
          onClick={() => onDownload('csv')}
          className="text-xs text-slate-400 hover:text-slate-200 px-2 py-1 rounded border border-slate-700 hover:border-slate-600 transition-colors"
        >
          CSV
        </button>
        <button
          type="button"
          onClick={() => onDownload('json')}
          className="text-xs text-slate-400 hover:text-slate-200 px-2 py-1 rounded border border-slate-700 hover:border-slate-600 transition-colors"
        >
          JSON
        </button>
      </div>
      {error && (
        <p role="alert" className="mt-1 text-xs text-red-400">
          {error}
        </p>
      )}
    </div>
  );
}

const PAGE_SIZE = 20;

// Reject the whole page before showing or exporting a misleading partial result.
// Older games can lack dates, player counts or a human winner (AI victories).
const completedGame = z
  .object({
    id: z
      .string()
      .regex(/^[A-Za-z0-9._~-]{1,64}$/)
      .refine((id) => id !== '.' && id !== '..'),
    boardType: z.enum(['square8', 'square19', 'hex8', 'hexagonal']),
    status: z.literal('completed'),
    maxPlayers: z.number().int().min(2).max(4),
    playerCount: z.number().int().positive().nullish(),
    winnerId: z.string().regex(/^\S+$/).nullish(),
    winnerSeat: z.number().int().positive().nullish(),
    moveCount: z.number().int().nonnegative().safe(),
    isRated: z.boolean().optional(),
    outcome: z.string().nullish(),
    resultReason: z.string().nullish(),
  })
  .refine(
    (game) =>
      (game.playerCount ?? 0) <= game.maxPlayers && (game.winnerSeat ?? 0) <= game.maxPlayers
  );

const BOARD_LABELS: Record<string, string> = {
  square8: 'Square 8x8',
  square19: 'Square 19x19',
  hex8: 'Hex Small',
  hexagonal: 'Hex Large',
};

type ResultFilter = 'all' | 'wins' | 'losses' | 'draws';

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
  return user ? <AccountHistory key={user.id} userId={user.id} /> : <GameHistorySkeleton />;
}

function AccountHistory({ userId }: { userId: string }) {
  const [games, setGames] = useState<GameSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [boardFilter, setBoardFilter] = useState<BoardType | 'all'>('all');
  const [resultFilter, setResultFilter] = useState<ResultFilter>('all');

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
            gameApi.getUserGames(userId, { limit: PAGE_SIZE, offset, status: 'completed', signal })
        );
        if (!current) return;
        const { games: rows, pagination } = data;
        if (
          !Array.isArray(rows) ||
          rows.length > PAGE_SIZE ||
          !rows.every((row) => completedGame.safeParse(row).success) ||
          new Set(rows.map((row) => row.id)).size !== rows.length ||
          pagination?.offset !== offset ||
          pagination.limit !== PAGE_SIZE ||
          !Number.isSafeInteger(pagination.total) ||
          pagination.total < 0 ||
          (rows.length ? pagination.total < offset + rows.length : pagination.total > offset)
        ) {
          throw new Error('Invalid game history page');
        }
        // The last page may vanish between reads. Only ever go back to zero.
        if (!rows.length && offset > 0) {
          current = false;
          setOffset(0);
          return;
        }
        setGames(rows);
        setTotal(pagination.total);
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
      return result === 'Draw';
    }
    return true;
  });

  const totalPages = Math.ceil(total / PAGE_SIZE);
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;

  if (isLoading) {
    return <GameHistorySkeleton />;
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-4xl">
      <div className="flex items-center justify-between mb-6">
        <h1 className="text-2xl font-bold text-white">Game History</h1>
        <div className="flex items-center gap-3">
          {!error && filtered.length > 0 && (
            <HistoryDownloads key={boardFilter + resultFilter} games={filtered} userId={userId} />
          )}
          <Link
            to="/profile"
            className="text-sm text-slate-400 hover:text-slate-200 transition-colors"
          >
            Back to Profile
          </Link>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-3 mb-6">
        <select
          value={boardFilter}
          onChange={(e) => setBoardFilter(e.target.value as BoardType | 'all')}
          className="bg-slate-800 border border-slate-700 text-slate-200 text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-emerald-500"
        >
          <option value="all">All Boards</option>
          <option value="square8">Square 8x8</option>
          <option value="square19">Square 19x19</option>
          <option value="hex8">Hex Small</option>
          <option value="hexagonal">Hex Large</option>
        </select>

        <select
          value={resultFilter}
          onChange={(e) => setResultFilter(e.target.value as ResultFilter)}
          className="bg-slate-800 border border-slate-700 text-slate-200 text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-emerald-500"
        >
          <option value="all">All Results</option>
          <option value="wins">Wins</option>
          <option value="losses">Losses</option>
          <option value="draws">Draws</option>
        </select>

        {!error && (
          <span className="ml-auto text-sm text-slate-500 self-center">{total} total games</span>
        )}
      </div>

      {error ? (
        <div className="text-center py-12" role="alert">
          <p className="text-red-400 mb-4">{error}</p>
          <button
            type="button"
            onClick={() => setAttempt((previous) => previous + 1)}
            className="px-4 py-2 bg-slate-700 hover:bg-slate-600 text-slate-200 rounded-lg text-sm transition-colors"
          >
            Try Again
          </button>
          {offset > 0 && (
            <button
              type="button"
              onClick={() => setOffset(0)}
              className="ml-3 text-slate-300 underline"
            >
              Back to first page
            </button>
          )}
        </div>
      ) : (
        <>
          {filtered.length === 0 && (
            <div className="text-center py-12 text-slate-500 bg-slate-800/50 rounded-xl border border-slate-700">
              {games.length === 0
                ? 'No completed games yet'
                : totalPages > 1
                  ? 'No games on this page match your filters. Try another page or change your filters.'
                  : 'No games match the selected filters'}
            </div>
          )}
          <div className="space-y-2">
            {filtered.map((game) => {
              const result = historyResult(game, userId);
              const isWin = result === 'Win';
              const isDraw = result === 'Draw';
              const reason = game.outcome || game.resultReason;
              const reasonLabel = reason
                ? isVictoryReason(reason)
                  ? formatVictoryReason(reason)
                  : reason
                : null;

              return (
                <div
                  key={game.id}
                  className="p-4 bg-slate-800 rounded-lg border border-slate-700 flex items-center justify-between hover:border-slate-600 transition-colors"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2 mb-1 flex-wrap">
                      <span
                        className={`text-sm font-bold ${
                          isWin ? 'text-emerald-400' : isDraw ? 'text-slate-400' : 'text-red-400'
                        }`}
                      >
                        {isWin ? 'Victory' : isDraw ? 'Draw' : 'Defeat'}
                      </span>
                      <span className="text-slate-500 text-xs">|</span>
                      <span className="text-slate-300 text-sm">
                        {BOARD_LABELS[game.boardType] ?? game.boardType}
                      </span>
                      <span className="text-slate-500 text-xs">|</span>
                      <span className="text-slate-400 text-xs">
                        {game.playerCount ?? game.maxPlayers}p
                      </span>
                      {reasonLabel && (
                        <>
                          <span className="text-slate-500 text-xs">|</span>
                          <span className="text-slate-400 text-xs">{reasonLabel}</span>
                        </>
                      )}
                    </div>
                    <div className="flex items-center gap-3 text-xs text-slate-500">
                      <span>
                        {creationDate(game.createdAt)?.toLocaleDateString() ?? 'Date unavailable'}
                      </span>
                      <span>{game.moveCount} moves</span>
                      {game.isRated && <span className="text-amber-500/70 font-medium">Rated</span>}
                    </div>
                  </div>
                  <Link
                    to={`/game/${game.id}`}
                    className="ml-3 px-3 py-1.5 bg-slate-700 hover:bg-slate-600 text-white text-xs font-medium rounded transition-colors flex-shrink-0"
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
                onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                className="px-3 py-1.5 text-sm bg-slate-800 border border-slate-700 rounded text-slate-300 hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                Previous
              </button>
              <span className="text-sm text-slate-400">
                Page {currentPage} of {totalPages}
              </span>
              <button
                type="button"
                disabled={offset + PAGE_SIZE >= total}
                onClick={() => setOffset(offset + PAGE_SIZE)}
                className="px-3 py-1.5 text-sm bg-slate-800 border border-slate-700 rounded text-slate-300 hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                Next
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
