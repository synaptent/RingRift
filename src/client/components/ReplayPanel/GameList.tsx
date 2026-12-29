/**
 * GameList - Paginated table of games from the replay database.
 */

import { useLayoutEffect, useRef, type Ref } from 'react';
import { captureFocusReturn } from '../ui/Dialog';
import { preventHeldEnter } from '../../utils/playbackShortcuts';
import type { ReplayGameMetadata } from '../../types/replay';
import { countIdPrefixes, historyDate, SCORE_ENDING_LABEL } from '../../utils/completedGames';

export interface GameListProps {
  games: ReplayGameMetadata[];
  /** Count prefixes before filtering and paging, if the other pages are known. */
  idPrefixCounts?: ReadonlyMap<string, number>;
  selectedGameId: string | null;
  selectedGameRef?: Ref<HTMLButtonElement>;
  onSelectGame: (gameId: string) => void;
  isLoading?: boolean;
  error?: string | null;
  /** Total count of games matching filters */
  total: number;
  /** Current page offset */
  offset: number;
  /** Page size */
  limit: number;
  /** Whether there are more results */
  hasMore: boolean;
  onPageChange: (newOffset: number) => void;
  className?: string;
}

export function formatDate(dateStr: string): string {
  const date = historyDate(dateStr);
  if (!date) return '—';
  return date.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

const BOARD_LABELS = new Map([
  ['square8', '8×8'],
  ['square19', '19×19'],
  ['hex8', 'Hex 8'],
  ['hexagonal', 'Hex'],
]);

function formatBoardType(boardType: string): string {
  return BOARD_LABELS.get(boardType) ?? boardType;
}

const ENDING_LABELS = new Map([
  ['ring_elimination', SCORE_ENDING_LABEL],
  ['territory', 'Territory'],
  ['territory_control', 'Territory'],
  ['lps', 'LPS'],
  ['last_player_standing', 'LPS'],
  ['timeout', 'Timeout'],
  ['resignation', 'Resignation'],
  ['draw', 'Draw'],
  ['abandonment', 'Abandonment'],
  ['stalemate', 'Stalemate'],
  ['game_completed', 'Stalemate'],
]);

function formatTermination(reason: string | null): string {
  if (!reason) return '—';
  return ENDING_LABELS.get(reason) ?? reason;
}

export function GameList({
  games,
  idPrefixCounts,
  selectedGameId,
  selectedGameRef,
  onSelectGame,
  isLoading = false,
  error = null,
  total,
  offset,
  limit,
  hasMore,
  onPageChange,
  className = '',
}: GameListProps) {
  const safeLimit = Number.isFinite(limit) && limit >= 1 ? Math.floor(limit) : 1;
  const safeTotal = Number.isFinite(total) && total > 0 ? Math.floor(total) : 0;
  const safeOffset = Number.isFinite(offset) && offset > 0 ? Math.floor(offset) : 0;
  const currentPage = Math.floor(safeOffset / safeLimit) + 1;
  const totalPages = Math.ceil(safeTotal / safeLimit);

  const pageRef = useRef<HTMLDivElement>(null);
  const pagingButton = useRef<HTMLButtonElement | null>(null);
  const pageTarget = {
    ref: pageRef,
    role: 'group',
    'aria-label': 'Replay games',
    'aria-busy': isLoading,
    tabIndex: -1,
  };

  function changePage(button: HTMLButtonElement, next: number) {
    pagingButton.current = document.activeElement === button ? button : null;
    onPageChange(next);
  }

  useLayoutEffect(() => {
    const button = pagingButton.current;
    pagingButton.current = null;
    // Keep the pager focused for repeated steps. At an end or during a remote
    // load, move to the stable container so Tab reaches the first new game.
    const target = pageRef.current;
    if (!button || !target || (button.isConnected && !button.disabled)) return;
    if (document.activeElement === button || document.activeElement === document.body) {
      target.focus();
    } else {
      // A dialog opened from the pager may still own focus during the update.
      captureFocusReturn(button)?.(target);
    }
  }, [offset]);

  if (error) {
    return (
      <div {...pageTarget} className={`text-xs text-red-400 p-2 ${className}`}>
        Error: {error}
      </div>
    );
  }

  if (isLoading && games.length === 0) {
    return (
      <div {...pageTarget} className={`text-xs text-slate-400 p-2 ${className}`}>
        Loading games...
      </div>
    );
  }

  if (games.length === 0) {
    return (
      <div {...pageTarget} className={`text-xs text-slate-400 p-2 ${className}`}>
        No games found. Try adjusting your filters or run some self-play games.
      </div>
    );
  }

  const prefixCounts = idPrefixCounts ?? countIdPrefixes(games.map((game) => game.gameId));

  return (
    <div {...pageTarget} className={`space-y-2 ${className}`}>
      {/* Game list */}
      <div key={offset} className="max-h-48 overflow-y-auto space-y-1">
        {games.map((game) => {
          const isSelected = game.gameId === selectedGameId;
          const prefix = game.gameId.slice(0, 8);
          const showFullId = prefixCounts.get(prefix) !== 1;
          return (
            <button
              key={game.gameId}
              ref={isSelected ? selectedGameRef : undefined}
              type="button"
              onKeyDown={preventHeldEnter}
              onClick={() => onSelectGame(game.gameId)}
              className={`w-full text-left px-2 py-1.5 rounded-lg text-xs transition ${
                isSelected
                  ? 'bg-emerald-900/40 border border-emerald-500/50 text-emerald-100'
                  : 'bg-slate-800/60 border border-slate-700 text-slate-200 hover:border-slate-500'
              }`}
            >
              {showFullId && (
                <span className="block break-all font-mono text-[10px] text-slate-400">
                  {game.gameId}
                </span>
              )}
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  {!showFullId && (
                    <span className="font-mono text-[10px] text-slate-400 truncate max-w-[60px]">
                      {prefix}
                    </span>
                  )}
                  <span className="px-1.5 py-0.5 rounded bg-slate-700/80 text-[10px]">
                    {formatBoardType(game.boardType as string)}
                  </span>
                  {/* A damaged snapshot may retain only the human account and omit AI seats. */}
                  <span className="text-slate-400">
                    {game.numPlayers === 1 ? (
                      <>
                        <span aria-hidden="true" title="Player count unavailable">
                          ?P
                        </span>
                        <span className="sr-only">Player count unavailable</span>
                      </>
                    ) : (
                      `${game.numPlayers}P`
                    )}
                  </span>
                </div>
                <div className="flex items-center gap-2 text-[10px]">
                  {game.winner !== null && (
                    <span className="text-emerald-400">P{game.winner} won</span>
                  )}
                  <span className="text-slate-500">{game.totalMoves} moves</span>
                </div>
              </div>
              <div className="flex items-center justify-between gap-2 mt-0.5 text-[10px] text-slate-500">
                <span>{formatTermination(game.terminationReason)}</span>
                <span>{formatDate(game.createdAt)}</span>
              </div>
            </button>
          );
        })}
      </div>

      {/* Pagination */}
      <div className="flex items-center justify-between text-[10px] text-slate-400 pt-1 border-t border-slate-700">
        <span aria-live="polite">
          {safeTotal > 0
            ? `${Math.min(safeOffset + 1, safeTotal)}–${Math.min(safeOffset + games.length, safeTotal)} of ${safeTotal}`
            : '0 games'}
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={(event) =>
              changePage(event.currentTarget, Math.max(0, safeOffset - safeLimit))
            }
            disabled={safeOffset === 0}
            className="px-2 py-0.5 rounded border border-slate-600 disabled:opacity-40 disabled:cursor-not-allowed hover:border-slate-400"
            aria-label="Previous page"
          >
            ‹
          </button>
          <span className="px-2">
            {currentPage} / {totalPages || 1}
          </span>
          <button
            type="button"
            onClick={(event) => changePage(event.currentTarget, safeOffset + safeLimit)}
            disabled={!hasMore}
            className="px-2 py-0.5 rounded border border-slate-600 disabled:opacity-40 disabled:cursor-not-allowed hover:border-slate-400"
            aria-label="Next page"
          >
            ›
          </button>
        </div>
      </div>
    </div>
  );
}
