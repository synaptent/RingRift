import { useState, useEffect, useEffectEvent, useLayoutEffect, useRef } from 'react';
import { z } from 'zod';
import { readWithDeadline } from '../utils/replayRead';
import { gameApi, type GameHistoryResponse, type GameHistoryMove } from '../services/api';
import { Badge } from './ui/Badge';
import { formatVictoryReason } from '../adapters/gameViewModels';
import { BoardView } from './BoardView';
import { MoveHistory } from './MoveHistory';
import { HistoryPlaybackPanel } from './HistoryPlaybackPanel';
import { reconstructStateAtMove } from '../../shared/engine/replayHelpers';
import { adaptHistoryToGameRecord } from '../services/ReplayService';
import type { GameRecord } from '../../shared/types/gameRecord';
import type { GameState, Move } from '../../shared/types/game';
import { formatMoveTypeLabel, positionlessMoveLabel } from '../utils/moveTypeLabels';

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

export interface GameHistoryPanelProps {
  /** Game ID to fetch history for */
  gameId: string;
  /** Changes when a live move or the game result changes. */
  historyRevision?: string;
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

/**
 * Extract position description from move data
 */
function getPositionDescription(moveData: Record<string, unknown>): string {
  const parts: string[] = [];

  if (moveData.from && typeof moveData.from === 'object') {
    const from = moveData.from as { x: number; y: number; z?: number };
    parts.push(`from (${from.x},${from.y}${from.z !== undefined ? `,${from.z}` : ''})`);
  }

  if (moveData.to && typeof moveData.to === 'object') {
    const to = moveData.to as { x: number; y: number; z?: number };
    parts.push(`to (${to.x},${to.y}${to.z !== undefined ? `,${to.z}` : ''})`);
  }

  return parts.join(' → ');
}

// ═══════════════════════════════════════════════════════════════════════════
// Sub-Components
// ═══════════════════════════════════════════════════════════════════════════

interface MoveItemProps {
  move: GameHistoryMove;
}

function MoveItem({ move }: MoveItemProps) {
  const [expanded, setExpanded] = useState(false);

  const action = positionlessMoveLabel(move.moveType as Move['type']);
  const positionDesc = action ? '' : getPositionDescription(move.moveData);
  const hasDetails =
    Object.keys(move.moveData).length > 0 &&
    Object.keys(move.moveData).some((k) => !['id', 'type', 'player', 'from', 'to'].includes(k));

  const isAutoResolved = !!move.autoResolved;
  let autoResolvedText: string | null = null;
  let autoResolvedAriaLabel: string | null = null;

  if (isAutoResolved && move.autoResolved) {
    const reason = move.autoResolved.reason;

    let reasonDisplay: string;
    if (reason === 'timeout') reasonDisplay = 'timeout';
    else if (reason === 'disconnected') reasonDisplay = 'disconnect';
    else if (reason === 'fallback') reasonDisplay = 'fallback move';
    else reasonDisplay = reason;

    const baseLabel = `Auto-resolved (${reasonDisplay})`;
    autoResolvedText = baseLabel;

    const detailParts: string[] = [];
    if (move.autoResolved.choiceKind) {
      detailParts.push(String(move.autoResolved.choiceKind));
    }
    if (move.autoResolved.choiceType) {
      detailParts.push(String(move.autoResolved.choiceType));
    }

    if (detailParts.length > 0) {
      autoResolvedAriaLabel = `${baseLabel} – ${detailParts.join(' ')} decision`;
    } else {
      autoResolvedAriaLabel = baseLabel;
    }
  }

  return (
    <div className="border-b border-slate-700/50 last:border-b-0">
      <div
        className={`px-3 py-2 flex items-center gap-2 ${hasDetails ? 'cursor-pointer hover:bg-slate-800/50' : ''}`}
        onClick={() => hasDetails && setExpanded((prev) => !prev)}
        role={hasDetails ? 'button' : undefined}
        tabIndex={hasDetails ? 0 : undefined}
        onKeyDown={(e) => {
          if (hasDetails && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            setExpanded((prev) => !prev);
          }
        }}
      >
        {/* Move Number */}
        <span className="text-xs font-mono text-slate-500 w-8">#{move.moveNumber}</span>

        {/* Player */}
        <span className="text-xs font-semibold text-blue-400 w-16 truncate" title={move.playerName}>
          {move.playerName}
        </span>

        {/* Move Type + Auto-resolve badge (if present) */}
        <div className="text-xs text-slate-300 flex-1 flex items-center gap-2 min-w-0">
          <span className="truncate">{action ?? formatMoveType(move.moveType)}</span>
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
        {positionDesc && (
          <span className="text-xs text-slate-400 hidden sm:inline">{positionDesc}</span>
        )}

        {/* Timestamp */}
        <span className="text-[10px] text-slate-500">{formatTimestamp(move.timestamp)}</span>

        {/* Expand indicator */}
        {hasDetails && <span className="text-slate-500 text-xs">{expanded ? '▼' : '▶'}</span>}
      </div>

      {/* Expanded details */}
      {expanded && hasDetails && (
        <div className="px-3 py-2 bg-slate-800/30 text-xs">
          {action && (move.moveData.from != null || move.moveData.to != null) && (
            <p className="mb-1 text-slate-300">
              Stored coordinates are placeholders for this action.
            </p>
          )}
          <pre className="text-slate-400 overflow-x-auto whitespace-pre-wrap">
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
  historyRevision,
  defaultCollapsed = false,
  className = '',
  onError,
}: GameHistoryPanelProps) {
  const [collapsed, setCollapsed] = useState(defaultCollapsed);
  const [loading, setLoading] = useState(false);
  const [loadedHistory, setHistory] = useState<GameHistoryResponse | null>(null);
  // A room change renders before the reset effect runs.
  const history = loadedHistory?.gameId === gameId ? loadedHistory : null;
  const [error, setError] = useState<string | null>(null);
  const [reloadVersion, setReloadVersion] = useState(0);

  // Backend replay state (single-game, backend-history based).
  const [replayOpen, setReplayOpen] = useState(false);
  const [replayLoading, setReplayLoading] = useState(false);
  const [replayRecord, setReplayRecord] = useState<GameRecord | null>(null);
  const [replayMoves, setReplayMoves] = useState<Move[]>([]);
  const [replayGameState, setReplayGameState] = useState<GameState | null>(null);
  const [replayError, setReplayError] = useState<string | null>(null);
  const [currentMoveIndex, setCurrentMoveIndex] = useState(0);
  const [isViewingHistory, setIsViewingHistory] = useState(false);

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
    setReplayError(null);
    setReplayRecord(null);
    setReplayMoves([]);
    setReplayGameState(null);
    setCurrentMoveIndex(0);
    setIsViewingHistory(false);
  });

  useEffect(() => {
    setHistory(null);
    resetReplay();
  }, [gameId, historyRevision, reloadVersion]);

  const acceptHistory = useEffectEvent((data: GameHistoryResponse) => {
    // Reopening refetches the JSON even without a new live revision. Retain a
    // scrubbed replay only for an identical response, including rules and result.
    if ((replayRecord || replayError) && JSON.stringify(history) !== JSON.stringify(data)) {
      resetReplay();
    }
    setHistory(data);
  });

  // Refresh the expanded panel on a live update, game change or explicit retry.
  useEffect(() => {
    if (collapsed || !gameId) return;

    let cancelled = false;
    const controller = new AbortController();
    setReplayLoading(false);

    async function fetchHistory() {
      setLoading(true);
      setError(null);

      try {
        const data = await readWithDeadline(
          controller,
          'The move history request timed out.',
          (signal) => gameApi.getGameHistory(gameId, signal)
        );
        if (cancelled) return;
        if (data?.gameId !== gameId) {
          throw new Error('The move history does not match this game.');
        }
        if (!displayHistory.safeParse(data).success || data.moves.length !== data.totalMoves) {
          throw new Error('The move history is incomplete or invalid.');
        }
        acceptHistory(data);
      } catch (err) {
        if (!cancelled) {
          const errorMessage = err instanceof Error ? err.message : 'Failed to load history';
          setError(errorMessage);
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
  }, [gameId, collapsed, historyRevision, reloadVersion]);

  // Recompute reconstructed GameState when replay record or index changes.
  useEffect(() => {
    if (!replayRecord || !replayOpen) {
      setReplayGameState(null);
      return;
    }

    const effectiveIndex = isViewingHistory ? currentMoveIndex : replayRecord.moves.length;

    try {
      const next = reconstructStateAtMove(replayRecord, effectiveIndex);
      setReplayGameState(next);
      setReplayError(null);
    } catch (err) {
      // Log for devs while surfacing a compact message in the UI.

      console.error('Failed to reconstruct replay state from backend history', err);
      setReplayGameState(null);
      setReplayError(
        err instanceof Error && err.message.startsWith('Cannot replay move')
          ? err.message
          : 'Failed to reconstruct game state for replay.'
      );
    }
  }, [replayRecord, replayOpen, currentMoveIndex, isViewingHistory]);

  const retryMetadata = replayOpen && !replayRecord && !!replayError;
  const handleToggleReplay = async () => {
    if (!history || history.moves.length === 0) {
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
    setReplayLoading(true);
    setReplayError(null);

    try {
      const details = await readWithDeadline(request, 'The replay request timed out.', (signal) =>
        gameApi.getGameDetails(gameId, signal)
      );
      if (request !== replayRequest.current) return;
      const { record, movesForDisplay } = adaptHistoryToGameRecord(history, details);
      setReplayRecord(record);
      setReplayMoves(movesForDisplay);
      setCurrentMoveIndex(record.moves.length);
      setIsViewingHistory(false);
      setReplayOpen(true);
    } catch (err) {
      if (request !== replayRequest.current) return;
      setReplayOpen(true);
      const message =
        err instanceof Error ? err.message : 'Failed to load replay metadata for this game';
      setReplayError(message);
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
    setIsViewingHistory(true);
    setCurrentMoveIndex(Math.max(0, Math.min(Math.round(index) + 1, replayRecord.moves.length)));
  };

  const hasReplaySnapshots = !!replayRecord && !!replayGameState;

  // At step zero no move has been played. MoveHistory reserves undefined
  // for following the most recent move, so the opening uses index -1.
  const activeMoveIndex = isViewingHistory ? currentMoveIndex - 1 : undefined;

  return (
    <div
      className={`border border-slate-700 rounded-lg bg-slate-900/70 overflow-hidden ${className}`}
      data-testid="game-history-panel"
    >
      {/* Header */}
      <button
        className="w-full px-4 py-3 flex items-center justify-between bg-slate-800/50 hover:bg-slate-800/70 transition-colors"
        onClick={() => {
          // Keep the previous board off screen until the refresh is accepted.
          if (collapsed && gameId) setLoading(true);
          setCollapsed(!collapsed);
        }}
        aria-expanded={!collapsed}
        aria-controls="game-history-content"
      >
        <div className="flex items-center gap-2">
          <span className="text-sm font-semibold text-slate-200">Move History</span>
          {history && <span className="text-xs text-slate-400">({history.totalMoves} moves)</span>}
        </div>
        <span className="text-slate-400">{collapsed ? '▶' : '▼'}</span>
      </button>

      {/* Content */}
      {!collapsed && (
        <div
          id="game-history-content"
          className="max-h-80 overflow-y-auto"
          role="region"
          aria-label="Move history"
        >
          {/* Terminal result summary, when available */}
          {history?.result && !loading && !error && (
            <div className="px-4 py-2 border-b border-slate-700/50 bg-slate-900/60 text-xs text-slate-200 flex items-center justify-between">
              <span className="font-semibold">
                Result: {formatVictoryReason(history.result.reason)}
              </span>
              {history.result.winner !== undefined && history.result.winner !== null && (
                <span className="text-slate-400">Winner: P{history.result.winner}</span>
              )}
            </div>
          )}

          {/* Backend replay entry point for finished games */}
          {history && history.result && history.moves.length > 0 && !loading && !error && (
            <div className="px-4 py-3 border-b border-slate-700/50 bg-slate-900/50 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-200">Replay this game</span>
                <button
                  type="button"
                  className="px-2 py-1 text-[11px] rounded bg-blue-600 text-white hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed"
                  onClick={handleToggleReplay}
                  disabled={replayLoading}
                  data-testid="open-replay-button"
                >
                  {retryMetadata ? 'Retry replay' : replayOpen ? 'Hide replay' : 'Replay'}
                </button>
              </div>

              {(replayOpen || replayLoading) && (
                <div className="mt-2 space-y-3" data-testid="backend-replay-panel">
                  {replayLoading && (
                    <div role="status" className="text-[11px] text-slate-400">
                      Preparing replay…
                    </div>
                  )}

                  {replayError && !replayLoading && (
                    <div className="text-[11px] text-red-400">
                      Replay unavailable: {replayError}
                    </div>
                  )}

                  {!replayLoading && !replayError && replayRecord && (
                    <>
                      <HistoryPlaybackPanel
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
                          <div className="flex flex-1 justify-center items-start min-w-0 overflow-clip border-t border-slate-800 pt-3 md:border-t-0 md:border-r md:pr-3">
                            <BoardView
                              fitParent
                              boardType={replayGameState.boardType}
                              board={replayGameState.board}
                              showCoordinateLabels={replayGameState.boardType === 'square8'}
                              showMovementGrid={false}
                              showLineOverlays={false}
                              showTerritoryRegionOverlays={false}
                            />
                          </div>
                          <div className="w-full md:w-56">
                            <MoveHistory
                              moves={replayMoves}
                              boardType={replayRecord.boardType}
                              currentMoveIndex={activeMoveIndex}
                              onMoveClick={handleMoveClick}
                              maxHeight="max-h-48"
                            />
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
            <div className="px-4 py-8 text-center">
              <div className="animate-spin w-6 h-6 border-2 border-slate-600 border-t-blue-500 rounded-full mx-auto mb-2"></div>
              <span className="text-xs text-slate-400">Loading history...</span>
            </div>
          )}

          {/* Error state */}
          {error && !loading && (
            <div className="px-4 py-6 text-center">
              <div className="text-red-400 text-sm mb-2">⚠ {error}</div>
              <button
                className="text-xs text-blue-400 hover:text-blue-300 underline"
                onClick={() => {
                  // Clear previous history and error, then trigger a refetch.
                  setHistory(null);
                  setError(null);
                  setReloadVersion((v) => v + 1);
                }}
              >
                Retry
              </button>
            </div>
          )}

          {/* Empty state */}
          {!loading && !error && history && history.moves.length === 0 && (
            <div className="px-4 py-6 text-center text-slate-400 text-sm">
              No moves recorded yet.
            </div>
          )}

          {/* Move list */}
          {!loading && !error && history && history.moves.length > 0 && (
            <div className="divide-y divide-slate-700/30">
              {history.moves.map((move) => (
                <MoveItem key={`${move.moveNumber}-${move.playerId}`} move={move} />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default GameHistoryPanel;
