import { useRef, useEffect } from 'react';
import { describeRecordedChoice } from '../adapters/decisionHistory';
import { formatMoveTypeLabel, positionlessMoveLabel } from '../utils/moveTypeLabels';
import {
  formatMove,
  formatPosition,
  formatLeft,
  formatWay,
  MoveNotationOptions,
} from '../../shared/engine/notation';
import { normalizeLegacyMoveType } from '../../shared/engine/legacy/legacyMoveTypes';
import type { Move, BoardType, GameHistoryEntry } from '../../shared/types/game';

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

export interface MoveHistoryProps {
  /** Array of moves from game state */
  moves: Move[];
  /** Board type for position notation formatting */
  boardType: BoardType;
  /** Zero-based move index. Use -1 for the opening or omit to follow the latest move. */
  currentMoveIndex?: number | undefined;
  /** Optional callback when a move is clicked (for future position review) */
  onMoveClick?: ((index: number) => void) | undefined;
  /** Maximum height for the scrollable area */
  maxHeight?: string | undefined;
  /** Optional class name for additional styling */
  className?: string | undefined;
  /**
   * Optional notation options to customize coordinate display.
   * When provided, these override the default notation derived from boardType.
   * Use this for sandbox contexts where the board labels use bottom-origin ranks.
   */
  notationOptions?: MoveNotationOptions | undefined;
}

/**
 * Alternative props using GameHistoryEntry for richer data
 */
export interface MoveHistoryFromEntriesProps {
  /** Array of history entries from game state */
  entries: GameHistoryEntry[];
  /** Board type for position notation formatting */
  boardType: BoardType;
  /** Current move index (0-based), usually entries.length - 1 for the latest */
  currentMoveIndex?: number | undefined;
  /** Optional callback when a move is clicked (for future position review) */
  onMoveClick?: ((index: number) => void) | undefined;
  /** Maximum height for the scrollable area */
  maxHeight?: string | undefined;
  /** Optional class name for additional styling */
  className?: string | undefined;
}

// ═══════════════════════════════════════════════════════════════════════════
// Helper Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Get a short notation for the move type
 */
function getMoveTypeSymbol(move: Move): string {
  if (move.type === 'line_formation') {
    return '━';
  }
  if (move.type === 'territory_claim') {
    return '◼';
  }

  const canonicalType = normalizeLegacyMoveType(move.type);
  switch (canonicalType) {
    case 'place_ring':
      return '◯'; // Ring symbol for placement
    case 'move_stack':
      return '→'; // Arrow for movement
    case 'overtaking_capture':
    case 'continue_capture_segment':
      return '×'; // Cross for capture
    case 'swap_sides':
      return '⇆'; // Swap symbol
    case 'skip_placement':
      return '−'; // Skip
    case 'skip_recovery':
      return '↻'; // Recovery skip
    case 'process_line':
    case 'choose_line_option':
      return '━'; // Line
    case 'choose_territory_option':
      return '◼'; // Territory
    default:
      return '•';
  }
}

function safeFormatPosition(
  pos: Move['to'] | Move['from'] | Move['captureTarget'],
  options: MoveNotationOptions
): string {
  if (
    !pos ||
    typeof pos.x !== 'number' ||
    typeof pos.y !== 'number' ||
    !Number.isFinite(pos.x) ||
    !Number.isFinite(pos.y)
  ) {
    return '?';
  }
  return formatPosition(pos, options);
}

/**
 * Format a move into compact notation
 */
function formatMoveCompact(move: Move, options: MoveNotationOptions): string {
  const typeSymbol = getMoveTypeSymbol(move);
  const canonicalType = normalizeLegacyMoveType(move.type);

  if (move.type === 'line_formation') {
    return `${typeSymbol} Line`;
  }
  if (move.type === 'territory_claim') {
    return `${typeSymbol} Territory`;
  }

  switch (canonicalType) {
    case 'place_ring': {
      const count = move.placementCount && move.placementCount > 1 ? `×${move.placementCount}` : '';
      const pos = safeFormatPosition(move.to, options);
      return `${typeSymbol}${pos}${count}`;
    }
    case 'move_stack': {
      if (move.from) {
        return `${safeFormatPosition(move.from, options)}${typeSymbol}${safeFormatPosition(move.to, options)}${formatWay(move)}${formatLeft(move)}`;
      }
      return `${typeSymbol}${safeFormatPosition(move.to, options)}`;
    }
    case 'overtaking_capture':
    case 'continue_capture_segment': {
      // A recorded target at either endpoint cannot identify the jumped stack.
      const from = safeFormatPosition(move.from, options);
      const target = safeFormatPosition(move.captureTarget, options);
      const to = safeFormatPosition(move.to, options);
      const over = target === from || target === to ? '?' : target;
      return `${from}${typeSymbol}${over}→${to}${formatWay(move)}${formatLeft(move)}`;
    }
    case 'process_line':
    case 'choose_line_option':
      return `${typeSymbol} Line`;
    case 'choose_territory_option':
      return `${typeSymbol} Territory`;
    default:
      try {
        return formatMove(move, options);
      } catch {
        return `${typeSymbol} ${move.type}`;
      }
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// Move Item Component
// ═══════════════════════════════════════════════════════════════════════════

interface MoveItemProps {
  move: Move;
  index: number;
  isCurrentMove: boolean;
  boardType: BoardType;
  onClick?: ((index: number) => void) | undefined;
  /** Optional notation options for custom coordinate display */
  notationOptions?: MoveNotationOptions | undefined;
}

function MoveItem({
  move,
  index,
  isCurrentMove,
  boardType,
  onClick,
  notationOptions: explicitOptions,
}: MoveItemProps) {
  // Merge explicit notation options with boardType fallback
  const notationOptions: MoveNotationOptions = {
    ...explicitOptions,
    boardType: explicitOptions?.boardType ?? boardType,
  };
  const action = positionlessMoveLabel(move.type);
  const choice = describeRecordedChoice(move, notationOptions, 'compact');
  const notation = action
    ? `${getMoveTypeSymbol(move)} ${action}`
    : (choice ?? formatMoveCompact(move, notationOptions));
  // The generic continuation label omits the target and can describe two
  // different jumps with the same endpoints. Keep the row and title in sync.
  const capture = move.type === 'overtaking_capture' || move.type === 'continue_capture_segment';
  const label =
    choice ?? action ?? (capture ? `${formatMoveTypeLabel(move.type)} ${notation}` : null);
  const description = label
    ? `P${move.player}: ${label}`
    : (() => {
        try {
          return formatMove(move, notationOptions);
        } catch {
          return `P${move.player}: ${notation}`;
        }
      })();

  // Get player indicator color class
  const playerColorClass = (() => {
    switch (move.player) {
      case 1:
        return 'bg-p1';
      case 2:
        return 'bg-p2';
      case 3:
        return 'bg-p3';
      case 4:
        return 'bg-p4';
      default:
        return 'bg-slate-500';
    }
  })();

  return (
    <button
      type="button"
      className={`
        flex w-full items-center gap-2 rounded-lg px-2 py-1 text-left tabular-nums
        ${isCurrentMove ? 'bg-raised font-bold' : ''}
        ${onClick ? 'min-h-11 cursor-pointer hover:bg-raised' : 'cursor-default'}
      `}
      onClick={() => onClick?.(index)}
      disabled={!onClick}
      aria-current={isCurrentMove ? 'true' : undefined}
      title={`Move ${index + 1}: ${description}`}
    >
      {/* Move number */}
      <span className="w-7 text-right text-soft">{index + 1}.</span>

      {/* Player indicator */}
      <span
        className={`h-3 w-3 shrink-0 rounded-full shadow-[0_0_0_2px_var(--color-rim)] ${playerColorClass}`}
        aria-label={`Player ${move.player}`}
      />

      {/* Move notation */}
      <span
        className={
          choice || capture ? 'min-w-0 whitespace-normal break-words text-left' : 'truncate'
        }
      >
        {notation}
      </span>
    </button>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// Main Component
// ═══════════════════════════════════════════════════════════════════════════

/**
 * MoveHistory Component
 *
 * Displays a compact, scrollable list of moves in chess-like notation.
 * Highlights the current move and auto-scrolls to keep it visible.
 *
 * @example
 * ```tsx
 * <MoveHistory
 *   moves={gameState.moveHistory}
 *   boardType={gameState.boardType}
 *   currentMoveIndex={gameState.moveHistory.length - 1}
 *   onMoveClick={(index) => console.log('Review move', index)}
 * />
 * ```
 */
export function MoveHistory({
  moves,
  boardType,
  currentMoveIndex,
  onMoveClick,
  maxHeight = 'max-h-48',
  className = '',
  notationOptions,
}: MoveHistoryProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const currentMoveRef = useRef<HTMLDivElement>(null);

  // Follow the latest move by default. A replacement game can change the
  // highlighted row without changing its index. Cloned lists should not scroll.
  const effectiveCurrentIndex = currentMoveIndex ?? (moves?.length ?? 0) - 1;
  // At the opening no row is selected. Follow the first entry so switching
  // recordings also rewinds the list, while a refresh preserves manual scrolling.
  const scrollAnchorId = moves?.[effectiveCurrentIndex === -1 ? 0 : effectiveCurrentIndex]?.id;

  useEffect(() => {
    if (effectiveCurrentIndex === -1 && scrollRef.current) {
      scrollRef.current.scrollTop = 0;
      return;
    }
    if (currentMoveRef.current && scrollRef.current) {
      const container = scrollRef.current;
      const element = currentMoveRef.current;

      // Calculate if element is visible within the scroll container
      const containerRect = container.getBoundingClientRect();
      const elementRect = element.getBoundingClientRect();

      const isAboveViewport = elementRect.top < containerRect.top;
      const isBelowViewport = elementRect.bottom > containerRect.bottom;

      // Only scroll within the container, don't affect page scroll
      if ((isAboveViewport || isBelowViewport) && typeof container.scrollTo === 'function') {
        const scrollTop = element.offsetTop - container.offsetTop;
        container.scrollTo({
          top: Math.max(0, scrollTop - container.clientHeight / 2 + element.clientHeight / 2),
          behavior: 'smooth',
        });
      }
    }
  }, [effectiveCurrentIndex, scrollAnchorId]);

  if (!moves || moves.length === 0) {
    return (
      <div className={`grid gap-2 ${className}`} data-testid="move-history">
        <h3 className="text-lg">Moves</h3>
        <p className="text-soft">No moves yet.</p>
      </div>
    );
  }

  return (
    <div className={`grid gap-2 ${className}`} data-testid="move-history">
      <h3 className="text-lg">Moves</h3>

      <div
        ref={scrollRef}
        className={`${maxHeight} overflow-y-auto rounded-xl bg-deep p-1.5`}
        role="list"
        aria-label="Move history"
      >
        {moves.map((move, index) => (
          <div
            key={`${move.id ?? 'move'}-${index}`}
            ref={index === effectiveCurrentIndex ? currentMoveRef : undefined}
            role="listitem"
          >
            <MoveItem
              move={move}
              index={index}
              isCurrentMove={index === effectiveCurrentIndex}
              boardType={boardType}
              onClick={onMoveClick}
              notationOptions={notationOptions}
            />
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * MoveHistoryFromEntries Component
 *
 * Alternative component that works with GameHistoryEntry array
 * for richer move information.
 */
export function MoveHistoryFromEntries({
  entries,
  boardType,
  currentMoveIndex,
  onMoveClick,
  maxHeight = 'max-h-48',
  className = '',
}: MoveHistoryFromEntriesProps) {
  // Extract moves from entries safely
  const moves = Array.isArray(entries)
    ? entries
        .filter((entry): entry is GameHistoryEntry => Boolean(entry?.action))
        .map((entry) => entry.action)
    : [];

  return (
    <MoveHistory
      moves={moves}
      boardType={boardType}
      currentMoveIndex={currentMoveIndex}
      onMoveClick={onMoveClick}
      maxHeight={maxHeight}
      className={className}
    />
  );
}

export default MoveHistory;
