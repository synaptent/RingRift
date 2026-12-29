import type {
  GameHistoryEntry,
  GameResult,
  BoardType,
  RulesOptions,
} from '../../shared/types/game';
import { toEventLogViewModel, type EventLogViewModel } from '../adapters/gameViewModels';

// ═══════════════════════════════════════════════════════════════════════════
// Props Types
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Legacy props interface for backward compatibility.
 * Components can pass raw domain data which will be transformed internally.
 */
export interface GameEventLogLegacyProps {
  history: GameHistoryEntry[];
  /**
   * Optional stream of system-level events (phase changes, connection
   * transitions, choice prompts) recorded by the hosting page.
   */
  systemEvents?: string[];
  victoryState?: GameResult | null;
  rulesOptions?: RulesOptions | undefined;
  maxEntries?: number;
  /** Board type for position formatting (defaults to square8) */
  boardType?: BoardType;
  /** When true, square board ranks are computed from the bottom (chess style) */
  squareRankFromBottom?: boolean;
}

/**
 * New view model props interface.
 * Components pass pre-transformed view model for maximum decoupling.
 */
export interface GameEventLogViewModelProps {
  /** Pre-transformed view model from useEventLogViewModel or toEventLogViewModel */
  viewModel: EventLogViewModel;
}

/**
 * Combined props type supporting both legacy and view model interfaces.
 * When viewModel is provided, legacy props are ignored.
 */
export type GameEventLogProps = GameEventLogLegacyProps | GameEventLogViewModelProps;

// ═══════════════════════════════════════════════════════════════════════════
// Type Guards
// ═══════════════════════════════════════════════════════════════════════════

function isViewModelProps(props: GameEventLogProps): props is GameEventLogViewModelProps {
  return 'viewModel' in props && props.viewModel !== undefined;
}

// ═══════════════════════════════════════════════════════════════════════════
// Legacy Transformation Functions (kept for backward compatibility)
// ═══════════════════════════════════════════════════════════════════════════

const DEFAULT_MAX_ENTRIES = 40;

/**
 * Convert legacy props to view model for internal use.
 * Delegates to the canonical toEventLogViewModel adapter so that both
 * backend and sandbox hosts share identical event formatting.
 */
function toLegacyViewModel(props: GameEventLogLegacyProps): EventLogViewModel {
  const {
    history,
    systemEvents = [],
    victoryState,
    maxEntries,
    boardType,
    squareRankFromBottom,
  } = props;

  // Default squareRankFromBottom based on board type if not explicitly provided
  const effectiveBoardType = boardType ?? 'square8';
  const effectiveSquareRankFromBottom =
    squareRankFromBottom ?? (effectiveBoardType === 'square8' || effectiveBoardType === 'square19');

  return toEventLogViewModel(history, systemEvents, victoryState ?? null, {
    maxEntries: maxEntries ?? DEFAULT_MAX_ENTRIES,
    rulesOptions: props.rulesOptions,
    boardType: effectiveBoardType,
    squareRankFromBottom: effectiveSquareRankFromBottom,
  });
}

// ═══════════════════════════════════════════════════════════════════════════
// Component
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Game Event Log Component
 *
 * Displays game history, system events, and victory messages in a scrollable list.
 *
 * Supports two usage patterns:
 *
 * 1. Legacy (backward compatible):
 * ```tsx
 * <GameEventLog
 *   history={gameState.history}
 *   systemEvents={eventLog}
 *   victoryState={victoryState}
 * />
 * ```
 *
 * 2. View Model (recommended for new code):
 * ```tsx
 * const viewModel = useEventLogViewModel({ systemEvents, maxEntries: 30 });
 * <GameEventLog viewModel={viewModel} />
 * ```
 */
export function GameEventLog(props: GameEventLogProps) {
  // Determine which props interface is being used
  const viewModel: EventLogViewModel = isViewModelProps(props)
    ? props.viewModel
    : toLegacyViewModel(props);

  const { entries, victoryMessage: _victoryMessage, hasContent } = viewModel;

  // Separate entries by type for structured rendering
  const victoryEntry = entries.find((e) => e.type === 'victory');
  const moveEntries = entries.filter((e) => e.type === 'move');
  const systemEntries = entries.filter((e) => e.type === 'system');

  return (
    <div
      className="grid gap-2"
      data-testid="game-event-log"
      role="log"
      aria-live="polite"
      aria-labelledby="game-event-log-title"
    >
      <h3 id="game-event-log-title" className="text-lg">
        Game log
      </h3>

      {!hasContent && <p className="text-soft">No events yet.</p>}

      {hasContent && (
        <div className="grid max-h-64 gap-3 overflow-y-auto rounded-xl bg-deep p-3">
          {victoryEntry && <p className="font-bold">{victoryEntry.text}</p>}

          {moveEntries.length > 0 && (
            <div>
              <h4 className="mb-1 font-bold">Recent moves</h4>
              <ul className="grid gap-1">
                {moveEntries.map((entry) => (
                  <li key={entry.key}>{entry.text}</li>
                ))}
              </ul>
            </div>
          )}

          {systemEntries.length > 0 && (
            <div>
              <h4 className="mb-1 font-bold">Connection and rules</h4>
              <ul className="grid gap-1 text-soft">
                {systemEntries.map((entry) => (
                  <li key={entry.key}>{entry.text}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
