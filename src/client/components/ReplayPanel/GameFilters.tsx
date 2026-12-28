/**
 * GameFilters - Filter dropdowns for browsing stored games.
 *
 * Provides board type, player count, outcome, and source filters.
 */

import type { RecordSource } from '../../../shared/types/gameRecord';
import { SCORE_ENDING_LABEL } from '../../utils/completedGames';
import type { ReplayGameQueryParams } from '../../types/replay';

export interface GameFiltersProps {
  filters: ReplayGameQueryParams;
  onFilterChange: (filters: ReplayGameQueryParams) => void;
  /** Additional sources seen in the account's unfiltered history. */
  sources?: readonly (string | undefined)[];
  className?: string;
}

const BOARD_TYPE_OPTIONS = [
  { value: '', label: 'All Boards' },
  { value: 'square8', label: '8×8' },
  { value: 'square19', label: '19×19' },
  { value: 'hex8', label: 'Hex 8' },
  { value: 'hexagonal', label: 'Hex' },
];

const PLAYER_COUNT_OPTIONS = [
  { value: '', label: 'Any Players' },
  { value: '2', label: '2 Players' },
  { value: '3', label: '3 Players' },
  { value: '4', label: '4 Players' },
];

const TERMINATION_OPTIONS = [
  { value: '', label: 'Any Outcome' },
  { value: 'ring_elimination', label: SCORE_ENDING_LABEL },
  { value: 'territory', label: 'Territory' },
  { value: 'last_player_standing', label: 'Last Standing' },
  { value: 'timeout', label: 'Timeout' },
  { value: 'resignation', label: 'Resignation' },
  { value: 'draw', label: 'Draw' },
  { value: 'abandonment', label: 'Abandonment' },
  { value: 'stalemate', label: 'Stalemate' },
];

const SOURCE_LABELS = new Map<string, string>(
  Object.entries({
    online_game: 'Online game',
    human_vs_ai: 'Human vs AI',
    self_play: 'Self-play',
    sandbox: 'Sandbox',
    tournament: 'Tournament',
    manual_import: 'Manual import',
    soak_test: 'Soak test',
    cmaes_optimization: 'CMA-ES optimization',
  } satisfies Record<RecordSource | 'sandbox', string>)
);

// A replay can come from an import even when the server supplied no source.
// Use the same labels in the open recording and its source filter.
export function formatReplaySource(source: string | null | undefined): string {
  if (!source?.trim()) return 'Source unavailable';
  return SOURCE_LABELS.get(source) ?? `Other (${source})`;
}

export function GameFilters({
  filters,
  onFilterChange,
  sources = [],
  className = '',
}: GameFiltersProps) {
  const sourceLabels = new Map(SOURCE_LABELS);
  const candidateSources = filters.source ? [...sources, filters.source] : sources;
  for (const source of candidateSources) {
    if (typeof source === 'string' && source.trim() && !sourceLabels.has(source)) {
      sourceLabels.set(source, formatReplaySource(source));
    }
  }

  const handleChange = (key: keyof ReplayGameQueryParams, value: string) => {
    const newFilters = { ...filters };
    if (value === '') {
      delete newFilters[key];
    } else if (key === 'num_players') {
      const parsed = Number(value);
      if (Number.isInteger(parsed) && parsed > 0) {
        newFilters[key] = parsed;
      } else {
        delete newFilters[key];
      }
    } else {
      (newFilters as Record<string, string | number | undefined>)[key] = value;
    }
    // Reset offset when filters change
    newFilters.offset = 0;
    onFilterChange(newFilters);
  };

  const selectClass =
    'px-2 py-1 text-xs rounded-lg border border-slate-600 bg-slate-800 text-slate-200 ' +
    'focus:outline-none focus:border-emerald-400 cursor-pointer';

  return (
    <div className={`flex flex-wrap gap-2 ${className}`}>
      <select
        value={filters.board_type ?? ''}
        onChange={(e) => handleChange('board_type', e.target.value)}
        className={selectClass}
        aria-label="Filter by board type"
      >
        {BOARD_TYPE_OPTIONS.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>

      <select
        value={filters.num_players?.toString() ?? ''}
        onChange={(e) => handleChange('num_players', e.target.value)}
        className={selectClass}
        aria-label="Filter by player count"
      >
        {PLAYER_COUNT_OPTIONS.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>

      <select
        value={filters.termination_reason ?? ''}
        onChange={(e) => handleChange('termination_reason', e.target.value)}
        className={selectClass}
        aria-label="Filter by outcome"
      >
        {TERMINATION_OPTIONS.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>

      <select
        value={filters.source ?? ''}
        onChange={(e) => handleChange('source', e.target.value)}
        className={selectClass}
        aria-label="Filter by source"
      >
        <option value="">Any Source</option>
        {Array.from(sourceLabels, ([value, label]) => (
          <option key={value} value={value}>
            {label}
          </option>
        ))}
      </select>
    </div>
  );
}
