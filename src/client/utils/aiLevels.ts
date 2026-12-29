import type { BoardType } from '../../shared/types/game';
import { apiPath } from './apiBase';

interface Tier {
  difficulty: number;
  board_type: string;
  num_players: number;
  availability: string;
  ai_type?: string;
  use_neural_net?: boolean;
  think_time_ms?: number;
}

export function matchingTier(
  data: unknown,
  board: BoardType,
  count: number,
  level: number
): Tier | undefined {
  const rows = (data as { tiers?: unknown } | null)?.tiers;
  if (!Array.isArray(rows)) return;
  const selected = rows.filter(
    (row: Tier | null) =>
      row?.board_type === board && row.num_players === count && row.difficulty === level
  );
  return selected.length === 1 ? selected[0] : undefined;
}

/** Leave difficulty out for an inventory read. A new game must always run
 * the separate decision-level probe for the requested opponent. */
export async function readLevels(
  board: BoardType,
  count: number,
  signal: AbortSignal,
  level?: number
): Promise<unknown> {
  const params = new URLSearchParams({ boardType: board, numPlayers: String(count) });
  if (level !== undefined) params.set('difficulty', String(level));
  const response = await fetch(apiPath('/games/sandbox/ai/ladder/health?') + params, {
    signal,
    cache: 'no-store',
  });
  if (!response.ok) throw Error('AI status unavailable');
  return response.json();
}

const engines = new Map([
  ['random', 'Random'],
  ['heuristic', 'Heuristic'],
  ['minimax', 'Minimax'],
  ['descent', 'Descent'],
  ['mcts', 'MCTS'],
  ['gumbel_mcts', 'Gumbel MCTS'],
  ['brs', 'Best reply'],
  ['whole_turn', 'Whole-turn search'],
]);

export function describeLevel(tier: Tier | undefined) {
  let status = 'Unknown';
  switch (tier?.availability) {
    case 'available':
      status = 'Available';
      break;
    case 'unverified':
      status = 'Check at start';
      break;
    case 'missing_checkpoint':
      status = 'Model missing';
      break;
    case 'unconfigured':
      status = 'Not configured';
      break;
    case 'missing_profile':
    case 'quarantined':
    case 'checksum_mismatch':
    case 'load_failed':
      status = 'Unavailable';
      break;
  }
  const engine = tier?.ai_type && engines.get(tier.ai_type);
  const ms = tier?.think_time_ms;
  const time = typeof ms === 'number' && Number.isFinite(ms) && ms > 0 ? ms / 1000 + ' s' : null;
  const method = engine && tier?.use_neural_net === true ? engine + ' + network' : engine;
  return { status, method: method || '—', time };
}
