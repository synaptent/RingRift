import type { BoardType, RulesOptions } from '../../shared/types/game';
import { apiPath } from './apiBase';
import { DIFFICULTY_DESCRIPTORS } from './difficultyUx';

interface Tier {
  difficulty: number;
  board_type: string;
  num_players: number;
  availability: string;
  ai_type?: string;
  use_neural_net?: boolean;
  think_time_ms?: number;
  /** Rules a level of the new ladder is for. In other games the board has its ten usual levels. */
  rules?: Partial<RulesOptions>;
  artifacts?: { new_ladder?: { player?: string | null } };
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
  ['easy', 'Mostly random'],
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

export interface OfferedLevel {
  id: number;
  name: string;
  shortDescription: string;
  recommendedAudience?: string;
  /** Usual time for one answer. Only the new ladder's levels have it. */
  usualMs?: number;
}

/** The players of the new ladder, by the name the AI service gives them. */
const PLAYERS: Record<string, [name: string, what: string]> = {
  random: ['Beginner', 'Plays at random.'],
  best_of_3: ['First steps', 'Picks the best of three random turns.'],
  best_of_6: ['Newcomer', 'Picks the best of six random turns.'],
  quarter: ['Learner', 'Thinks about one turn in four and plays the others at random.'],
  half: ['Casual', 'Thinks about half of its turns and plays the others at random.'],
  mostly: ['Keen', 'Thinks about most of its turns and plays the others at random.'],
  heuristic: ['Apprentice', 'Looks for the best next step.'],
  careful: [
    'Careful',
    'Looks for the best next step, and in half of its turns checks that you cannot win at once.',
  ],
  greedy: ['Steady', 'Plays the best whole turn it finds, without looking ahead.'],
  tree_4: ['Curious', 'Tries out four ways the game could go on.'],
  tree_8: ['Eager', 'Tries out eight ways the game could go on.'],
  brs: ['Challenging', 'Looks ahead at your strongest reply.'],
  minimax_brief: ['Alert', 'Looks several steps ahead, but only for a moment.'],
  minimax: ['Tough', 'Looks several steps ahead.'],
  minimax_or_styles: [
    'Changeable',
    'Looks several steps ahead in half of its turns and plays one of six styles in the others.',
  ],
  styles: ['Many faces', 'Plays each game in one of six styles.'],
  alpha_beta: ['Expert', 'Compares whole turns and your answers to them.'],
  descent: ['Strong Expert', 'Follows the most promising turns further than the others.'],
  tree: ['Elite', 'Tries out thousands of ways the game could go on.'],
  gumbel: ['Master', 'Searches whole turns with a small trained network.'],
  best_first: [
    'Max Challenge',
    'Searches the best whole turns longer, with a small trained network.',
  ],
};

/**
 * Measured time for the slowest answer of a usual turn, in seconds, on the slower of the two
 * boards. The players that are not named here answer in less than one second.
 */
const USUAL_SECONDS: Record<string, number> = {
  brs: 1,
  minimax: 1,
  minimax_or_styles: 2,
  styles: 4,
  alpha_beta: 2,
  tree: 2,
};

/**
 * The levels to choose from: the new ladder's, if the AI service reports one for exactly these
 * rules, otherwise the usual ten.
 */
export function offeredLevels(
  data: unknown,
  board: BoardType,
  count: number,
  rules: RulesOptions
): readonly OfferedLevel[] {
  const all = (data as { tiers?: unknown } | null | undefined)?.tiers;
  if (!Array.isArray(all)) return DIFFICULTY_DESCRIPTORS;
  const rows = all
    .filter((row: Tier | null) => row?.board_type === board && row.num_players === count)
    .sort((a: Tier, b: Tier) => a.difficulty - b.difficulty) as Tier[];
  const needed = Object.entries(rows.find((row) => row.rules)?.rules ?? {});
  const fits = needed.every(([name, value]) => rules[name as keyof RulesOptions] === value);
  if (!needed.length || !fits || rows.some((row, i) => row.difficulty !== i + 1)) {
    return DIFFICULTY_DESCRIPTORS;
  }
  return rows.map(({ difficulty: id, ai_type, artifacts }) => {
    const player = artifacts?.new_ladder?.player ?? ai_type ?? '';
    const [name, shortDescription] = PLAYERS[player] ?? [`Level ${id}`, ''];
    return { id, name, shortDescription, usualMs: (USUAL_SECONDS[player] ?? 1) * 1000 };
  });
}

/** The practice opponent of the guided game. The name also marks its seats in a saved position. */
export const BEST_OF_TWO = 'Best of two';
