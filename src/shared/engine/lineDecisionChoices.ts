/**
 * Human-facing line decisions.
 *
 * A line_order decision lists process_line moves for exact-length lines and,
 * for each overlength line, its choose_line_option variants (collapse the
 * whole line and pay one ring, or collapse one minimum segment for free).
 * Hosts with a person at the seat ask in two steps: which line (when there is
 * more than one), then which reward (when that line has more than one
 * variant). The rules say the overlength choice must never default silently.
 */
import type {
  LineOrderChoice,
  LineRewardChoice,
  Move,
  PlayerChoice,
  PlayerChoiceResponse,
  Position,
} from '../types/game';

export interface LineDecisionGroup {
  /** Sorted cell keys of the line. */
  key: string;
  positions: Position[];
  /** The moves for this line, in the decision's order. */
  moves: Move[];
}

type LineRewardOption = LineRewardChoice['options'][number];

// On every RingRift board (square and hex, where z = -x - y), (x, y) uniquely
// identifies a cell, ensuring 2D and 3D hex representations group identically.
const lineKeyOf = (positions: Position[]) =>
  positions
    .map((p) => `${p.x},${p.y}`)
    .sort()
    .join('|');

/** Group a line decision's moves by the line they process. */
export function groupLineDecisionOptions(options: Move[]): LineDecisionGroup[] {
  const groups: LineDecisionGroup[] = [];
  const byKey = new Map<string, LineDecisionGroup>();
  options.forEach((move, idx) => {
    const positions = move.formedLines?.[0]?.positions ?? [];
    const key = positions.length > 0 ? lineKeyOf(positions) : `move-${idx}`;
    let group = byKey.get(key);
    if (!group) {
      group = { key, positions, moves: [] };
      byKey.set(key, group);
      groups.push(group);
    }
    group.moves.push(move);
  });
  return groups;
}

/** True when the move collapses its whole line (and so costs a ring). */
export function collapsesWholeLine(move: Move): boolean {
  if (move.type === 'process_line') return true;
  const lineLength = move.formedLines?.[0]?.positions?.length;
  const collapsed = move.collapsedMarkers?.length;
  return collapsed === undefined || (lineLength !== undefined && collapsed >= lineLength);
}

const rewardOptionOf = (move: Move): LineRewardOption =>
  collapsesWholeLine(move)
    ? 'option_1_collapse_all_and_eliminate'
    : 'option_2_min_collapse_no_elimination';

interface ChoiceBase {
  id: string;
  gameId: string;
  playerNumber: number;
}

export function buildLineOrderChoice(
  groups: LineDecisionGroup[],
  base: ChoiceBase
): LineOrderChoice {
  return {
    ...base,
    type: 'line_order',
    prompt: `Choose which line to process first (${groups.length} lines)`,
    options: groups.map((g, idx) => ({
      lineId: `line-${idx}`,
      markerPositions: g.positions,
      moveId: g.moves[0].id,
    })),
  };
}

/**
 * Reward choice for one overlength line. options[i] and segments[i] both
 * describe group.moves[i]; a segment's optionId is that move's id.
 */
export function buildLineRewardChoice(
  group: LineDecisionGroup,
  base: ChoiceBase
): LineRewardChoice {
  const moveIds: NonNullable<LineRewardChoice['moveIds']> = {};
  for (const m of group.moves) {
    const opt = rewardOptionOf(m);
    if (!moveIds[opt]) moveIds[opt] = m.id;
  }
  return {
    ...base,
    type: 'line_reward_option',
    prompt:
      'Overlength line: collapse the whole line and remove one of your rings, ' +
      'or collapse one segment of minimum length and keep your rings',
    options: group.moves.map(rewardOptionOf),
    moveIds,
    segments: group.moves.map((m) => ({
      optionId: m.id,
      positions: m.collapsedMarkers ?? group.positions,
      isCollapseAll: collapsesWholeLine(m),
    })),
    linePositions: group.positions,
  };
}

type LineResponse = PlayerChoiceResponse<unknown> & { selectedLineIndex?: number };

export function resolveLineOrderResponse(
  groups: LineDecisionGroup[],
  response: LineResponse
): LineDecisionGroup {
  const idx = response.selectedLineIndex;
  if (idx !== undefined && groups[idx]) return groups[idx];
  const sel = response.selectedOption as
    | { lineId?: string; moveId?: string; markerPositions?: Position[] }
    | undefined;
  if (sel?.moveId) {
    const byId = groups.find((g) => g.moves.some((m) => m.id === sel.moveId));
    if (byId) return byId;
  }
  if (sel?.markerPositions?.length) {
    const key = lineKeyOf(sel.markerPositions);
    const byKey = groups.find((g) => g.key === key);
    if (byKey) return byKey;
  }
  if (sel?.lineId) {
    const match = /^line-(\d+)$/.exec(sel.lineId);
    if (match) {
      const lineIdx = Number(match[1]);
      if (groups[lineIdx]) return groups[lineIdx];
    }
  }
  throw new Error('Unknown line choice');
}

export function resolveLineRewardResponse(group: LineDecisionGroup, response: LineResponse): Move {
  const moves = group.moves;
  const idx = response.selectedLineIndex;
  if (idx !== undefined && moves[idx]) return moves[idx];
  const sel = response.selectedOption as string | { optionId?: string } | undefined;
  const wanted = typeof sel === 'string' ? sel : sel?.optionId;
  if (wanted) {
    const byId = moves.find((m) => m.id === wanted);
    if (byId) return byId;
    if (wanted === 'option_1_collapse_all_and_eliminate') {
      const all = moves.find(collapsesWholeLine);
      if (all) return all;
    }
    if (wanted === 'option_2_min_collapse_no_elimination') {
      const segment = moves.find((m) => !collapsesWholeLine(m));
      if (segment) return segment;
    }
  }
  throw new Error('Unknown line reward');
}

/**
 * Ask for a line decision in up to two steps and return the chosen move.
 * `makeId` names each prompt.
 */
export async function chooseLineDecisionMove(
  options: Move[],
  ask: (choice: PlayerChoice) => Promise<PlayerChoiceResponse<unknown>>,
  base: { gameId: string; playerNumber: number; makeId: (kind: string) => string }
): Promise<Move> {
  const groups = groupLineDecisionOptions(options);
  if (groups.length === 0) {
    throw new Error('line decision with no options');
  }
  const choiceBase = (kind: string): ChoiceBase => ({
    id: base.makeId(kind),
    gameId: base.gameId,
    playerNumber: base.playerNumber,
  });

  let group = groups[0];
  if (groups.length > 1) {
    const choice = buildLineOrderChoice(groups, choiceBase('line_order'));
    group = resolveLineOrderResponse(groups, await ask(choice));
  }
  if (group.moves.length === 1) {
    return group.moves[0];
  }
  const reward = buildLineRewardChoice(group, choiceBase('line_reward'));
  return resolveLineRewardResponse(group, await ask(reward));
}
