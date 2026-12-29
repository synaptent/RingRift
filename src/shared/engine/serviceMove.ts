import type { Move, Position } from '../types/game';

const positionless = new Set<Move['type']>([
  'skip_placement',
  'no_placement_action',
  'no_movement_action',
  'skip_capture',
  'no_line_action',
  'no_territory_action',
  'skip_territory_processing',
  'skip_recovery',
  'swap_sides',
]);

function square(pos: Position | undefined) {
  // Python sends null for the unused z coordinate on square boards.
  return pos ? [pos.x, pos.y, pos.z ?? null] : null;
}

function squares(points: Position[] | undefined) {
  return (points ?? []).map((p) => JSON.stringify(square(p))).sort();
}

/** Identify a legal choice independently of generated IDs, timing and effects.
 * Apply the host's candidate only when it represents the requested action.
 */
export function moveMatchKey(move: Move): string {
  const type = move.type === 'continue_capture_segment' ? 'overtaking_capture' : move.type;
  const actor = [type, move.player];
  // The two engines attach different placeholder squares to no-op moves.
  if (positionless.has(type)) return JSON.stringify(actor);

  // A line or region may start at a different square when enumerated in reverse.
  if ((type === 'process_line' || type === 'choose_line_option') && move.formedLines?.length) {
    const lines = move.formedLines
      .map((l) => JSON.stringify([l.player, squares(l.positions)]))
      .sort();
    // Legacy engines also recorded the full collapse as a reward choice
    // for exact lines, or process_line for a long line. R122 gives both
    // the same cost. Never infer a missing segment on choose_line_option.
    const collapsed =
      type === 'process_line' && !move.collapsedMarkers?.length
        ? move.formedLines.flatMap((l) => l.positions)
        : move.collapsedMarkers;
    return JSON.stringify(['choose_line_option', move.player, lines, squares(collapsed)]);
  }
  if (
    (type === 'choose_territory_option' || type === 'process_territory_region') &&
    move.disconnectedRegions?.length
  ) {
    // The service annotates a region with the actor. The TS detector
    // can label it with the enclosing player. Only the actor and the
    // exact squares are chosen. Always apply the host's region metadata.
    const regions = move.disconnectedRegions.map((r) => JSON.stringify(squares(r.spaces))).sort();
    return JSON.stringify(['choose_territory_option', move.player, regions]);
  }
  const endpoints = [...actor, square(move.from), square(move.to)];
  if (type === 'place_ring') return JSON.stringify([...endpoints, move.placementCount ?? 1]);
  if (type === 'recovery_slide') {
    const mode = move.recoveryMode ?? 'line';
    return JSON.stringify([
      ...endpoints,
      mode,
      move.recoveryOption ?? 1,
      squares(move.collapsePositions),
      [...(move.extractionStacks ?? [])].sort(),
    ]);
  }
  // Only with joined edges, where two ways can lead to the same square.
  const way = move.direction ? [square(move.direction)] : [];
  return JSON.stringify([
    ...endpoints,
    square(move.captureTarget),
    move.buildAmount ?? null,
    ...way,
    ...(move.leaves ? [move.leaves] : []),
  ]);
}

export function matchServiceMove(move: Move, candidates: readonly Move[]): Move | undefined {
  const key = moveMatchKey(move);
  return candidates.find((candidate) => moveMatchKey(candidate) === key);
}
