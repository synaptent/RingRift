import type { Move, MoveType, Territory } from '../types/game';

type RecordedTurn = { readonly moveHistory: readonly Move[] };

/** Every turn records exactly one of these first (RR-CANON-R075). */
const TURN_OPENING: ReadonlySet<MoveType> = new Set<MoveType>([
  'place_ring',
  'skip_placement',
  'no_placement_action',
]);

/**
 * The recorded actions of `player`'s current turn, latest first.
 *
 * A change of player does not mark every turn boundary: the last player with
 * rings takes one turn after another, and those are separate turns.
 */
export function* currentTurnMoves(state: RecordedTurn, player: number): Generator<Move> {
  for (let i = state.moveHistory.length - 1; i >= 0; i--) {
    const move = state.moveHistory[i];
    if (move.player !== player) return;
    yield move;
    if (TURN_OPENING.has(move.type)) return;
  }
}

/** Territory self-elimination after a recovery slide costs a buried ring (RR-CANON-R114). */
export function didCurrentTurnIncludeRecoverySlide(state: RecordedTurn, player: number): boolean {
  for (const move of currentTurnMoves(state, player)) {
    if (move.type === 'recovery_slide') return true;
  }
  return false;
}

/** A recorded claim requires a payment before the next claim (R114, R145). */
export function getPendingTerritorySelfEliminationRegion(
  state: RecordedTurn,
  player: number
): Territory | null {
  const last = state.moveHistory[state.moveHistory.length - 1];
  if (
    !last ||
    last.player !== player ||
    (last.type !== 'choose_territory_option' && last.type !== 'process_territory_region')
  )
    return null;
  return last.disconnectedRegions?.[0] ?? null;
}

export function deriveTerritoryEliminationContext(
  state: RecordedTurn,
  player: number
): 'territory' | 'recovery' {
  return didCurrentTurnIncludeRecoverySlide(state, player) ? 'recovery' : 'territory';
}
