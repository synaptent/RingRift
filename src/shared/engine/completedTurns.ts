/**
 * RR-CANON-R172 for explicit-v2 recordings. One observed turn may belong
 * to several possible cycles. The rule says a qualifying cycle exists,
 * without privileging the opening seat or the first observed handover.
 */
import type { GameState, Move, TurnEvidence } from '../types/game';
import { playerHasMaterial } from './playerStateHelpers';
import { hasRealActionAtTurnStart } from './turnStartLps';

const real = new Set<Move['type']>([
  'place_ring',
  'move_stack',
  'overtaking_capture',
  'continue_capture_segment',
]);
const bit = (seat: number) => 1 << (seat - 1);

function masks(state: GameState): [number, number] {
  let rotation = 0,
    available = 0;
  for (const { playerNumber: p } of state.players) {
    if (!playerHasMaterial(state, p)) continue;
    rotation |= bit(p);
    if (hasRealActionAtTurnStart(state, p)) available |= bit(p);
  }
  return [rotation, available];
}

/** Test complete suffixes only. Removed seats cease to owe a turn. */
export function completedRoundWinner(
  turns: readonly TurnEvidence[],
  required: number
): number | undefined {
  if (!Number.isInteger(required) || required < 1) throw new Error('Invalid LPS round count');
  for (let start = 0; start <= turns.length - required; start++) {
    let winner = 0,
      rounds = 0,
      pending = 0,
      blocked = 0,
      actedInRound = false;
    for (let i = start; i < turns.length; i++) {
      const [actor, rotation, available, acted, remaining, following] = turns[i];
      if (remaining < 0 || !Number.isInteger(actor) || actor < 1 || actor > 30) break;
      const seat = bit(actor);
      if (!pending) pending = rotation;
      if (!(pending & seat) || !(rotation & seat) || (i > start && turns[i - 1][4] !== rotation))
        break;
      if (i > start) {
        const previous = turns[i - 1];
        const higher = rotation & ~((bit(previous[0]) << 1) - 1);
        const candidates = higher || rotation;
        if (seat !== (candidates & -candidates) || available !== previous[5]) break;
      }
      if (available & seat) {
        if (!acted || (winner && winner !== actor)) break;
        winner = actor;
        actedInRound = true;
      } else {
        if (acted || winner === actor) break;
        blocked |= seat;
      }
      // A recovery or forced payment may return control of a buried ring
      // before the other seat's next turn. Check the completed boundary too.
      if (blocked & following || (winner && !(remaining & bit(winner)))) break;
      pending &= remaining & ~seat;
      if (!pending) {
        if (!actedInRound) break;
        actedInRound = false;
        rounds++;
        if (rounds === required) {
          if (i === turns.length - 1 && !(following & ~bit(winner))) return winner;
          break;
        }
      }
    }
  }
  return undefined;
}

export function recordExplicitAction(before: GameState, move: Move, after: GameState) {
  const required = before.lpsRoundsRequired ?? before.rulesOptions?.lpsRoundsRequired ?? 3;
  if (!Number.isInteger(required) || required < 1) throw new Error('Invalid LPS round count');
  const limit = before.players.length * required;
  const previous = before.moveHistory[before.moveHistory.length - 1];
  const rows = (before.turnEvidence ?? []).slice(-(limit + 1));
  if (
    !rows.length &&
    before.moveHistory.length &&
    previous?.type !== 'swap_sides' &&
    !(
      before.rulesOptions?.departureProtocol === 'r185-v1' &&
      ['resign', 'timeout'].includes(previous?.type ?? '')
    )
  ) {
    throw new Error('Missing explicit-v2 turn evidence');
  }
  // The pie decision transfers identities, not the right to another turn.
  if (move.type === 'swap_sides') return { rows: [] as TurnEvidence[], winner: undefined };
  const actor = before.currentPlayer;
  const last = rows[rows.length - 1];
  let open: TurnEvidence;
  if (last && last[4] === -1) {
    if (last[0] !== actor) throw new Error('Unfinished turn before handover');
    open = last;
    rows.pop();
  } else {
    if (before.currentPhase !== 'ring_placement') throw new Error('Missing explicit turn start');
    const [rotation, available] = masks(before);
    open = [actor, rotation, available, 0, -1, -1];
  }
  const acted = open[3] || Number(real.has(move.type));
  if (after.currentPlayer === actor && after.currentPhase !== 'ring_placement') {
    rows.push([actor, open[1], open[2], acted, -1, -1]);
    return { rows, winner: undefined };
  }
  const [remaining, following] = masks(after);
  rows.push([actor, open[1], open[2], acted, remaining, following]);
  const complete = rows.slice(-limit);
  return { rows: complete, winner: completedRoundWinner(complete, required) };
}
