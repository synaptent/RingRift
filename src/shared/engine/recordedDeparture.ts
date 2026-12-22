/** Private R185 replay contract. A departure is a host event, never an AI choice.
 * Hosts record it when effective. An unrelated player may not interrupt a turn.
 * The normal replay reader appends the action exactly once after processTurn.
 */
import type { GameState, Move } from '../types/game';
import { calculateCapHeight, countRingsInPlayForPlayer } from './core';

export function recordedDeparture(state: GameState, type: Move['type']): boolean {
  return (
    state.rulesOptions?.departureProtocol === 'r185-v1' && (type === 'resign' || type === 'timeout')
  );
}

export function applyRecordedDeparture(state: GameState, move: Move): GameState {
  const who = move.player;
  const seats = state.players.map((p) => p.playerNumber).sort((a, b) => a - b);
  if (
    !recordedDeparture(state, move.type) ||
    state.rulesOptions?.turnProtocol !== 'explicit-v2' ||
    state.gameStatus !== 'active' ||
    !seats.includes(who) ||
    move.moveNumber !== state.moveHistory.length + 1 ||
    state.moveHistory.some((m) => m.player === who && recordedDeparture(state, m.type)) ||
    countRingsInPlayForPlayer(state, who) === 0
  )
    throw new Error('Invalid or repeated seat departure');
  const own = who === state.currentPlayer;
  if (
    seats.length > 2 &&
    !own &&
    (state.currentPhase !== 'ring_placement' ||
      state.turnEvidence?.[state.turnEvidence.length - 1]?.[4] === -1 ||
      state.pendingLineRewardElimination ||
      state.chainCapturePosition ||
      state.mustMoveFromStackKey)
  ) {
    throw new Error('Off-turn departure requires a completed turn boundary');
  }
  // Changing the set of seats interrupts any R172 observation. The partial
  // turn supplies neither an exclusive round nor an obligation to pay.
  const next: GameState = {
    ...state,
    turnEvidence: [],
    mustMoveFromStackKey: undefined,
    pendingLineRewardElimination: false,
    chainCapturePosition: undefined,
    lastMoveAt: move.timestamp,
  };
  if (seats.length === 2) {
    const winner = seats.find((p) => p !== who);
    if (winner === undefined) throw new Error('Missing departure opponent');
    return {
      ...next,
      gameStatus: 'completed',
      currentPhase: 'game_over',
      currentPlayer: winner,
      winner,
    };
  }
  const stacks = new Map(state.board.stacks);
  for (const [key, stack] of stacks) {
    if (!stack.rings.includes(who)) continue;
    const rings = stack.rings.filter((p) => p !== who);
    if (!rings.length) stacks.delete(key);
    else
      stacks.set(key, {
        ...stack,
        rings,
        stackHeight: rings.length,
        capHeight: calculateCapHeight(rings),
        controllingPlayer: rings[0],
      });
  }
  next.board = {
    ...state.board,
    stacks,
    formedLines: [],
    territories: new Map(),
  };
  next.players = state.players.map((p) => (p.playerNumber === who ? { ...p, ringsInHand: 0 } : p));
  const remaining = seats.filter((p) => countRingsInPlayForPlayer(next, p) > 0);
  if (remaining.length <= 1) {
    return {
      ...next,
      gameStatus: 'completed',
      currentPhase: 'game_over',
      winner: remaining[0],
      currentPlayer: remaining[0] ?? state.currentPlayer,
    };
  }
  if (own) {
    next.currentPlayer = remaining.find((p) => p > who) ?? remaining[0];
    next.currentPhase = 'ring_placement';
  }
  return next;
}
