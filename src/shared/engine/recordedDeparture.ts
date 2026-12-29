/** RR-CANON-R185. A departure is a host event, never an AI choice.
 * Hosts record it when effective. An unrelated player may not interrupt a turn.
 * The normal replay reader appends the action exactly once after processTurn.
 */
import type { GameState, Move } from '../types/game';
import { calculateCapHeight, countRingsInPlayForPlayer } from './core';
import { departedSeats, isDeparture, playsOnAfterDeparture, recordsDepartures } from './departures';

export function recordedDeparture(state: GameState, type: Move['type']): boolean {
  return isDeparture(type) && recordsDepartures(state);
}

/** No turn is in progress: the player to move has not acted yet. */
export function atTurnBoundary(state: GameState): boolean {
  return (
    state.currentPhase === 'ring_placement' &&
    state.turnEvidence?.[state.turnEvidence.length - 1]?.[4] !== -1 &&
    !state.pendingLineRewardElimination &&
    !state.chainCapturePosition &&
    !state.mustMoveFromStackKey
  );
}

export function applyRecordedDeparture(state: GameState, move: Move): GameState {
  const who = move.player;
  const playOn = playsOnAfterDeparture(state);
  const left = departedSeats(state);
  const seats = state.players.map((p) => p.playerNumber).sort((a, b) => a - b);
  if (
    !recordedDeparture(state, move.type) ||
    (state.rulesOptions?.turnProtocol === 'explicit-v2') === playOn ||
    state.gameStatus !== 'active' ||
    !seats.includes(who) ||
    move.moveNumber !== state.moveHistory.length + 1 ||
    left.includes(who) ||
    countRingsInPlayForPlayer(state, who) === 0
  )
    throw new Error('Invalid or repeated seat departure');
  const own = who === state.currentPlayer;
  if (seats.length > 2 && !own && !atTurnBoundary(state)) {
    throw new Error('Off-turn departure requires a completed turn boundary');
  }
  // Changing the set of seats interrupts any R172 observation. The partial
  // turn supplies neither an exclusive round nor an obligation to pay.
  const next: GameState = {
    ...state,
    ...(!playOn && { turnEvidence: [] }),
    mustMoveFromStackKey: undefined,
    pendingLineRewardElimination: false,
    chainCapturePosition: undefined,
    // Removing rings can free or block the others, so R174 counts afresh too.
    ...(state.quietTurns && { quietTurns: { idle: [] } }),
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
  // Play-on ends only when one player has not left. Someone without rings who
  // stayed still counts, and the last player with rings needs R172's rounds.
  const contenders = playOn ? seats.filter((p) => p !== who && !left.includes(p)) : remaining;
  if (contenders.length <= 1) {
    return {
      ...next,
      gameStatus: 'completed',
      currentPhase: 'game_over',
      winner: contenders[0],
      currentPlayer: contenders[0] ?? state.currentPlayer,
    };
  }
  if (own) {
    // Without any rings left the stalemate tiebreaks decide (R173).
    next.currentPlayer = remaining.find((p) => p > who) ?? remaining[0] ?? contenders[0];
    next.currentPhase = 'ring_placement';
    if (state.turnPoints) {
      // The next player's turn starts from their own rings, not from the leaver's.
      const starter = next.players.find((p) => p.playerNumber === next.currentPlayer);
      next.turnPoints = {
        ...state.turnPoints,
        ringsAtTurnStart: starter?.eliminatedRings ?? 0,
      };
    }
  }
  return next;
}
