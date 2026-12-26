/**
 * EXPERIMENTAL, off by default: points for "rings eliminated this turn × stacks
 * controlled at the end of the turn", first to 36. Not a RingRift rule; see
 * docs/planning/MULTIPLIER_36_EXPERIMENT.md. Two players, square8.
 */
import type { GameState, Move, RulesOptions } from '../types/game';
import { isDeparture } from './departures';

export const MULTIPLIER_TARGET = 36;

export function usesMultiplierScoring(state: { rulesOptions?: RulesOptions | undefined }): boolean {
  return state.rulesOptions?.scoring === 'multiplier-36';
}

/** Eliminated rings that win at once. With multiplier scoring no number does. */
export function winningRingCount(
  state: Pick<GameState, 'victoryThreshold' | 'rulesOptions'>
): number {
  return usesMultiplierScoring(state) ? Infinity : state.victoryThreshold;
}

const ringsOut = (state: GameState, player: number): number =>
  state.players.find((p) => p.playerNumber === player)?.eliminatedRings ?? 0;

/** Points by seat, seat one first. */
export function pointsOf(state: GameState): number[] {
  return state.turnPoints?.points ?? state.players.map(() => 0);
}

/**
 * What the current player's turn would score if it ended on this board.
 * A forced elimination scores nothing.
 */
export function scoreOfTurn(state: GameState, player = state.currentPlayer) {
  const start = state.turnPoints?.ringsAtTurnStart ?? ringsOut(state, player);
  const rings = ringsOut(state, player) - start;
  let stacks = 0;
  for (const stack of state.board.stacks.values()) if (stack.controllingPlayer === player) stacks++;
  return { rings, stacks, points: state.currentPhase === 'forced_elimination' ? 0 : rings * stacks };
}

/**
 * The state after `move` with its points. `before` is the state the move was
 * played in. Points are added only when the turn is over: after lines, claims
 * and the rings paid for them.
 */
export function withTurnPoints(
  before: GameState,
  move: Move,
  after: GameState,
  turnIsOver: boolean
): GameState {
  if (!usesMultiplierScoring(before) || isDeparture(move.type)) return after;
  const turnPoints = before.turnPoints ?? {
    points: pointsOf(before),
    ringsAtTurnStart: ringsOut(before, move.player),
  };
  if (!turnIsOver) return { ...after, turnPoints };
  const { rings, stacks } = scoreOfTurn({ ...after, turnPoints }, move.player);
  const earned = move.type === 'forced_elimination' ? 0 : rings * stacks;
  return {
    ...after,
    turnPoints: {
      points: after.players.map(
        (p, seat) => turnPoints.points[seat] + (p.playerNumber === move.player ? earned : 0)
      ),
      ringsAtTurnStart: ringsOut(after, after.currentPlayer),
    },
  };
}

/** The player whose points have reached the target. Only the mover can get there. */
export function pointsWinner(state: GameState): number | undefined {
  const seat = pointsOf(state).findIndex((points) => points >= MULTIPLIER_TARGET);
  return seat < 0 ? undefined : state.players[seat].playerNumber;
}
