/**
 * Points for "rings eliminated this turn × stacks
 * controlled at the end of the turn", first to a target (RR-CANON-R063). Games
 * from before 28 December 2026 do not have it; see docs/rules/STANDARD_RULES.md.
 */
import type { GameState, Move, Player, RulesOptions } from '../types/game';
import { isDeparture } from './departures';
import { playerControlsAnyStack } from './playerStateHelpers';

/** Points that win when `rulesOptions.pointsTarget` is not given. */
export const DEFAULT_POINTS_TARGET = 36;

export function usesMultiplierScoring(state: { rulesOptions?: RulesOptions | undefined }): boolean {
  return state.rulesOptions?.scoring === 'multiplier';
}

export function pointsTarget(state: { rulesOptions?: RulesOptions | undefined }): number {
  return state.rulesOptions?.pointsTarget ?? DEFAULT_POINTS_TARGET;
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
export function pointsOf(state: Pick<TurnStart, 'turnPoints' | 'players'>): number[] {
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
  return {
    rings,
    stacks,
    points: state.currentPhase === 'forced_elimination' ? 0 : rings * stacks,
  };
}

/** What the rules of a turn need to know about its start. */
export type TurnStart = Pick<GameState, 'board' | 'currentPlayer'> & {
  players: readonly Pick<Player, 'playerNumber'>[];
  rulesOptions?: GameState['rulesOptions'] | undefined;
  turnPoints?: GameState['turnPoints'] | undefined;
};

/**
 * The player who is far ahead: more than half the target, and more than twice every other player's
 * points. Points are added when a turn ends, so this does not change during a turn.
 */
export function farAheadPlayer(state: TurnStart): number | undefined {
  const points = pointsOf(state);
  const seat = points.findIndex(
    (own, i) =>
      2 * own > pointsTarget(state) && points.every((other, j) => j === i || own > 2 * other)
  );
  return seat < 0 ? undefined : state.players[seat].playerNumber;
}

/** Whether a claim or a recovery can depend on what the player controlled when the turn began. */
const needsStackAtTurnStart = ({ rulesOptions: rules }: TurnStart): boolean =>
  rules?.territoryClaim === 'stack-at-start' ||
  rules?.territoryClaim === 'any-when-ahead' ||
  rules?.recovery === 'empty-hand' ||
  rules?.recovery === 'empty-hand-or-no-stack';

/** Whether the current player controlled a stack when the turn began. */
export const hadStackAtTurnStart = (state: TurnStart): boolean =>
  state.turnPoints?.stackAtTurnStart ?? playerControlsAnyStack(state.board, state.currentPlayer);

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
  if (!turnIsOver) {
    // Every turn opens with one move in this phase, so the board before it is the one at its start.
    const opens = before.currentPhase === 'ring_placement' && needsStackAtTurnStart(before);
    const stackAtTurnStart = opens && playerControlsAnyStack(before.board, move.player);
    return { ...after, turnPoints: { ...turnPoints, ...(opens && { stackAtTurnStart }) } };
  }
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
  const points = state.turnPoints?.points;
  if (
    !usesMultiplierScoring(state) ||
    !Array.isArray(points) ||
    points.length !== state.players.length
  ) {
    return undefined;
  }
  const target = pointsTarget(state);
  const seat = points.findIndex((total) => total >= target);
  return seat < 0 ? undefined : state.players[seat].playerNumber;
}
