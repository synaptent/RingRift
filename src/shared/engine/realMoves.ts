/**
 * Rounds counted by the real moves that players made (RR-CANON-R174, `rulesOptions.realMoves`).
 *
 * A turn is a real move if the player places, moves or captures, or if a blocked player claims a
 * region. The exception is the lost single ring: one ring, placed on an empty space, moved onto a
 * marker and eliminated there, in a turn without a line and without a claim.
 * Recovery is never a real move.
 *
 * - A full round without a real move ends the game by the stalemate ladder.
 * - A player who alone made real moves for three rounds, and can make another, wins.
 *
 * Games without the option count what players could do: see lpsTracking.ts.
 */
import type { GameState, Move, Position, RealMoveCount, RulesOptions } from '../types/game';
import { positionToString } from '../types/game';
import {
  checkScoreThreshold,
  stalemateLadder,
  type VictoryResult,
} from './aggregates/VictoryAggregate';
import { enumerateAllCaptureMoves } from './aggregates/CaptureAggregate';
import { enumerateSimpleMovesForPlayer } from './aggregates/MovementAggregate';
import { hasAnyPlacementOption } from './aggregates/PlacementAggregate';
import { isDeparture } from './departures';
import { LPS_DEFAULT_REQUIRED_ROUNDS } from './lpsTracking';
import { playerHasMaterial } from './playerStateHelpers';

export const countsRealMoves = (state: { rulesOptions?: RulesOptions | undefined }): boolean =>
  state.rulesOptions?.realMoves === 'played';

/** Whether some placement, movement or capture would be a real move, without looking at lines and claims. */
export function hasRealMove(state: GameState, player: number): boolean {
  return (
    enumerateSimpleMovesForPlayer(state, player).length > 0 ||
    enumerateAllCaptureMoves(state, player).length > 0 ||
    hasAnyPlacementOption(state, player, { keepsRing: true })
  );
}

/** The single ring placed in this turn, if `move` takes it onto a marker. */
function losesPlacedRing(state: GameState, move: Move): Position | undefined {
  if (move.type !== 'move_stack' || !move.from || !move.to) return undefined;
  const from = positionToString(move.from);
  return state.mustMoveFromStackKey === from &&
    state.board.stacks.get(from)?.stackHeight === 1 &&
    state.board.markers.has(positionToString(move.to))
    ? move.from
    : undefined;
}

/** The board at the start of the turn in which `player` placed one ring on `space`. */
function beforePlacement(state: GameState, player: number, space: Position): GameState {
  const stacks = new Map(state.board.stacks);
  stacks.delete(positionToString(space));
  return {
    ...state,
    board: { ...state.board, stacks },
    players: state.players.map((p) =>
      p.playerNumber === player ? { ...p, ringsInHand: p.ringsInHand + 1 } : p
    ),
    currentPhase: 'ring_placement',
    mustMoveFromStackKey: undefined,
  };
}

/** With `rulesOptions.recovery` a player may slide although a real move was there, as for a lost ring. */
const recoversByChoice = (state: GameState, player: number): boolean =>
  !!state.rulesOptions?.recovery && hasRealMove(state, player);

/** What the open turn is after `move`. `before` is the state the move was played in. */
function turnAfter(before: GameState, move: Move): RealMoveCount['turn'] {
  const turn = before.realMoves?.turn;
  switch (move.type) {
    case 'move_stack': {
      const space = losesPlacedRing(before, move);
      if (!space) return 'real';
      return hasRealMove(beforePlacement(before, move.player, space), move.player)
        ? 'lost-by-choice'
        : 'lost';
    }
    case 'overtaking_capture':
    case 'continue_capture_segment':
      return 'real';
    case 'process_line':
    case 'choose_line_option':
      return turn === 'lost' || turn === 'lost-by-choice' ? 'real' : turn;
    case 'choose_territory_option':
    case 'process_territory_region':
      return turn === 'recovery' || turn === 'recovery-by-choice' ? turn : 'real';
    case 'recovery_slide':
      return recoversByChoice(before, move.player) ? 'recovery-by-choice' : 'recovery';
    case 'forced_elimination':
      return 'forced';
    default:
      return turn;
  }
}

const roundsNeeded = (state: GameState): number =>
  state.lpsRoundsRequired ?? state.rulesOptions?.lpsRoundsRequired ?? LPS_DEFAULT_REQUIRED_ROUNDS;

/** The state after `move` with its count. `before` is the state the move was played in. */
export function withRealMoves(
  before: GameState,
  move: Move,
  after: GameState,
  turnIsOver: boolean
): GameState {
  if (!countsRealMoves(before) || isDeparture(move.type)) return after;
  const { idle, solo, soloTurns } = before.realMoves ?? { idle: [], solo: 0, soloTurns: 0 };
  const turn = turnAfter(before, move);
  if (!turnIsOver) {
    return { ...after, realMoves: { idle, solo, soloTurns, ...(turn && { turn }) } };
  }
  const player = move.player;
  if (turn === 'real') {
    const turns = solo === player ? Math.min(soloTurns + 1, roundsNeeded(before)) : 1;
    return { ...after, realMoves: { idle: [], solo: player, soloTurns: turns } };
  }
  const startsAgain =
    turn === 'forced' || turn === 'lost-by-choice' || turn === 'recovery-by-choice';
  return {
    ...after,
    realMoves: {
      idle: startsAgain ? [] : [...new Set([...idle, player])].sort((a, b) => a - b),
      ...(solo === player ? { solo: 0, soloTurns: 0 } : { solo, soloTurns }),
    },
  };
}

/** Whether every player who still has rings has had a turn without a real move, one after another. */
export function roundWithoutRealMove(state: GameState): boolean {
  const idle = state.realMoves?.idle;
  if (!idle?.length) return false;
  const inPlay = state.players.filter((p) => playerHasMaterial(state, p.playerNumber));
  return inPlay.length > 0 && inPlay.every((p) => idle.includes(p.playerNumber));
}

/** Whether the ladder decided the game after such a round, and not points or territory. */
export const endedWithoutRealMove = (state: GameState): boolean =>
  roundWithoutRealMove(state) && !checkScoreThreshold(state);

/** The result at the start of a turn, if the count ends the game there. */
export function realMovesVictory(state: GameState): VictoryResult | undefined {
  if (!state.realMoves) return undefined;
  if (roundWithoutRealMove(state)) return stalemateLadder(state, true);
  const { solo, soloTurns } = state.realMoves;
  if (solo !== state.currentPlayer || soloTurns < roundsNeeded(state) || !hasRealMove(state, solo))
    return undefined;
  // Without handCountsAsEliminated, which would name this a step of the stalemate ladder.
  return { isGameOver: true, winner: solo, reason: 'last_player_standing' };
}
