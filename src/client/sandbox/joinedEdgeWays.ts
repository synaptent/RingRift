import { enumerateAllCaptureMoves, enumerateSimpleMovesForPlayer } from '../../shared/engine';
import { withRingsToLeave } from '../../shared/engine/leaveRing';
import {
  positionsEqual,
  type GameState,
  type Move,
  type Position,
  type RulesOptions,
} from '../../shared/types/game';

/** What tells apart several moves of one stack to the same space. */
export type MoveChoice = Pick<Move, 'direction' | 'leaves'>;

/** Whether a move takes the way that is asked for, and leaves that ring, or else a marker. */
export const goesBy = (
  move: Move,
  { direction, leaves }: MoveChoice = {},
  rules?: RulesOptions | undefined
) =>
  // Where only a jump leaves a ring, a plain move leaves its marker whatever was chosen.
  (move.leaves === leaves || (rules?.leaveRing === 'jumps' && move.type === 'move_stack')) &&
  (!direction || (!!move.direction && positionsEqual(move.direction, direction)));

/** A stack can move before placement, while the turn only lists placements and a skip. */
export function movesBeforePlacement(state: GameState): Move[] {
  return [
    ...enumerateSimpleMovesForPlayer(state, state.currentPlayer),
    ...enumerateAllCaptureMoves(state, state.currentPlayer),
  ];
}

/**
 * With joined edges, two ways can lead to the same space. When they do, these
 * are the moves to choose from; otherwise there is nothing to ask. What the stack leaves behind
 * has been chosen before.
 */
export function waysTo(
  state: GameState,
  from: Position | undefined,
  to: Position,
  validMoves: (player: number) => Move[],
  leaves?: Move['leaves']
): Move[] {
  if (!state.board.edges) return [];
  // Without a chosen stack only a jump can be meant: any other click places a ring or picks a stack.
  if (!from && !['capture', 'chain_capture'].includes(state.currentPhase)) return [];
  const moves =
    state.currentPhase === 'ring_placement'
      ? withRingsToLeave(state, movesBeforePlacement(state))
      : validMoves(state.currentPlayer);
  const ways = moves.filter(
    (m) =>
      m.direction &&
      m.leaves === leaves &&
      m.from &&
      (!from || positionsEqual(m.from, from)) &&
      positionsEqual(m.to, to)
  );
  return ways.length > 1 ? ways : [];
}
