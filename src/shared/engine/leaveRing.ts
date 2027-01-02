/**
 * A rule of a game, `rulesOptions.leaveRing = 'either'`: when a stack of two or more moves or
 * jumps, it may leave its top or its bottom ring on the space instead of a marker. With 'jumps' it
 * may do so only when it jumps.
 *
 * Distance and what may be jumped go by the stack as it stood. The ring left is a stack of its own
 * for the player of its colour. If that puts another player's ring on top, the moving stack is
 * theirs and the turn's jumps end. See docs/rules/STANDARD_RULES.md.
 *
 * With `leftRings = 'safe'`, and always with joined edges, a ring just left cannot be jumped again in
 * the same turn. `board.leftRings` lists those spaces until the jumps of the turn end.
 */
import type { BoardState, GameState, Move, RingStack, RulesOptions } from '../types/game';
import { calculateCapHeight } from './core';
import { storedKey } from './positionKeys';

export type LeftRing = NonNullable<Move['leaves']>;

const STEPS: ReadonlySet<Move['type']> = new Set([
  'move_stack',
  'overtaking_capture',
  'continue_capture_segment',
]);

/** Not where territory also joins over corners: no target is decided for that. */
export const mayLeaveRings = (state: { rulesOptions?: RulesOptions | undefined }): boolean =>
  !!state.rulesOptions?.leaveRing && !state.rulesOptions.territoryJoins;

/** The action engine calls a move `MOVE_STACK`. */
const isPlainMove = ({ type }: { type?: string | undefined }): boolean =>
  type === 'move_stack' || type === 'MOVE_STACK';

/** What a stack can leave instead of a marker. With rings of one colour both ends are the same. */
export function ringsToLeave({ rings }: Pick<RingStack, 'rings'>): LeftRing[] {
  if (rings.length < 2) return [];
  return rings.every((ring) => ring === rings[0]) ? ['top'] : ['top', 'bottom'];
}

type StepState = Pick<GameState, 'board' | 'rulesOptions'>;
type Step = Pick<Move, 'from'> & {
  /** Needed to tell a move from a jump, which matters with 'jumps'. */
  type?: string | undefined;
  leaves?: LeftRing | null | undefined;
};

function choicesFor(state: StepState, move: Step): LeftRing[] {
  if (!mayLeaveRings(state) || !move.from) return [];
  if (state.rulesOptions?.leaveRing === 'jumps' && isPlainMove(move)) return [];
  const { stacks, type } = state.board;
  const stack = stacks.get(storedKey(stacks, move.from, type));
  return stack ? ringsToLeave(stack) : [];
}

/** Every step with a marker, followed by the same step with each ring that may stay instead. */
export function withRingsToLeave(state: GameState, moves: Move[]): Move[] {
  if (!mayLeaveRings(state)) return moves;
  return moves.flatMap((move) => [
    move,
    ...(STEPS.has(move.type) ? choicesFor(state, move) : []).map((leaves) => ({
      ...move,
      id: `${move.id}-leaves-${leaves}`,
      leaves,
    })),
  ]);
}

/** Whether a move leaves nothing, or a ring that its stack may leave. Python writes nothing as null. */
export function leavesLegally(state: GameState, move: Move): boolean {
  return move.leaves == null || (STEPS.has(move.type) && stepLeavesLegally(state, move));
}

/** Of moves that differ only in what stays: the one that leaves that ring, or else the one with a marker. */
export function moveLeaving(moves: readonly Move[], leaves?: LeftRing | null): Move | undefined {
  const ring = leaves ?? undefined;
  return (
    moves.find((m) => (m.leaves ?? undefined) === ring) ?? moves.find((m) => !m.leaves) ?? moves[0]
  );
}

/** Also used by the action engine, whose steps use different type names. */
export function stepLeavesLegally(state: StepState, step: Step): boolean {
  return step.leaves == null || choicesFor(state, step).includes(step.leaves);
}

/** Direct board mutations can also be called without the action validator. */
export function splitForStep(state: StepState, stack: RingStack, step: Step) {
  if (step.leaves == null) return undefined;
  if (!stepLeavesLegally(state, step)) throw new Error('This stack cannot leave that ring');
  return splitStack(stack, step.leaves);
}

/** Puts the ring that stays on the board. */
export function keepRing(
  board: BoardState,
  key: string,
  stays: RingStack,
  rules: RulesOptions | undefined
): void {
  board.stacks.set(key, stays);
  if (board.edges || rules?.leftRings === 'safe')
    board.leftRings = [...(board.leftRings ?? []), key];
}

/** Once the jumps of a turn are over, its rings are like all others. */
export function afterJumps(state: GameState): GameState {
  if (!state.board.leftRings) return state;
  const { leftRings: _, ...board } = state.board;
  return { ...state, board };
}

/** Splits a stack that sets off into the ring that stays and the stack that goes on. */
export function splitStack(
  stack: RingStack,
  leaves: LeftRing
): { stays: RingStack; goes: RingStack } {
  const [top, ...below] = stack.rings;
  const left = leaves === 'top' ? top : stack.rings[stack.rings.length - 1];
  const rings = leaves === 'top' ? below : stack.rings.slice(0, -1);
  const stackOf = (own: number[]): RingStack => ({
    position: stack.position,
    rings: own,
    stackHeight: own.length,
    capHeight: calculateCapHeight(own),
    controllingPlayer: own[0],
  });
  return { stays: stackOf([left]), goes: stackOf(rings) };
}
