/**
 * An option of a game, `rulesOptions.leaveRing = 'either'`: when a stack of two or more moves or
 * jumps, it may leave its top or its bottom ring on the space instead of a marker.
 *
 * Distance and what may be jumped go by the stack as it stood. The ring left is a stack of its own
 * for the player of its colour. If that puts another player's ring on top, the moving stack is
 * theirs and the turn's jumps end. See docs/rules/STANDARD_RULES.md.
 */
import type { GameState, Move, RingStack, RulesOptions } from '../types/game';
import { calculateCapHeight } from './core';
import { storedKey } from './positionKeys';

export type LeftRing = NonNullable<Move['leaves']>;

const STEPS: ReadonlySet<Move['type']> = new Set([
  'move_stack',
  'overtaking_capture',
  'continue_capture_segment',
]);

/** Not with joined edges: there a stack could go round for ever. */
export const mayLeaveRings = (state: { rulesOptions?: RulesOptions | undefined }): boolean =>
  state.rulesOptions?.leaveRing === 'either' && !state.rulesOptions.boardEdges;

/** What a stack can leave instead of a marker. With rings of one colour both ends are the same. */
export function ringsToLeave({ rings }: Pick<RingStack, 'rings'>): LeftRing[] {
  if (rings.length < 2) return [];
  return rings.every((ring) => ring === rings[0]) ? ['top'] : ['top', 'bottom'];
}

function choicesFor(state: GameState, move: Move): LeftRing[] {
  if (!mayLeaveRings(state) || !STEPS.has(move.type) || !move.from) return [];
  const { stacks, type } = state.board;
  const stack = stacks.get(storedKey(stacks, move.from, type));
  return stack ? ringsToLeave(stack) : [];
}

/** Every step with a marker, followed by the same step with each ring that may stay instead. */
export function withRingsToLeave(state: GameState, moves: Move[]): Move[] {
  if (!mayLeaveRings(state)) return moves;
  return moves.flatMap((move) => [
    move,
    ...choicesFor(state, move).map((leaves) => ({
      ...move,
      id: `${move.id}-leaves-${leaves}`,
      leaves,
    })),
  ]);
}

/** Whether a move leaves nothing, or a ring that its stack may leave. Python writes nothing as null. */
export function leavesLegally(state: GameState, move: Move): boolean {
  const { leaves } = move as { leaves?: LeftRing | null };
  return leaves === undefined || leaves === null || choicesFor(state, move).includes(leaves);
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
