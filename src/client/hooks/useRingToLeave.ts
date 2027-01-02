import { useEffect, useRef, useState } from 'react';
import { enumerateCaptureMoves } from '../../shared/engine';
import { createMovementBoardView } from '../../shared/engine/movementBoardView';
import {
  mayLeaveRings,
  ringsToLeave,
  splitStack,
  type LeftRing,
} from '../../shared/engine/leaveRing';
import {
  positionToString,
  type GameState,
  type Move,
  type Position,
  type RingStack,
} from '../../shared/types/game';

/** What a step leaves behind: a marker, unless `leaves` names a ring. */
export type Leaving = Pick<Move, 'leaves'>;

export interface RingToLeave {
  position: Position;
  leaves: LeftRing | undefined;
  /** The ring that stays, and the stack that goes on. Without `leaves` a marker stays. */
  stays: RingStack | undefined;
  goes: RingStack;
}

/** The part of `useRingToLeave` that a press on a landing needs. */
export interface RingChoice {
  canChoose: boolean;
  now: () => Leaving;
}

/**
 * With `rulesOptions.leaveRing`: what the chosen stack will leave on its space.
 *
 * Pressing the stack goes from a marker to its top ring, its bottom ring and back. While a press
 * still adds a ring, holding down on the stack does the same. Holding Shift (top) or Option/Alt
 * (bottom) while pressing a landing chooses for that step alone. Every step starts with a marker.
 * Where only jumps may leave a ring, there is a choice only for a stack that can jump.
 */
export function useRingToLeave(
  state: GameState | null | undefined,
  selected: Position | undefined
) {
  const active = !!state && state.gameStatus === 'active' && mayLeaveRings(state);
  const held = useRef<LeftRing | undefined>(undefined);
  const [, setHeld] = useState<LeftRing | undefined>(undefined);
  useEffect(() => {
    if (!active) return;
    const note = (e: Event) => {
      const { shiftKey, altKey } = e as MouseEvent;
      held.current = shiftKey ? 'top' : altKey ? 'bottom' : undefined;
      setHeld(held.current);
    };
    const events = ['keydown', 'keyup', 'pointerdown', 'pointerup', 'click', 'blur'];
    events.forEach((name) => window.addEventListener(name, note, true));
    return () => {
      events.forEach((name) => window.removeEventListener(name, note, true));
      held.current = undefined;
    };
  }, [active]);

  // A jump can be pressed before its stack is: that stack has just landed.
  const jumping = state?.currentPhase === 'capture' || state?.currentPhase === 'chain_capture';
  const position =
    selected ?? (jumping ? state?.moveHistory[state.moveHistory.length - 1]?.to : undefined);
  const key = position && positionToString(position);
  const stack = active && key ? state.board.stacks.get(key) : undefined;
  const canLeave = (from: Position) =>
    state?.rulesOptions?.leaveRing !== 'jumps' ||
    enumerateCaptureMoves(
      state.board.type,
      from,
      state.currentPlayer,
      createMovementBoardView(state.board),
      0
    ).length > 0;
  const choices =
    stack && stack.controllingPlayer === state?.currentPlayer && canLeave(stack.position)
      ? ringsToLeave(stack)
      : [];

  const step = state && [state.id, state.moveHistory.length, state.currentPhase, key].join('|');
  const [chosen, setChosen] = useState<{ step: typeof step } & Leaving>();
  const pressed = chosen?.step === step ? chosen?.leaves : undefined;

  const now = (): LeftRing | undefined => {
    const wanted = held.current ?? pressed;
    if (!wanted || choices.includes(wanted)) return wanted;
    // With rings of one colour the two ends are the same.
    return choices[0];
  };
  const leaves = now();
  const split = stack && leaves && splitStack(stack, leaves);
  const shown: RingToLeave | undefined =
    selected && stack && choices.length > 0
      ? { position: selected, leaves, stays: split?.stays, goes: split ? split.goes : stack }
      : undefined;

  return {
    /** What to show on the chosen stack. Undefined while there is nothing to choose. */
    shown,
    canChoose: choices.length > 0,
    /** What a press on a landing leaves right now, with the keys that are held. */
    now: (): Leaving => {
      const ring = now();
      return ring ? { leaves: ring } : {};
    },
    /** Pressing the chosen stack. */
    next: () => {
      const order = [undefined, ...choices];
      const ring = order[(order.indexOf(pressed) + 1) % order.length];
      setChosen({ step, ...(ring && { leaves: ring }) });
    },
  };
}
