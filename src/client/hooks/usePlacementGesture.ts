import { useCallback, useRef } from 'react';
import { positionsEqual, type Position } from '../../shared/types/game';
import type { PartialMove } from './useGameActions';

/** A browser double click fires click, click, dblclick before the server may reply. */
export function usePlacementGesture(submitMove: (move: PartialMove) => void) {
  const placements = useRef(0);
  const consumed = useRef<Position | null>(null);
  const submit = useCallback(
    (move: PartialMove) => {
      if (move.type === 'place_ring') placements.current++;
      submitMove(move);
    },
    [submitMove]
  );

  function dispatchCellClick(
    pos: Position,
    detail: number,
    handle: ((to: Position) => void) | undefined
  ) {
    // Only skip the rest of this native sequence. A new click (1) or keyboard
    // activation (0) must work immediately, even if the server refused a move.
    if (detail > 1 && consumed.current && positionsEqual(consumed.current, pos)) return;
    const before = placements.current;
    handle?.(pos);
    // A preview still needs the next click to add a ring and dblclick to confirm.
    consumed.current = placements.current !== before ? pos : null;
  }

  return { submit, dispatchCellClick };
}
