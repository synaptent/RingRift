import { useCallback, useRef } from 'react';
import { positionsEqual, type Position } from '../../shared/types/game';
import type { SubmitMove } from './useGameActions';

/** A browser double click fires click, click, dblclick before the server may reply. */
export function usePlacementGesture(submitMove: SubmitMove) {
  const placementActions = useRef(0);
  const consumed = useRef<Position | null>(null);
  const submit = useCallback(
    (...args: Parameters<SubmitMove>) => {
      const [move] = args;
      // Choosing a landing for an existing stack also consumes the placement
      // phase. A repeat must not send another skip or place rings at that landing.
      if (
        move.type === 'place_ring' ||
        move.type === 'skip_placement' ||
        move.type === 'no_placement_action'
      ) {
        placementActions.current++;
      }
      submitMove(...args);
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
    const before = placementActions.current;
    handle?.(pos);
    // A preview still needs the next click to add a ring and dblclick to confirm.
    consumed.current = placementActions.current !== before ? pos : null;
  }

  return { submit, dispatchCellClick };
}
