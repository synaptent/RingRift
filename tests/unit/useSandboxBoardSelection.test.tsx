/**
 * Unit tests for useSandboxBoardSelection.
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import defaultExport, {
  useSandboxBoardSelection,
} from '../../src/client/hooks/useSandboxBoardSelection';
import type { Position } from '../../src/shared/types/game';

const cellA: Position = { x: 1, y: 2 };
const cellB: Position = { x: 5, y: 6, z: -11 };
const targetsA: Position[] = [
  { x: 3, y: 4 },
  { x: 7, y: 0 },
];
const targetsB: Position[] = [{ x: 2, y: 9 }];

function mount() {
  return renderHook(() => useSandboxBoardSelection());
}

describe('useSandboxBoardSelection', () => {
  it('starts with selectedCell null (not undefined)', () => {
    const { result } = mount();
    expect(result.current[0].selectedCell).toBeNull();
  });

  it('starts with an empty highlightedCells array', () => {
    const { result } = mount();
    expect(result.current[0].highlightedCells).toEqual([]);
  });

  it('setSelectedCell stores the same object', () => {
    const { result } = mount();
    act(() => result.current[1].setSelectedCell(cellA));
    expect(result.current[0].selectedCell).toBe(cellA);
  });

  it('setSelectedCell(null) after a selection gives null', () => {
    const { result } = mount();
    act(() => result.current[1].setSelectedCell(cellA));
    act(() => result.current[1].setSelectedCell(null));
    expect(result.current[0].selectedCell).toBeNull();
  });

  // The tuple is a new object on every render, so `toBe` on it shows whether a render happened.
  it('setSelectedCell(null) on a fresh hook does not re-render (same tuple)', () => {
    const { result } = mount();
    const tuple = result.current;
    act(() => result.current[1].setSelectedCell(null));
    expect(result.current).toBe(tuple);
  });

  it('setSelectedCell(null) right after clearSelection does not re-render (same tuple)', () => {
    const { result } = mount();
    act(() => result.current[1].setSelectedCell(cellA));
    act(() => result.current[1].clearSelection());
    const tuple = result.current;
    act(() => result.current[1].setSelectedCell(null));
    expect(result.current).toBe(tuple);
  });

  it('setSelectedCell(null) on a fresh hook stays null', () => {
    const { result } = mount();
    act(() => result.current[1].setSelectedCell(null));
    expect(result.current[0].selectedCell).toBeNull();
  });

  it('a second setSelectedCell replaces the first', () => {
    const { result } = mount();
    act(() => result.current[1].setSelectedCell(cellA));
    act(() => result.current[1].setSelectedCell(cellB));
    expect(result.current[0].selectedCell).toBe(cellB);
  });

  it('setHighlightedCells stores the same array', () => {
    const { result } = mount();
    act(() => result.current[1].setHighlightedCells(targetsA));
    expect(result.current[0].highlightedCells).toBe(targetsA);
  });

  it('setHighlightedCells with an empty array stores that empty array', () => {
    const { result } = mount();
    const empty: Position[] = [];
    act(() => result.current[1].setHighlightedCells(targetsA));
    act(() => result.current[1].setHighlightedCells(empty));
    expect(result.current[0].highlightedCells).toBe(empty);
  });

  it('a second setHighlightedCells replaces the first', () => {
    const { result } = mount();
    act(() => result.current[1].setHighlightedCells(targetsA));
    act(() => result.current[1].setHighlightedCells(targetsB));
    expect(result.current[0].highlightedCells).toBe(targetsB);
  });

  it('setSelectedCell does not change highlightedCells', () => {
    const { result } = mount();
    act(() => result.current[1].setHighlightedCells(targetsA));
    act(() => result.current[1].setSelectedCell(cellA));
    expect(result.current[0].highlightedCells).toBe(targetsA);
  });

  it('setHighlightedCells does not change selectedCell', () => {
    const { result } = mount();
    act(() => result.current[1].setSelectedCell(cellA));
    act(() => result.current[1].setHighlightedCells(targetsA));
    expect(result.current[0].selectedCell).toBe(cellA);
  });

  describe('clearSelection', () => {
    it('clears a selected cell when no highlights were set', () => {
      const { result } = mount();
      act(() => result.current[1].setSelectedCell(cellA));
      act(() => result.current[1].clearSelection());
      expect(result.current[0].selectedCell).toBeNull();
      expect(result.current[0].highlightedCells).toEqual([]);
    });

    it('clears highlights when no cell was selected', () => {
      const { result } = mount();
      act(() => result.current[1].setHighlightedCells(targetsA));
      act(() => result.current[1].clearSelection());
      expect(result.current[0].selectedCell).toBeNull();
      expect(result.current[0].highlightedCells).toEqual([]);
    });

    it('clears both when both were set', () => {
      const { result } = mount();
      act(() => result.current[1].setSelectedCell(cellA));
      act(() => result.current[1].setHighlightedCells(targetsA));
      act(() => result.current[1].clearSelection());
      expect(result.current[0].selectedCell).toBeNull();
      expect(result.current[0].highlightedCells).toEqual([]);
    });

    it('leaves a new empty array that is not the array passed in earlier', () => {
      const { result } = mount();
      act(() => result.current[1].setHighlightedCells(targetsA));
      act(() => result.current[1].clearSelection());
      expect(result.current[0].highlightedCells).not.toBe(targetsA);
      // The array passed in is not mutated by clearing.
      expect(targetsA).toEqual([
        { x: 3, y: 4 },
        { x: 7, y: 0 },
      ]);
    });

    it('leaves an empty array that is not the initial one', () => {
      const { result } = mount();
      const initial = result.current[0].highlightedCells;
      act(() => result.current[1].setHighlightedCells(targetsA));
      act(() => result.current[1].clearSelection());
      expect(result.current[0].highlightedCells).not.toBe(initial);
    });

    it('gives a different empty array on each clear, even when already empty', () => {
      const { result } = mount();
      act(() => result.current[1].clearSelection());
      const afterFirst = result.current[0].highlightedCells;
      act(() => result.current[1].clearSelection());
      expect(result.current[0].highlightedCells).not.toBe(afterFirst);
      expect(result.current[0].highlightedCells).toEqual([]);
    });

    it('gives a different empty array on each clear of a hook instance, after new highlights', () => {
      const { result } = mount();
      act(() => result.current[1].setHighlightedCells(targetsA));
      act(() => result.current[1].clearSelection());
      const afterFirst = result.current[0].highlightedCells;
      act(() => result.current[1].setHighlightedCells(targetsB));
      act(() => result.current[1].clearSelection());
      expect(result.current[0].highlightedCells).not.toBe(afterFirst);
    });

    it('does not share the cleared array between two hook instances', () => {
      const one = mount();
      const two = mount();
      act(() => one.result.current[1].clearSelection());
      act(() => two.result.current[1].clearSelection());
      expect(one.result.current[0].highlightedCells).not.toBe(
        two.result.current[0].highlightedCells
      );
    });

    it('can select again after clearing', () => {
      const { result } = mount();
      act(() => result.current[1].setSelectedCell(cellA));
      act(() => result.current[1].clearSelection());
      act(() => result.current[1].setSelectedCell(cellB));
      expect(result.current[0].selectedCell).toBe(cellB);
    });
  });

  describe('identity across renders', () => {
    it('keeps the three action functions across rerender and state changes', () => {
      const { result, rerender } = mount();
      const first = result.current[1];
      const setSelectedCell = first.setSelectedCell;
      const setHighlightedCells = first.setHighlightedCells;
      const clearSelection = first.clearSelection;
      rerender();
      expect(result.current[1].setSelectedCell).toBe(setSelectedCell);
      expect(result.current[1].setHighlightedCells).toBe(setHighlightedCells);
      expect(result.current[1].clearSelection).toBe(clearSelection);
      act(() => result.current[1].setSelectedCell(cellA));
      act(() => result.current[1].setHighlightedCells(targetsA));
      act(() => result.current[1].clearSelection());
      expect(result.current[1].setSelectedCell).toBe(setSelectedCell);
      expect(result.current[1].setHighlightedCells).toBe(setHighlightedCells);
      expect(result.current[1].clearSelection).toBe(clearSelection);
    });

    // NOTE(owner): the tuple, the state object and the actions object are new on every
    // render (pinned below), so a consumer that listed `actions` in a dependency array
    // would see it change each render. I read src/client/pages/SandboxGameHost.tsx:317-324:
    // it destructures the tuple, reads `boardSelection.selectedCell` and
    // `boardSelection.highlightedCells`, and uses `boardSelectionActions.setHighlightedCells`
    // (line 324) and `boardSelectionActions.setSelectedCell` (lines 322-323, inside an inline
    // arrow function); a grep of that file finds `boardSelectionActions` only on lines 317, 323 and 324.
    it('returns a new tuple, state object and actions object on every render', () => {
      const { result, rerender } = mount();
      const tuple = result.current;
      const state = result.current[0];
      const actions = result.current[1];
      rerender();
      expect(result.current).not.toBe(tuple);
      expect(result.current[0]).not.toBe(state);
      expect(result.current[1]).not.toBe(actions);
    });
  });

  it('the default export is the same function as the named export', () => {
    expect(defaultExport).toBe(useSandboxBoardSelection);
  });
});
