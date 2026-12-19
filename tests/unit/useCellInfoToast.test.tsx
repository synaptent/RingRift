/**
 * Unit tests for useCellInfoToast.
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import { useCellInfoToast, type CellInfoState } from '../../src/client/hooks/useCellInfoToast';

const first: CellInfoState = { position: { x: 1, y: 2 }, isValidTarget: true };
const second: CellInfoState = { position: { x: 3, y: 4, z: -7 }, isCollapsed: true };

describe('useCellInfoToast', () => {
  it('starts with no cell info', () => {
    const { result } = renderHook(() => useCellInfoToast());
    expect(result.current.cellInfo).toBeNull();
  });

  it('showCellInfo stores the same object', () => {
    const { result } = renderHook(() => useCellInfoToast());
    act(() => result.current.showCellInfo(first));
    expect(result.current.cellInfo).toBe(first);
  });

  it('a second showCellInfo replaces the first', () => {
    const { result } = renderHook(() => useCellInfoToast());
    act(() => result.current.showCellInfo(first));
    act(() => result.current.showCellInfo(second));
    expect(result.current.cellInfo).toBe(second);
  });

  it('hideCellInfo returns to null', () => {
    const { result } = renderHook(() => useCellInfoToast());
    act(() => result.current.showCellInfo(first));
    act(() => result.current.hideCellInfo());
    expect(result.current.cellInfo).toBeNull();
  });

  it('hideCellInfo when already null stays null', () => {
    const { result } = renderHook(() => useCellInfoToast());
    act(() => result.current.hideCellInfo());
    expect(result.current.cellInfo).toBeNull();
  });

  it('hiding twice in a row after a show stays null after each hide', () => {
    const { result } = renderHook(() => useCellInfoToast());
    act(() => result.current.showCellInfo(first));
    act(() => result.current.hideCellInfo());
    expect(result.current.cellInfo).toBeNull();
    act(() => result.current.hideCellInfo());
    expect(result.current.cellInfo).toBeNull();
  });

  it('shows the new info after show, hide, show, then hides it again', () => {
    const { result } = renderHook(() => useCellInfoToast());
    act(() => result.current.showCellInfo(first));
    act(() => result.current.hideCellInfo());
    act(() => result.current.showCellInfo(second));
    expect(result.current.cellInfo).toBe(second);
    act(() => result.current.hideCellInfo());
    expect(result.current.cellInfo).toBeNull();
  });

  it('can show again after hiding', () => {
    const { result } = renderHook(() => useCellInfoToast());
    act(() => result.current.showCellInfo(first));
    act(() => result.current.hideCellInfo());
    act(() => result.current.showCellInfo(second));
    expect(result.current.cellInfo).toBe(second);
  });

  it('keeps showCellInfo and hideCellInfo identities across renders and state changes', () => {
    const { result, rerender } = renderHook(() => useCellInfoToast());
    const show = result.current.showCellInfo;
    const hide = result.current.hideCellInfo;
    rerender();
    expect(result.current.showCellInfo).toBe(show);
    expect(result.current.hideCellInfo).toBe(hide);
    act(() => result.current.showCellInfo(first));
    expect(result.current.showCellInfo).toBe(show);
    expect(result.current.hideCellInfo).toBe(hide);
  });
});
