import { fireEvent, render, renderHook, screen } from '@testing-library/react';
import { BoardControlsOverlay } from '../../../src/client/components/BoardControlsOverlay';
import { useGlobalGameShortcuts } from '../../../src/client/hooks/useKeyboardNavigation';

describe('game history shortcuts behind a dialog', () => {
  it.each([
    ['Undo', { key: 'z', ctrlKey: true }],
    ['Redo', { key: 'Z', metaKey: true, shiftKey: true }],
  ] as const)('leaves %s to Controls until the overlay closes', (action, keys) => {
    const onUndo = jest.fn();
    const onRedo = jest.fn();
    renderHook(() => useGlobalGameShortcuts({ onUndo, onRedo }));
    const overlay = render(<BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />);
    const close = screen.getByTestId('board-controls-close-button');
    close.focus();

    expect(fireEvent.keyDown(close, keys)).toBe(true);
    // Focus can briefly fall back to the document while controls change.
    expect(fireEvent.keyDown(document.body, { ...keys, repeat: true })).toBe(true);
    expect(onUndo).not.toHaveBeenCalled();
    expect(onRedo).not.toHaveBeenCalled();

    overlay.unmount();
    expect(fireEvent.keyDown(document.body, keys)).toBe(false);
    expect(fireEvent.keyDown(document.body, { ...keys, repeat: true })).toBe(false);
    expect(onUndo).toHaveBeenCalledTimes(action === 'Undo' ? 2 : 0);
    expect(onRedo).toHaveBeenCalledTimes(action === 'Redo' ? 2 : 0);
  });

  it('respects an open native dialog even if focus is outside it', () => {
    const onUndo = jest.fn();
    renderHook(() => useGlobalGameShortcuts({ onUndo }));
    const { rerender } = render(<dialog open />);
    fireEvent.keyDown(window, { key: 'z', metaKey: true });
    expect(onUndo).not.toHaveBeenCalled();

    rerender(<dialog />);
    fireEvent.keyDown(window, { key: 'z', metaKey: true });
    expect(onUndo).toHaveBeenCalledTimes(1);
  });
});
