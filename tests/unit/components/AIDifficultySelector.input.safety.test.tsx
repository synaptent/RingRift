/**
 * Safety & correctness regression tests for:
 * - src/client/components/AIDifficultySelector.tsx
 *
 * @jest-environment jsdom
 */

import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  AIDifficultyBadge,
  AIDifficultySelector,
} from '../../../src/client/components/AIDifficultySelector';

describe('AIDifficultySelector safety regressions', () => {
  it('does not call onChange on keyboard navigation when disabled is true', () => {
    const onChange = jest.fn();
    render(<AIDifficultySelector value={5} onChange={onChange} playerNumber={1} disabled={true} />);

    const slider = screen.getByRole('slider');
    fireEvent.keyDown(slider, { key: 'ArrowRight' });
    fireEvent.keyDown(slider, { key: 'ArrowLeft' });
    fireEvent.keyDown(slider, { key: 'Home' });
    fireEvent.keyDown(slider, { key: 'End' });

    expect(onChange).not.toHaveBeenCalled();
  });

  it('clamps out-of-range values to [1, 10] during keyboard navigation', () => {
    const onChange = jest.fn();
    const { rerender } = render(
      <AIDifficultySelector value={15} onChange={onChange} playerNumber={1} />
    );

    const slider = screen.getByRole('slider');
    fireEvent.keyDown(slider, { key: 'ArrowLeft' });
    expect(onChange).toHaveBeenLastCalledWith(9);

    onChange.mockClear();
    rerender(<AIDifficultySelector value={0} onChange={onChange} playerNumber={1} />);
    fireEvent.keyDown(screen.getByRole('slider'), { key: 'ArrowRight' });
    expect(onChange).toHaveBeenLastCalledWith(2);
  });

  it('preserves quick-select button DOM node identity across value updates (no inline component remount)', () => {
    const onChange = jest.fn();
    const { rerender } = render(
      <AIDifficultySelector value={2} onChange={onChange} playerNumber={1} />
    );

    const d4Before = screen.getByRole('button', { name: /^D4$/i });
    rerender(<AIDifficultySelector value={4} onChange={onChange} playerNumber={1} />);
    const d4After = screen.getByRole('button', { name: /^D4$/i });

    expect(d4After).toBe(d4Before);
  });

  it('ignores non-numeric select values in compact selector and AIDifficultyBadge', () => {
    const onChange = jest.fn();
    const { rerender } = render(
      <AIDifficultySelector value={5} onChange={onChange} playerNumber={1} compact={true} />
    );
    fireEvent.change(screen.getByRole('combobox'), { target: { value: '' } });
    expect(onChange).not.toHaveBeenCalled();

    rerender(<AIDifficultyBadge value={5} onChange={onChange} />);
    fireEvent.change(screen.getByRole('combobox'), { target: { value: '' } });
    expect(onChange).not.toHaveBeenCalled();
  });
});
