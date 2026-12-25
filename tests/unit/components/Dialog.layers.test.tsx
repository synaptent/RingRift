import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { BoardControlsOverlay } from '../../../src/client/components/BoardControlsOverlay';
import { Dialog } from '../../../src/client/components/ui/Dialog';

describe('visible order of game dialogs', () => {
  // Jest does not load the Tailwind utilities used by the actual overlays.
  const styles = document.createElement('style');
  beforeAll(() => {
    styles.textContent = '.z-40 { z-index: 40 } .z-50 { z-index: 50 } .teaching { z-index: 60 }';
    document.head.appendChild(styles);
  });
  afterAll(() => styles.remove());

  function level(name: string) {
    const overlay = screen.getByRole('button', { name }).closest('[role="presentation"]');
    if (!overlay) throw new Error('Missing dialog overlay');
    return Number(getComputedStyle(overlay).zIndex);
  }

  it('keeps Controls visible over review, then restores the review on dismissal', () => {
    const dismiss = jest.fn();
    const back = jest.fn();
    const view = (help: boolean) => (
      <>
        <Dialog isOpen onClose={back}>
          <button>Back to result</button>
        </Dialog>
        {help && <BoardControlsOverlay mode="sandbox" onClose={dismiss} />}
      </>
    );
    const { rerender } = render(view(false));
    rerender(view(true));
    expect(screen.getByRole('button', { name: 'Close board controls' })).toHaveFocus();
    expect(level('Close board controls')).toBeGreaterThan(level('Back to result'));
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(dismiss).toHaveBeenCalledTimes(1);
    expect(back).not.toHaveBeenCalled();
    rerender(view(false));
    expect(screen.getByText('Back to result')).toHaveFocus();
    expect(level('Back to result')).toBe(50);
  });

  it('restores the normal controls level when the underlying review closes first', () => {
    const view = (review: boolean, help: boolean) => (
      <>
        <Dialog isOpen={review} onClose={jest.fn()}>
          <button>Review</button>
        </Dialog>
        {help && <BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />}
      </>
    );
    const { rerender } = render(view(true, false));
    rerender(view(true, true));
    expect(level('Close board controls')).toBeGreaterThan(level('Review'));
    rerender(view(false, true));
    expect(screen.getByRole('button', { name: 'Close board controls' })).toHaveFocus();
    expect(level('Close board controls')).toBe(40);
  });

  it('keeps a new choice above a later sibling and preserves a higher teaching layer', () => {
    const view = (choice: boolean, teaching: boolean, result: boolean) => (
      <>
        <Dialog isOpen={choice} onClose={jest.fn()} overlayClassName="z-40">
          <button>Choose</button>
        </Dialog>
        <BoardControlsOverlay mode="backend" onClose={jest.fn()} />
        <Dialog isOpen={teaching} onClose={jest.fn()} overlayClassName="teaching">
          <button>Learn</button>
        </Dialog>
        <Dialog isOpen={result} onClose={jest.fn()}>
          <button>Result</button>
        </Dialog>
      </>
    );
    const { rerender } = render(view(false, false, false));
    expect(level('Close board controls')).toBe(40);
    rerender(view(true, false, false));
    expect(screen.getByText('Choose')).toHaveFocus();
    expect(level('Choose')).toBeGreaterThan(level('Close board controls'));
    rerender(view(true, true, false));
    expect(level('Learn')).toBe(60);
    rerender(view(true, true, true));
    expect(level('Result')).toBeGreaterThan(level('Learn'));
    rerender(view(false, true, true));
    expect(screen.getByText('Result')).toHaveFocus();
    expect(level('Result')).toBeGreaterThan(level('Learn'));
    rerender(view(false, true, false));
    expect(screen.getByText('Learn')).toHaveFocus();
  });
});
