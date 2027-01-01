import '@testing-library/jest-dom';
import { createRef, StrictMode, useState } from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { Dialog } from '../../../src/client/components/ui/Dialog';

describe('Dialog focus during updates', () => {
  afterEach(() => {
    document.body.style.overflow = '';
  });

  it('keeps Shift+Tab from the review heading on Back while a recording loads', async () => {
    const user = userEvent.setup();
    render(
      <>
        <button>New game</button>
        <GameReviewDialog
          load={() =>
            new Promise(() => {
              /* stalled read */
            })
          }
          onBack={jest.fn()}
        />
      </>
    );
    expect(screen.getByRole('heading', { name: 'Game review' })).toHaveFocus();
    await user.tab({ shift: true });
    expect(screen.getByRole('button', { name: 'Back to result' })).toHaveFocus();
  });

  it.each([true, false])(
    'wraps at the actual tab stops with skipped cells (backwards %s)',
    async (backwards) => {
      const user = userEvent.setup();
      render(
        <>
          <button>Leave game</button>
          <Dialog isOpen onClose={jest.fn()}>
            <button tabIndex={-1}>First cell</button>
            <button>Selected cell</button>
            <button>Done</button>
            <button tabIndex={-1}>Last cell</button>
          </Dialog>
          <button>New game</button>
        </>
      );
      const first = screen.getByText('Selected cell');
      const last = screen.getByText('Done');
      (backwards ? first : last).focus();
      await user.tab({ shift: backwards });
      expect(backwards ? last : first).toHaveFocus();
    }
  );

  it('wraps at the analysis summary until the player opens it', async () => {
    const user = userEvent.setup();
    render(
      <>
        <Dialog isOpen onClose={jest.fn()}>
          <button>Back to saves</button>
          <details>
            <summary>Import analysis</summary>
            <div>
              <button>Download analysis request</button>
              <input type="file" aria-label="Analysis file" />
            </div>
          </details>
        </Dialog>
        <button>Import notation</button>
      </>
    );
    const back = screen.getByText('Back to saves');
    const summary = screen.getByText('Import analysis');
    const file = screen.getByLabelText('Analysis file');
    await user.tab({ shift: true });
    expect(summary).toHaveFocus();
    await user.tab();
    expect(back).toHaveFocus();

    await user.click(summary);
    back.focus();
    await user.tab({ shift: true });
    expect(file).toHaveFocus();
    await user.tab();
    expect(back).toHaveFocus();
    await user.click(summary);
    await user.tab();
    expect(back).toHaveFocus();
  });

  it('allows native traversal on each side of a focused section title', () => {
    render(
      <Dialog isOpen onClose={jest.fn()}>
        <button>Back</button>
        <h2 tabIndex={-1}>Review</h2>
        <button>Export</button>
      </Dialog>
    );
    const title = screen.getByText('Review');
    title.focus();
    for (const shiftKey of [true, false]) {
      expect(fireEvent.keyDown(title, { key: 'Tab', shiftKey })).toBe(true);
    }
  });

  it('does not refocus the trigger or first item on a callback change', () => {
    const opener = document.createElement('button');
    document.body.append(opener);
    try {
      opener.focus();
      document.body.style.overflow = 'auto';
      const old = jest.fn();
      const current = jest.fn();
      const view = (onClose: () => void) => (
        <Dialog isOpen onClose={onClose}>
          <button>First</button>
          <button>Second</button>
        </Dialog>
      );
      const { rerender, unmount } = render(view(old));
      const first = screen.getByText('First');
      const second = screen.getByText('Second');
      expect(first).toHaveFocus();
      second.focus();
      const refocused = jest.fn();
      opener.addEventListener('focus', refocused);
      first.addEventListener('focus', refocused);
      rerender(view(current));
      expect(refocused).not.toHaveBeenCalled();
      expect(second).toHaveFocus();
      expect(document.body.style.overflow).toBe('hidden');
      fireEvent.keyDown(document, { key: 'Escape' });
      expect(current).toHaveBeenCalledTimes(1);
      expect(old).not.toHaveBeenCalled();
      unmount();
      expect(document.body.style.overflow).toBe('auto');
      expect(opener).toHaveFocus();
    } finally {
      opener.remove();
    }
  });

  it.each([{ isComposing: true }, { keyCode: 229 }])(
    'leaves composition Escape to the input method and handles the next Escape (%j)',
    (event) => {
      const close = jest.fn();
      render(
        <Dialog isOpen onClose={close}>
          <input aria-label="Search" />
        </Dialog>
      );
      const input = screen.getByRole('textbox');
      expect(fireEvent.keyDown(input, { key: 'Escape', ...event })).toBe(true);
      expect(close).not.toHaveBeenCalled();
      expect(input).toHaveFocus();
      expect(fireEvent.keyDown(input, { key: 'Escape' })).toBe(false);
      expect(close).toHaveBeenCalledTimes(1);
    }
  );

  it('uses the current Escape permission without losing focus', () => {
    const close = jest.fn();
    const view = (enabled: boolean) => (
      <Dialog isOpen onClose={close} closeOnEscape={enabled}>
        <button>First</button>
        <button>Second</button>
      </Dialog>
    );
    const { rerender } = render(view(true));
    const second = screen.getByText('Second');
    second.focus();
    rerender(view(false));
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(close).not.toHaveBeenCalled();
    expect(second).toHaveFocus();
    rerender(view(true));
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(close).toHaveBeenCalledTimes(1);
    expect(second).toHaveFocus();
  });

  it('reads the initial focus target on opening only and preserves Tab wrapping', async () => {
    const user = userEvent.setup();
    const close = jest.fn();
    const view = () => {
      const target = createRef<HTMLButtonElement>();
      return (
        <Dialog isOpen onClose={close} initialFocusRef={target}>
          <button>First</button>
          <button ref={target}>Second</button>
        </Dialog>
      );
    };
    const { rerender } = render(view());
    expect(screen.getByText('Second')).toHaveFocus();
    await user.tab();
    rerender(view());
    expect(screen.getByText('First')).toHaveFocus();
    await user.tab({ shift: true });
    expect(screen.getByText('Second')).toHaveFocus();
  });

  it('keeps the child in control during parent updates and closes one layer per Escape', async () => {
    const user = userEvent.setup();
    const parent = jest.fn();
    function Layers() {
      const [open, setOpen] = useState(false);
      return (
        <>
          <Dialog isOpen onClose={() => parent()}>
            <button onClick={() => setOpen(true)}>Open child</button>
          </Dialog>
          <Dialog isOpen={open} onClose={() => setOpen(false)}>
            <button>Child</button>
          </Dialog>
        </>
      );
    }
    const { rerender, unmount } = render(<Layers />);
    await user.click(screen.getByText('Open child'));
    expect(screen.getByText('Child')).toHaveFocus();
    rerender(<Layers />);
    expect(screen.getByText('Child')).toHaveFocus();
    expect(document.body.style.overflow).toBe('hidden');
    await user.keyboard('{Escape}');
    expect(screen.queryByText('Child')).not.toBeInTheDocument();
    expect(screen.getByText('Open child')).toHaveFocus();
    expect(parent).not.toHaveBeenCalled();
    expect(document.body.style.overflow).toBe('hidden');
    await user.keyboard('{Escape}');
    expect(parent).toHaveBeenCalledTimes(1);
    unmount();
    expect(document.body.style.overflow).toBe('');
  });
});

describe('Dialog cleanup with multiple open layers', () => {
  let opener: HTMLButtonElement;
  let overflow: string;

  beforeEach(() => {
    overflow = document.body.style.overflow;
    document.body.style.overflow = 'auto';
    opener = document.createElement('button');
    document.body.append(opener);
    opener.focus();
  });

  afterEach(() => {
    opener.remove();
    document.body.style.overflow = overflow;
  });

  const close = jest.fn();
  function layers(ids: string[]) {
    return (
      <>
        {ids.map((id) => (
          <Dialog isOpen key={id} onClose={() => close(id)} ariaLabel={id}>
            <button>{id}</button>
            <button>{id} More</button>
          </Dialog>
        ))}
      </>
    );
  }

  it.each([true, false])(
    'leaves the current layer in control when its opener closes (StrictMode %s)',
    (strict) => {
      const view = (ids: string[]) =>
        strict ? <StrictMode>{layers(ids)}</StrictMode> : layers(ids);
      const { rerender } = render(view(['A']));
      rerender(view(['A', 'B']));
      const target = screen.getByText('B More');
      target.focus();
      const focused = jest.fn();
      opener.addEventListener('focus', focused);
      rerender(view(['B']));
      expect(focused).not.toHaveBeenCalled();
      expect(target).toHaveFocus();
      expect(document.body.style.overflow).toBe('hidden');
      rerender(view([]));
      expect(document.body.style.overflow).toBe('auto');
      expect(opener).toHaveFocus();
    }
  );

  it('restores scrolling and focus on simultaneous unmount', () => {
    const { rerender, unmount } = render(layers(['A']));
    rerender(layers(['A', 'B']));
    unmount();
    expect(document.body.style.overflow).toBe('auto');
    expect(opener).toHaveFocus();
  });

  it('returns to the surviving opener across a removed middle layer', () => {
    const { rerender } = render(layers(['A']));
    const parentButton = screen.getByText('A More');
    parentButton.focus();
    rerender(layers(['A', 'B']));
    rerender(layers(['A', 'B', 'C']));
    rerender(layers(['A', 'C']));
    expect(screen.getByText('C')).toHaveFocus();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(close).toHaveBeenCalledTimes(1);
    expect(close).toHaveBeenCalledWith('C');
    rerender(layers(['A']));
    expect(parentButton).toHaveFocus();
    expect(document.body.style.overflow).toBe('hidden');
    rerender(layers([]));
    expect(opener).toHaveFocus();
  });

  it('returns focus to a usable control when the opener was disabled', () => {
    const { rerender } = render(layers(['A']));
    rerender(layers(['A', 'B']));
    screen.getByText('A').setAttribute('disabled', '');
    rerender(layers(['A']));
    expect(screen.getByText('A More')).toHaveFocus();
  });
});
