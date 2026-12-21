import '@testing-library/jest-dom';
import { createRef, useState } from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { Dialog } from '../../../src/client/components/ui/Dialog';

describe('Dialog focus during updates', () => {
  afterEach(() => {
    document.body.style.overflow = '';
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
