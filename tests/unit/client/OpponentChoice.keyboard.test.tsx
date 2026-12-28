import '@testing-library/jest-dom';
import { fireEvent, render, renderHook, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { Dialog } from '../../../src/client/components/ui/Dialog';
import { useGlobalGameShortcuts } from '../../../src/client/hooks/useKeyboardNavigation';
import { checkOpponents, chooseLocalAI } from '../../../src/client/utils/aiOpponent';

describe('opponent choices over a game', () => {
  const prototype = HTMLDialogElement.prototype;
  const original = Object.getOwnPropertyDescriptor(prototype, 'showModal');
  const originalFetch = global.fetch;
  let controller: AbortController;

  beforeEach(() => {
    controller = new AbortController();
    Object.defineProperty(prototype, 'showModal', {
      configurable: true,
      value() {
        throw new DOMException('Unavailable', 'InvalidStateError');
      },
    });
  });

  afterEach(() => {
    controller.abort();
    if (original) Object.defineProperty(prototype, 'showModal', original);
    else Reflect.deleteProperty(prototype, 'showModal');
    global.fetch = originalFetch;
  });

  function prompt() {
    const close = jest.fn();
    render(
      <Dialog isOpen onClose={close} ariaLabel="Result">
        <button type="button">Play again</button>
        <button type="button">Review</button>
      </Dialog>
    );
    const opener = screen.getByText('Play again');
    const choice = chooseLocalAI(
      'Unavailable',
      'Back to result',
      controller.signal,
      false,
      'Play locally'
    );
    return {
      close,
      opener,
      choice,
      back: screen.getByText('Back to result'),
      local: screen.getByText('Play locally'),
    };
  }

  it('keeps Tab and Shift+Tab among the choices above the result', async () => {
    const user = userEvent.setup();
    const { back, local, choice } = prompt();
    expect(back).toHaveFocus();
    await user.tab();
    expect(local).toHaveFocus();
    await user.tab();
    expect(back).toHaveFocus();
    await user.tab({ shift: true });
    expect(local).toHaveFocus();
    await user.keyboard('[Enter]');
    await expect(choice).resolves.toBe(true);
  });

  it('uses one Escape for the opponent choice and a second for the result', async () => {
    const user = userEvent.setup();
    const { close, opener, choice } = prompt();
    await user.keyboard('[Escape]');
    await expect(choice).resolves.toBe(false);
    expect(close).not.toHaveBeenCalled();
    expect(opener).toHaveFocus();
    await user.keyboard('[Escape]');
    expect(close).toHaveBeenCalledTimes(1);
  });

  it('wraps through all three connection choices even without a result dialog', async () => {
    const user = userEvent.setup();
    global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
    render(<button type="button">Start game</button>);
    const start = screen.getByText('Start game');
    start.focus();
    const choice = checkOpponents('hex8', 2, [9], false, controller.signal);
    const retry = await screen.findByText('Try again');
    expect(retry).toHaveFocus();
    await user.tab({ shift: true });
    expect(screen.getByText('Back to setup')).toHaveFocus();
    await user.tab();
    expect(retry).toHaveFocus();
    await user.keyboard('[Escape]');
    await expect(choice).resolves.toBeNull();
    expect(start).toHaveFocus();
    expect(global.fetch).toHaveBeenCalledTimes(1);
  });

  function enableNativeDialog() {
    Object.defineProperty(prototype, 'showModal', {
      configurable: true,
      value(this: HTMLDialogElement) {
        this.open = true;
        this.querySelector('button')?.focus();
      },
    });
  }

  it.each(['native', 'fallback'])(
    'requires a fresh Enter to retry in the %s dialog',
    async (mode) => {
      if (mode === 'native') enableNativeDialog();
      global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
      const choice = checkOpponents('square8', 2, [9], false, controller.signal);
      const retry = await screen.findByText('Try again');
      expect(retry).toHaveFocus();
      expect(fireEvent.keyDown(retry, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyDown(retry, { key: 'Enter' })).toBe(true);
      controller.abort();
      await expect(choice).resolves.toBeNull();
    }
  );

  it('does not pass a shortcut through or allow stale consent after cancellation', async () => {
    const resign = jest.fn();
    renderHook(() => useGlobalGameShortcuts({ onResign: resign }));
    const { choice, back, local, opener } = prompt();
    fireEvent.keyDown(back, { key: 'r' });
    controller.abort();
    local.click();
    await expect(choice).resolves.toBe(false);
    expect(resign).not.toHaveBeenCalled();
    expect(opener).toHaveFocus();
    fireEvent.keyDown(opener, { key: 'r' });
    expect(resign).toHaveBeenCalledTimes(1);
  });

  it('keeps a later focus destination when the original request is aborted', async () => {
    const { choice } = prompt();
    const next = screen.getByText('Review');
    next.focus();
    controller.abort();
    await expect(choice).resolves.toBe(false);
    expect(next).toHaveFocus();
  });

  it('leaves the browser in charge of native Tab and Escape above the result', async () => {
    enableNativeDialog();
    const { back, close, choice } = prompt();
    expect(fireEvent.keyDown(back, { key: 'Tab' })).toBe(true);
    expect(fireEvent.keyDown(back, { key: 'Escape' })).toBe(true);
    expect(close).not.toHaveBeenCalled();
    fireEvent(screen.getByRole('dialog', { name: /Choose/ }), new Event('close'));
    await expect(choice).resolves.toBe(false);
  });
});
