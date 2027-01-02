import '@testing-library/jest-dom';
import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HistoryPlaybackPanel } from '../../../src/client/components/HistoryPlaybackPanel';
import { Dialog } from '../../../src/client/components/ui/Dialog';
import { useRematchPress } from '../../../src/client/hooks/useRematchPress';
import { useGlobalGameShortcuts } from '../../../src/client/hooks/useKeyboardNavigation';
import {
  checkOpponents,
  chooseLocalAI,
  SandboxOpponents,
} from '../../../src/client/utils/aiOpponent';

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

  const press = (target: HTMLElement, time: number, clientX = 188) => {
    for (const type of ['pointerdown', 'click']) {
      const event = new MouseEvent(type, {
        bubbles: true,
        cancelable: true,
        detail: 1,
        clientX,
        clientY: 318,
      });
      fireEvent(target, Object.defineProperty(event, 'timeStamp', { value: time }));
    }
  };

  it('requires a fresh press between a landing, a retry and changing opponent', async () => {
    const { result } = renderHook(() => useRematchPress(() => {}, true));
    const onCell = jest.fn();
    render(
      <main data-local-game="" {...result.current.guard}>
        <button data-x="3" data-y="7" onClick={onCell}>
          Land
        </button>
      </main>
    );
    const cell = screen.getByText('Land');
    press(cell, 900);
    press(cell, 1000);
    expect(onCell).toHaveBeenCalledTimes(2);

    const policy = new SandboxOpponents();
    const request = jest.fn().mockResolvedValue(null);
    const turn = policy.request('one', 9, request, () => true);
    const weaker = await screen.findByRole('button', { name: /weaker/i });
    press(weaker, 1120);
    expect(weaker).toBeInTheDocument();
    expect(request).toHaveBeenCalledTimes(1);

    press(screen.getByRole('button', { name: /level 9/i }), 1400);
    const retry = await screen.findByRole('button', { name: /level 9/i });
    press(retry, 1490);
    expect(retry).toBeInTheDocument();
    expect(request).toHaveBeenCalledTimes(2);
    press(screen.getByRole('button', { name: /weaker/i }), 1850);
    await expect(turn).resolves.toBeNull();
    expect(policy.localAfterMove('one')).toBe(0);

    press(cell, 1910);
    expect(onCell).toHaveBeenCalledTimes(2);
    press(cell, 2150);
    expect(onCell).toHaveBeenCalledTimes(3);
  });

  it.each([
    ['Leave it for now', /weaker/i],
    ["Don't slide", /level 9/i],
  ] as const)('keeps the opponent choice after a repeated tap on %s', async (label, name) => {
    renderHook(() => useRematchPress(() => {}, true));
    const policy = new SandboxOpponents();
    const request = jest.fn().mockResolvedValue(null);
    let turn!: Promise<unknown>;
    render(
      <main data-local-game="">
        <button
          onClick={() => {
            turn = policy.request('one', 9, request, () => true);
          }}
        >
          <span>{label}</span>
        </button>
      </main>
    );
    press(screen.getByText(label), 1000);
    const choice = await screen.findByRole('button', { name });
    press(choice, 1100);
    expect(choice).toBeInTheDocument();
    press(choice, 1150);
    expect(choice).toBeInTheDocument();
    expect(request).toHaveBeenCalledTimes(1);
    // A different point is deliberate, even inside the double-tap interval.
    press(screen.getByRole('button', { name: /weaker/i }), 1170, 120);
    await expect(turn).resolves.toBeNull();
    expect(policy.localAfterMove('one')).toBe(0);
  });

  it.each(['square8', 'hex8'] as const)(
    'does not treat repeated Play again taps as consent to a weaker opponent on %s',
    async (board) => {
      global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
      let choice!: ReturnType<typeof checkOpponents>;
      const { result } = renderHook(() =>
        useRematchPress(() => {
          choice = checkOpponents(board, 2, [2], false, controller.signal, 'rematch');
        }, false)
      );
      render(<button onClick={result.current.playAgain}>Play again</button>);
      press(screen.getByText('Play again'), 1000);
      const weaker = await screen.findByRole('button', { name: /weaker/i });
      press(weaker, 1140);
      expect(weaker).toBeInTheDocument();
      press(weaker, 1299);
      expect(weaker).toBeInTheDocument();
      expect(global.fetch).toHaveBeenCalledTimes(1);
      press(weaker, 1300);
      await expect(choice).resolves.toBe('local_heuristic');
    }
  );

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

  function useNativePrompt() {
    Object.defineProperty(prototype, 'showModal', {
      configurable: true,
      value(this: HTMLDialogElement) {
        this.open = true;
        this.querySelector('button')?.focus();
      },
    });
  }

  it('keeps the first button focused when only later choices overflow', async () => {
    useNativePrompt();
    const height = jest.spyOn(Element.prototype, 'scrollHeight', 'get').mockReturnValue(800);
    try {
      const { choice, back } = prompt();
      expect(back).toHaveFocus();
      controller.abort();
      await expect(choice).resolves.toBe(false);
    } finally {
      height.mockRestore();
    }
  });

  it.each(['native', 'fallback'])(
    'starts a scrolling %s prompt at the explanation and keeps the choices reachable',
    async (kind) => {
      if (kind === 'native') {
        Object.defineProperty(prototype, 'showModal', {
          configurable: true,
          value(this: HTMLDialogElement) {
            this.open = true;
            this.querySelector('button')?.focus();
            this.scrollTop = 300;
          },
        });
      }
      const user = userEvent.setup();
      const height = jest.spyOn(Element.prototype, 'scrollHeight', 'get').mockReturnValue(800);
      try {
        const { choice, back, local } = prompt();
        const title = screen.getByRole('heading', { name: /Choose/ });
        expect(title).toHaveFocus();
        expect(title.parentElement?.scrollTop).toBe(0);
        if (kind === 'fallback') {
          await user.tab({ shift: true });
          expect(local).toHaveFocus();
          await user.tab();
          expect(back).toHaveFocus();
        } else {
          await user.tab();
          expect(back).toHaveFocus();
        }
        controller.abort();
        await expect(choice).resolves.toBe(false);
      } finally {
        height.mockRestore();
      }
    }
  );

  it('releases a hidden opponent button when text or orientation changes', async () => {
    const disconnect = jest.fn();
    let resize: () => void = () => undefined;
    const watcher = jest.spyOn(window, 'ResizeObserver').mockImplementation((report) => {
      const observer = { observe: jest.fn(), unobserve: jest.fn(), disconnect };
      resize = () => report([], observer);
      return observer;
    });
    try {
      const user = userEvent.setup();
      const { back, local, choice } = prompt();
      const title = screen.getByRole('heading', { name: /Choose/ });
      const card = title.parentElement;
      if (!card) throw new Error('Missing opponent dialog');
      await user.tab();
      expect(local).toHaveFocus();

      const bounds = (bottom: number, top = 0) => ({ top, bottom }) as DOMRect;
      jest.spyOn(card, 'getBoundingClientRect').mockReturnValue(bounds(500));
      const button = jest.spyOn(local, 'getBoundingClientRect').mockReturnValue(bounds(460, 416));
      resize();
      expect(local).toHaveFocus();
      button.mockReturnValue(bounds(720, 676));
      local.scrollIntoView = jest.fn();
      card.scrollTop = 80;
      resize();
      expect(local.scrollIntoView).toHaveBeenCalledWith({ block: 'nearest' });
      expect(local).toHaveFocus();

      card.scrollTop = 0;
      resize();
      expect(title).toHaveFocus();
      await user.keyboard('[Enter]');
      expect(local).toBeInTheDocument();

      await user.tab();
      expect(back).toHaveFocus();
      controller.abort();
      await expect(choice).resolves.toBe(false);
      expect(disconnect).toHaveBeenCalled();
    } finally {
      watcher.mockRestore();
    }
  });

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
    fireEvent.keyDown(opener, { key: 'Escape', repeat: true });
    expect(close).not.toHaveBeenCalled();
    await user.keyboard('[Escape]');
    expect(close).toHaveBeenCalledTimes(1);
  });

  it('keeps game keys and reverse Tab inside the fallback after clicking its text', async () => {
    const user = userEvent.setup();
    const resign = jest.fn();
    renderHook(() => useGlobalGameShortcuts({ onResign: resign }));
    const { choice, close, local } = prompt();
    await user.click(screen.getByText('Unavailable'));
    await user.keyboard('r');
    expect(resign).not.toHaveBeenCalled();
    await user.tab({ shift: true });
    expect(local).toHaveFocus();
    await user.keyboard('[Escape]');
    await expect(choice).resolves.toBe(false);
    expect(close).not.toHaveBeenCalled();
  });

  it.each(['back', 'abort'])(
    'stops the last history step under an in-page opponent prompt (%s)',
    async (action) => {
      jest.useFakeTimers();
      try {
        const seek = jest.fn();
        render(
          <HistoryPlaybackPanel
            totalMoves={12}
            currentMoveIndex={11}
            isViewingHistory
            onMoveIndexChange={seek}
            onExitHistoryView={jest.fn()}
            onEnterHistoryView={jest.fn()}
          />
        );
        const play = () => fireEvent.click(screen.getByLabelText('Play'));
        const tick = (ms: number) =>
          act(() => {
            jest.advanceTimersByTime(ms);
          });
        play();
        tick(999);
        const choice = chooseLocalAI('Unavailable', 'Keep board', controller.signal, false);
        tick(1);
        expect(seek).not.toHaveBeenCalled();
        const panel = screen.getByRole('dialog', { name: /Choose/ });
        expect(panel).toHaveAttribute('aria-modal', 'true');
        if (action === 'abort') controller.abort();
        else fireEvent.click(screen.getByText('Keep board'));
        await expect(choice).resolves.toBe(false);
        expect(panel).not.toBeInTheDocument();
        tick(1000);
        expect(seek).not.toHaveBeenCalled();
        play();
        tick(1000);
        expect(seek).toHaveBeenCalledTimes(1);
        expect(seek.mock.calls[0][0]).toBe(12);
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it('keeps a tap outside the opponent choices off the board without accepting either choice', async () => {
    const user = userEvent.setup();
    const { back, local, choice, opener, close } = prompt();
    const panel = screen.getByRole('dialog', { name: /Choose/ });
    expect(panel).toHaveClass('fixed', 'inset-0');
    await user.click(panel);
    expect(back).toBeVisible();
    await user.tab({ shift: true });
    expect(local).toHaveFocus();
    await user.keyboard('{Escape}');
    await expect(choice).resolves.toBe(false);
    expect(close).not.toHaveBeenCalled();
    expect(opener).toHaveFocus();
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

  it('requires a new press before retrying an outage again', async () => {
    const user = userEvent.setup();
    global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
    const choice = checkOpponents('square8', 2, [9], false, controller.signal);
    const first = await screen.findByText('Try again');
    await user.keyboard('[Enter>]');
    const second = await screen.findByText('Try again');
    expect(second).not.toBe(first);
    expect(second).toHaveFocus();
    expect(fireEvent.keyDown(second, { key: 'Enter', repeat: true })).toBe(false);
    await user.keyboard('[/Enter]');
    expect(global.fetch).toHaveBeenCalledTimes(2);
    await user.keyboard('[Space]');
    expect(global.fetch).toHaveBeenCalledTimes(3);
    await user.keyboard('[Escape]');
    await expect(choice).resolves.toBeNull();
  });

  it('does not turn one held Escape into repeated service calls during a turn', async () => {
    const user = userEvent.setup();
    const policy = new SandboxOpponents();
    const request = jest
      .fn()
      .mockResolvedValueOnce(null)
      .mockResolvedValueOnce(null)
      .mockResolvedValue({ move: 'ready' });
    const turn = policy.request('one', 9, request, () => true);
    const first = await screen.findByRole('button', { name: /level 9/i });
    await user.keyboard('[Escape>]');
    const second = await screen.findByRole('button', { name: /level 9/i });
    expect(second).not.toBe(first);
    fireEvent.keyDown(second, { key: 'Escape', repeat: true });
    await user.keyboard('[/Escape]');
    expect(request).toHaveBeenCalledTimes(2);
    await user.keyboard('[Enter]');
    await expect(turn).resolves.toEqual({ move: 'ready' });
    expect(policy.localAfterMove('one')).toBeUndefined();
  });

  it('ignores Space released on a retry that appeared after the key went down', async () => {
    const user = userEvent.setup();
    global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
    render(<button type="button">Cancel check</button>);
    screen.getByText('Cancel check').focus();
    await user.keyboard('[Space>]');
    const choice = checkOpponents('hex8', 2, [9], false, controller.signal);
    const retry = await screen.findByText('Try again');
    await user.keyboard('[/Space]');
    expect(global.fetch).toHaveBeenCalledTimes(1);
    expect(retry).toHaveFocus();
    await user.keyboard('[Escape]');
    await expect(choice).resolves.toBeNull();
  });

  it('does not switch opponents when Space was pressed on a different choice', async () => {
    const user = userEvent.setup();
    const { choice, back, local } = prompt();
    expect(back).toHaveFocus();
    await user.keyboard('[Space>]');
    await user.tab();
    expect(local).toHaveFocus();
    await user.keyboard('[/Space]');
    expect(local).toHaveFocus();
    await user.keyboard('[Space]');
    await expect(choice).resolves.toBe(true);
  });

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

  it('keeps shortcuts off the underlying game when focus leaves the native prompt', async () => {
    const toggle = jest.fn();
    renderHook(() => useGlobalGameShortcuts({ onShowHelp: toggle }));
    useNativePrompt();
    const { back, close, choice } = prompt();
    // Shift+Tab can leave the browser's native dialog with body as the event target.
    back.blur();
    expect(document.body).toHaveFocus();
    fireEvent.keyDown(document.body, { key: '?' });
    expect(toggle).not.toHaveBeenCalled();
    expect(fireEvent.keyDown(document.body, { key: 'Escape', repeat: true })).toBe(false);
    expect(fireEvent.keyDown(document.body, { key: 'Escape' })).toBe(true);
    expect(close).not.toHaveBeenCalled();
    controller.abort();
    await expect(choice).resolves.toBe(false);
    fireEvent.keyDown(document.body, { key: '?' });
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(toggle).toHaveBeenCalledTimes(1);
    expect(close).toHaveBeenCalledTimes(1);
  });

  it('leaves the browser in charge of native Tab and Escape above the result', async () => {
    useNativePrompt();
    const { back, close, choice } = prompt();
    expect(fireEvent.keyDown(back, { key: 'Enter', repeat: true })).toBe(false);
    expect(fireEvent.keyDown(back, { key: 'Escape', repeat: true })).toBe(false);
    expect(fireEvent.keyDown(back, { key: 'Enter' })).toBe(true);
    expect(fireEvent.keyDown(back, { key: 'Tab' })).toBe(true);
    expect(fireEvent.keyDown(back, { key: 'Escape' })).toBe(true);
    expect(close).not.toHaveBeenCalled();
    fireEvent(screen.getByRole('dialog', { name: /Choose/ }), new Event('close'));
    await expect(choice).resolves.toBe(false);
  });
});
