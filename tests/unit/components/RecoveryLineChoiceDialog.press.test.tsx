import { useState } from 'react';
import { useBoardDialogs } from '../../../src/client/hooks/useLastStackWarning';
import { usePressGuard } from '../../../src/client/hooks/useRematchPress';
import userEvent from '@testing-library/user-event';
import { act, render, renderHook, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useRecoveryChoice } from '../../../src/client/hooks/useRecoveryChoice';
import { Dialog } from '../../../src/client/components/ui/Dialog';
import { RecoveryLineChoiceDialog } from '../../../src/client/components/RecoveryLineChoiceDialog';
import type { Move } from '../../../src/shared/types/game';

const payments: Move[] = ['0,0', '7,7'].map((stack) => ({
  id: 'pay-' + stack,
  type: 'recovery_slide',
  player: 1,
  recoveryMode: 'line',
  recoveryOption: 1,
  extractionStacks: [stack],
  from: { x: 3, y: 2 },
  to: { x: 3, y: 3 },
  moveNumber: 1,
  thinkTime: 0,
  timestamp: new Date(0),
}));

it.each(['payment', 'cancel'])(
  'a stale %s press cannot answer a reissued recovery',
  async (action) => {
    const { result } = renderHook(() => useRecoveryChoice('game', 1));
    const offer = () => {
      let answer!: Promise<Move | null>;
      act(() => {
        answer = result.current.requestRecoveryChoice(payments);
      });
      return answer;
    };
    const prompt = () => (
      <RecoveryLineChoiceDialog
        boardType="square8"
        choices={result.current.recoveryChoices}
        onChoose={result.current.resolveRecoveryChoice}
      />
    );
    const first = offer();
    const { rerender } = render(prompt());
    const buttons = () => screen.getAllByRole('button');
    const user = userEvent.setup();
    const target = () => buttons()[action === 'payment' ? 1 : 2];
    const old = target();
    await user.pointer({ target: old, keys: '[MouseLeft>]' });
    rerender(prompt());
    expect(old).toHaveFocus();

    // The caller can reuse the same moves and IDs in a new request.
    const second = offer();
    rerender(prompt());
    await expect(first).resolves.toBeNull();
    await user.pointer({ target: target(), keys: '[/MouseLeft]' });
    expect(result.current.recoveryChoicePromptOpen).toBe(true);
    expect(buttons()[0]).toHaveFocus();
    await user.click(target());
    await expect(second).resolves.toBe(action === 'payment' ? payments[1] : null);
  }
);

it('blocks a repeating key at a recovery payment but allows a fresh press', () => {
  render(<RecoveryLineChoiceDialog boardType="square8" choices={payments} onChoose={jest.fn()} />);
  const pay = screen.getAllByRole('button')[0];
  for (const key of ['Enter', ' ']) {
    expect(fireEvent.keyDown(pay, { key, repeat: true })).toBe(false);
    expect(fireEvent.keyDown(pay, { key })).toBe(true);
  }
});

it('refreshes payment controls without stealing focus from a covering dialog', () => {
  const show = (choices: Move[]) => (
    <>
      <RecoveryLineChoiceDialog boardType="square8" choices={choices} onChoose={jest.fn()} />
      <Dialog isOpen onClose={jest.fn()} ariaLabel="Help">
        <button>Close help</button>
      </Dialog>
    </>
  );
  const { rerender } = render(show(payments));
  const close = screen.getByRole('button', { name: 'Close help' });
  expect(close).toHaveFocus();
  rerender(show(payments.slice()));
  expect(close).toHaveFocus();
});

describe('repeated taps across the payment dialog', () => {
  function tap(target: Element, time: number) {
    for (const type of ['pointerdown', 'click']) {
      const event = new MouseEvent(type, { bubbles: true, detail: 1, clientX: 64, clientY: 413 });
      Object.defineProperty(event, 'timeStamp', { value: time });
      fireEvent(target, event);
    }
  }

  function table() {
    const choose = jest.fn();
    const skip = jest.fn();
    function Turn() {
      const [open, setOpen] = useState(false);
      const press = usePressGuard();
      const dialogs = useBoardDialogs(press, {
        state: null,
        canAct: true,
        pendingChoice: null,
        from: undefined,
        landings: [],
        validMoves: payments,
        play: jest.fn(),
      });
      return (
        <>
          <main {...dialogs.tableGuard}>
            <button onClick={() => setOpen(true)}>Landing</button>
            <button onClick={skip}>{"Don't slide"}</button>
          </main>
          <RecoveryLineChoiceDialog
            {...dialogs.moveChoice}
            boardType="square8"
            choices={open ? payments : []}
            onChoose={(move) => {
              choose(move);
              setOpen(false);
            }}
          />
        </>
      );
    }
    render(<Turn />);
    tap(screen.getByText('Landing'), 1000);
    return { choose, skip };
  }

  it('starts at the question and requires a fresh press before spending a ring', () => {
    const { choose } = table();
    const pay = screen.getAllByRole('button', { name: /Pay one buried ring/ })[0];
    tap(pay, 1090);
    expect(choose).not.toHaveBeenCalled();
    expect(screen.getByRole('heading', { name: 'How do you want to pay?' })).toHaveFocus();
    tap(pay, 1500);
    expect(choose.mock.calls).toEqual([[payments[0]]]);
  });

  it.each(['back', 'backdrop', 'pay'] as const)(
    'keeps a second tap on %s off the exposed turn',
    (action) => {
      const { choose, skip } = table();
      const controls = {
        back: screen.getByText('Back to the board'),
        backdrop: screen.getByTestId('recovery-choice-overlay'),
        pay: screen.getAllByRole('button', { name: /Pay one buried ring/ })[1],
      };
      tap(controls[action], 1500);
      expect(choose.mock.calls).toEqual([[action === 'pay' ? payments[1] : null]]);
      const decline = screen.getByText("Don't slide");
      tap(decline, 1560);
      expect(skip).not.toHaveBeenCalled();
      tap(decline, 1940);
      expect(skip).toHaveBeenCalledTimes(1);
    }
  );
});

it.each([420, 800])(
  'keeps the question in view if a free claim starts at %i in a short dialog',
  async (top) => {
    const user = userEvent.setup();
    const onChoose = jest.fn();
    const free: Move = {
      ...payments[0],
      id: 'free',
      recoveryOption: 2,
      extractionStacks: [],
      collapsePositions: [1, 2, 3, 4].map((x) => ({ x, y: 3 })),
    };
    const rect = jest
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function (this: HTMLElement) {
        if (this.tagName === 'BUTTON') return { top, bottom: top + 80 } as DOMRect;
        return { top: 20, bottom: 460 } as DOMRect;
      });
    try {
      render(
        <RecoveryLineChoiceDialog
          boardType="square8"
          choices={[...payments, free]}
          onChoose={onChoose}
        />
      );
      expect(screen.getByRole('heading', { name: 'How do you want to pay?' })).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(onChoose).not.toHaveBeenCalled();
      await user.tab();
      expect(screen.getByRole('button', { name: /for free/ })).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(onChoose.mock.calls).toEqual([[free]]);
    } finally {
      rect.mockRestore();
    }
  }
);

it('keeps the payment under keyboard focus in view when the phone turns', async () => {
  let resize = () => {};
  const observer = { observe: jest.fn(), unobserve: jest.fn(), disconnect: jest.fn() };
  jest.spyOn(window, 'ResizeObserver').mockImplementation((report) => {
    resize = () => report([], observer);
    return observer;
  });
  const user = userEvent.setup();
  const onChoose = jest.fn();
  const view = render(
    <RecoveryLineChoiceDialog boardType="square8" choices={payments} onChoose={onChoose} />
  );
  const [first, last] = screen.getAllByRole('button', { name: /Pay one buried ring/ });
  first.scrollIntoView = jest.fn();
  last.scrollIntoView = jest.fn();
  resize();
  expect(screen.getByRole('heading')).toHaveFocus();
  await user.tab();
  await user.tab();
  expect(last).toHaveFocus();
  resize();
  expect(last.scrollIntoView).toHaveBeenCalledWith(expect.objectContaining({ block: 'nearest' }));
  expect(first.scrollIntoView).not.toHaveBeenCalled();
  expect(observer.observe).toHaveBeenCalledWith(screen.getByRole('dialog'));
  expect(last).toHaveFocus();
  expect(onChoose).not.toHaveBeenCalled();
  await user.keyboard('{Enter}');
  expect(onChoose.mock.calls).toEqual([[payments[1]]]);
  view.unmount();
  expect(observer.disconnect).toHaveBeenCalled();
});
