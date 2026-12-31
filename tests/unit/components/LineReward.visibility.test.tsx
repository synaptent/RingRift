import { lineRewardFromClick } from '../../../src/client/utils/lineRewardClick';
import { StrictMode } from 'react';
import { LineClockReady } from '../../../src/client/hooks/useLineRewardVisibility';
import { render, screen } from '@testing-library/react';
import type { LineRewardChoice } from '../../../src/shared/types/game';
import { LineRewardChoices } from '../../../src/client/components/game/LineRewardChoices';

const choice: LineRewardChoice = {
  type: 'line_reward_option',
  id: 'reward',
  gameId: 'first-game',
  playerNumber: 1,
  prompt: 'Which markers?',
  timeoutMs: 30000,
  timeoutAction: 'keep your rings and collapse 0,0 · 1,0 · 2,0 · 3,0',
  options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
  segments: [
    { optionId: 'all', isCollapseAll: true, positions: [0, 1, 2, 3, 4].map((x) => ({ x, y: 0 })) },
    { optionId: 'first', isCollapseAll: false, positions: [0, 1, 2, 3].map((x) => ({ x, y: 0 })) },
  ],
};

describe('visibility of timed line choices', () => {
  const scroll = jest.fn();
  const onSelect = jest.fn();
  const previous = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'scrollIntoView');
  function position(top: number, height: number) {
    jest
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockReturnValue({ top, height, bottom: top + height } as DOMRect);
  }
  const panel = (offer = choice) => (
    <LineRewardChoices boardType="square8" choice={offer} onSelect={onSelect} />
  );

  beforeEach(() => {
    Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', {
      configurable: true,
      value: scroll,
    });
    position(window.innerHeight - 10, 150);
  });
  afterEach(() => {
    jest.restoreAllMocks();
    jest.clearAllMocks();
    if (previous) Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', previous);
    else Reflect.deleteProperty(HTMLElement.prototype, 'scrollIntoView');
  });

  it('reveals clipped buttons once without choosing or taking focus, even if time changes', () => {
    const original = document.activeElement;
    const { rerender } = render(panel());
    expect(scroll).toHaveBeenCalledWith(expect.objectContaining({ block: 'nearest' }));
    rerender(panel({ ...choice, timeoutMs: 5000 }));
    expect(scroll).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(original);
    expect(onSelect).not.toHaveBeenCalled();
  });

  it('recognizes different markers with reused IDs and a restored offer after disconnect', () => {
    const { rerender } = render(panel());
    const next = {
      ...choice,
      segments: (choice.segments ?? []).map((s) => ({
        ...s,
        positions: s.positions.map((p) => ({ ...p, y: 1 })),
      })),
    };
    rerender(panel(next));
    expect(scroll).toHaveBeenCalledTimes(2);
    rerender(<div />);
    rerender(panel(next));
    expect(scroll).toHaveBeenCalledTimes(3);
  });

  it('waits for the inserted clock row and ignores later clock resets on the same offer', () => {
    const view = (ready: boolean) => (
      <LineClockReady.Provider value={ready}>{panel()}</LineClockReady.Provider>
    );
    const { rerender } = render(view(false));
    expect(scroll).not.toHaveBeenCalled();
    rerender(view(true));
    expect(scroll).toHaveBeenCalledTimes(1);
    rerender(view(false));
    rerender(view(true));
    expect(scroll).toHaveBeenCalledTimes(1);
  });

  it('leaves an entirely visible choice alone', () => {
    position(100, 150);
    render(panel());
    expect(scroll).not.toHaveBeenCalled();
  });

  it.each([
    ['the last button would push the clock out of view', 160, window.innerHeight - 32],
    ['the buttons fit but the clock is clipped', -12, 200],
  ] as const)('shows the time and first alternatives when %s', (_, top, height) => {
    jest.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: HTMLElement
    ) {
      const y = this.hasAttribute('data-choice-clock') ? top : top + 100;
      const h = y === top ? 24 : height;
      return { top: y, height: h, bottom: y + h } as DOMRect;
    });
    render(
      <section>
        <p data-choice-clock="">30s left to choose</p>
        <p>If time runs out, the game will keep your rings.</p>
        {panel()}
      </section>
    );
    expect(scroll.mock.instances[0]).toBe(screen.getByText('30s left to choose'));
    expect(scroll).toHaveBeenCalledWith(expect.objectContaining({ block: 'start' }));
    expect(onSelect).not.toHaveBeenCalled();
  });

  it('does not scroll an untimed local choice', () => {
    const local = { ...choice };
    delete local.timeoutMs;
    delete local.timeoutAction;
    render(panel(local));
    expect(scroll).not.toHaveBeenCalled();
  });

  it('does not move the page under an open dialog', () => {
    render(
      <>
        <div role="dialog" aria-modal="true" />
        {panel()}
      </>
    );
    expect(scroll).not.toHaveBeenCalled();
  });

  it('respects a player typing in chat', () => {
    const { rerender } = render(
      <>
        <input aria-label="Chat" />
      </>
    );
    const field = screen.getByRole('textbox');
    field.focus();
    rerender(
      <>
        <input aria-label="Chat" />
        {panel()}
      </>
    );
    expect(document.activeElement).toBe(field);
    expect(scroll).not.toHaveBeenCalled();
  });

  it('reveals the first alternatives rather than the end of a list taller than the phone', () => {
    position(window.innerHeight, window.innerHeight + 200);
    render(panel());
    expect(scroll.mock.instances[0]).toBe(screen.getAllByRole('button')[1]);
  });

  describe('asking for the line buttons from the board', () => {
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      jest.useRealTimers();
    });
    it.each([
      ['shared marker', 1],
      ['blank space', 7],
    ] as const)(
      'shows the buttons again after tapping a %s without activating a default',
      (_, x) => {
        const { container } = render(panel());
        const group = container.firstElementChild;
        scroll.mockClear();
        expect(lineRewardFromClick(choice, { x, y: 0 })).toBeUndefined();
        jest.advanceTimersByTime(299);
        expect(scroll).not.toHaveBeenCalled();
        jest.advanceTimersByTime(1);
        expect(scroll).toHaveBeenCalledTimes(1);
        expect(document.activeElement).toBe(group);
        expect(onSelect).not.toHaveBeenCalled();
      }
    );

    it('keeps a unique answer direct and leaves focus with the board', () => {
      render(panel());
      const initial = document.activeElement;
      scroll.mockClear();
      expect(lineRewardFromClick(choice, { x: 4, y: 0 })).toBe('all');
      expect(document.activeElement).toBe(initial);
      expect(scroll).not.toHaveBeenCalled();
    });

    it('works for an untimed game without scrolling or focusing on mount', () => {
      const untimed = { ...choice, timeoutMs: 0 };
      const before = document.activeElement;
      const { container } = render(panel(untimed));
      expect(scroll).not.toHaveBeenCalled();
      expect(document.activeElement).toBe(before);
      lineRewardFromClick(untimed, { x: 1, y: 0 });
      expect(document.activeElement).toBe(container.firstElementChild);
      jest.advanceTimersByTime(300);
      expect(scroll).toHaveBeenCalledTimes(1);
    });

    it('follows the actual displayed choice, even with repeated IDs and strict effects', () => {
      const next = { ...choice, timeoutMs: 500 };
      const { rerender, unmount, container } = render(<StrictMode>{panel()}</StrictMode>);
      rerender(<StrictMode>{panel(next)}</StrictMode>);
      scroll.mockClear();
      lineRewardFromClick(choice, { x: 7, y: 0 });
      expect(scroll).not.toHaveBeenCalled();
      lineRewardFromClick(next, { x: 1, y: 0 });
      expect(document.activeElement).toBe(container.firstElementChild);
      unmount();
      jest.advanceTimersByTime(300);
      expect(scroll).not.toHaveBeenCalled();
      scroll.mockClear();
      lineRewardFromClick(next, { x: 1, y: 0 });
      expect(scroll).not.toHaveBeenCalled();
    });

    it('does not jump out of a dialog on a missed press', () => {
      render(
        <>
          {panel()}
          <aside aria-modal="true" role="dialog">
            <input aria-label="Message" />
          </aside>
        </>
      );
      const field = screen.getByRole('textbox');
      field.focus();
      lineRewardFromClick(choice, { x: 1, y: 0 });
      jest.advanceTimersByTime(300);
      expect(document.activeElement).toBe(field);
      expect(scroll).not.toHaveBeenCalled();
    });

    it('does not move buttons underneath a second tap', () => {
      render(panel());
      scroll.mockClear();
      lineRewardFromClick(choice, { x: 1, y: 0 });
      jest.advanceTimersByTime(120);
      lineRewardFromClick(choice, { x: 1, y: 0 });
      jest.advanceTimersByTime(180);
      expect(scroll).not.toHaveBeenCalled();
      jest.advanceTimersByTime(120);
      expect(scroll).toHaveBeenCalledTimes(1);
    });
    it('leaves the view alone if the player has moved on', () => {
      render(
        <>
          {panel()}
          <input aria-label="Message" />
        </>
      );
      scroll.mockClear();
      lineRewardFromClick(choice, { x: 1, y: 0 });
      screen.getByRole('textbox').focus();
      jest.advanceTimersByTime(300);
      expect(scroll).not.toHaveBeenCalled();
    });
  });

  describe('returning to the board', () => {
    const existing = Object.getOwnPropertyDescriptor(document, 'scrollingElement');
    const page = document.documentElement;
    beforeEach(() => {
      Object.defineProperty(document, 'scrollingElement', { configurable: true, value: page });
      page.scrollTop = 48;
      scroll.mockImplementation(() => {
        page.scrollTop = 216;
      });
    });
    afterEach(() => {
      scroll.mockReset();
      page.scrollTop = 0;
      if (existing) Object.defineProperty(document, 'scrollingElement', existing);
      else Reflect.deleteProperty(document, 'scrollingElement');
    });

    it('returns to the original view on dismissal, including in strict mode', () => {
      const { unmount } = render(<StrictMode>{panel()}</StrictMode>);
      expect(page.scrollTop).toBe(216);
      window.dispatchEvent(new Event('scroll'));
      unmount();
      expect(page.scrollTop).toBe(48);
    });

    it('keeps the original view across two successive offers and a clock reset', () => {
      const view = (ready: boolean, id: string) => (
        <LineClockReady.Provider value={ready}>{panel({ ...choice, id })}</LineClockReady.Provider>
      );
      const { rerender, unmount } = render(view(true, 'A'));
      rerender(view(false, 'B'));
      expect(page.scrollTop).toBe(216);
      scroll.mockImplementationOnce(() => {
        page.scrollTop = 312;
      });
      rerender(view(true, 'B'));
      expect(page.scrollTop).toBe(312);
      unmount();
      expect(page.scrollTop).toBe(48);
    });

    it('handles an inserted disconnect banner when the table stays put on screen', () => {
      const { rerender } = render(<section className="game-table">{panel()}</section>);
      expect(page.scrollTop).toBe(216);
      // Simulate native scroll anchoring under a new banner. The table's
      // rectangle stays fixed even though the document offset changes.
      page.scrollTop = 340;
      rerender(<section className="game-table" />);
      expect(page.scrollTop).toBe(48);
    });

    it('respects a new reading position after the reveal', () => {
      const { unmount } = render(panel());
      page.scrollTop = 119;
      window.dispatchEvent(new Event('scroll'));
      unmount();
      expect(page.scrollTop).toBe(119);
    });

    it('remembers the new starting position if the player moved between offers', () => {
      const { rerender, unmount } = render(panel());
      page.scrollTop = 119;
      window.dispatchEvent(new Event('scroll'));
      rerender(panel({ ...choice, id: 'second' }));
      expect(page.scrollTop).toBe(216);
      window.dispatchEvent(new Event('scroll'));
      unmount();
      expect(page.scrollTop).toBe(119);
    });

    it('does not move the page when a dialog is open at dismissal', () => {
      const { rerender } = render(<>{panel()}</>);
      rerender(
        <>
          {panel()}
          <div role="dialog" aria-modal="true" />
        </>
      );
      rerender(
        <>
          {null}
          <div role="dialog" aria-modal="true" />
        </>
      );
      expect(page.scrollTop).toBe(216);
    });

    it('does not move focused chat input when an offer times out', () => {
      const { rerender } = render(
        <>
          <input aria-label="Chat" />
          {panel()}
        </>
      );
      const field = screen.getByRole('textbox');
      field.focus();
      rerender(
        <>
          <input aria-label="Chat" />
        </>
      );
      expect(page.scrollTop).toBe(216);
      expect(document.activeElement).toBe(field);
    });
  });
});
