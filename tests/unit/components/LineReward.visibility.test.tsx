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
});
