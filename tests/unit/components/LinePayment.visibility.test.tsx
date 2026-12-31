import { render } from '@testing-library/react';
import type { PlayerChoice } from '../../../src/shared/types/game';
import { useLinePaymentVisibility } from '../../../src/client/hooks/useLineRewardVisibility';

const choice: PlayerChoice = {
  id: 'cost',
  playerNumber: 1,
  gameId: 'first-game',
  type: 'ring_elimination',
  eliminationContext: 'line',
  prompt: 'Pay for your line',
  timeoutMs: 30000,
  timeoutAction: 'remove 1 ring at 1,0',
  options: [
    {
      moveId: 'pay',
      stackPosition: { x: 1, y: 0 },
      capHeight: 2,
      totalHeight: 2,
      ringsToEliminate: 1,
    },
  ],
};

function Notice({
  offer = choice,
  ready = true,
}: {
  offer?: PlayerChoice | null;
  ready?: boolean;
}) {
  const notice = useLinePaymentVisibility(offer, ready);
  return (
    <main>
      <div className="game-table">
        <div role="grid" />
        {offer && <p ref={notice}>Remove a ring at b8</p>}
      </div>
    </main>
  );
}

describe('paying for a whole line on a phone', () => {
  const page = document.documentElement;
  const original = Object.getOwnPropertyDescriptor(document, 'scrollingElement');
  let boardTop = 176;
  let hidden = 116;
  beforeEach(() => {
    page.scrollTop = 0;
    boardTop = 176;
    hidden = 116;
    Object.defineProperty(document, 'scrollingElement', { configurable: true, value: page });
    jest.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: HTMLElement
    ) {
      const top =
        this.getAttribute('role') === 'grid' ? boardTop : window.innerHeight + hidden - 48;
      return { top, bottom: top + 48, height: 48 } as DOMRect;
    });
  });
  afterEach(() => {
    jest.restoreAllMocks();
    page.scrollTop = 0;
    if (original) Object.defineProperty(document, 'scrollingElement', original);
    else Reflect.deleteProperty(document, 'scrollingElement');
  });
  it('waits for the timer then reveals the complete fallback without hiding the top stack', () => {
    const { rerender } = render(<Notice ready={false} />);
    expect(page.scrollTop).toBe(0);
    rerender(<Notice />);
    expect(page.scrollTop).toBeGreaterThanOrEqual(hidden);
    expect(page.scrollTop).toBeLessThanOrEqual(boardTop);
  });
  it('does not fight manual scrolling on a clock reset but shows the cost again after disconnect', () => {
    const { rerender } = render(<Notice />);
    page.scrollTop = 12;
    rerender(<Notice ready={false} />);
    rerender(<Notice offer={{ ...choice, timeoutMs: 9000 }} />);
    expect(page.scrollTop).toBe(12);
    rerender(<Notice offer={null} />);
    rerender(<Notice />);
    expect(page.scrollTop).toBeGreaterThanOrEqual(hidden);
  });
  it('keeps the grid visible on an unusually short screen', () => {
    boardTop = 54;
    render(<Notice />);
    expect(page.scrollTop).toBe(0);
  });
  it('leaves a visible notice alone', () => {
    hidden = -30;
    render(<Notice />);
    expect(page.scrollTop).toBe(0);
  });
  it('leaves other phases alone', () => {
    render(<Notice offer={{ ...choice, eliminationContext: 'territory' }} />);
    expect(page.scrollTop).toBe(0);
  });
  it('leaves the board in place under an open dialog', () => {
    render(
      <>
        <div role="dialog" aria-modal="true" />
        <Notice />
      </>
    );
    expect(page.scrollTop).toBe(0);
  });
});
