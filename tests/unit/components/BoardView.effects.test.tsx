/** A claim fills space by space, and rings that are out travel to their player's total. */
import { act, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardView } from '../../../src/client/components/BoardView';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { createTestBoard } from '../../utils/fixtures';

const show = (effects: Partial<React.ComponentProps<typeof BoardView>>) => {
  const board = createTestBoard('square8');
  board.markers.set('1,1', { player: 2, position: { x: 1, y: 1 }, type: 'regular' });
  const page = (props: typeof effects) => (
    <AccessibilityProvider>
      <b data-rings-out="2">4</b>
      <BoardView boardType="square8" board={board} {...props} />
    </AccessibilityProvider>
  );
  const view = render(page({}));
  view.rerender(page(effects));
  return view;
};

describe('what a move causes, on the board', () => {
  it('marks the whole claim, then fills one space after another', () => {
    const cells = [
      { x: 1, y: 1 },
      { x: 2, y: 1 },
      { x: 3, y: 1 },
    ];
    show({ claim: { id: 'claim', cells, player: 1, highlightMs: 500, cellMs: 160 } });
    const fill = screen.getByTestId('claim-fill');
    expect(fill).toHaveAttribute('aria-hidden', 'true');
    expect(fill.querySelectorAll('.claim-area rect')).toHaveLength(3);
    const delays = [...fill.querySelectorAll<SVGElement>('.claim-space')].map(
      (space) => space.style.animationDelay
    );
    expect(delays).toEqual(['500ms', '660ms', '820ms']);
    // The marker that was there gives way as its space fills.
    expect(document.querySelectorAll('.claimed-marker')).toHaveLength(1);
  });

  it('takes each ring from its space to the total it adds to, then puts it away', () => {
    const at = (left: number, top: number) => ({ left, top, width: 40, height: 40 }) as DOMRect;
    jest.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: Element
    ) {
      return this.hasAttribute('data-rings-out') ? at(500, 0) : at(100, 200);
    });
    let frame: FrameRequestCallback = () => {};
    jest.spyOn(window, 'requestAnimationFrame').mockImplementation((next) => {
      frame = next;
      return 1;
    });
    try {
      const rings = [1, 2].map((color) => ({ from: { x: 3, y: 3 }, color, creditedTo: 2 }));
      const { unmount } = show({ leaving: { id: 'out', rings, staggerMs: 100, flightMs: 700 } });
      const pieces = [...screen.getByTestId('leaving-rings').children] as HTMLElement[];
      expect(pieces).toHaveLength(2);
      expect(pieces[0].style.transform).toBe('translate(100px, 200px)');
      act(() => frame(0));
      act(() => frame(700));
      expect(pieces[0].style.transform).toBe('translate(500px, 0px) scale(0.5)');
      expect(pieces[0].style.opacity).toBe('0');
      expect(pieces[1].style.opacity).toBe('1');
      unmount();
      expect(screen.queryByTestId('leaving-rings')).not.toBeInTheDocument();
    } finally {
      jest.restoreAllMocks();
    }
  });
});
