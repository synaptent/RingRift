import { render } from '@testing-library/react';
import {
  MarkerArt,
  SelectedArt,
  StackArt,
  TargetArt,
} from '../../../src/client/components/board/pieces';
import { BoardView } from '../../../src/client/components/BoardView';
import { LOOKS, ThemeProvider, type StackView } from '../../../src/client/contexts/ThemeContext';
import { addStack, createTestBoard } from '../../utils/fixtures';

const RINGS = [1, 2, 2];
const every = LOOKS.flatMap((look) => [[look, '3d'] as const, [look, 'above'] as const]);

function draw(look: string, view: StackView, piece: React.ReactElement) {
  localStorage.setItem('ringrift:look', look);
  localStorage.setItem(`ringrift:stacks:${look}`, view);
  return render(
    <ThemeProvider>
      <svg>{piece}</svg>
    </ThemeProvider>
  ).container;
}

describe('the two ways to show stacks and markers', () => {
  afterEach(() => localStorage.clear());

  it.each(every)('%s, %s: shows whose rings are in a stack, and its height', (look, view) => {
    const svg = draw(look, view, <StackArt rings={RINGS} />);
    expect(svg.querySelector('text')).toHaveTextContent('3');
    expect(svg.innerHTML).toContain('var(--color-p1');
    expect(svg.innerHTML).toContain('var(--color-p2');
    expect(svg.innerHTML).not.toMatch(/NaN|undefined/);
  });

  it.each(LOOKS)('%s: the number of a tall stack in the top row stays on the board', (look) => {
    const board = createTestBoard('hex8');
    addStack(board, { x: -4, y: 0, z: 4 }, 1, 12);
    addStack(board, { x: 0, y: 0, z: 0 }, 1, 12);
    const svg = draw(look, '3d', <BoardView boardType="hex8" board={board} />);
    const topOfNumber = (x: number, y: number) => {
      const space = `button[data-x="${x}"][data-y="${y}"]`;
      const badge = svg.querySelector(`${space} [data-piece="stack"] text`)?.previousElementSibling;
      return Number(badge?.getAttribute('cy')) - Number(badge?.getAttribute('r'));
    };
    // The picture ends 78 units above the middle of a space in the top row.
    expect(topOfNumber(-4, 0)).toBeGreaterThanOrEqual(-78);
    // Elsewhere a stack of the same height keeps its full size.
    expect(topOfNumber(0, 0)).toBeLessThan(-90);
  });

  it.each(LOOKS)('%s: piles the rings up in 3D, the lowest drawn first', (look) => {
    const svg = draw(look, '3d', <StackArt rings={RINGS} />);
    const sides = [...svg.querySelectorAll('path[fill$="-side)"]')];
    expect(sides.map((side) => side.getAttribute('fill'))).toEqual([
      'var(--color-p2-side)',
      'var(--color-p2-side)',
      'var(--color-p1-side)',
    ]);
    const heights = sides.map((side) =>
      Number(side.getAttribute('d')?.match(/^M\S+ ([-\d.]+)/)?.[1])
    );
    expect(heights[0]).toBeGreaterThan(heights[1]);
    expect(heights[1]).toBeGreaterThan(heights[2]);
  });

  it.each(LOOKS)(
    '%s: from above, the lowest ring is the widest and the top one innermost',
    (look) => {
      const svg = draw(look, 'above', <StackArt rings={RINGS} showHeight={false} />);
      // Each ring's band, whether drawn as a line or as a disc under the next one.
      const colour = /^var\(--color-p(\d)\)$/;
      const bands = [...svg.querySelectorAll('circle, path')].flatMap((shape) => {
        const line = shape.getAttribute('stroke')?.match(colour);
        const disc = look === 'approachable' && shape.getAttribute('fill')?.match(colour);
        const found = line || disc;
        if (!found) return [];
        const start = shape.getAttribute('d')?.match(/^M([-\d.]+)/)?.[1];
        return [{ player: Number(found[1]), reach: Number(shape.getAttribute('r') ?? start) }];
      });
      expect(bands.map(({ player }) => player)).toEqual([2, 2, 1]);
      expect(bands[0].reach).toBeGreaterThan(bands[1].reach);
      expect(bands[1].reach).toBeGreaterThan(bands[2].reach);
    }
  );

  it.each(['tabletop', 'original'])('%s: a tall stack still shows whose it is', (look) => {
    const svg = draw(look, 'above', <StackArt rings={[1, 2, 2, 2, 2, 2, 2, 2, 2, 2]} />);
    const own = svg.querySelector('circle[stroke="var(--color-p1)"]');
    const others = [...svg.querySelectorAll('circle[stroke="var(--color-p2)"]')];
    expect(others).toHaveLength(7);
    for (const other of others) {
      const width = Number(other.getAttribute('stroke-width'));
      expect(width).toBeGreaterThan(0);
      expect(Number(own?.getAttribute('stroke-width'))).toBeGreaterThan(2 * width);
      expect(Number(other.getAttribute('r'))).toBeGreaterThan(Number(own?.getAttribute('r')));
    }
  });

  it.each(LOOKS)('%s: draws a marker for every player, with a side only in 3D', (look) => {
    for (const player of [1, 2, 3, 4]) {
      const solid = draw(look, '3d', <MarkerArt player={player} />);
      const flat = draw(look, 'above', <MarkerArt player={player} />);
      expect(solid.querySelector(`[fill="var(--color-p${player}-side)"]`)).not.toBeNull();
      expect(solid.innerHTML).toContain(`var(--color-p${player})`);
      expect(flat.innerHTML).toContain(`var(--color-p${player})`);
      expect(flat.innerHTML).not.toBe(solid.innerHTML);
      expect(solid.innerHTML).not.toMatch(/NaN|undefined/);
    }
  });

  it.each(every)('%s, %s: marks a stack at its foot, or all round it', (look, view) => {
    for (const mark of [<SelectedArt onStack />, <TargetArt kind="stack" />]) {
      const svg = draw(look, view, mark);
      expect(svg.querySelectorAll('ellipse')).toHaveLength(view === '3d' ? 1 : 0);
      expect(svg.querySelectorAll('circle')).toHaveLength(view === '3d' ? 0 : 1);
    }
  });

  it('can show the other view than the chosen one', () => {
    const chosen = draw('tabletop', 'above', <StackArt rings={RINGS} />).innerHTML;
    const other = draw('tabletop', '3d', <StackArt rings={RINGS} view="above" />).innerHTML;
    expect(other).toBe(chosen);
  });
});
