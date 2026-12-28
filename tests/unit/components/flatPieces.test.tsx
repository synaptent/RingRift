import { render } from '@testing-library/react';
import { FlatSpace, FlatStack } from '../../../src/client/components/board/flatPieces';
import { signPath, ToyStack } from '../../../src/client/components/board/toyPieces';

const draw = (piece: React.ReactElement) => render(<svg>{piece}</svg>).container;

describe('Notebook pieces', () => {
  it('shows every ring of a stack, from the top one outwards in', () => {
    const svg = draw(<FlatStack x={0} y={0} look="notebook" rings={[1, 2, 2]} showHeight />);
    const bands = [...svg.querySelectorAll('circle[fill="none"]')];
    expect(bands.map((band) => band.getAttribute('stroke'))).toEqual([
      'var(--color-p1)',
      'var(--color-p2)',
      'var(--color-p2)',
    ]);
    const radii = bands.map((band) => Number(band.getAttribute('r')));
    expect(radii).toEqual([...radii].sort((a, b) => b - a));
    expect(svg.querySelector('text')).toHaveTextContent('3');
  });

  it.each([true, false])('stripes claimed ground differently for each player (hex: %s)', (hex) => {
    const paths = [1, 2, 3, 4].map((owner) =>
      draw(<FlatSpace x={200} y={100} look="notebook" owner={owner} hex={hex} />)
        .querySelector('path')
        ?.getAttribute('d')
    );
    expect(new Set(paths).size).toBe(4);
    for (const path of paths) {
      const lines = path?.match(/M[^M]+/g) ?? [];
      expect(lines.length).toBeGreaterThan(4);
      for (const line of lines) {
        const ends = [...line.matchAll(/(-?[\d.]+) (-?[\d.]+)/g)];
        expect(ends).toHaveLength(2);
        for (const [, x, y] of ends) {
          expect(Math.abs(Number(x) - 200)).toBeLessThanOrEqual(54.5);
          expect(Math.abs(Number(y) - 100)).toBeLessThanOrEqual(54.5);
        }
      }
    }
  });
});

describe('Lattice pieces', () => {
  it('gives every player shapes of their own shade, with no space drawn under them', () => {
    const empty = draw(<FlatSpace x={0} y={0} look="lattice" hex={false} />);
    expect(empty.querySelectorAll('circle')).toHaveLength(1);
    expect(empty.querySelector('rect, path, polygon')).toBeNull();

    const claimed = draw(<FlatSpace x={0} y={0} look="lattice" owner={2} hex={false} />);
    const field = claimed.querySelector('path');
    expect(field?.getAttribute('d')?.match(/M/g)).toHaveLength(16);
    expect(field).toHaveAttribute('fill', 'var(--color-p2)');
  });

  it('shows the rings of a stack from the top one outwards in, and its height', () => {
    const svg = draw(<FlatStack x={0} y={0} look="lattice" rings={[1, 2, 2]} showHeight />);
    const shades = [...svg.querySelectorAll('g > circle[stroke^="var(--color-p"]')];
    expect(shades.map((c) => c.getAttribute('stroke'))).toEqual([
      'var(--color-p1)',
      'var(--color-p2)',
      'var(--color-p2)',
    ]);
    expect(svg.querySelector('text')).toHaveTextContent('3');
  });
});

describe('Approachable pieces', () => {
  it('gives a face to the top ring only, whatever the height of the stack', () => {
    const eyes = (rings: number[]) =>
      draw(<ToyStack x={0} y={0} rings={rings} base={4} step={17} />).querySelectorAll(
        'circle[fill="#1d2440"]'
      );
    expect(eyes([1])).toHaveLength(2);
    expect(eyes([1, 2, 2, 1])).toHaveLength(2);
  });

  it('gives every player a sign of their own', () => {
    const signs = [1, 2, 3, 4].map((player) => signPath(player, 0, 0, 10));
    expect(new Set(signs).size).toBe(4);
    for (const sign of signs) expect(sign).not.toMatch(/NaN|undefined/);
  });
});
