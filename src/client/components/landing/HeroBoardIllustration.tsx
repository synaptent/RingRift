import { useLook } from '../../contexts/ThemeContext';
import { HexSpaceArt, MarkerArt, StackArt } from '../board/pieces';

const ROW = 50 * Math.sqrt(3);
const place = (q: number, r: number): [number, number] => [(q + r / 2) * 100, r * ROW];

/** A small hex board in the middle of a game. Stacks list their rings top first. */
const STACKS: ReadonlyArray<[number, number, number[]]> = [
  [-1, -3, [1, 1, 1, 2]],
  [-1, -1, [2, 1]],
  [0, 3, [1, 2]],
  [1, 2, [2]],
];
const MARKERS: ReadonlyArray<[number, number, number]> = [
  [3, -4, 1],
  [0, -2, 2],
  [0, -1, 1],
  [3, -1, 1],
  [-4, 0, 1],
  [-3, 1, 2],
  [-1, 1, 2],
  [3, 1, 2],
  [-4, 2, 1],
  [-3, 2, 1],
  [-3, 3, 2],
];
const GROUND: Record<string, number> = {
  '2,-4': 1,
  '-2,-2': 1,
  '-1,-2': 2,
  '0,0': 1,
  '1,0': 1,
  '2,0': 1,
  '3,0': 1,
  '4,0': 1,
};

const SPACES: Array<[number, number]> = [];
for (let r = -4; r <= 4; r++) {
  for (let q = Math.max(-4, -4 - r); q <= Math.min(4, 4 - r); q++) SPACES.push([q, r]);
}

const EDGE = Array.from({ length: 6 }, (_, i) => {
  const a = (Math.PI / 3) * i;
  return `${(Math.cos(a) * 510).toFixed(0)},${(Math.sin(a) * 470).toFixed(0)}`;
}).join(' ');

export function HeroBoardIllustration({ className }: { className?: string }) {
  const flat = useLook() !== 'tabletop';
  const slab = { strokeWidth: 30, strokeLinejoin: 'round' as const };
  return (
    <svg
      viewBox={`-545 ${-ROW * 4 - 170} 1090 ${ROW * 8 + 345}`}
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="hero-wood" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--color-wood-light)" />
          <stop offset="1" stopColor="var(--color-wood-deep)" />
        </linearGradient>
      </defs>
      {!flat && (
        <>
          <polygon
            points={EDGE}
            transform="translate(8 26)"
            fill="#1a0d16"
            stroke="#1a0d16"
            opacity={0.55}
            {...slab}
          />
          <polygon
            points={EDGE}
            transform="translate(0 13)"
            fill="var(--color-wood-edge)"
            stroke="var(--color-wood-edge)"
            {...slab}
          />
        </>
      )}
      <polygon points={EDGE} fill="url(#hero-wood)" stroke="url(#hero-wood)" {...slab} />
      {SPACES.map(([q, r]) => {
        const [x, y] = place(q, r);
        return <HexSpaceArt key={`${q},${r}`} x={x} y={y} owner={GROUND[`${q},${r}`]} />;
      })}
      {MARKERS.map(([q, r, player]) => {
        const [x, y] = place(q, r);
        return <MarkerArt key={`${q},${r}`} x={x} y={y} player={player} />;
      })}
      {STACKS.map(([q, r, rings]) => {
        const [x, y] = place(q, r);
        return <StackArt key={`${q},${r}`} x={x} y={y} rings={rings} />;
      })}
    </svg>
  );
}
