import type { ColorVisionMode } from '../../utils/playerTheme';
import { hexPoints, pieceColors } from './pieceShapes';

/**
 * Approachable: Tabletop as a toy. The board is a meadow, the rings are fat and have a rim
 * like a sticker, and the top ring of a stack has a face, since it says whose stack it is.
 * Each player has a sign of their own: a flower, a drop, a sun or a star. A marker is one
 * of them, and claimed ground is a field of them. Units are those of pieces.tsx.
 */

interface ToyProps {
  x: number;
  y: number;
  mode?: ColorVisionMode | undefined;
}

const RIM = 'var(--color-sticker)';
const SHADOW = '#2c4a1c';
const W = 34;
const H = 17;
const THICK = 17;

const circle = (x: number, y: number, r: number) =>
  `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0z`;

function spikes(x: number, y: number, r: number, count: number, inner: number): string {
  const points = Array.from({ length: count * 2 }, (_, i) => {
    const a = (Math.PI * i) / count - Math.PI / 2;
    const d = i % 2 ? r * inner : r;
    return `${(x + d * Math.cos(a)).toFixed(1)} ${(y + d * Math.sin(a)).toFixed(1)}`;
  });
  return `M${points.join('L')}z`;
}

/** The outline of a player's sign. */
export function signPath(player: number, x: number, y: number, r: number): string {
  switch (player) {
    case 1:
      return Array.from({ length: 5 }, (_, i) => {
        const a = (2 * Math.PI * i) / 5 - Math.PI / 2;
        return circle(
          Number((x + 0.53 * r * Math.cos(a)).toFixed(1)),
          Number((y + 0.53 * r * Math.sin(a)).toFixed(1)),
          Number((0.47 * r).toFixed(1))
        );
      }).join('');
    case 2: {
      const w = 0.74 * r;
      return `M${x} ${y - r}C${x + 0.2 * r} ${y - 0.5 * r} ${x + w} ${y - 0.2 * r} ${x + w} ${
        y + 0.26 * r
      }a${w} ${w} 0 0 1 ${-2 * w} 0C${x - w} ${y - 0.2 * r} ${x - 0.2 * r} ${y - 0.5 * r} ${x} ${
        y - r
      }z`;
    }
    case 3:
      return spikes(x, y, r, 9, 0.68);
    default:
      return spikes(x, y, r * 1.08, 5, 0.52);
  }
}

const ringPath = (x: number, y: number) =>
  `M${x - W} ${y}a${W} ${H} 0 0 1 ${2 * W} 0v${THICK}a${W} ${H} 0 0 1 ${-2 * W} 0z`;

/** The top ring's face: eyes round (x, y), and a smile below them. */
function Face({ x, y }: { x: number; y: number }) {
  return (
    <g>
      {[-10.5, 10.5].map((dx) => (
        <g key={dx}>
          <circle cx={x + dx} cy={y} r={6.4} fill="#fff" />
          <circle cx={x + dx * 0.94} cy={y + 0.6} r={3.7} fill="#1d2440" />
          <circle cx={x + dx * 0.94 + 1.3} cy={y - 1} r={1.3} fill="#fff" />
        </g>
      ))}
      <path
        d={`M${x - 3} ${y + 3}q3 3.4 6 0`}
        fill="none"
        stroke="#fff"
        strokeWidth={2}
        strokeLinecap="round"
      />
    </g>
  );
}

function ToyRing({ x, y, mode, player, face }: ToyProps & { player: number; face: boolean }) {
  const c = pieceColors(player, mode);
  return (
    <g>
      <path d={ringPath(x, y)} fill={c.side} stroke={c.hole} strokeWidth={1.5} />
      <ellipse cx={x} cy={y} rx={W - 1} ry={H - 0.5} fill={c.face} />
      <path
        d={`M${x - W + 7} ${y - 1}a${W - 7} ${H - 4} 0 0 1 ${W - 7} ${-(H - 4)}`}
        fill="none"
        stroke={c.shine}
        strokeWidth={4}
        strokeLinecap="round"
      />
      <ellipse cx={x} cy={y + 1} rx={W * 0.4} ry={H * 0.4} fill={c.hole} />
      {face && <Face x={x} y={y + H + THICK / 2 - 1} />}
    </g>
  );
}

/** The rings of a stack from the top down, with one rim round all of them. */
export function ToyStack({
  x,
  y,
  mode,
  rings,
  base,
  step,
}: ToyProps & { rings: readonly number[]; base: number; step: number }) {
  const at = rings.map((_, i) => base - (rings.length - 1 - i) * step);
  return (
    <g>
      <ellipse cx={x + 3} cy={y + 27} rx={42} ry={19} fill={SHADOW} opacity={0.32} />
      <path
        d={at.map((ringY) => ringPath(x, ringY)).join('')}
        fill={RIM}
        stroke={RIM}
        strokeWidth={8}
        strokeLinejoin="round"
      />
      {rings
        .map((player, i) => (
          <ToyRing key={i} x={x} y={at[i] ?? base} player={player} mode={mode} face={i === 0} />
        ))
        .reverse()}
    </g>
  );
}

/** The same rings from above, the top one outermost. Its owner's face looks out of the middle. */
export function ToyStackFromAbove({ x, y, mode, rings }: ToyProps & { rings: readonly number[] }) {
  // Beyond this many, bands are too thin to tell apart. The badge gives the height.
  const bands = rings.slice(0, 8);
  const top = pieceColors(rings[0], mode);
  const pitch = Math.min(9, 21 / bands.length);
  return (
    <g>
      <circle cx={x + 1} cy={y + 5} r={43} fill={SHADOW} opacity={0.32} />
      <circle cx={x} cy={y} r={43} fill={RIM} />
      {bands.map((player, i) => {
        const c = pieceColors(player, mode);
        const r = 39 - i * pitch;
        return (
          <circle key={i} cx={x} cy={y} r={r} fill={c.face} stroke={c.side} strokeWidth={1.5} />
        );
      })}
      <circle
        cx={x}
        cy={y}
        r={39 - bands.length * pitch}
        fill={top.side}
        stroke={RIM}
        strokeWidth={2}
      />
      <Face x={x} y={y - 1} />
    </g>
  );
}

export function ToyMarker({
  x,
  y,
  mode,
  player,
  solid,
}: ToyProps & {
  player: number;
  /** Cut from something thick, to go with solid rings. */ solid: boolean;
}) {
  const c = pieceColors(player, mode);
  const thick = solid ? 6 : 0;
  y -= thick / 2;
  const sign = signPath(player, x, y, 17);
  const foot = signPath(player, x, y + thick, 17);
  return (
    <g strokeLinejoin="round">
      <path
        d={signPath(player, x + 1, y + thick + 4, 17)}
        stroke={SHADOW}
        strokeWidth={8}
        fill={SHADOW}
        opacity={0.3}
      />
      {solid && <path d={foot} stroke={RIM} strokeWidth={8} />}
      <path d={sign} stroke={RIM} strokeWidth={8} />
      {solid && (
        <path
          d={foot + signPath(player, x, y + thick / 2, 17)}
          fill={c.side}
          stroke={c.side}
          strokeWidth={1}
        />
      )}
      <path d={sign} fill={c.face} />
      {player % 2 === 1 && <circle cx={x} cy={y} r={5} fill={player === 1 ? '#ffe28a' : c.side} />}
    </g>
  );
}

const SQUARE_FIELD = [
  [-25, -25],
  [25, -25],
  [0, 0],
  [-25, 25],
  [25, 25],
] as const;
/** The middle stays free: small boards write the name of the space there. */
const HEX_FIELD = [
  ...Array.from({ length: 6 }, (_, i): [number, number] => [
    Math.round(32 * Math.cos((Math.PI / 3) * i)),
    Math.round(32 * Math.sin((Math.PI / 3) * i)),
  ]),
] as ReadonlyArray<readonly [number, number]>;

/** A patch of grass, or a field of its owner's signs. `tone` says how deep the green is. */
export function ToySpace({
  x,
  y,
  mode,
  owner,
  hex,
  tone,
}: ToyProps & { owner?: number | undefined; hex: boolean; tone: number }) {
  const c = owner ? pieceColors(owner, mode) : undefined;
  const fill = c
    ? `color-mix(in oklab, ${c.face} 72%, ${c.side})`
    : `color-mix(in oklab, var(--color-cell) ${tone}%, var(--color-wood-light))`;
  const tile = (color: string, inset: number) =>
    hex ? (
      <polygon
        points={hexPoints(x, y, 46 - inset)}
        fill={color}
        stroke={color}
        strokeWidth={14}
        strokeLinejoin="round"
      />
    ) : (
      <rect
        x={x - 46.5 + inset}
        y={y - 46.5 + inset}
        width={93 - 2 * inset}
        height={93 - 2 * inset}
        rx={17 - inset}
        fill={color}
      />
    );
  // The colour-vision palettes have a lime and an orange that look much like grass.
  const edged = c && mode !== undefined && mode !== 'normal';
  // Signs are cream, or dark on the colours that are too pale for that.
  const pale = mode === undefined || mode === 'normal' ? owner === 3 : c?.on !== '#fff';
  return (
    <g>
      {edged && tile(c.hole, 0)}
      {tile(fill, edged ? 5 : 0)}
      {owner && c && (
        <path
          d={(hex ? HEX_FIELD : SQUARE_FIELD)
            .map(([dx, dy]) => signPath(owner, x + dx, y + dy, hex ? 10 : 11))
            .join('')}
          fill={pale ? c.hole : RIM}
          opacity={0.8}
        />
      )}
    </g>
  );
}
