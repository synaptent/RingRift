import React from 'react';
import { PLAYER_COLOR_PALETTES, type ColorVisionMode } from '../../utils/playerTheme';

/**
 * The pieces, drawn in SVG. One unit is one hundredth of a space's width, so the
 * same drawing serves a board space, an illustration and a score panel.
 */

export interface PieceColors {
  face: string;
  side: string;
  shine: string;
  hole: string;
}

/** Colours for one player's pieces. Colour-vision palettes shade their own base colour. */
export function pieceColors(player: number, mode: ColorVisionMode = 'normal'): PieceColors {
  const seat = Math.min(4, Math.max(1, player));
  const base = mode === 'normal' ? undefined : PLAYER_COLOR_PALETTES[mode]?.[seat - 1];
  if (!base) {
    return {
      face: `var(--color-p${seat})`,
      side: `var(--color-p${seat}-side)`,
      shine: `var(--color-p${seat}-shine)`,
      hole: `var(--color-p${seat}-hole)`,
    };
  }
  return {
    face: base,
    side: `color-mix(in oklab, ${base} 70%, black)`,
    shine: `color-mix(in oklab, ${base} 60%, white)`,
    hole: `color-mix(in oklab, ${base} 45%, black)`,
  };
}

const RING_W = 33;
/** Vertical distance between two rings of a stack. */
export const RING_STEP = 15;

export function RingArt({
  x = 0,
  y = 0,
  player,
  mode,
}: {
  x?: number;
  y?: number;
  player: number;
  mode?: ColorVisionMode | undefined;
}) {
  const c = pieceColors(player, mode);
  const w = RING_W;
  const h = w * 0.5;
  const t = w * 0.42;
  return (
    <g>
      <path
        d={`M${x - w} ${y}v${t}a${w} ${h} 0 0 0 ${2 * w} 0v${-t}z`}
        fill={c.side}
        stroke={c.hole}
        strokeWidth={1}
      />
      <ellipse cx={x} cy={y} rx={w} ry={h} fill={c.face} />
      <path
        d={`M${x - w + 3} ${y - 1}a${w - 3} ${h - 2} 0 0 1 ${2 * w - 6} 0`}
        fill="none"
        stroke={c.shine}
        strokeWidth={3}
      />
      <ellipse cx={x} cy={y + 1} rx={w * 0.46} ry={h * 0.46} fill={c.hole} />
    </g>
  );
}

/** A stack, with `rings` listed from the top down. Two or more rings show the height. */
export function StackArt({
  x = 0,
  y = 0,
  rings,
  mode,
  showHeight = true,
}: {
  x?: number;
  y?: number;
  rings: readonly number[];
  mode?: ColorVisionMode | undefined;
  showHeight?: boolean;
}) {
  const base = y + 9;
  const top = base - (rings.length - 1) * RING_STEP;
  return (
    <g>
      <ellipse cx={x + 5} cy={y + 22} rx={40} ry={21} fill="#4a230e" opacity={0.35} />
      {[...rings].reverse().map((player, i) => (
        <RingArt key={i} x={x} y={base - i * RING_STEP} player={player} mode={mode} />
      ))}
      {showHeight && rings.length > 1 && <HeightBadge x={x + 32} y={top - 15} n={rings.length} />}
    </g>
  );
}

export function HeightBadge({ x, y, n }: { x: number; y: number; n: number }) {
  return (
    <g>
      <circle cx={x} cy={y} r={15} fill="#33202f" />
      <text
        x={x}
        y={y + 7}
        textAnchor="middle"
        fontFamily="var(--font-display)"
        fontWeight={700}
        fontSize={n > 9 ? 17 : 21}
        fill="#fff"
      >
        {n}
      </text>
    </g>
  );
}

/** What a stack leaves behind: a small dome, never mistaken for a ring. */
export function MarkerArt({
  x = 0,
  y = 0,
  player,
  mode,
}: {
  x?: number;
  y?: number;
  player: number;
  mode?: ColorVisionMode | undefined;
}) {
  const c = pieceColors(player, mode);
  return (
    <g>
      <circle cx={x + 1.5} cy={y + 3} r={15} fill="#4a230e" opacity={0.4} />
      <circle cx={x} cy={y} r={15} fill={c.face} stroke={c.side} strokeWidth={1.5} />
      <path
        d={`M${x - 10} ${y - 3}a11 11 0 0 1 15 -6`}
        fill="none"
        stroke={c.shine}
        strokeWidth={3}
        strokeLinecap="round"
      />
    </g>
  );
}

/** Points of a hexagon with a corner at the top, as on the hex boards. */
export function hexPoints(x: number, y: number, r: number): string {
  return Array.from({ length: 6 }, (_, i) => {
    const a = (Math.PI / 3) * i + Math.PI / 6;
    return `${(x + r * Math.cos(a)).toFixed(1)},${(y + r * Math.sin(a)).toFixed(1)}`;
  }).join(' ');
}

/** One wooden space, or one that a player has claimed. */
export function HexSpaceArt({ x, y, owner }: { x: number; y: number; owner?: number | undefined }) {
  if (owner) {
    const c = pieceColors(owner);
    return (
      <g>
        <polygon points={hexPoints(x, y, 53)} fill={c.face} stroke={c.side} strokeWidth={2} />
        <polygon points={hexPoints(x, y, 40)} fill="none" stroke={c.side} strokeWidth={4} />
      </g>
    );
  }
  return (
    <g>
      <polygon
        points={hexPoints(x, y, 53)}
        fill="var(--color-cell)"
        stroke="var(--color-cell-edge)"
        strokeWidth={2}
      />
      <path
        d={`M${x - 40} ${y - 26}L${x} ${y - 49}L${x + 40} ${y - 26}`}
        fill="none"
        stroke="var(--color-cell-shade)"
        strokeWidth={4}
      />
    </g>
  );
}
