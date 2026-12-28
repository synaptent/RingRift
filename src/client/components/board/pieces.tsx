import React from 'react';
import { isFlatLook, useLook, type StandingLook } from '../../contexts/ThemeContext';
import type { ColorVisionMode } from '../../utils/playerTheme';
import { FlatMarker, FlatSelected, FlatSpace, FlatStack, FlatTarget } from './flatPieces';
import { hexPoints, hexTone, pieceColors, stripes } from './pieceShapes';

export { hexPoints, pieceColors } from './pieceShapes';

/**
 * The pieces, drawn in SVG. One unit is one hundredth of a space's width, so the
 * same drawing serves a board space, an illustration and a score panel.
 *
 * This file holds the drawings of the looks seen from the front of a table: Tabletop,
 * with thick turned rings, and Approachable, with thin ones on a plain chequered board. The
 * other looks see the board from above: flatPieces.tsx.
 */

const RING_W = 33;

/** How thick a ring is, how far apart two rings of a stack lie, and where the lowest one sits. */
const RINGS: Record<StandingLook, { thick: number; step: number; tallest: number; base: number }> =
  {
    tabletop: { thick: 14, step: 15, tallest: 75, base: 9 },
    approachable: { thick: 7, step: 10, tallest: 52, base: 19 },
  };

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
  const thin = useLook() === 'approachable';
  const w = RING_W;
  const h = w * (thin ? 0.42 : 0.5);
  const t = RINGS[thin ? 'approachable' : 'tabletop'].thick;
  return (
    <g>
      <path
        d={`M${x - w} ${y}v${t}a${w} ${h} 0 0 0 ${2 * w} 0v${-t}z`}
        fill={c.side}
        stroke={c.hole}
        strokeWidth={thin ? 1.6 : 1}
      />
      <ellipse
        cx={x}
        cy={y}
        rx={w}
        ry={h}
        fill={c.face}
        stroke={thin ? c.hole : 'none'}
        strokeWidth={1.6}
      />
      {!thin && (
        <path
          d={`M${x - w + 3} ${y - 1}a${w - 3} ${h - 2} 0 0 1 ${2 * w - 6} 0`}
          fill="none"
          stroke={c.shine}
          strokeWidth={3}
        />
      )}
      <ellipse
        cx={x}
        cy={thin ? y : y + 1}
        rx={w * (thin ? 0.4 : 0.46)}
        ry={h * (thin ? 0.4 : 0.46)}
        fill={c.hole}
      />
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
  const look = useLook();
  if (isFlatLook(look)) {
    return <FlatStack x={x} y={y} look={look} mode={mode} rings={rings} showHeight={showHeight} />;
  }
  const { step: apart, tallest, base: foot } = RINGS[look];
  const base = y + foot;
  // Tall stacks close up.
  const step = Math.min(apart, tallest / Math.max(1, rings.length - 1));
  const top = base - (rings.length - 1) * step;
  return (
    <g>
      {look === 'tabletop' ? (
        <ellipse cx={x + 5} cy={y + 22} rx={40} ry={21} fill="#4a230e" opacity={0.35} />
      ) : (
        <ellipse cx={x} cy={base + 11} rx={37} ry={14} fill="#4a230e" opacity={0.28} />
      )}
      {[...rings].reverse().map((player, i) => (
        <RingArt key={i} x={x} y={base - i * step} player={player} mode={mode} />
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
  const look = useLook();
  if (isFlatLook(look)) {
    return <FlatMarker x={x} y={y} look={look} mode={mode} player={player} />;
  }
  const c = pieceColors(player, mode);
  if (look === 'approachable') {
    return <circle cx={x} cy={y} r={14} fill={c.face} stroke={c.hole} strokeWidth={2.5} />;
  }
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

interface SpaceArtProps {
  x: number;
  y: number;
  owner?: number | undefined;
  mode?: ColorVisionMode | undefined;
  /** Every other space of a square board is a shade deeper, to show the diagonals. */
  dark?: boolean | undefined;
}

/**
 * A space of the Approachable board: flat, in one of the board's tones. Claimed ground is
 * darker than its owner's pieces and striped, so it cannot be taken for a piece.
 */
function PlainSpace({
  x,
  y,
  owner,
  mode,
  hex,
  tone,
}: Omit<SpaceArtProps, 'dark'> & { hex: boolean; tone: string }) {
  const shape = (fill: string, stroke: string) =>
    hex ? (
      <polygon points={hexPoints(x, y, 57)} fill={fill} stroke={stroke} strokeWidth={2} />
    ) : (
      <rect
        x={x - 49.5}
        y={y - 49.5}
        width={99}
        height={99}
        rx={3}
        fill={fill}
        stroke={stroke}
        strokeWidth={2}
      />
    );
  if (!owner) {
    return shape(
      `color-mix(in oklab, var(--color-cell-shade) ${tone}, var(--color-cell))`,
      'var(--color-cell-edge)'
    );
  }
  const c = pieceColors(owner, mode);
  return (
    <g>
      {shape(`color-mix(in oklab, ${c.face} 55%, ${c.side})`, c.side)}
      <path d={stripes(x, y, hex, owner, 20)} stroke={c.side} strokeWidth={8} opacity={0.55} />
    </g>
  );
}

/** One wooden space, or one that a player has claimed. */
export function HexSpaceArt({ x, y, owner, mode }: SpaceArtProps) {
  const look = useLook();
  if (isFlatLook(look)) {
    return <FlatSpace x={x} y={y} look={look} mode={mode} owner={owner} hex />;
  }
  const tone = hexTone(x, y);
  if (look === 'approachable') {
    return (
      <PlainSpace x={x} y={y} mode={mode} owner={owner} hex tone={['0%', '50%', '100%'][tone]} />
    );
  }
  if (owner) {
    const c = pieceColors(owner, mode);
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
        fill={`color-mix(in oklab, var(--color-cell) ${100 - tone * 14}%, var(--color-wood-light))`}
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

/** The same space on a square board. */
export function SquareSpaceArt({ x, y, owner, mode, dark }: SpaceArtProps) {
  const look = useLook();
  if (isFlatLook(look)) {
    return <FlatSpace x={x} y={y} look={look} mode={mode} owner={owner} dark={dark} hex={false} />;
  }
  if (look === 'approachable') {
    return (
      <PlainSpace x={x} y={y} mode={mode} owner={owner} hex={false} tone={dark ? '100%' : '0%'} />
    );
  }
  if (owner) {
    const c = pieceColors(owner, mode);
    return (
      <g>
        <rect
          x={x - 47}
          y={y - 47}
          width={94}
          height={94}
          rx={7}
          fill={c.face}
          stroke={c.side}
          strokeWidth={2}
        />
        <rect
          x={x - 35}
          y={y - 35}
          width={70}
          height={70}
          rx={4}
          fill="none"
          stroke={c.side}
          strokeWidth={4}
        />
      </g>
    );
  }
  return (
    <g>
      <rect
        x={x - 47}
        y={y - 47}
        width={94}
        height={94}
        rx={7}
        fill={
          dark
            ? 'var(--color-cell)'
            : 'color-mix(in oklab, var(--color-cell) 72%, var(--color-wood-light))'
        }
        stroke="var(--color-cell-edge)"
        strokeWidth={2}
      />
      <path
        d={`M${x - 40} ${y - 44}H${x + 40}`}
        fill="none"
        stroke="var(--color-cell-shade)"
        strokeWidth={4}
      />
    </g>
  );
}

/**
 * Marks that say what a space offers. They lie on the wood, under the pieces.
 * A plain dot is a free landing; a disc under a marker warns that it costs a ring.
 * 'open' is the small dot for a space to start from, when most of the board is on offer.
 */
export function TargetArt({ kind }: { kind: 'open' | 'free' | 'marker' | 'stack' }) {
  const look = useLook();
  if (isFlatLook(look)) return <FlatTarget look={look} kind={kind} />;
  if (kind === 'stack') {
    return (
      <ellipse
        cx={0}
        cy={18}
        rx={45}
        ry={27}
        fill="none"
        stroke="var(--color-mark)"
        strokeWidth={6}
      />
    );
  }
  if (kind === 'open') return <circle r={8} fill="var(--color-mark)" opacity={0.75} />;
  const r = kind === 'free' ? 15 : 34;
  return (
    <>
      <circle cy={2} r={r + 1.5} fill="var(--color-cell-shade)" opacity={0.6} />
      <circle r={r} fill="var(--color-mark)" opacity={0.92} />
    </>
  );
}

/** A small word on a space: what landing here does. */
export function SpaceNote({ text }: { text: string }) {
  const look = useLook();
  const flat = isFlatLook(look);
  const [fill, ink] =
    look === 'lattice'
      ? ['var(--color-ink)', 'var(--color-ground)']
      : [flat ? 'var(--color-mark)' : '#33202f', '#fff'];
  const width = text.length * 11 + 16;
  return (
    <g transform="translate(24 28)">
      <rect x={-width / 2} y={-14} width={width} height={27} rx={flat ? 0 : 13} fill={fill} />
      <text
        y={6.5}
        textAnchor="middle"
        fontFamily="var(--font-display)"
        fontWeight={700}
        fontSize={20}
        fill={ink}
      >
        {text}
      </text>
    </g>
  );
}

/** The space or stack the player has picked. */
export function SelectedArt({ onStack }: { onStack: boolean }) {
  const look = useLook();
  if (isFlatLook(look)) return <FlatSelected look={look} onStack={onStack} />;
  return onStack ? (
    <ellipse cx={0} cy={18} rx={47} ry={29} fill="var(--color-mark)" />
  ) : (
    <circle r={38} fill="none" stroke="var(--color-mark)" strokeWidth={7} />
  );
}
