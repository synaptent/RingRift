import React from 'react';
import { isFlatLook, useLook, useStackView, type StackView } from '../../contexts/ThemeContext';
import type { ColorVisionMode } from '../../utils/playerTheme';
import { FlatMarker, FlatSelected, FlatSpace, FlatStack, FlatTarget } from './flatPieces';
import { hexPoints, hexTone, pieceColors } from './pieceShapes';
import { StandingMarker, StandingStack } from './standingPieces';
import { ToyMarker, ToySpace, ToyStack, ToyStackFromAbove } from './toyPieces';

export { hexPoints, pieceColors } from './pieceShapes';
export { RingArt } from './standingPieces';

/**
 * The pieces, drawn in SVG. One unit is one hundredth of a space's width, so the
 * same drawing serves a board space, an illustration and a score panel.
 *
 * Each drawing here picks the version for the chosen look. Stacks and markers have two in
 * every look: solid ones seen from the front (standingPieces.tsx) and flat ones seen from
 * above (flatPieces.tsx). Approachable's are in toyPieces.tsx, and Tabletop's spaces here.
 */

/** How far apart two rings of a pile lie, and where the lowest one sits. */
const PILE = { step: 15, tallest: 75, base: 9 };
const TOY_PILE = { step: 17, tallest: 76, base: 4 };

/** A stack, with `rings` listed from the top down. Two or more rings show the height. */
export function StackArt({
  x = 0,
  y = 0,
  rings,
  mode,
  showHeight = true,
  view,
  roomAbove = Infinity,
}: {
  x?: number;
  y?: number;
  rings: readonly number[];
  mode?: ColorVisionMode | undefined;
  showHeight?: boolean;
  /** For showing the other view than the chosen one. */
  view?: StackView;
  /** From the middle of the space up to where the board's picture is cut off. */
  roomAbove?: number;
}) {
  const look = useLook();
  const chosen = useStackView();
  const toy = look === 'approachable';
  if ((view ?? chosen) === 'above') {
    return toy ? (
      <g>
        <ToyStackFromAbove x={x} y={y} mode={mode} rings={rings} />
        {showHeight && rings.length > 1 && <HeightBadge x={x + 33} y={y - 33} n={rings.length} />}
      </g>
    ) : (
      <FlatStack x={x} y={y} look={look} mode={mode} rings={rings} showHeight={showHeight} />
    );
  }
  const { step: apart, tallest, base: foot } = toy ? TOY_PILE : PILE;
  const base = y + foot;
  // Tall stacks close up, and a little more in the top row, where the number would be cut off.
  const room = Math.min(tallest, roomAbove + foot - 31);
  const step = Math.min(apart, room / Math.max(1, rings.length - 1));
  const top = base - (rings.length - 1) * step;
  return (
    <g>
      {toy ? (
        <ToyStack x={x} y={y} mode={mode} rings={rings} base={base} step={step} />
      ) : (
        <StandingStack x={x} y={y} mode={mode} look={look} rings={rings} base={base} step={step} />
      )}
      {showHeight && rings.length > 1 && <HeightBadge x={x + 32} y={top - 15} n={rings.length} />}
    </g>
  );
}

export function HeightBadge({ x, y, n }: { x: number; y: number; n: number }) {
  const lattice = useLook() === 'lattice';
  return (
    <g>
      <circle cx={x} cy={y} r={15} fill={lattice ? 'var(--color-ink)' : '#33202f'} />
      <text
        x={x}
        y={y + 7}
        textAnchor="middle"
        fontFamily="var(--font-display)"
        fontWeight={700}
        fontSize={n > 9 ? 17 : 21}
        fill={lattice ? 'var(--color-ground)' : '#fff'}
      >
        {n}
      </text>
    </g>
  );
}

/** In the corner of a chosen stack: the marker or the ring that it will leave on its space. */
export function LeftBehind({
  stays,
  player,
  mode,
}: {
  stays: { rings: readonly number[] } | undefined;
  player: number;
  mode?: ColorVisionMode | undefined;
}) {
  return (
    <g transform="translate(-29 29) scale(0.6)">
      <circle r={33} fill="var(--color-ground)" stroke="var(--color-ink)" strokeWidth={4} />
      {stays ? (
        <StackArt rings={stays.rings} mode={mode} showHeight={false} />
      ) : (
        <MarkerArt player={player} mode={mode} />
      )}
    </g>
  );
}

/** What a stack leaves behind: small and low, never mistaken for a ring. */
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
  const solid = useStackView() === '3d';
  if (look === 'approachable') {
    return <ToyMarker x={x} y={y} mode={mode} player={player} solid={solid} />;
  }
  if (solid) return <StandingMarker x={x} y={y} look={look} mode={mode} player={player} />;
  if (isFlatLook(look)) {
    return <FlatMarker x={x} y={y} look={look} mode={mode} player={player} />;
  }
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

interface SpaceArtProps {
  x: number;
  y: number;
  owner?: number | undefined;
  mode?: ColorVisionMode | undefined;
  /** Every other space of a square board is a shade deeper, to show the diagonals. */
  dark?: boolean | undefined;
}

/** One wooden space, or one that a player has claimed. */
export function HexSpaceArt({ x, y, owner, mode }: SpaceArtProps) {
  const look = useLook();
  if (isFlatLook(look)) {
    return <FlatSpace x={x} y={y} look={look} mode={mode} owner={owner} hex />;
  }
  const tone = hexTone(x, y);
  if (look === 'approachable') {
    return <ToySpace x={x} y={y} mode={mode} owner={owner} hex tone={100 - tone * 22} />;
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
    return <ToySpace x={x} y={y} mode={mode} owner={owner} hex={false} tone={dark ? 100 : 74} />;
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
  const solid = useStackView() === '3d';
  if (isFlatLook(look)) return <FlatTarget look={look} kind={kind} solid={solid} />;
  if (kind === 'stack') {
    return !solid ? (
      <circle r={46} fill="none" stroke="var(--color-mark)" strokeWidth={6} />
    ) : (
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
  const solid = useStackView() === '3d';
  if (isFlatLook(look)) return <FlatSelected look={look} onStack={onStack} solid={solid} />;
  if (onStack && !solid) return <circle r={49} fill="var(--color-mark)" />;
  return onStack ? (
    <ellipse cx={0} cy={18} rx={47} ry={29} fill="var(--color-mark)" />
  ) : (
    <circle r={38} fill="none" stroke="var(--color-mark)" strokeWidth={7} />
  );
}
