import type { Look } from '../../contexts/ThemeContext';
import type { ColorVisionMode } from '../../utils/playerTheme';
import { pieceColors, shore } from './pieceShapes';

/**
 * The pieces seen from the front, as solid things: a stack is a pile of rings, and a marker
 * has a little height of its own. Tabletop shows them this way unless told otherwise, and
 * the looks that show the board as a plan can. Approachable has its own: toyPieces.tsx.
 * Units are those of pieces.tsx.
 */

type SolidLook = Exclude<Look, 'approachable'>;

interface SolidProps {
  x: number;
  y: number;
  mode?: ColorVisionMode | undefined;
}

const RING_W = 33;
const RING_H = RING_W * 0.5;
const THICK = 14;

interface Finish {
  /** A line round the whole piece, for boards that give it little contrast. */
  rim?: string;
  /** What shows through the middle of a ring. A player's own dark shade if left out. */
  hole?: string;
  /** Whether light catches the edge of a ring. The printed looks have no light. */
  shine: boolean;
  shadow?: string;
}

const PAGE = 'var(--color-ground)';

const FINISHES: Record<SolidLook, Finish> = {
  tabletop: { shine: true, shadow: '#4a230e' },
  poster: { rim: '#fff', hole: '#fff', shine: false },
  chart: { hole: 'var(--color-land)', shine: false },
  notebook: { rim: 'var(--color-paper)', hole: 'var(--color-paper)', shine: false },
  lattice: { rim: PAGE, hole: PAGE, shine: false },
  original: { rim: '#0f172a', hole: '#0f172a', shine: true, shadow: '#020617' },
};

/**
 * The line round one ring, which keeps rings of one colour apart. The printed looks leave a
 * pale gap. Lattice's black needs a lighter line, or a black stack is one blot.
 */
function lineOf(look: SolidLook, player: number, dark: string, mode?: ColorVisionMode): string {
  switch (look) {
    case 'poster':
    case 'chart':
    case 'notebook':
      return FINISHES[look].hole ?? dark;
    case 'lattice':
      return player === 1 && (mode === undefined || mode === 'normal')
        ? 'var(--color-p1-line)'
        : `var(--color-edge-${player}, var(--color-ink))`;
    default:
      return dark;
  }
}

const outline = (x: number, y: number) =>
  `M${x - RING_W} ${y}a${RING_W} ${RING_H} 0 0 1 ${2 * RING_W} 0v${THICK}a${RING_W} ${RING_H} 0 0 1 ${-2 * RING_W} 0z`;

/** Upright lines round the side of a ring, for the player whose shapes are hatched in Lattice. */
const grooves = (x: number, y: number) =>
  Array.from({ length: 11 }, (_, i) => {
    const a = ((i + 1) / 12) * Math.PI;
    return `M${(x + RING_W * Math.cos(a)).toFixed(1)} ${(y + RING_H * Math.sin(a)).toFixed(1)}v${THICK}`;
  }).join('');

/** One ring. */
export function RingArt({
  x = 0,
  y = 0,
  player,
  mode,
  look = 'tabletop',
}: Partial<SolidProps> & { player: number; look?: SolidLook }) {
  const c = pieceColors(player, mode);
  const { hole = c.hole, shine } = FINISHES[look];
  const line = lineOf(look, player, c.hole, mode);
  const w = RING_W;
  const h = RING_H;
  const lattice = look === 'lattice';
  return (
    <g>
      <path
        d={`M${x - w} ${y}v${THICK}a${w} ${h} 0 0 0 ${2 * w} 0v${-THICK}z`}
        fill={c.side}
        stroke={line}
        strokeWidth={shine ? 1 : 2}
      />
      {lattice && player === 4 && <path d={grooves(x, y)} stroke={line} strokeWidth={2} />}
      <ellipse
        cx={x}
        cy={y}
        rx={w}
        ry={h}
        fill={c.face}
        stroke={lattice ? line : 'none'}
        strokeWidth={2}
      />
      {shine && (
        <path
          d={`M${x - w + 3} ${y - 1}a${w - 3} ${h - 2} 0 0 1 ${2 * w - 6} 0`}
          fill="none"
          stroke={c.shine}
          strokeWidth={3}
        />
      )}
      <ellipse
        cx={x}
        cy={y + 1}
        rx={w * 0.46}
        ry={h * 0.46}
        fill={hole}
        stroke={lattice ? line : 'none'}
        strokeWidth={2}
      />
    </g>
  );
}

/** A pile of rings, listed from the top down. The lowest lies at `base`. */
export function StandingStack({
  x,
  y,
  mode,
  look,
  rings,
  base,
  step,
}: SolidProps & { look: SolidLook; rings: readonly number[]; base: number; step: number }) {
  const { rim, shadow } = FINISHES[look];
  const heights = rings.map((_, i) => base - i * step);
  return (
    <g>
      {shadow && <ellipse cx={x + 5} cy={y + 22} rx={40} ry={21} fill={shadow} opacity={0.35} />}
      {look === 'chart' && (
        <path
          d={shore(x, y, 47)}
          transform={`translate(0 ${y * 0.38 + 20}) scale(1 0.62)`}
          fill="var(--color-land)"
        />
      )}
      {rim && (
        <path
          d={heights.map((ringY) => outline(x, ringY)).join('')}
          fill={rim}
          stroke={rim}
          strokeWidth={7}
          strokeLinejoin="round"
        />
      )}
      {[...rings].reverse().map((player, i) => (
        <RingArt key={i} x={x} y={heights[i]} player={player} mode={mode} look={look} />
      ))}
    </g>
  );
}

/** A marker beside solid stacks: low, and without a hole, so that it is never taken for a ring. */
export function StandingMarker({
  x,
  y,
  mode,
  look,
  player,
}: SolidProps & { look: SolidLook; player: number }) {
  const c = pieceColors(player, mode);
  const { rim, shine, shadow } = FINISHES[look];
  const line = lineOf(look, player, c.hole, mode);
  if (look === 'chart') {
    // The beacon as a cone, lit from the left.
    return (
      <g>
        <path d={`M${x} ${y - 20}L${x + 17} ${y + 10}a17 7 0 0 1 -34 0z`} fill={c.face} />
        <path d={`M${x} ${y - 20}L${x + 17} ${y + 10}a17 7 0 0 1 -13 6.8z`} fill={c.side} />
        <circle cx={x - 3} cy={y + 4} r={4.5} fill="#fff" />
      </g>
    );
  }
  if (look === 'lattice') {
    // The pixel as a block, with the fourth player's cross on its front.
    const side = 18;
    const depth = 8;
    const left = x - 11;
    const top = y - 7;
    return (
      <g stroke={line} strokeWidth={2.5} strokeLinejoin="round">
        <circle cx={x} cy={y} r={22} fill={PAGE} stroke="none" />
        <path
          d={`M${left} ${top}l${depth} ${-depth}h${side}v${side}l${-depth} ${depth}h${-side}z`}
          fill={c.side}
        />
        <path d={`M${left} ${top}h${side}v${side}h${-side}z`} fill={c.face} />
        <path d={`M${left + side} ${top}l${depth} ${-depth}`} />
        {player === 4 && (
          <path
            d={`M${left} ${top}l${side} ${side}m0 ${-side}l${-side} ${side}`}
            strokeWidth={1.5}
          />
        )}
      </g>
    );
  }
  const [w, h, thick] = [16, 11.5, 6];
  const top = y - thick / 2;
  const body = `M${x - w} ${top}a${w} ${h} 0 0 1 ${2 * w} 0v${thick}a${w} ${h} 0 0 1 ${-2 * w} 0z`;
  return (
    <g>
      {shadow && (
        <ellipse cx={x + 2} cy={top + thick + 3} rx={w + 1} ry={h} fill={shadow} opacity={0.4} />
      )}
      {rim && <path d={body} fill={rim} stroke={rim} strokeWidth={5} />}
      <path d={body} fill={c.side} stroke={c.hole} strokeWidth={1} />
      <ellipse cx={x} cy={top} rx={w - 0.5} ry={h - 0.5} fill={c.face} />
      {shine && (
        <path
          d={`M${x - 10.5} ${top - 2}a11 8 0 0 1 14 -5`}
          fill="none"
          stroke={c.shine}
          strokeWidth={3}
          strokeLinecap="round"
        />
      )}
    </g>
  );
}
