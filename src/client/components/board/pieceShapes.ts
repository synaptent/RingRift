import { PLAYER_COLOR_PALETTES, type ColorVisionMode } from '../../utils/playerTheme';

export interface PieceColors {
  face: string;
  side: string;
  shine: string;
  hole: string;
  /** For writing on the face. */
  on: string;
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
      on: `var(--color-on-p${seat})`,
    };
  }
  return {
    face: base,
    side: `color-mix(in oklab, ${base} 70%, black)`,
    shine: `color-mix(in oklab, ${base} 60%, white)`,
    hole: `color-mix(in oklab, ${base} 45%, black)`,
    // The cyan, lime and orange of the blue-yellow palette are too pale for white.
    on: mode === 'tritanopia' && seat > 1 ? '#15120e' : '#fff',
  };
}

/**
 * The rings of a stack as bands seen from above, the outermost first. A stack is like a cone
 * then: its lowest ring is the widest, and its top ring lies round the middle. Beyond eight,
 * bands are too thin to tell apart, so only the top eight show. The number gives the height.
 */
export const bandsOf = (rings: readonly number[]): number[] => rings.slice(0, 8).reverse();

/** Round the foot of a pile of rings. */
export const FOOT = { cx: 0, cy: 19, rx: 48, ry: 30 };

/** Points of a hexagon with a corner at the top, as on the hex boards. */
export function hexPoints(x: number, y: number, r: number): string {
  return Array.from({ length: 6 }, (_, i) => {
    const a = (Math.PI / 3) * i + Math.PI / 6;
    return `${(x + r * Math.cos(a)).toFixed(1)},${(y + r * Math.sin(a)).toFixed(1)}`;
  }).join(' ');
}

/** One of three tones, so that no two neighbours on a hex board share one. */
export function hexTone(x: number, y: number): 0 | 1 | 2 {
  const row = Math.round(y / (50 * Math.sqrt(3)));
  const column = Math.round(x / 100 - row / 2);
  return ((((column - row) % 3) + 3) % 3) as 0 | 1 | 2;
}

/**
 * Stripes across a claimed space, slanting a different way for each player, so
 * that the owner shows without the colour.
 */
export function stripes(x: number, y: number, hex: boolean, player: number, gap = 14): string {
  const corners = hex
    ? hexPoints(x, y, 54.5)
        .split(' ')
        .map((p) => p.split(',').map(Number) as [number, number])
    : [-47.5, 47.5].flatMap((dx) => [dx, -dx].map((dy): [number, number] => [x + dx, y + dy]));
  const angle = [-45, 45, 0, 90][(player - 1) % 4] * (Math.PI / 180);
  const [nx, ny] = [-Math.sin(angle), Math.cos(angle)];
  const across = corners.map(([px, py]) => px * nx + py * ny);
  let path = '';
  for (let at = Math.min(...across) + gap / 2; at < Math.max(...across); at += gap) {
    const ends: string[] = [];
    corners.forEach(([px, py], i) => {
      const j = (i + 1) % corners.length;
      if (across[i] < at === across[j] < at) return;
      const t = (at - across[i]) / (across[j] - across[i]);
      const [qx, qy] = corners[j];
      ends.push(`${(px + t * (qx - px)).toFixed(1)} ${(py + t * (qy - py)).toFixed(1)}`);
    });
    path += `M${ends.join('L')}`;
  }
  return path;
}

/** A circle drawn by hand: the shore of a small island. The same place always gets the same shore. */
export function shore(x: number, y: number, r: number): string {
  const seed = x * 0.7 + y * 0.31;
  return `M${Array.from({ length: 24 }, (_, i) => {
    const a = (i / 24) * 2 * Math.PI;
    const q = r * (1 + 0.035 * Math.sin(3 * a + seed) + 0.025 * Math.sin(5 * a + seed * 2));
    return `${(x + q * Math.cos(a)).toFixed(1)} ${(y + q * Math.sin(a)).toFixed(1)}`;
  }).join('L')}z`;
}
