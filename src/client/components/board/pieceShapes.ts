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

/** Points of a hexagon with a corner at the top, as on the hex boards. */
export function hexPoints(x: number, y: number, r: number): string {
  return Array.from({ length: 6 }, (_, i) => {
    const a = (Math.PI / 3) * i + Math.PI / 6;
    return `${(x + r * Math.cos(a)).toFixed(1)},${(y + r * Math.sin(a)).toFixed(1)}`;
  }).join(' ');
}
