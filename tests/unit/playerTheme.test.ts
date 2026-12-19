/**
 * Direct tests for the player colour lookups in src/client/utils/playerTheme.ts.
 *
 * ColorVisionMode has four members: 'normal', 'deuteranopia', 'protanopia',
 * 'tritanopia' (playerTheme.ts line 1). Every per-mode test below has a literal
 * row for each of the four.
 *
 * Expected values are typed out here; only the consistency block at the end reads
 * the module's tables on both sides, because comparing them with each other is its
 * point.
 */
import {
  DEFAULT_PLAYER_THEME,
  PLAYER_COLOR_CLASSES,
  PLAYER_COLOR_PALETTES,
  PLAYER_THEMES,
  getPlayerColorClass,
  getPlayerColorHex,
  getPlayerIndicatorPatternClass,
  getPlayerTheme,
  isNonNormalColorVisionMode,
  type ColorVisionMode,
  type PlayerTheme,
} from '../../src/client/utils/playerTheme';

type ClassType = 'bg' | 'text' | 'border' | 'ring';

// Unknown mode used by several tests. The cast is deliberate: it simulates a stale or
// corrupted persisted setting that the type system would otherwise reject.
const UNKNOWN_MODE = 'monochromacy' as unknown as ColorVisionMode;

describe('getPlayerColorHex', () => {
  it.each<[ColorVisionMode, number, string]>([
    ['normal', 0, '#10b981'],
    ['normal', 1, '#0ea5e9'],
    ['normal', 2, '#f59e0b'],
    ['normal', 3, '#d946ef'],
    ['deuteranopia', 0, '#2563eb'],
    ['deuteranopia', 1, '#ea580c'],
    ['deuteranopia', 2, '#0891b2'],
    ['deuteranopia', 3, '#7c3aed'],
    ['protanopia', 0, '#2563eb'],
    ['protanopia', 1, '#ea580c'],
    ['protanopia', 2, '#0891b2'],
    ['protanopia', 3, '#7c3aed'],
    ['tritanopia', 0, '#db2777'],
    ['tritanopia', 1, '#06b6d4'],
    ['tritanopia', 2, '#84cc16'],
    ['tritanopia', 3, '#f97316'],
  ])('mode %s, index %i gives %s', (mode, index, hex) => {
    expect(getPlayerColorHex(index, mode)).toBe(hex);
  });

  it.each<[number, string]>([
    [-1, '#10b981'],
    [-0.5, '#10b981'],
    [0.9, '#10b981'],
    [1.9, '#0ea5e9'],
    [3.5, '#d946ef'],
    [4, '#d946ef'],
    [99, '#d946ef'],
  ])('clamps index %d into the palette (normal mode gives %s)', (index, hex) => {
    expect(getPlayerColorHex(index, 'normal')).toBe(hex);
  });

  it.each<[number]>([[NaN], [Infinity], [-Infinity]])(
    'maps non-finite index %d to index 0 (Infinity is not clamped to 3)',
    (index) => {
      expect(getPlayerColorHex(index, 'normal')).toBe('#10b981');
    }
  );

  it('falls back to the normal palette for an unknown mode', () => {
    expect(getPlayerColorHex(1, UNKNOWN_MODE)).toBe('#0ea5e9');
  });
});

describe('getPlayerColorClass', () => {
  it.each<[ColorVisionMode, ClassType, [string, string, string, string]]>([
    ['normal', 'bg', ['bg-emerald-500', 'bg-sky-500', 'bg-amber-500', 'bg-fuchsia-500']],
    ['normal', 'text', ['text-emerald-500', 'text-sky-500', 'text-amber-500', 'text-fuchsia-500']],
    [
      'normal',
      'border',
      ['border-emerald-500', 'border-sky-500', 'border-amber-500', 'border-fuchsia-500'],
    ],
    ['normal', 'ring', ['ring-emerald-500', 'ring-sky-500', 'ring-amber-500', 'ring-fuchsia-500']],
    ['deuteranopia', 'bg', ['bg-blue-600', 'bg-orange-600', 'bg-cyan-600', 'bg-violet-600']],
    [
      'deuteranopia',
      'text',
      ['text-blue-600', 'text-orange-600', 'text-cyan-600', 'text-violet-600'],
    ],
    [
      'deuteranopia',
      'border',
      ['border-blue-600', 'border-orange-600', 'border-cyan-600', 'border-violet-600'],
    ],
    [
      'deuteranopia',
      'ring',
      ['ring-blue-600', 'ring-orange-600', 'ring-cyan-600', 'ring-violet-600'],
    ],
    ['protanopia', 'bg', ['bg-blue-600', 'bg-orange-600', 'bg-cyan-600', 'bg-violet-600']],
    [
      'protanopia',
      'text',
      ['text-blue-600', 'text-orange-600', 'text-cyan-600', 'text-violet-600'],
    ],
    [
      'protanopia',
      'border',
      ['border-blue-600', 'border-orange-600', 'border-cyan-600', 'border-violet-600'],
    ],
    [
      'protanopia',
      'ring',
      ['ring-blue-600', 'ring-orange-600', 'ring-cyan-600', 'ring-violet-600'],
    ],
    ['tritanopia', 'bg', ['bg-pink-600', 'bg-cyan-500', 'bg-lime-500', 'bg-orange-500']],
    ['tritanopia', 'text', ['text-pink-600', 'text-cyan-500', 'text-lime-500', 'text-orange-500']],
    [
      'tritanopia',
      'border',
      ['border-pink-600', 'border-cyan-500', 'border-lime-500', 'border-orange-500'],
    ],
    ['tritanopia', 'ring', ['ring-pink-600', 'ring-cyan-500', 'ring-lime-500', 'ring-orange-500']],
  ])('mode %s, type %s gives the four per-index classes', (mode, type, expected) => {
    expect([0, 1, 2, 3].map((i) => getPlayerColorClass(i, mode, type))).toEqual(expected);
  });

  it.each<[number, string]>([
    [-0.5, 'bg-emerald-500'],
    [99, 'bg-fuchsia-500'],
    [1.9, 'bg-sky-500'],
    [NaN, 'bg-emerald-500'],
    [Infinity, 'bg-emerald-500'],
  ])('clamps index %d (bg, normal mode gives %s)', (index, cls) => {
    expect(getPlayerColorClass(index, 'normal', 'bg')).toBe(cls);
  });

  it('falls back to the normal classes for an unknown mode', () => {
    expect(getPlayerColorClass(2, UNKNOWN_MODE, 'text')).toBe('text-amber-500');
  });

  it('throws a TypeError for an unknown type', () => {
    // Cast: 'outline' is not a member of the type union; this simulates a caller that
    // bypasses the type check.
    const badType = 'outline' as unknown as ClassType;
    expect(() => getPlayerColorClass(0, 'normal', badType)).toThrow(TypeError);
  });
  // NOTE(owner): an unknown `type` makes getPlayerColorClass throw a TypeError
  // (playerTheme.ts:231 indexes palette[type] then [index]; run in this file). Only the
  // error type is pinned. Whether callers guard against it was not checked.
});

describe('getPlayerTheme', () => {
  const THEMES: Array<[ColorVisionMode, number, PlayerTheme]> = [
    [
      'normal',
      1,
      {
        ring: 'bg-emerald-400',
        ringBorder: 'border-emerald-200',
        marker: 'border-emerald-400',
        territory: 'bg-emerald-700/85',
        card: 'bg-emerald-500',
        hex: '#10b981',
      },
    ],
    [
      'normal',
      2,
      {
        ring: 'bg-sky-600',
        ringBorder: 'border-sky-300',
        marker: 'border-sky-500',
        territory: 'bg-sky-700/85',
        card: 'bg-sky-500',
        hex: '#0ea5e9',
      },
    ],
    [
      'normal',
      3,
      {
        ring: 'bg-amber-400',
        ringBorder: 'border-amber-200',
        marker: 'border-amber-400',
        territory: 'bg-amber-600/85',
        card: 'bg-amber-500',
        hex: '#f59e0b',
      },
    ],
    [
      'normal',
      4,
      {
        ring: 'bg-fuchsia-400',
        ringBorder: 'border-fuchsia-200',
        marker: 'border-fuchsia-400',
        territory: 'bg-fuchsia-700/85',
        card: 'bg-fuchsia-500',
        hex: '#d946ef',
      },
    ],
    [
      'deuteranopia',
      1,
      {
        ring: 'bg-blue-500',
        ringBorder: 'border-blue-200',
        marker: 'border-blue-400',
        territory: 'bg-blue-800/85',
        card: 'bg-blue-600',
        hex: '#2563eb',
      },
    ],
    [
      'deuteranopia',
      2,
      {
        ring: 'bg-orange-500',
        ringBorder: 'border-orange-200',
        marker: 'border-orange-400',
        territory: 'bg-orange-800/85',
        card: 'bg-orange-600',
        hex: '#ea580c',
      },
    ],
    [
      'deuteranopia',
      3,
      {
        ring: 'bg-cyan-500',
        ringBorder: 'border-cyan-200',
        marker: 'border-cyan-400',
        territory: 'bg-cyan-800/85',
        card: 'bg-cyan-600',
        hex: '#0891b2',
      },
    ],
    [
      'deuteranopia',
      4,
      {
        ring: 'bg-violet-500',
        ringBorder: 'border-violet-200',
        marker: 'border-violet-400',
        territory: 'bg-violet-800/85',
        card: 'bg-violet-600',
        hex: '#7c3aed',
      },
    ],
    [
      'protanopia',
      1,
      {
        ring: 'bg-blue-500',
        ringBorder: 'border-blue-200',
        marker: 'border-blue-400',
        territory: 'bg-blue-800/85',
        card: 'bg-blue-600',
        hex: '#2563eb',
      },
    ],
    [
      'protanopia',
      2,
      {
        ring: 'bg-orange-500',
        ringBorder: 'border-orange-200',
        marker: 'border-orange-400',
        territory: 'bg-orange-800/85',
        card: 'bg-orange-600',
        hex: '#ea580c',
      },
    ],
    [
      'protanopia',
      3,
      {
        ring: 'bg-cyan-500',
        ringBorder: 'border-cyan-200',
        marker: 'border-cyan-400',
        territory: 'bg-cyan-800/85',
        card: 'bg-cyan-600',
        hex: '#0891b2',
      },
    ],
    [
      'protanopia',
      4,
      {
        ring: 'bg-violet-500',
        ringBorder: 'border-violet-200',
        marker: 'border-violet-400',
        territory: 'bg-violet-800/85',
        card: 'bg-violet-600',
        hex: '#7c3aed',
      },
    ],
    [
      'tritanopia',
      1,
      {
        ring: 'bg-pink-500',
        ringBorder: 'border-pink-200',
        marker: 'border-pink-400',
        territory: 'bg-pink-800/85',
        card: 'bg-pink-600',
        hex: '#db2777',
      },
    ],
    [
      'tritanopia',
      2,
      {
        ring: 'bg-cyan-400',
        ringBorder: 'border-cyan-200',
        marker: 'border-cyan-400',
        territory: 'bg-cyan-800/85',
        card: 'bg-cyan-500',
        hex: '#06b6d4',
      },
    ],
    [
      'tritanopia',
      3,
      {
        ring: 'bg-lime-400',
        ringBorder: 'border-lime-200',
        marker: 'border-lime-400',
        territory: 'bg-lime-800/85',
        card: 'bg-lime-500',
        hex: '#84cc16',
      },
    ],
    [
      'tritanopia',
      4,
      {
        ring: 'bg-orange-400',
        ringBorder: 'border-orange-200',
        marker: 'border-orange-400',
        territory: 'bg-orange-800/85',
        card: 'bg-orange-500',
        hex: '#f97316',
      },
    ],
  ];

  it.each(THEMES)('mode %s, player %i returns the whole six-key theme', (mode, player, theme) => {
    expect(getPlayerTheme(player, mode)).toEqual(theme);
  });

  it('covers every mode and every player 1-4 exactly once in the literal table above', () => {
    expect(THEMES.map(([mode, player]) => `${mode}:${player}`)).toEqual([
      'normal:1',
      'normal:2',
      'normal:3',
      'normal:4',
      'deuteranopia:1',
      'deuteranopia:2',
      'deuteranopia:3',
      'deuteranopia:4',
      'protanopia:1',
      'protanopia:2',
      'protanopia:3',
      'protanopia:4',
      'tritanopia:1',
      'tritanopia:2',
      'tritanopia:3',
      'tritanopia:4',
    ]);
  });

  it.each<[string, number | undefined]>([
    ['undefined', undefined],
    ['0', 0],
    ['NaN', NaN],
    ['Infinity', Infinity],
    ['-Infinity', -Infinity],
    ['-1', -1],
    ['5', 5],
    ['0.5 (floors to 0)', 0.5],
  ])('returns the DEFAULT_PLAYER_THEME object itself for %s', (_label, input) => {
    expect(getPlayerTheme(input, 'normal')).toBe(DEFAULT_PLAYER_THEME);
  });

  it('floors 4.9 to 4 and returns player 4 (not the default)', () => {
    expect(getPlayerTheme(4.9, 'normal')).toEqual({
      ring: 'bg-fuchsia-400',
      ringBorder: 'border-fuchsia-200',
      marker: 'border-fuchsia-400',
      territory: 'bg-fuchsia-700/85',
      card: 'bg-fuchsia-500',
      hex: '#d946ef',
    });
  });

  it('floors 1.7 to 1 and returns player 1', () => {
    expect(getPlayerTheme(1.7, 'normal').hex).toBe('#10b981');
    expect(getPlayerTheme(1.7, 'tritanopia').hex).toBe('#db2777');
  });

  it('falls back to the normal theme for the same player when the mode is unknown', () => {
    expect(getPlayerTheme(3, UNKNOWN_MODE)).toEqual({
      ring: 'bg-amber-400',
      ringBorder: 'border-amber-200',
      marker: 'border-amber-400',
      territory: 'bg-amber-600/85',
      card: 'bg-amber-500',
      hex: '#f59e0b',
    });
  });

  it('returns the DEFAULT_PLAYER_THEME object for an out-of-range player in an unknown mode', () => {
    expect(getPlayerTheme(5, UNKNOWN_MODE)).toBe(DEFAULT_PLAYER_THEME);
  });

  it('returns DEFAULT_PLAYER_THEME when player 1 is missing from both the mode and the normal table', () => {
    // The module's tables are shared objects: remove the two entries, then restore the
    // originals in `finally` so no other test sees the change.
    const savedNormal = PLAYER_THEMES.normal[1];
    const savedTritanopia = PLAYER_THEMES.tritanopia[1];
    try {
      delete PLAYER_THEMES.normal[1];
      delete PLAYER_THEMES.tritanopia[1];
      expect(getPlayerTheme(1, 'tritanopia')).toBe(DEFAULT_PLAYER_THEME);
    } finally {
      PLAYER_THEMES.normal[1] = savedNormal;
      PLAYER_THEMES.tritanopia[1] = savedTritanopia;
    }
  });

  it('returns the very object stored in the table for a valid lookup', () => {
    expect(getPlayerTheme(2, 'tritanopia')).toBe(PLAYER_THEMES.tritanopia[2]);
  });
  // NOTE(owner): getPlayerTheme returns the shared table object (and
  // DEFAULT_PLAYER_THEME itself), not a copy; run in this file, `toBe` passes for both.
});

describe('DEFAULT_PLAYER_THEME', () => {
  it('is the slate theme', () => {
    expect(DEFAULT_PLAYER_THEME).toEqual({
      ring: 'bg-slate-300',
      ringBorder: 'border-slate-100',
      marker: 'border-slate-300',
      territory: 'bg-slate-800/70',
      card: 'bg-slate-500',
      hex: '#64748b',
    });
  });
});

describe('getPlayerIndicatorPatternClass', () => {
  it.each<[number, string]>([
    [1, 'player-indicator-pattern-0'],
    [2, 'player-indicator-pattern-1'],
    [3, 'player-indicator-pattern-2'],
    [4, 'player-indicator-pattern-3'],
    [5, 'player-indicator-pattern-0'],
    [6, 'player-indicator-pattern-1'],
    [8, 'player-indicator-pattern-3'],
    [9, 'player-indicator-pattern-0'],
    [2.9, 'player-indicator-pattern-1'],
    [0, 'player-indicator-pattern-0'],
    [-3, 'player-indicator-pattern-0'],
    [NaN, 'player-indicator-pattern-0'],
    [Infinity, 'player-indicator-pattern-0'],
    [-Infinity, 'player-indicator-pattern-0'],
  ])('player %d gives %s', (player, cls) => {
    expect(getPlayerIndicatorPatternClass(player)).toBe(cls);
  });
});

describe('isNonNormalColorVisionMode', () => {
  it.each<[ColorVisionMode, boolean]>([
    ['normal', false],
    ['deuteranopia', true],
    ['protanopia', true],
    ['tritanopia', true],
  ])('mode %s gives %s', (mode, expected) => {
    expect(isNonNormalColorVisionMode(mode)).toBe(expected);
  });
});

describe('table consistency (reads the module tables on both sides)', () => {
  const MODES: ColorVisionMode[] = ['normal', 'deuteranopia', 'protanopia', 'tritanopia'];

  it.each(MODES)('%s: PLAYER_THEMES hex equals the palette entry for each player 1-4', (mode) => {
    for (const n of [1, 2, 3, 4]) {
      expect(PLAYER_THEMES[mode][n].hex).toBe(PLAYER_COLOR_PALETTES[mode][n - 1]);
    }
  });

  it.each(MODES)('%s: the four palette colours are distinct', (mode) => {
    expect(new Set(PLAYER_COLOR_PALETTES[mode]).size).toBe(4);
  });

  it.each(MODES)('%s: every palette entry is a lowercase #rrggbb string', (mode) => {
    for (const hex of PLAYER_COLOR_PALETTES[mode]) {
      expect(hex).toMatch(/^#[0-9a-f]{6}$/);
    }
  });

  it('deuteranopia and protanopia palettes are equal', () => {
    expect(PLAYER_COLOR_PALETTES.protanopia).toEqual(PLAYER_COLOR_PALETTES.deuteranopia);
  });

  it('deuteranopia and protanopia classes are equal', () => {
    expect(PLAYER_COLOR_CLASSES.protanopia).toEqual(PLAYER_COLOR_CLASSES.deuteranopia);
  });

  it('deuteranopia and protanopia PLAYER_THEMES entries are equal', () => {
    // Found by running: they are equal today (playerTheme.ts:108-175).
    expect(PLAYER_THEMES.protanopia).toEqual(PLAYER_THEMES.deuteranopia);
  });

  it.each<[ColorVisionMode, ClassType]>([
    ['normal', 'bg'],
    ['normal', 'text'],
    ['normal', 'border'],
    ['normal', 'ring'],
    ['deuteranopia', 'bg'],
    ['deuteranopia', 'text'],
    ['deuteranopia', 'border'],
    ['deuteranopia', 'ring'],
    ['protanopia', 'bg'],
    ['protanopia', 'text'],
    ['protanopia', 'border'],
    ['protanopia', 'ring'],
    ['tritanopia', 'bg'],
    ['tritanopia', 'text'],
    ['tritanopia', 'border'],
    ['tritanopia', 'ring'],
  ])('%s: the %s list names the same colour tokens as the bg list, per index', (mode, type) => {
    const tokens = (list: readonly string[], prefix: string): string[] =>
      list.map((cls) => cls.slice(prefix.length + 1));
    expect(tokens(PLAYER_COLOR_CLASSES[mode][type], type)).toEqual(
      tokens(PLAYER_COLOR_CLASSES[mode].bg, 'bg')
    );
  });

  it.each(MODES)('%s: PLAYER_THEMES has exactly the keys 1, 2, 3, 4', (mode) => {
    expect(Object.keys(PLAYER_THEMES[mode]).sort()).toEqual(['1', '2', '3', '4']);
  });

  it('PLAYER_THEMES has exactly the four modes', () => {
    expect(Object.keys(PLAYER_THEMES).sort()).toEqual([
      'deuteranopia',
      'normal',
      'protanopia',
      'tritanopia',
    ]);
  });

  it.each(MODES)('%s: every theme has exactly the six keys', (mode) => {
    for (const n of [1, 2, 3, 4]) {
      expect(Object.keys(PLAYER_THEMES[mode][n]).sort()).toEqual([
        'card',
        'hex',
        'marker',
        'ring',
        'ringBorder',
        'territory',
      ]);
    }
  });
});

describe('runtime mutability of the tables', () => {
  // `as const` is compile-time only. Run in this file: none of these objects is frozen.
  it('leaves the exported tables unfrozen at runtime', () => {
    expect(Object.isFrozen(PLAYER_COLOR_PALETTES)).toBe(false);
    expect(Object.isFrozen(PLAYER_COLOR_CLASSES)).toBe(false);
    expect(Object.isFrozen(PLAYER_THEMES)).toBe(false);
    expect(Object.isFrozen(PLAYER_THEMES.normal)).toBe(false);
    expect(Object.isFrozen(PLAYER_THEMES.normal[1])).toBe(false);
    expect(Object.isFrozen(PLAYER_COLOR_PALETTES.normal)).toBe(false);
    expect(Object.isFrozen(DEFAULT_PLAYER_THEME)).toBe(false);
  });
  // NOTE(owner): the `as const` on playerTheme.ts:19, 36, 71 and 210 does not freeze
  // anything at runtime; the assertions above were run and report isFrozen false.
});
