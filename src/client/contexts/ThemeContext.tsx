import { createContext, useCallback, useContext, useLayoutEffect, useRef, useState } from 'react';

export type Theme = 'dark' | 'light';

/** Tabletop is the standard look. The styles are in styles/looks.css and alternate-looks.css. */
export const LOOKS = [
  'tabletop',
  'approachable',
  'poster',
  'chart',
  'notebook',
  'lattice',
  'original',
] as const;
export type Look = (typeof LOOKS)[number];

/** Looks that show the board from the front of a table. The others see it from straight above. */
export type StandingLook = 'tabletop' | 'approachable';
export type FlatLook = Exclude<Look, StandingLook>;
export const isFlatLook = (look: Look): look is FlatLook =>
  look !== 'tabletop' && look !== 'approachable';

interface ThemeContextValue {
  theme: Theme;
  toggleTheme: () => void;
  setTheme: (theme: Theme) => void;
  look: Look;
  setLook: (look: Look) => void;
}

const THEME_KEY = 'ringrift:theme';
const LOOK_KEY = 'ringrift:look';
const THEMES = ['dark', 'light'] as const;

const ThemeContext = createContext<ThemeContextValue | null>(null);

function readChoice<T extends string>(key: string, choices: readonly T[]): T {
  try {
    const stored = localStorage.getItem(key);
    return choices.find((choice) => choice === stored) ?? choices[0];
  } catch {
    // localStorage unavailable
    return choices[0];
  }
}

function saveChoice(key: string, choice: string) {
  try {
    localStorage.setItem(key, choice);
  } catch {
    // Keep the selection in this tab when storage is unavailable.
  }
}

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(() => readChoice(THEME_KEY, THEMES));
  const [look, setLookState] = useState<Look>(() => readChoice(LOOK_KEY, LOOKS));

  // Before the first paint, so that a saved choice does not flash the standard one.
  useLayoutEffect(() => {
    const root = document.documentElement;
    root.classList.toggle('light', theme === 'light');
    root.classList.toggle('dark', theme === 'dark');
    root.dataset.look = look;
  }, [theme, look]);

  // A mount can show a fallback. Only an explicit choice should replace the
  // saved theme, even when it matches the one currently displayed.
  const selection = useRef(theme);
  const setTheme = useCallback((next: Theme) => {
    selection.current = next;
    setThemeState(next);
    saveChoice(THEME_KEY, next);
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme(selection.current === 'dark' ? 'light' : 'dark');
  }, [setTheme]);

  const setLook = useCallback((next: Look) => {
    setLookState(next);
    saveChoice(LOOK_KEY, next);
  }, []);

  return (
    <ThemeContext.Provider value={{ theme, toggleTheme, setTheme, look, setLook }}>
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error('useTheme must be used within ThemeProvider');
  return ctx;
}

/** The current look. Drawings also appear where no provider is mounted, and use Tabletop there. */
export function useLook(): Look {
  return useContext(ThemeContext)?.look ?? 'tabletop';
}
