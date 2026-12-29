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

/** Looks whose board lies on a table, seen from the front. The others show it as a plan. */
export type StandingLook = 'tabletop' | 'approachable';
export type FlatLook = Exclude<Look, StandingLook>;
export const isFlatLook = (look: Look): look is FlatLook =>
  look !== 'tabletop' && look !== 'approachable';

/** How stacks and markers are drawn: solid, from the front, or as rings within rings, from above. */
export const STACK_VIEWS = ['3d', 'above'] as const;
export type StackView = (typeof STACK_VIEWS)[number];
/** Every look has a view it was drawn for. The other one is there for who prefers it. */
const usualStackView = (look: Look): StackView => (isFlatLook(look) ? 'above' : '3d');

interface ThemeContextValue {
  theme: Theme;
  toggleTheme: () => void;
  setTheme: (theme: Theme) => void;
  look: Look;
  setLook: (look: Look) => void;
  /** Of the current look: each one keeps its own choice. */
  stackView: StackView;
  setStackView: (view: StackView) => void;
}

const THEME_KEY = 'ringrift:theme';
const LOOK_KEY = 'ringrift:look';
const stackViewKey = (look: Look) => `ringrift:stacks:${look}`;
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

/** What has been chosen for each look. A look without a choice shows its usual view. */
function readStackViews(): Record<Look, StackView> {
  const views = {} as Record<Look, StackView>;
  for (const look of LOOKS) {
    const usual = usualStackView(look);
    views[look] = readChoice(stackViewKey(look), [usual, usual === '3d' ? 'above' : '3d']);
  }
  return views;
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
  const [stackViews, setStackViews] = useState(readStackViews);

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

  const setStackView = useCallback(
    (next: StackView) => {
      setStackViews((views) => ({ ...views, [look]: next }));
      saveChoice(stackViewKey(look), next);
    },
    [look]
  );

  return (
    <ThemeContext.Provider
      value={{
        theme,
        toggleTheme,
        setTheme,
        look,
        setLook,
        stackView: stackViews[look],
        setStackView,
      }}
    >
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

/** How the current look shows its stacks and markers. */
export function useStackView(): StackView {
  return useContext(ThemeContext)?.stackView ?? '3d';
}
