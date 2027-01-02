/** Wins and losses of this browser tab, shown after a practice game. */
export interface SandboxSessionRecord {
  wins: number;
  losses: number;
}

const SANDBOX_SESSION_RECORD_STORAGE_KEY = 'ringrift_sandbox_session_record';

// The navigation entry still reports reload on every route change in this
// document. Clear the old session only once, before recording new games.
let resetAfterReload = false;

export function loadSandboxSessionRecord(): SandboxSessionRecord {
  if (typeof window === 'undefined') {
    return { wins: 0, losses: 0 };
  }

  try {
    const navigationEntries = window.performance?.getEntriesByType?.('navigation') as
      PerformanceNavigationTiming[] | undefined;
    const navigationEntry = navigationEntries?.[0];

    if (navigationEntry?.type === 'reload' && !resetAfterReload) {
      window.sessionStorage.removeItem(SANDBOX_SESSION_RECORD_STORAGE_KEY);
      resetAfterReload = true;
      return { wins: 0, losses: 0 };
    }

    const raw = window.sessionStorage.getItem(SANDBOX_SESSION_RECORD_STORAGE_KEY);
    if (!raw) {
      return { wins: 0, losses: 0 };
    }

    const parsed = JSON.parse(raw) as Partial<SandboxSessionRecord> | null;
    const wins =
      typeof parsed?.wins === 'number' && Number.isFinite(parsed.wins) && parsed.wins >= 0
        ? Math.floor(parsed.wins)
        : 0;
    const losses =
      typeof parsed?.losses === 'number' && Number.isFinite(parsed.losses) && parsed.losses >= 0
        ? Math.floor(parsed.losses)
        : 0;

    return { wins, losses };
  } catch {
    return { wins: 0, losses: 0 };
  }
}

export function persistSandboxSessionRecord(record: SandboxSessionRecord): void {
  if (typeof window === 'undefined') {
    return;
  }

  try {
    window.sessionStorage.setItem(SANDBOX_SESSION_RECORD_STORAGE_KEY, JSON.stringify(record));
  } catch {
    // Storage might be disabled; ignore.
  }
}
