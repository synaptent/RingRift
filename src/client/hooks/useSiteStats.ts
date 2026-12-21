import { apiPath } from '../utils/apiBase';
import { useState, useEffect } from 'react';

interface SiteStats {
  playersOnline: number;
  activeGames: number;
  gamesPlayed: number;
}

function count(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

/** An invalid poll must not supersede the last usable response. */
function readStats(body: unknown, previous: SiteStats | null): SiteStats | null {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return null;
  const data = body as Record<string, unknown>;
  const playersOnline = count(data.playersOnline);
  const activeGames = count(data.activeGames);
  const gamesPlayed = count(data.gamesPlayed);
  if (playersOnline === undefined && activeGames === undefined && gamesPlayed === undefined)
    return null;
  return {
    playersOnline: playersOnline ?? previous?.playersOnline ?? 0,
    activeGames: activeGames ?? previous?.activeGames ?? 0,
    gamesPlayed: gamesPlayed ?? previous?.gamesPlayed ?? 0,
  };
}

/**
 * Fetches public site stats from /api/stats.
 * Polls every 60s while mounted. Returns null until first successful fetch.
 */
export function useSiteStats(): SiteStats | null {
  const [stats, setStats] = useState<SiteStats | null>(null);

  useEffect(() => {
    const pending = new Map<number, AbortController>();
    let issued = 0;
    let lastSuccess = 0;
    let previous: SiteStats | null = null;

    const fetchStats = async () => {
      const request = ++issued;
      // Keep one earlier poll eligible if this refresh fails. Retire a read
      // still pending after two polling intervals, including a stalled body.
      pending.get(request - 2)?.abort();
      pending.delete(request - 2);
      const controller = new AbortController();
      pending.set(request, controller);
      try {
        const res = await fetch(apiPath('/stats'), { signal: controller.signal });
        if (!res.ok) return;
        const data = await res.json();
        if (controller.signal.aborted || request <= lastSuccess) return;
        const next = readStats(data, previous);
        if (!next) return;
        previous = next;
        lastSuccess = request;
        setStats(next);
      } catch {
        // Keep the last usable counts on error or cancellation.
      } finally {
        pending.delete(request);
      }
    };

    fetchStats();
    const interval = setInterval(fetchStats, 60_000);

    return () => {
      clearInterval(interval);
      for (const controller of pending.values()) controller.abort();
      pending.clear();
    };
  }, []);

  return stats;
}
