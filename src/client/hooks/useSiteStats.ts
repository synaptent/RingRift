import { apiPath } from '../utils/apiBase';
import { useState, useEffect } from 'react';

interface SiteStats {
  playersOnline: number;
  activeGames: number;
  gamesPlayed: number;
}

/**
 * Fetches public site stats from /api/stats.
 * Polls every 60s while mounted. Returns null until first successful fetch.
 */
export function useSiteStats(): SiteStats | null {
  const [stats, setStats] = useState<SiteStats | null>(null);

  useEffect(() => {
    let cancelled = false;
    let issued = 0;
    let lastSuccess = 0;

    const fetchStats = async () => {
      const request = ++issued;
      try {
        const res = await fetch(apiPath('/stats'));
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled && request > lastSuccess) {
          setStats({
            playersOnline: data.playersOnline ?? 0,
            activeGames: data.activeGames ?? 0,
            gamesPlayed: data.gamesPlayed ?? 0,
          });
          lastSuccess = request;
        }
      } catch {
        // Silently fail — stats are non-critical
      }
    };

    fetchStats();
    const interval = setInterval(fetchStats, 60_000);

    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  return stats;
}
