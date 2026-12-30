import {
  useId,
  useEffect,
  useState,
  useCallback,
  useLayoutEffect,
  useRef,
  type MouseEvent,
} from 'react';
import { Link, useLocation, useNavigationType } from 'react-router-dom';
import { z } from 'zod';
import type { User } from '../../shared/types/user';
import { useAuth } from '../contexts/AuthContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { preventHeldEnter } from '../utils/playbackShortcuts';
import { readWithDeadline } from '../utils/replayRead';
import { type LeaderboardEntry, userApi } from '../services/api';
import LoadingSpinner from '../components/LoadingSpinner';
import { LeaderboardSkeleton } from '../components/Skeleton';

const MIN_QUERY_LENGTH = 2;
const SEARCH_LIMIT = 10;
const playerIdentity = z.object({
  id: z
    .string()
    .regex(/^[A-Za-z0-9._~-]+$/)
    .refine((id) => id !== '.' && id !== '..'),
  username: z.string().regex(/\S/),
});
const uniquePlayers = (players: { id: string }[]) =>
  new Set(players.map((player) => player.id)).size === players.length;
const rankedPlayers = z.array(playerIdentity).refine(uniquePlayers);
const searchPlayer = playerIdentity
  .extend({
    rating: z.number().finite(),
    gamesPlayed: z.number().int().nonnegative(),
    gamesWon: z.number().int().nonnegative(),
  })
  .refine((player) => player.gamesWon <= player.gamesPlayed);
const searchMatches = z.array(searchPlayer).max(SEARCH_LIMIT).refine(uniquePlayers);
type SearchResult = z.infer<typeof searchPlayer>;

// The narrow layout repeats the column names visually. The native headers
// still associate each value with its label for assistive technology.
function MobileStatLabel({ children }: { children: string }) {
  return (
    <span aria-hidden="true" className="block font-sans text-sm font-medium text-soft sm:hidden">
      {children}
    </span>
  );
}

const unavailableStat = (
  <>
    <span aria-hidden="true">—</span>
    <span className="sr-only">Unavailable</span>
  </>
);

function isGameCount(value: number): boolean {
  return Number.isSafeInteger(value) && value >= 0;
}

// Match the leaderboard API's precision for both rankings and search results.
function formatWinRate(won: number, played: number | null): string | null {
  if (played === null || !isGameCount(won) || won > played) return null;
  if (played === 0) return '0%';
  return `${Math.round((won / played) * 10000) / 100}%`;
}

/**
 * Returns the user list from the payload `userApi.getLeaderboard` resolves with
 * (`{ users, filters, pagination }`, the `data` object of the server reply).
 * A missing or malformed payload yields an empty list.
 */
export function leaderboardUsersFromResponse(response: unknown): LeaderboardEntry[] {
  if (typeof response !== 'object' || response === null) return [];
  const { users } = response as { users?: unknown };
  return Array.isArray(users) ? (users as LeaderboardEntry[]) : [];
}

// Keep only the last same-tab profile visit, in memory for this sign-in.
// Never put a search in the address bar, history state or durable storage.
const profileVisits = new WeakMap<User, { entry: string; query: string; player: string }>();

export default function LeaderboardPage() {
  const { user } = useAuth();
  const { key } = useLocation();
  return <Rankings key={JSON.stringify([user?.id, key])} viewer={user} entry={key} />;
}

function Rankings({ viewer, entry }: { viewer: User | null; entry: string }) {
  const navigation = useNavigationType();
  const [visit] = useState(() => {
    const saved = viewer && profileVisits.get(viewer);
    return navigation === 'POP' && saved?.entry === entry ? saved : undefined;
  });
  const returning = useRef(Boolean(visit));
  const visitedLink = useRef<HTMLAnchorElement>(null);

  useDocumentTitle(
    'Leaderboard',
    'Top RingRift players ranked by Elo rating. See who leads on every board type.'
  );
  const [users, setUsers] = useState<LeaderboardEntry[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Search state
  const [searchQuery, setSearchQuery] = useState(visit?.query ?? '');
  const [searchResults, setSearchResults] = useState<SearchResult[] | null>(null);
  const [isSearching, setIsSearching] = useState(Boolean(visit?.query));
  const [searchFailed, setSearchFailed] = useState(false);
  const searchStatusId = useId();
  const searchInput = useRef<HTMLInputElement>(null);
  const searchTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const searchVersion = useRef(0);
  const searchRequest = useRef<AbortController | null>(null);

  const heading = useRef<HTMLHeadingElement>(null);
  const focusAfterRetry = useRef(false);
  const loadVersion = useRef(0);
  const loadRequest = useRef<AbortController | null>(null);
  const fetchLeaderboard = useCallback(async (retry?: HTMLButtonElement) => {
    const version = ++loadVersion.current;
    loadRequest.current?.abort();
    const controller = new AbortController();
    loadRequest.current = controller;
    setIsLoading(true);
    try {
      const response = await readWithDeadline(controller, 'Leaderboard timed out.', (signal) =>
        userApi.getLeaderboard({ limit: 50 }, signal)
      );
      if (version !== loadVersion.current) return;
      // Never drop a bad entry and silently promote everyone below it.
      if (!rankedPlayers.safeParse(response?.users).success) {
        setError('Failed to load leaderboard data');
        return;
      }
      focusAfterRetry.current = retry === document.activeElement;
      setError(null);
      setUsers(leaderboardUsersFromResponse(response));
    } catch (err) {
      if (version !== loadVersion.current) return;
      console.error('Failed to fetch leaderboard:', err);
      setError('Failed to load leaderboard data');
    } finally {
      if (version === loadVersion.current) {
        loadRequest.current = null;
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void fetchLeaderboard();
    return () => {
      loadVersion.current++;
      loadRequest.current?.abort();
    };
  }, [fetchLeaderboard]);

  const handleSearch = useCallback((query: string) => {
    // An earlier search may already be in flight when the query changes.
    const version = ++searchVersion.current;
    searchRequest.current?.abort();
    searchRequest.current = null;
    setSearchQuery(query);
    setSearchResults(null);
    setSearchFailed(false);

    if (searchTimerRef.current) {
      clearTimeout(searchTimerRef.current);
    }

    const trimmedQuery = query.trim();
    if (trimmedQuery.length < MIN_QUERY_LENGTH) {
      setIsSearching(false);
      return;
    }

    setIsSearching(true);
    searchTimerRef.current = setTimeout(async () => {
      const controller = new AbortController();
      searchRequest.current = controller;
      try {
        const result = await readWithDeadline(controller, 'Player search timed out.', (signal) =>
          userApi.searchUsers(trimmedQuery, SEARCH_LIMIT, signal)
        );
        if (version !== searchVersion.current) return;
        // Only a confirmed empty list means nobody matched. Keep the rankings
        // and offer a retry if the server returned unusable rows.
        setSearchResults(searchMatches.parse(result?.users));
      } catch {
        // Leaderboard stays visible; the status line says the search failed
        if (version === searchVersion.current) setSearchFailed(true);
      } finally {
        if (version === searchVersion.current) {
          searchRequest.current = null;
          setIsSearching(false);
        }
      }
    }, 300);
  }, []);

  function editSearch(query: string) {
    returning.current = false;
    if (viewer) profileVisits.delete(viewer);
    handleSearch(query);
  }

  const clearSearch = () => {
    editSearch('');
    searchInput.current?.focus();
  };

  function rememberProfile(event: MouseEvent<HTMLAnchorElement>, player: string) {
    if (!viewer || event.defaultPrevented || event.button !== 0) return;
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    profileVisits.set(viewer, { entry, player, query: searchResults ? searchQuery : '' });
  }

  useEffect(() => {
    if (visit?.query) handleSearch(visit.query);
    return () => {
      searchVersion.current++;
      searchRequest.current?.abort();
      if (searchTimerRef.current) clearTimeout(searchTimerRef.current);
    };
  }, [handleSearch, visit]);

  // Retry keeps its button until the new ranking succeeds. Only move focus
  // if the player stayed there, or is returning to a profile by ID.
  useLayoutEffect(() => {
    const restoringSearch = returning.current && visit?.query;
    if (restoringSearch ? isSearching : isLoading || error) return;
    if (document.activeElement === document.body) {
      if (returning.current) {
        const link = visit?.query && !searchResults ? null : visitedLink.current;
        (link ?? searchInput.current)?.focus();
      } else if (focusAfterRetry.current) {
        heading.current?.focus();
      }
    }
    returning.current = false;
    focusAfterRetry.current = false;
  }, [isLoading, isSearching, error, visit, searchResults]);

  const displayUsers = searchResults ?? users;
  const showingSearch = searchResults !== null;
  const queryLength = searchQuery.trim().length;
  const tooShort = queryLength > 0 && queryLength < MIN_QUERY_LENGTH;

  function searchStatus() {
    if (tooShort) return `Type at least ${MIN_QUERY_LENGTH} characters to search.`;
    if (!searchResults) return null;
    const count = searchResults.length;
    if (count === 0) return 'No players found';
    // The server caps the list without returning a total.
    if (count === SEARCH_LIMIT) return `Showing the top ${SEARCH_LIMIT} matches by rating.`;
    return `${count} player${count !== 1 ? 's' : ''} found`;
  }

  // Player lookup and rankings use independent endpoints. Never hide a
  // search result or remove its focused link when the ranking request settles.
  function renderResults() {
    // Don't let Tab + Enter open an unrelated ranking while a match is pending.
    if (isSearching) {
      return <p className="py-8 text-center text-sm text-soft">Searching players…</p>;
    }
    if (!showingSearch && isLoading && !error) {
      return <LeaderboardSkeleton />;
    }

    if (!showingSearch && error) {
      return (
        <div className="container mx-auto px-4 py-8 text-center">
          {isLoading ? (
            <p role="status" aria-label="Leaderboard" className="mb-4">
              Loading leaderboard…
            </p>
          ) : (
            <p role="alert" className="text-red-400 mb-4">
              {error}
            </p>
          )}
          <button
            type="button"
            aria-disabled={isLoading}
            onKeyDown={preventHeldEnter}
            onClick={(event) => {
              if (!isLoading) void fetchLeaderboard(event.currentTarget);
            }}
            className="min-h-11 rounded-xl bg-slate-700 px-4 py-2 font-display font-bold text-ink hover:bg-slate-600"
          >
            Try Again
          </button>
        </div>
      );
    }
    return (
      <div className="bg-raised rounded-2xl border-2 border-transparent overflow-hidden">
        <div className="relative overflow-x-auto">
          <table
            aria-label={showingSearch ? 'Player search results' : 'Leaderboard'}
            className="max-sm:block w-full text-left text-base"
          >
            <thead className="max-sm:sr-only text-soft font-medium">
              <tr>
                {!showingSearch && <th className="px-3 py-4 lg:px-6 w-16 text-center">Rank</th>}
                <th className="px-3 py-4 lg:px-6">Player</th>
                <th className="px-3 py-4 lg:px-6 text-right">Rating</th>
                <th className="whitespace-nowrap px-3 py-4 lg:px-6 text-right">Win Rate</th>
                <th className="px-3 py-4 lg:px-6 text-right">Games</th>
              </tr>
            </thead>
            <tbody className="max-sm:block divide-y divide-slate-700">
              {displayUsers.length === 0 && (
                <tr className="max-sm:block">
                  <td
                    colSpan={showingSearch ? 4 : 5}
                    className="max-sm:block px-6 py-8 text-center text-soft"
                  >
                    {showingSearch ? 'No players match your search' : 'No players yet'}
                  </td>
                </tr>
              )}
              {displayUsers.map((user, index) => {
                const gamesPlayed = isGameCount(user.gamesPlayed) ? user.gamesPlayed : null;
                const winRate = formatWinRate(user.gamesWon, gamesPlayed);
                const rank = index + 1;

                // Search returns matches ordered by rating without their global ranks.
                const rankBadge = showingSearch ? null : rank === 1 ? (
                  <span className="inline-flex items-center justify-center w-7 h-7 rounded-full bg-ground text-amber-400 font-bold">
                    1
                  </span>
                ) : rank === 2 ? (
                  <span className="inline-flex items-center justify-center w-7 h-7 rounded-full bg-ground text-ink font-bold">
                    2
                  </span>
                ) : rank === 3 ? (
                  <span className="inline-flex items-center justify-center w-7 h-7 rounded-full bg-ground text-orange-400 font-bold">
                    3
                  </span>
                ) : (
                  <span className="tabular-nums text-soft">{rank}</span>
                );

                return (
                  <tr
                    key={user.id}
                    className="max-sm:grid max-sm:grid-cols-6 max-sm:items-center max-sm:gap-y-1 max-sm:p-3 hover:bg-slate-700/50 focus-within:bg-slate-700/50 transition-colors"
                  >
                    {!showingSearch && (
                      <td className="text-center sm:px-3 sm:py-4 lg:px-6">{rankBadge}</td>
                    )}
                    <td
                      className={`min-w-0 font-medium sm:px-3 sm:py-2 lg:px-6 ${showingSearch ? 'col-span-full' : 'col-span-5'}`}
                    >
                      <Link
                        to={`/player/${user.id}`}
                        ref={user.id === visit?.player ? visitedLink : undefined}
                        onClick={(event) => rememberProfile(event, user.id)}
                        className="flex min-h-11 items-center [overflow-wrap:anywhere] text-ink hover:text-emerald-400 focus-visible:underline underline-offset-4 transition-colors"
                      >
                        {user.username}
                      </Link>
                    </td>
                    <td className="col-span-2 min-w-0 text-center max-sm:[overflow-wrap:anywhere] sm:whitespace-nowrap sm:px-3 sm:py-4 sm:text-right lg:px-6 tabular-nums text-emerald-400 font-bold">
                      <MobileStatLabel>Rating</MobileStatLabel>
                      {Number.isFinite(user.rating) ? user.rating : unavailableStat}
                    </td>
                    <td className="col-span-2 min-w-0 text-center max-sm:[overflow-wrap:anywhere] sm:whitespace-nowrap sm:px-3 sm:py-4 sm:text-right lg:px-6 text-ink">
                      <MobileStatLabel>Win Rate</MobileStatLabel>
                      {winRate ?? unavailableStat}
                    </td>
                    <td className="col-span-2 min-w-0 text-center max-sm:[overflow-wrap:anywhere] sm:whitespace-nowrap sm:px-3 sm:py-4 sm:text-right lg:px-6 text-ink">
                      <MobileStatLabel>Games</MobileStatLabel>
                      {gamesPlayed ?? unavailableStat}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl pt-2 pb-10">
      <header className="mb-6">
        <h1
          ref={heading}
          tabIndex={-1}
          className="mb-2 text-4xl leading-none font-extrabold break-words sm:text-5xl"
        >
          Leaderboard
        </h1>
        <p className="text-soft">Top players ranked by rating</p>
      </header>

      {/* Search bar */}
      <div className="mb-4 relative">
        <div className="relative">
          <div className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2">
            {isSearching ? (
              <LoadingSpinner size="sm" />
            ) : (
              <svg
                aria-hidden="true"
                className="w-4 h-4 text-soft"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={2}
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M21 21l-5.197-5.197m0 0A7.5 7.5 0 105.196 5.196a7.5 7.5 0 0010.607 10.607z"
                />
              </svg>
            )}
          </div>
          <input
            ref={searchInput}
            type="text"
            onKeyDown={(event) => {
              if (event.key === 'Escape' && !event.nativeEvent.isComposing && searchQuery) {
                event.preventDefault();
                clearSearch();
              }
            }}
            value={searchQuery}
            onChange={(e) => editSearch(e.target.value)}
            aria-label="Search players"
            aria-describedby={tooShort ? searchStatusId : undefined}
            placeholder="Search players..."
            maxLength={50}
            className="w-full pl-10 pr-12 py-2.5 bg-slate-800 border border-slate-700 rounded-lg text-base text-ink placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent transition-colors"
          />
          {searchQuery.length > 0 && (
            <button
              type="button"
              onClick={clearSearch}
              className="absolute right-0 top-1/2 -translate-y-1/2 h-11 w-11 grid place-items-center rounded-lg text-soft hover:text-slate-300 transition-colors"
              aria-label="Clear search"
            >
              <svg
                aria-hidden="true"
                className="w-4 h-4"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={2}
              >
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          )}
        </div>
        {searchFailed && (
          <div className="mt-1.5 flex flex-wrap items-center gap-x-3">
            <p className="text-sm text-red-400" role="alert">
              Search failed. Please try again.
            </p>
            <button
              type="button"
              className="min-h-11 font-bold text-emerald-400 underline underline-offset-4"
              onClick={() => {
                searchInput.current?.focus();
                editSearch(searchQuery);
              }}
            >
              Retry search
            </button>
          </div>
        )}
        <div role="status" id={searchStatusId}>
          {(showingSearch || tooShort) && (
            <p className="text-sm text-soft mt-1.5">{searchStatus()}</p>
          )}
        </div>
      </div>

      {renderResults()}
    </div>
  );
}
