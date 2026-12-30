import { z } from 'zod';
import { useEffect, useState } from 'react';
import { useParams, Link, Navigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { userApi } from '../services/api';
import { historyResult } from '../utils/completedGames';
import { readWithDeadline } from '../utils/replayRead';
import { Button } from '../components/ui/Button';
import LoadingSpinner from '../components/LoadingSpinner';
import { RatingHistoryChart } from '../components/RatingHistoryChart';

const BOARD_LABELS: Record<string, string> = {
  square8: 'Square 8x8',
  square19: 'Square 19x19',
  hex8: 'Hex Small',
  hexagonal: 'Hex Large',
};

type PublicProfile = Awaited<ReturnType<typeof userApi.getPublicProfile>>;

// Check the public projection before using it in the document title, chart or game list.
const dateString = z.string().refine((value) => Number.isFinite(Date.parse(value)));
const publicSeat = z.object({ id: z.string().min(1), username: z.string() }).nullable();
const publicGame = z
  .object({
    id: z.string().min(1),
    boardType: z.enum(['square8', 'square19', 'hex8', 'hexagonal']),
    winnerId: z.string().min(1).nullable(),
    winnerSeat: z.number().int().positive().optional(),
    outcomeAvailable: z.boolean().optional(),
    resultReason: z.string().optional(),
    maxPlayers: z.number().int().min(2).max(4),
    endedAt: dateString.nullable(),
    player1: publicSeat,
    player2: publicSeat,
    player3: publicSeat,
    player4: publicSeat,
  })
  .refine((game) => game.winnerSeat === undefined || game.winnerSeat <= game.maxPlayers);
const publicProfile = z.object({
  user: z.object({
    id: z.string().min(1),
    username: z.string().trim().min(1),
    rating: z.number().finite(),
    gamesPlayed: z.number().int().nonnegative(),
    gamesWon: z.number().int().nonnegative(),
    winRate: z.number().min(0).max(100),
    isProvisional: z.boolean(),
    memberSince: dateString,
  }),
  recentGamesAvailable: z.boolean().optional(),
  recentGames: z.array(publicGame),
  ratingHistory: z.array(
    z.object({ date: dateString, rating: z.number().finite(), change: z.number().finite() })
  ),
});

function gamesForPlayer(games: PublicProfile['recentGames'], userId: string) {
  // Count before checking seats. Two copies can disagree about who played.
  const counts = new Map<string, number>();
  for (const game of games) counts.set(game.id, (counts.get(game.id) ?? 0) + 1);

  return games.filter((game) => {
    if (counts.get(game.id) !== 1) return false;
    const seats = [game.player1, game.player2, game.player3, game.player4];
    const players = new Set<string>();
    for (const [index, player] of seats.entries()) {
      if (!player) continue; // AI seats need no public account.
      if (index >= game.maxPlayers || players.has(player.id)) return false;
      players.add(player.id);
    }
    // A swap can change which seat won. Only check membership here.
    return players.has(userId);
  });
}

export default function PlayerProfilePage() {
  const { userId } = useParams<{ userId: string }>();
  const { user: currentUser } = useAuth();
  if (!userId) return <Navigate to="/leaderboard" replace />;
  if (currentUser?.id === userId) return <Navigate to="/profile" replace />;

  return <PublicPlayerProfile key={userId} userId={userId} />;
}

function PublicPlayerProfile({ userId }: { userId: string }) {
  const [profile, setProfile] = useState<PublicProfile | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useDocumentTitle(profile ? `${profile.user.username}'s Profile` : 'Player Profile');

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();

    const fetchProfile = async () => {
      try {
        const data = await readWithDeadline(
          controller,
          'Player profile request timed out.',
          (signal) => userApi.getPublicProfile(userId, signal)
        );
        if (cancelled) return;
        if (data?.user?.id !== userId) return;
        if (!publicProfile.safeParse(data).success) {
          setError('Failed to load player profile');
          return;
        }
        setProfile(data);
      } catch (err: unknown) {
        const status = (err as { response?: { status?: number } } | null)?.response?.status;
        const message =
          status === 404
            ? 'Player not found'
            : err instanceof Error
              ? err.message
              : 'Failed to load player profile';
        if (!cancelled) setError(message);
      } finally {
        if (!cancelled) setIsLoading(false);
      }
    };

    fetchProfile();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [userId, attempt]);

  if (isLoading) {
    return (
      <div className="flex justify-center py-12">
        <LoadingSpinner size="lg" />
      </div>
    );
  }

  if (error || !profile) {
    return (
      <div className="mx-auto max-w-4xl pt-2 pb-10">
        <div className="bg-red-900/30 border border-red-700 rounded-xl p-6 text-center">
          <p role="alert" className="text-red-400 mb-4">
            {error || 'Player not found'}
          </p>
          <Button
            type="button"
            variant="secondary"
            onClick={() => {
              setIsLoading(true);
              setError(null);
              setAttempt((value) => value + 1);
            }}
          >
            Try again
          </Button>
          <Link
            to="/leaderboard"
            className="block w-fit mx-auto mt-4 text-base text-sky-400 hover:text-sky-300 underline"
          >
            Back to Leaderboard
          </Link>
        </div>
      </div>
    );
  }

  const { user, ratingHistory } = profile;
  const recentGames = gamesForPlayer(profile.recentGames, userId);
  const withheld = recentGames.length < profile.recentGames.length;

  return (
    <div className="mx-auto max-w-4xl space-y-6 pt-2 pb-10">
      {/* Header */}
      <header className="flex items-center gap-4">
        <div
          aria-hidden="true"
          className="w-14 h-14 shrink-0 rounded-full bg-slate-700 flex items-center justify-center text-2xl font-bold text-emerald-400"
        >
          {user.username.charAt(0).toUpperCase()}
        </div>
        <div className="min-w-0 [overflow-wrap:anywhere]">
          <h1 className="mb-2 text-4xl leading-none font-extrabold sm:text-5xl">{user.username}</h1>
          <p className="text-base text-soft">
            Member since {new Date(user.memberSince).toLocaleDateString()}
          </p>
        </div>
      </header>

      {/* Stats cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <StatCard
          label="Rating"
          value={user.rating.toString()}
          subtitle={user.isProvisional ? 'Provisional' : undefined}
          accent
        />
        <StatCard label="Games Played" value={user.gamesPlayed.toString()} />
        <StatCard label="Games Won" value={user.gamesWon.toString()} />
        <StatCard label="Win Rate" value={`${user.winRate}%`} />
      </div>

      {/* Rating history chart */}
      {ratingHistory.length > 1 && (
        <section className="bg-raised rounded-2xl border-2 border-transparent p-5">
          <h2 className="text-2xl font-bold text-ink mb-4">Rating History</h2>
          <RatingHistoryChart
            history={ratingHistory.map((e) => ({
              date: e.date,
              rating: e.rating,
              change: e.change,
              gameId: null,
            }))}
            currentRating={user.rating}
          />
        </section>
      )}

      {/* Recent games */}
      <section className="bg-raised rounded-2xl border-2 border-transparent overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-700">
          <h2 className="text-2xl font-bold text-ink">Recent Games</h2>
        </div>
        {profile.recentGamesAvailable === false || recentGames.length === 0 ? (
          <div className="px-5 py-8 text-center text-soft">
            {profile.recentGamesAvailable === false || withheld
              ? 'Recent games are unavailable.'
              : 'No public games to show.'}
          </div>
        ) : (
          <>
            {withheld && (
              <p className="px-5 py-3 text-base text-soft">Some recent games are unavailable.</p>
            )}
            <ul className="divide-y divide-slate-700">
              {recentGames.map((game) => {
                // The same result as history, home and the player's own profile.
                const result = historyResult(game, userId);
                const opponents = [game.player1, game.player2, game.player3, game.player4].flatMap(
                  (player) =>
                    player && player.id !== userId && player.username.trim()
                      ? [player.username]
                      : []
                );

                return (
                  <li
                    key={game.id}
                    className="px-5 py-3 grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-3 gap-y-1 sm:grid-cols-[auto_minmax(0,1fr)_auto] hover:bg-slate-700/30 transition-colors"
                  >
                    {result === 'Unavailable' || result === 'Abandoned' ? (
                      <span className="max-w-24 [overflow-wrap:anywhere] text-sm text-soft">
                        {result === 'Abandoned' ? result : 'Result unavailable'}
                      </span>
                    ) : (
                      <span
                        className={`inline-flex items-center justify-center w-6 h-6 rounded-full text-sm font-bold ${
                          result === 'Win'
                            ? 'bg-ground text-emerald-400'
                            : result === 'Draw'
                              ? 'bg-ground text-soft'
                              : 'bg-ground text-red-400'
                        }`}
                      >
                        <span aria-hidden="true">{result[0]}</span>
                        <span className="sr-only">{result}</span>
                      </span>
                    )}
                    <div className="[overflow-wrap:anywhere]">
                      <span className="text-base text-ink">
                        {BOARD_LABELS[game.boardType] || game.boardType}
                      </span>
                      {opponents.length > 0 && (
                        <span className="text-sm text-soft block">vs {opponents.join(', ')}</span>
                      )}
                    </div>
                    {game.endedAt && (
                      <time
                        className="col-start-2 sm:col-start-3 text-sm text-soft"
                        dateTime={game.endedAt}
                      >
                        {new Date(game.endedAt).toLocaleDateString()}
                      </time>
                    )}
                  </li>
                );
              })}
            </ul>
          </>
        )}
      </section>

      <div className="text-center">
        <Link to="/leaderboard" className="text-base text-sky-400 hover:text-sky-300 underline">
          Back to Leaderboard
        </Link>
      </div>
    </div>
  );
}

function StatCard({
  label,
  value,
  subtitle,
  accent,
}: {
  label: string;
  value: string;
  subtitle?: string;
  accent?: boolean;
}) {
  return (
    <div className="bg-raised rounded-2xl border-2 border-transparent p-4 text-center">
      <p className="text-sm text-soft mb-1">{label}</p>
      <p className={`text-xl font-bold ${accent ? 'text-emerald-400' : 'text-ink'}`}>{value}</p>
      {subtitle && <p className="text-sm text-soft mt-0.5">{subtitle}</p>}
    </div>
  );
}
