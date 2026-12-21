import { useEffect, useState } from 'react';
import { useParams, Link, Navigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { userApi } from '../services/api';
import LoadingSpinner from '../components/LoadingSpinner';
import { RatingHistoryChart } from '../components/RatingHistoryChart';

const BOARD_LABELS: Record<string, string> = {
  square8: 'Square 8x8',
  square19: 'Square 19x19',
  hex8: 'Hex Small',
  hexagonal: 'Hex Large',
};

type PublicProfile = Awaited<ReturnType<typeof userApi.getPublicProfile>>;

export default function PlayerProfilePage() {
  const { userId } = useParams<{ userId: string }>();
  const { user: currentUser } = useAuth();
  if (!userId) return <Navigate to="/leaderboard" replace />;
  if (currentUser?.id === userId) return <Navigate to="/profile" replace />;

  return <PublicPlayerProfile key={userId} userId={userId} />;
}

function PublicPlayerProfile({ userId }: { userId: string }) {
  const [profile, setProfile] = useState<PublicProfile | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useDocumentTitle(profile ? `${profile.user.username}'s Profile` : 'Player Profile');

  useEffect(() => {
    let cancelled = false;

    const fetchProfile = async () => {
      try {
        const data = await userApi.getPublicProfile(userId);
        if (!cancelled && data?.user?.id === userId) setProfile(data);
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : 'Failed to load player profile';
        if (!cancelled) setError(message);
      } finally {
        if (!cancelled) setIsLoading(false);
      }
    };

    fetchProfile();
    return () => {
      cancelled = true;
    };
  }, [userId]);

  if (isLoading) {
    return (
      <div className="flex justify-center py-12">
        <LoadingSpinner size="lg" />
      </div>
    );
  }

  if (error || !profile) {
    return (
      <div className="container mx-auto px-4 py-8 max-w-4xl">
        <div className="bg-red-900/30 border border-red-700 rounded-xl p-6 text-center">
          <p className="text-red-400">{error || 'Player not found'}</p>
          <Link
            to="/leaderboard"
            className="inline-block mt-4 text-sm text-sky-400 hover:text-sky-300 underline"
          >
            Back to Leaderboard
          </Link>
        </div>
      </div>
    );
  }

  const { user, recentGames, ratingHistory } = profile;

  return (
    <div className="container mx-auto px-4 py-8 max-w-4xl space-y-6">
      {/* Header */}
      <header className="flex items-center gap-4">
        <div className="w-14 h-14 rounded-full bg-slate-700 flex items-center justify-center text-2xl font-bold text-emerald-400">
          {user.username.charAt(0).toUpperCase()}
        </div>
        <div>
          <h1 className="text-2xl font-bold text-white">{user.username}</h1>
          <p className="text-sm text-slate-400">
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
        <section className="bg-slate-800 rounded-xl border border-slate-700 p-5">
          <h2 className="text-lg font-semibold text-white mb-4">Rating History</h2>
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
      <section className="bg-slate-800 rounded-xl border border-slate-700 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-700">
          <h2 className="text-lg font-semibold text-white">Recent Games</h2>
        </div>
        {profile.recentGamesAvailable === false || recentGames.length === 0 ? (
          <div className="px-5 py-8 text-center text-slate-400">
            {profile.recentGamesAvailable === false
              ? 'Recent games are unavailable.'
              : 'No public games to show.'}
          </div>
        ) : (
          <div className="divide-y divide-slate-700">
            {recentGames.map((game) => {
              const won = game.winnerId === userId;
              const drew = !game.winnerId && game.winnerSeat == null;
              const opponents = [game.player1, game.player2, game.player3, game.player4].flatMap(
                (player) =>
                  player && player.id !== userId && player.username.trim() ? [player.username] : []
              );

              return (
                <div
                  key={game.id}
                  className="px-5 py-3 flex items-center justify-between hover:bg-slate-700/30 transition-colors"
                >
                  <div className="flex items-center gap-3">
                    <span
                      className={`inline-flex items-center justify-center w-6 h-6 rounded-full text-xs font-bold ${
                        won
                          ? 'bg-emerald-500/20 text-emerald-400'
                          : drew
                            ? 'bg-slate-500/20 text-slate-400'
                            : 'bg-red-500/20 text-red-400'
                      }`}
                    >
                      {won ? 'W' : drew ? 'D' : 'L'}
                    </span>
                    <div>
                      <span className="text-sm text-white">
                        {BOARD_LABELS[game.boardType] || game.boardType}
                      </span>
                      {opponents.length > 0 && (
                        <span className="text-xs text-slate-500 ml-2">
                          vs {opponents.join(', ')}
                        </span>
                      )}
                    </div>
                  </div>
                  <span className="text-xs text-slate-500">
                    {game.endedAt ? new Date(game.endedAt).toLocaleDateString() : ''}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </section>

      <div className="text-center">
        <Link to="/leaderboard" className="text-sm text-sky-400 hover:text-sky-300 underline">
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
    <div className="bg-slate-800 rounded-xl border border-slate-700 p-4 text-center">
      <p className="text-xs uppercase tracking-wide text-slate-400 mb-1">{label}</p>
      <p className={`text-xl font-bold ${accent ? 'text-emerald-400' : 'text-white'}`}>{value}</p>
      {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
    </div>
  );
}
