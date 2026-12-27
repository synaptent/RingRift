import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';
import toast from 'react-hot-toast';
import { useAuth } from '../contexts/AuthContext';
import { historyDate, historyResult, isProfileHistory } from '../utils/completedGames';
import { readWithDeadline } from '../utils/replayRead';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import {
  authApi,
  gameApi,
  userApi,
  type GameSummary,
  type UserGamesResponse,
} from '../services/api';
import { User } from '../../shared/types/user';
import type { GameResult } from '../../shared/types/game';
import { ConfirmEmailReminder } from '../components/ConfirmEmailReminder';
import { DeleteAccountDialog } from '../components/DeleteAccountDialog';
import { ProfileSkeleton } from '../components/Skeleton';
import { InlineAlert } from '../components/ui/InlineAlert';
import { Button } from '../components/ui/Button';
import { extractErrorMessage, isUnconfirmed } from '../utils/errorReporting';
import { formatVictoryReason } from '../adapters/gameViewModels';
import { RatingHistoryChart } from '../components/RatingHistoryChart';
import {
  computeAchievements,
  ACHIEVEMENT_DEFS,
  RARITY_COLORS,
  RARITY_TEXT,
  type UnlockedAchievement,
} from '../utils/achievements';

interface RatingHistoryEntry {
  date: string;
  rating: number;
  change: number;
  gameId: string | null;
}

interface BoardStats {
  boardType: string;
  label: string;
  played: number;
  won: number;
  drawn: number;
  unknown: number;
}

function resultForPlayer(game: GameSummary, userId: string) {
  const result = historyResult(game, userId);
  return result === 'Win' ? 'Victory' : result === 'Loss' ? 'Defeat' : result;
}

const PROFILE_GAME_LIMIT = 100;
const BOARD_LABELS: Record<string, string> = {
  square8: 'Square 8x8',
  square19: 'Square 19x19',
  hex8: 'Hex Small',
  hexagonal: 'Hex Large',
};

export default function ProfilePage() {
  useDocumentTitle('Profile');
  const { user, updateUser, logout } = useAuth();
  // Keep loaded data, edit drafts and pending saves within one account.
  return user ? (
    <>
      <ConfirmEmailReminder />
      <AccountProfile
        key={user.id}
        userId={user.id}
        onUserUpdated={updateUser}
        onAccountDeleted={() => {
          logout();
          toast.success('Your account has been deleted.', { duration: 10_000 });
        }}
      />
    </>
  ) : (
    <ProfileSkeleton />
  );
}

function AccountProfile({
  userId,
  onUserUpdated,
  onAccountDeleted,
}: {
  userId: string;
  onUserUpdated?: (userData: Partial<User>) => void;
  onAccountDeleted: () => void;
}) {
  const [profile, setProfile] = useState<User | null>(null);

  const [ratingHistory, setRatingHistory] = useState<RatingHistoryEntry[] | null>(null);
  const [gamePage, setGamePage] = useState<UserGamesResponse | null>(null);
  const allGames = gamePage?.games ?? [];
  const pagination = gamePage?.pagination;
  const hasKnownTotal =
    pagination && Number.isSafeInteger(pagination.total) && pagination.total > allGames.length;
  const gamesLoadFailed = gamePage === null;
  const recentGames = allGames.slice(0, 5);
  const [achievements, setAchievements] = useState<UnlockedAchievement[]>([]);
  const [boardStats, setBoardStats] = useState<BoardStats[]>([]);
  const [attempt, setAttempt] = useState(0);
  const [isLoading, setIsLoading] = useState(true);
  const [isEditing, setIsEditing] = useState(false);
  const [isDeleteOpen, setIsDeleteOpen] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [editForm, setEditForm] = useState({ username: '' });
  const [error, setError] = useState<string | null>(null);
  const savingRef = useRef(false);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    let current = true;
    const account = new AbortController();
    const ratings = new AbortController();
    const games = new AbortController();
    const cancelReads = () => {
      account.abort();
      ratings.abort();
      games.abort();
    };
    async function fetchProfileData() {
      try {
        const [userData, statsData, userGamesData] = await Promise.all([
          readWithDeadline(account, 'Profile request timed out.', (signal) =>
            authApi.getProfile(signal)
          ),
          readWithDeadline(ratings, 'Ratings request timed out.', (signal) =>
            userApi.getStats(signal)
          ).catch(() => null),
          readWithDeadline(games, 'Recent games request timed out.', (signal) =>
            gameApi.getUserGames(userId, { limit: PROFILE_GAME_LIMIT, status: 'completed', signal })
          ).catch(() => null),
        ]);
        if (!current) return;
        if (userData.id !== userId) {
          setError('Failed to load profile data');
          return;
        }
        setProfile(userData);

        // Reserve [] for an explicitly empty history. A partial chart can misstate the trend.
        const history = statsData?.stats?.ratingHistory;
        const usableHistory =
          Array.isArray(history) &&
          history.every(
            (point) =>
              typeof point?.date === 'string' &&
              Number.isFinite(Date.parse(point.date)) &&
              Number.isFinite(point.rating) &&
              Number.isFinite(point.change)
          );
        setRatingHistory(usableHistory ? history : null);

        const page =
          userGamesData && isProfileHistory(userGamesData, PROFILE_GAME_LIMIT)
            ? userGamesData
            : null;
        const completedGames = page?.games ?? [];
        setGamePage(page);

        // Compute per-board stats
        const statsMap = new Map<
          string,
          Pick<BoardStats, 'played' | 'won' | 'drawn' | 'unknown'>
        >();
        for (const g of completedGames) {
          const result = resultForPlayer(g, userData.id);
          // Nobody won or lost an abandoned game.
          if (result === 'Abandoned') continue;
          const bt = g.boardType;
          const entry = statsMap.get(bt) || { played: 0, won: 0, drawn: 0, unknown: 0 };
          entry.played++;
          if (result === 'Victory') entry.won++;
          if (result === 'Draw') entry.drawn++;
          if (result === 'Unavailable') entry.unknown++;
          statsMap.set(bt, entry);
        }
        const computed: BoardStats[] = [];
        for (const [bt, s] of statsMap) {
          computed.push({ boardType: bt, label: BOARD_LABELS[bt] ?? bt, ...s });
        }
        computed.sort((a, b) => b.played - a.played);
        setBoardStats(computed);

        // Compute achievements
        setAchievements(computeAchievements(userData, completedGames));

        setEditForm({ username: userData.username ?? '' });
      } catch (err) {
        if (!current) return;
        cancelReads();
        console.error('Failed to fetch profile:', err);
        setError('Failed to load profile data');
      } finally {
        if (current) setIsLoading(false);
      }
    }
    void fetchProfileData();
    return () => {
      current = false;
      cancelReads();
    };
  }, [userId, attempt]);

  const handleUpdateProfile = async (e: FormEvent) => {
    e.preventDefault();
    if (savingRef.current) return;
    savingRef.current = true;
    setIsSaving(true);
    let unconfirmed = false;
    try {
      const updatedUser = await authApi
        .updateProfile({ username: editForm.username })
        .catch((error: unknown) => {
          if (!isUnconfirmed(error)) throw error;
          // The server may have saved the name. Look instead of sending it again.
          unconfirmed = true;
          return readWithDeadline(new AbortController(), 'Profile request timed out.', (signal) =>
            authApi.getProfile(signal)
          ).catch(() => {
            throw new Error(
              'Could not confirm the change. Reload the page to see your saved username.'
            );
          });
        });
      if (!isMountedRef.current) return;
      if (updatedUser.id !== userId) {
        setError('Failed to update profile');
        return;
      }
      setProfile(updatedUser);
      onUserUpdated?.(updatedUser);
      if (unconfirmed && updatedUser.username !== editForm.username) {
        setError(`Could not confirm the change. Your saved username is ${updatedUser.username}.`);
        return;
      }
      setEditForm({ username: updatedUser.username });
      setIsEditing(false);
      setError(null);
    } catch (error: unknown) {
      if (!isMountedRef.current) return;
      setError(extractErrorMessage(error, 'Failed to update profile'));
    } finally {
      savingRef.current = false;
      if (isMountedRef.current) {
        setIsSaving(false);
      }
    }
  };

  if (isLoading) {
    return <ProfileSkeleton />;
  }

  if (!profile) {
    return (
      <div className="container mx-auto px-4 py-8 text-center text-red-400">
        <p role="alert" className="mb-4">
          {error || 'Profile not found'}
        </p>
        <Button
          type="button"
          variant="secondary"
          onClick={() => {
            setIsLoading(true);
            setError(null);
            setAttempt((previous) => previous + 1);
          }}
        >
          Try again
        </Button>
      </div>
    );
  }

  const totalAchievements = ACHIEVEMENT_DEFS.length;
  const partialHistory = hasKnownTotal || pagination?.hasMore;
  const remaining = ACHIEVEMENT_DEFS.filter((def) => !achievements.some((a) => a.id === def.id));
  const unconfirmed = partialHistory ? remaining.filter((def) => def.requiresGameHistory) : [];
  const locked = remaining.filter((def) => !unconfirmed.includes(def));
  const progressKnown = !gamesLoadFailed && unconfirmed.length === 0;

  return (
    <div className="container mx-auto px-4 py-8 max-w-4xl">
      {/* Profile header + stats */}
      <div className="bg-slate-800 rounded-xl border border-slate-700 overflow-hidden mb-6">
        <div className="p-6 md:p-8">
          <div className="flex justify-between items-start mb-6">
            <div>
              <h1 className="text-3xl font-bold text-ink mb-2">
                {isEditing ? 'Edit Profile' : profile.username}
              </h1>
              <p className="text-slate-400">
                Member since {historyDate(profile.createdAt)?.toLocaleDateString() ?? 'Unknown'}
              </p>
            </div>
            {!isEditing && userId === profile.id && (
              <Button type="button" variant="secondary" onClick={() => setIsEditing(true)}>
                Edit Profile
              </Button>
            )}
          </div>

          {isEditing ? (
            <form onSubmit={handleUpdateProfile} className="space-y-4 max-w-md">
              <div>
                <label
                  htmlFor="profile-username"
                  className="block text-sm font-medium text-slate-300 mb-1"
                >
                  Username
                </label>
                <input
                  id="profile-username"
                  type="text"
                  value={editForm.username}
                  onChange={(e) => setEditForm({ ...editForm, username: e.target.value })}
                  className="w-full px-3 py-2 bg-slate-900 border border-slate-600 rounded-lg text-ink focus:outline-none focus:border-emerald-500"
                  minLength={3}
                  maxLength={20}
                  readOnly={isSaving}
                />
              </div>
              {error && <InlineAlert variant="error">{error}</InlineAlert>}
              <div className="flex gap-3">
                <Button type="submit" disabled={isSaving}>
                  {isSaving ? 'Saving...' : 'Save Changes'}
                </Button>
                <Button
                  type="button"
                  variant="secondary"
                  disabled={isSaving}
                  onClick={() => {
                    setIsEditing(false);
                    setEditForm({ username: profile.username });
                    setError(null);
                  }}
                >
                  Cancel
                </Button>
              </div>
            </form>
          ) : (
            <>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <div className="p-4 bg-slate-900/50 rounded-lg border border-slate-700">
                  <div className="text-slate-400 text-xs uppercase tracking-wider mb-1">Rating</div>
                  <div className="text-2xl font-bold text-emerald-400" data-testid="profile-rating">
                    {profile.rating}
                  </div>
                </div>
                <div className="p-4 bg-slate-900/50 rounded-lg border border-slate-700">
                  <div className="text-slate-400 text-xs uppercase tracking-wider mb-1">
                    Games Played
                  </div>
                  <div className="text-2xl font-bold text-ink">{profile.gamesPlayed}</div>
                </div>
                <div className="p-4 bg-slate-900/50 rounded-lg border border-slate-700">
                  <div className="text-slate-400 text-xs uppercase tracking-wider mb-1">Wins</div>
                  <div className="text-2xl font-bold text-ink">{profile.gamesWon}</div>
                </div>
                <div className="p-4 bg-slate-900/50 rounded-lg border border-slate-700">
                  <div className="text-slate-400 text-xs uppercase tracking-wider mb-1">
                    Win Rate
                  </div>
                  <div className="text-2xl font-bold text-ink">
                    {typeof profile.gamesPlayed === 'number' &&
                    Number.isFinite(profile.gamesPlayed) &&
                    profile.gamesPlayed > 0 &&
                    typeof profile.gamesWon === 'number' &&
                    Number.isFinite(profile.gamesWon)
                      ? `${Math.min(100, Math.max(0, Math.round((profile.gamesWon / profile.gamesPlayed) * 100)))}%`
                      : '0%'}
                  </div>
                </div>
              </div>

              {/* Rating History Chart */}
              <div className="mt-6">
                {ratingHistory === null ? (
                  <p className="text-red-400 text-sm" role="alert">
                    Could not load rating history
                  </p>
                ) : (
                  <RatingHistoryChart history={ratingHistory} currentRating={profile.rating} />
                )}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Per-board stats */}
      {gamesLoadFailed && (
        <div className="bg-slate-800 rounded-xl border border-slate-700 overflow-hidden mb-6">
          <div className="p-6">
            <h2 className="text-lg font-bold text-ink mb-4">Stats by Board</h2>
            <p className="text-red-400 text-sm" role="alert">
              Could not load games
            </p>
          </div>
        </div>
      )}
      {!gamesLoadFailed && boardStats.length > 0 && (
        <div className="bg-slate-800 rounded-xl border border-slate-700 overflow-hidden mb-6">
          <div className="p-6">
            <h2 className="text-lg font-bold text-ink mb-4">Stats by Board</h2>
            {partialHistory && (
              <p className="text-sm text-slate-400 mb-4">
                {hasKnownTotal
                  ? `Based on your most recent ${allGames.length} of ${pagination.total} completed games.`
                  : 'Based on your most recent completed games only.'}
              </p>
            )}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              {boardStats.map((bs) => {
                const losses = bs.played - bs.won - bs.drawn - bs.unknown;
                const counts = `${bs.won}W / ${bs.drawn ? bs.drawn + 'D / ' : ''}${losses}L`;
                return (
                  <div
                    key={bs.boardType}
                    className="p-3 bg-slate-900/50 rounded-lg border border-slate-700"
                  >
                    <div className="text-slate-300 text-sm font-medium mb-2">{bs.label}</div>
                    <div className="flex items-baseline gap-2">
                      <span className="text-lg font-bold text-ink">{bs.played}</span>
                      <span className="text-xs text-slate-500">games</span>
                    </div>
                    <div className="flex items-baseline gap-2 mt-1">
                      {bs.unknown > 0 ? (
                        <span className="text-xs text-slate-500">
                          {counts} / {bs.unknown} unknown
                        </span>
                      ) : (
                        <>
                          <span className="text-sm font-semibold text-emerald-400">
                            {Math.round((bs.won / bs.played) * 100)}%
                          </span>
                          <span className="text-xs text-slate-500">win ({counts})</span>
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Achievements */}
      <div className="bg-slate-800 rounded-xl border border-slate-700 overflow-hidden mb-6">
        <div className="p-6">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-bold text-ink">Achievements</h2>
            {progressKnown && (
              <span className="text-sm text-slate-400">
                {achievements.length}/{totalAchievements}
              </span>
            )}
          </div>

          {/* Progress bar */}
          {progressKnown && (
            <div className="w-full bg-slate-900 rounded-full h-2 mb-5">
              <div
                className="bg-emerald-500 h-2 rounded-full transition-all duration-500"
                style={{ width: `${(achievements.length / totalAchievements) * 100}%` }}
              />
            </div>
          )}

          {gamesLoadFailed && (
            <p className="text-red-400 text-sm mb-3" role="alert">
              Could not load games
            </p>
          )}

          {unconfirmed.length > 0 && (
            <p className="text-sm text-slate-400 mb-3">
              Older games may confirm {unconfirmed.map((def) => def.name).join(' and ')}.
            </p>
          )}

          {achievements.length === 0 ? (
            progressKnown && (
              <p className="text-slate-500 text-sm text-center py-4">
                Play games to unlock achievements!
              </p>
            )
          ) : (
            <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
              {achievements.map((a) => (
                <div key={a.id} className={`p-3 rounded-lg border ${RARITY_COLORS[a.rarity]}`}>
                  <div className="flex items-center gap-2 mb-1">
                    <span className="text-xl" role="img" aria-label={a.name}>
                      {a.icon}
                    </span>
                    <span className="text-sm font-semibold text-ink truncate">{a.name}</span>
                  </div>
                  <p className="text-xs text-slate-400 leading-snug">{a.description}</p>
                  <span
                    className={`text-[10px] font-semibold uppercase tracking-wider mt-1.5 inline-block ${RARITY_TEXT[a.rarity]}`}
                  >
                    {a.rarity}
                  </span>
                </div>
              ))}
            </div>
          )}

          {/* Locked achievements preview */}
          {!gamesLoadFailed && locked.length > 0 && (
            <div className="mt-4 pt-4 border-t border-slate-700">
              <p className="text-sm text-soft mb-2">Locked</p>
              <div className="flex flex-wrap gap-2">
                {locked.slice(0, 6).map((def) => (
                  <div
                    key={def.id}
                    className="px-3 py-2 rounded-lg border border-slate-700/50 bg-slate-900/30"
                  >
                    <div className="flex items-center gap-1.5">
                      <span className="text-base grayscale opacity-50">{def.icon}</span>
                      <span className="text-sm text-soft">{def.name}</span>
                    </div>
                  </div>
                ))}
                {locked.length > 6 && (
                  <div className="px-3 py-2 flex items-center">
                    <span className="text-sm text-soft">+{locked.length - 6} more</span>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Recent Games */}
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-xl font-bold text-ink">Recent Games</h2>
        {allGames.length > 0 && (
          <Link
            to="/history"
            className="text-sm text-emerald-400 hover:text-emerald-300 transition-colors"
          >
            View All Games
          </Link>
        )}
      </div>
      {gamesLoadFailed ? (
        <div
          className="text-center py-8 text-red-400 bg-slate-800/50 rounded-xl border border-slate-700"
          role="alert"
        >
          Could not load games
        </div>
      ) : recentGames.length === 0 ? (
        <div className="text-center py-8 text-slate-500 bg-slate-800/50 rounded-xl border border-slate-700">
          No games played yet
        </div>
      ) : (
        <div className="space-y-3">
          {recentGames.map((game) => {
            const result = resultForPlayer(game, profile.id);
            // Draw already describes the result. A structural tiebreak still
            // has a separate game_completed reason, even for a draw category.
            const reasonLabel =
              game.resultReason && game.resultReason !== 'draw' && result !== 'Abandoned'
                ? formatVictoryReason(game.resultReason as GameResult['reason'])
                : null;

            return (
              <div
                key={game.id}
                className="p-4 bg-slate-800 rounded-lg border border-slate-700 flex items-center justify-between hover:border-slate-600 transition-colors"
              >
                <div>
                  <div className="flex items-center gap-2 mb-1">
                    <span
                      className={`text-sm font-bold ${
                        result === 'Victory'
                          ? 'text-emerald-400'
                          : result === 'Defeat'
                            ? 'text-red-400'
                            : 'text-slate-400'
                      }`}
                    >
                      {result}
                    </span>
                    <span className="text-slate-500 text-xs">•</span>
                    <span className="text-slate-300 text-sm">
                      {BOARD_LABELS[game.boardType] ?? game.boardType}
                    </span>
                    {reasonLabel && (
                      <>
                        <span className="text-slate-500 text-xs">•</span>
                        <span className="text-slate-400 text-xs">{reasonLabel}</span>
                      </>
                    )}
                  </div>
                  <div className="text-xs text-slate-500">
                    {historyDate(game.createdAt)?.toLocaleDateString() ?? 'Date unavailable'}
                  </div>
                </div>
                <Link
                  to={`/game/${game.id}`}
                  className="px-3 py-1.5 bg-slate-700 hover:bg-slate-600 text-ink text-xs font-medium rounded transition-colors"
                >
                  View Game
                </Link>
              </div>
            );
          })}
        </div>
      )}

      <section aria-labelledby="account-heading" className="mt-10 border-t border-line pt-6">
        <h2 id="account-heading" className="text-xl font-bold text-ink">
          Your account
        </h2>
        <p className="mt-2 mb-4 text-soft">
          You can delete your account. You first see what happens and have to confirm.
        </p>
        <Button variant="outline" onClick={() => setIsDeleteOpen(true)}>
          Delete my account
        </Button>
      </section>
      {isDeleteOpen && (
        <DeleteAccountDialog
          userId={userId}
          username={profile.username}
          onClose={() => setIsDeleteOpen(false)}
          onDeleted={onAccountDeleted}
        />
      )}
    </div>
  );
}
