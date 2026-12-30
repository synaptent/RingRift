import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { BOARD_CHOICES } from '../components/BoardPicker';
import { HeroBoardIllustration } from '../components/landing/HeroBoardIllustration';
import { ButtonLink } from '../components/ui/ButtonLink';
import { ConfirmEmailReminder } from '../components/ConfirmEmailReminder';
import { WelcomeBanner } from '../components/WelcomeBanner';
import { useAuth } from '../contexts/AuthContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { useSiteStats } from '../hooks/useSiteStats';
import { gameApi, GameSummary } from '../services/api';
import { gameIdLabels, historyDate, historyResult, isCompletedPage } from '../utils/completedGames';
import { readWithDeadline } from '../utils/replayRead';

const MORE = [
  {
    to: '/lobby',
    title: 'Find a game',
    body: 'Join someone in the lobby, or open a game and wait for a player.',
  },
  {
    to: '/puzzles',
    title: 'Chain capture puzzles',
    body: 'Find the longest run of jumps in 60 positions.',
  },
  { to: '/leaderboard', title: 'Leaderboard', body: 'See who is on top, and where you stand.' },
];

export default function HomePage() {
  const { user } = useAuth();
  const stats = useSiteStats();
  useDocumentTitle(
    'Home',
    'Play RingRift online. Practice against AI, join multiplayer games, or challenge a friend.'
  );

  return (
    <div className="space-y-12 pb-10">
      <ConfirmEmailReminder />
      <div className="grid items-center gap-8 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className="space-y-6">
          <h1 className="text-[clamp(2.25rem,4.4vw,3.75rem)] leading-none font-extrabold break-words">
            Welcome{user?.username ? `, ${user.username}` : ' to RingRift'}
          </h1>
          <div className="flex flex-wrap gap-3">
            <ButtonLink to="/sandbox" size="lg" className="grow sm:grow-0">
              Play the computer
            </ButtonLink>
            <ButtonLink to="/friend" size="lg" variant="outline" className="grow sm:grow-0">
              Play a friend
            </ButtonLink>
          </div>
        </div>
        <HeroBoardIllustration className="mx-auto hidden w-full max-w-md md:block" />
      </div>

      {user?.id && <RecentGames key={user.id} userId={user.id} />}

      <section className="grid gap-3 md:grid-cols-3">
        {MORE.map(({ to, title, body }) => (
          <Link
            key={to}
            to={to}
            className="rounded-2xl border-3 border-transparent bg-raised px-5 py-4 hover:border-line"
          >
            <h2 className="text-xl font-bold">{title}</h2>
            <p className="mt-1 text-soft">{body}</p>
          </Link>
        ))}
      </section>

      {stats && stats.playersOnline + stats.activeGames > 0 && (
        <p className="text-soft">
          {stats.playersOnline} {stats.playersOnline === 1 ? 'player' : 'players'} online,{' '}
          {stats.activeGames} {stats.activeGames === 1 ? 'game' : 'games'} being played.
        </p>
      )}
    </div>
  );
}

const RECENT_GAME_LIMIT = 5;

function RecentGames({ userId }: { userId: string }) {
  // Only a successful empty response identifies a new player.
  const [recentGames, setRecentGames] = useState<GameSummary[] | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    readWithDeadline(controller, 'Recent games request timed out.', (signal) =>
      gameApi.getUserGames(
        userId,
        { limit: RECENT_GAME_LIMIT, status: 'completed', signal },
        userId
      )
    )
      .then((res) => {
        if (!controller.signal.aborted && isCompletedPage(res, RECENT_GAME_LIMIT)) {
          setRecentGames(res.games);
        }
      })
      .catch(() => {
        // History is optional on the home page. Leave it hidden on failure.
      });
    return () => controller.abort();
  }, [userId]);

  if (!recentGames) return null;
  if (recentGames.length === 0) return <WelcomeBanner />;
  const idLabels = gameIdLabels(recentGames);

  return (
    <section className="space-y-3">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold">Recent games</h2>
        <Link
          to="/history"
          className="inline-flex min-h-11 items-center font-bold underline underline-offset-4"
        >
          See all
        </Link>
      </div>
      <ul className="divide-y divide-line overflow-hidden rounded-2xl bg-raised">
        {recentGames.map((game) => (
          <li key={game.id}>
            <Link
              to={`/game/${game.id}`}
              className="flex min-h-14 flex-wrap items-center gap-x-5 gap-y-1 px-5 py-2 hover:bg-line/40"
            >
              <span className="min-w-12 font-bold">{historyResult(game, userId)}</span>
              <span>
                {BOARD_CHOICES.find(({ value }) => value === game.boardType)?.name ??
                  game.boardType}
              </span>
              <span className="text-soft">{game.moveCount} moves</span>
              <span
                title={game.id}
                className="min-w-0 font-mono text-sm text-soft [overflow-wrap:anywhere]"
              >
                Game ID {idLabels.get(game.id)}
              </span>
              <span className="ml-auto text-soft">
                {historyDate(game.endedAt)?.toLocaleDateString()}
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
