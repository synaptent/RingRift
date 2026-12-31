import { useLayoutEffect, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import type { BoardType } from '../../shared/types/game';
import { BoardPicker } from '../components/BoardPicker';
import Layout from '../components/Layout';
import { Button } from '../components/ui/Button';
import { ButtonLink } from '../components/ui/ButtonLink';
import { InlineAlert } from '../components/ui/InlineAlert';
import { useAuth } from '../contexts/AuthContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { gameApi, UnconfirmedGameCreation } from '../services/api';
import { extractErrorMessage } from '../utils/errorReporting';

const TIME_CONTROL = { type: 'rapid', initialTime: 900, increment: 10 } as const;

// The public page survives sign-out. Only the requesting viewer may follow a reply.
function PrivateGameCreator({ viewerId }: { viewerId: string }) {
  const navigate = useNavigate();
  const [board, setBoard] = useState<BoardType>('square8');
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<{ message: string; unconfirmed: boolean } | null>(null);
  const busy = useRef(false);
  const mounted = useRef(true);
  useLayoutEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  async function createGame() {
    if (busy.current) return;
    busy.current = true;
    setCreating(true);
    setError(null);
    try {
      const game = await gameApi.createGame(
        {
          boardType: board,
          maxPlayers: 2,
          isRated: false,
          isPrivate: true,
          timeControl: TIME_CONTROL,
        },
        viewerId
      );
      if (mounted.current) navigate(`/game/${game.id}`);
    } catch (err: unknown) {
      if (mounted.current)
        setError({
          message: extractErrorMessage(err, 'Could not create the game. Try again.'),
          unconfirmed: err instanceof UnconfirmedGameCreation,
        });
    } finally {
      busy.current = false;
      if (mounted.current) setCreating(false);
    }
  }

  return (
    <>
      <BoardPicker online value={board} onChange={setBoard} />
      {error && <InlineAlert variant="error">{error.message}</InlineAlert>}
      <div className="flex flex-wrap gap-3">
        {error?.unconfirmed && (
          <ButtonLink to="/lobby" size="lg">
            Check my games
          </ButtonLink>
        )}
        <Button
          type="button"
          size="lg"
          variant={error?.unconfirmed ? 'outline' : 'primary'}
          disabled={creating}
          onClick={() => void createGame()}
        >
          {creating
            ? 'Creating the game…'
            : error?.unconfirmed
              ? 'Create another game'
              : 'Create the game'}
        </Button>
      </div>
    </>
  );
}

/** Two ways to play someone you know: a private game by link, or one shared screen. */
export default function FriendPage() {
  useDocumentTitle('Play a friend', 'Send a friend a link to a private RingRift game.');
  const { user } = useAuth();
  const { pathname } = useLocation();

  return (
    <Layout>
      <div className="mx-auto max-w-5xl space-y-12">
        <h1 className="text-4xl leading-none font-extrabold sm:text-5xl">Play a friend</h1>

        <section className="space-y-6">
          <div>
            <h2 className="text-2xl font-bold">On two devices</h2>
            <p className="max-w-[60ch] text-soft">
              Create a private game, then send your friend its link. The game starts when they join.
              You both need a free account. Each of you has 15 minutes, and gets 10 seconds back
              after every turn.
            </p>
          </div>
          {user ? (
            <PrivateGameCreator key={user.id} viewerId={user.id} />
          ) : (
            <div className="flex flex-wrap gap-3">
              <ButtonLink to="/register" state={{ from: pathname }} size="lg">
                Create an account
              </ButtonLink>
              <ButtonLink to="/login" state={{ from: pathname }} size="lg" variant="outline">
                Sign in
              </ButtonLink>
            </div>
          )}
        </section>

        <section className="space-y-4 rounded-2xl bg-raised p-5 sm:p-6">
          <div>
            <h2 className="text-2xl font-bold">On this device</h2>
            <p className="max-w-[60ch] text-soft">
              Sit together and pass the screen across after each turn. No account needed.
            </p>
          </div>
          <div className="flex flex-wrap gap-3">
            <ButtonLink to="/sandbox?preset=sq8-2h" variant="secondary">
              Start on the small square board
            </ButtonLink>
            <ButtonLink to="/sandbox?preset=hex8-2h" variant="secondary">
              Start on the small hex board
            </ButtonLink>
          </div>
        </section>
      </div>
    </Layout>
  );
}
