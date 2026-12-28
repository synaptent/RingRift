import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import type { Game, Player } from '../../../shared/types/game';
import { InviteCodeSchema } from '../../../shared/validation/schemas';
import { gameApi } from '../../services/api';
import { extractErrorMessage } from '../../utils/errorReporting';
import { Button } from '../ui/Button';
import { CopyInviteLinkButton } from '../CopyInviteLinkButton';

const ROOM_WAIT_MS = 15_000;

type WaitingRoomProps = {
  gameId: string;
  players: Player[];
  userId: string | undefined;
  boardLabel: string;
};

export function WaitingRoom(props: WaitingRoomProps) {
  return <RoomSession key={JSON.stringify([props.gameId, props.userId])} {...props} />;
}

function RoomSession({ gameId, players, userId, boardLabel }: WaitingRoomProps) {
  const navigate = useNavigate();
  const active = useRef(false);
  const leaveNotice = useRef<number | undefined>(undefined);

  // A successful departure may arrive after the player has opened a different room.
  useLayoutEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
      window.clearTimeout(leaveNotice.current);
    };
  }, []);

  const [details, setDetails] = useState<Game>();
  const [failed, setFailed] = useState(false);
  const [retry, setRetry] = useState(0);
  const [leaving, setLeaving] = useState(false);
  const [error, setError] = useState('');
  const humans = players.filter((p) => p.type === 'human');
  const hostId = humans.find((p) => p.playerNumber === 1)?.id;
  const member = !!userId && humans.some((p) => p.id === userId);
  const host = member && hostId === userId;
  const alone = humans.length === 1;
  // Seats arrive live. Fetch the invite and capacity separately so a reload
  // or a change of host works without relying on the create-game route.
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setFailed(false);
    const timer = setTimeout(() => {
      // Show Retry even if a transport ignores cancellation.
      controller.abort();
      setFailed(true);
    }, ROOM_WAIT_MS);
    gameApi
      .getGame(gameId, signal)
      .then((game) => {
        if (signal.aborted) return;
        if (
          game?.id !== gameId ||
          game.status !== 'waiting' ||
          !Number.isInteger(game.maxPlayers) ||
          game.maxPlayers < Math.max(2, players.length) ||
          game.maxPlayers > 4 ||
          typeof game.allowSpectators !== 'boolean' ||
          (game.inviteCode != null && !InviteCodeSchema.safeParse(game.inviteCode).success) ||
          (game.player1Id ?? game.player1?.id) !== hostId
        ) {
          setDetails(undefined);
          setFailed(true);
          return;
        }
        setDetails(game);
      })
      .catch(() => {
        if (!signal.aborted) setFailed(true);
      })
      .finally(() => clearTimeout(timer));
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [gameId, hostId, players.length, retry]);

  const current =
    details?.id === gameId &&
    details.maxPlayers >= players.length &&
    (details.player1Id ?? details.player1?.id) === hostId
      ? details
      : undefined;
  const invite =
    host && current && current.maxPlayers > players.length ? current.inviteCode : undefined;
  async function leave() {
    if (!active.current || !member || !userId) return;
    if (leaving || leaveNotice.current !== undefined) return;
    setLeaving(true);
    setError('');
    // The server may have committed the departure even if the response stalls.
    // Keep the request pending so the player cannot accidentally send it twice.
    leaveNotice.current = window.setTimeout(() => {
      setError(
        'Still waiting for confirmation. You may already have left. Check your games in the lobby.'
      );
    }, ROOM_WAIT_MS);
    try {
      await gameApi.leaveGame(gameId, 'waiting', userId);
      if (!active.current) return;
      setError('');
      navigate('/lobby', { replace: true });
    } catch (reason) {
      if (!active.current) return;
      setError(
        extractErrorMessage(reason, 'Could not leave. Check the game status and try again.')
      );
      setLeaving(false);
    } finally {
      window.clearTimeout(leaveNotice.current);
      leaveNotice.current = undefined;
    }
  }

  return (
    <section
      data-testid="waiting-room"
      aria-labelledby="waiting-heading"
      className="mx-auto max-w-lg px-4 py-6 sm:py-12"
    >
      <div className="rounded-2xl bg-raised p-5 sm:p-7">
        <h1 id="waiting-heading" className="text-3xl">
          Waiting for players
        </h1>
        <p role="status" className="mt-2 text-soft">
          {current && (
            <>
              {players.length} of {current.maxPlayers} seats filled.{' '}
            </>
          )}
          Play starts when all seats are filled.
        </p>
        <p className="mt-2 text-soft">
          Board: {boardLabel.toLowerCase()}.
          {current &&
            (current.allowSpectators ? ' Anyone can watch.' : ' Only the players can see it.')}
        </p>
        <ul className="my-4 divide-y divide-line rounded-xl bg-ground px-3">
          {players.map((player) => (
            <li key={player.id} className="flex items-center justify-between gap-2 py-3">
              <span className="min-w-0 break-words">
                {player.username}
                {player.id === userId ? ' (you)' : ''}
              </span>
              <span className="shrink-0 text-soft">
                {player.type === 'ai' ? 'Computer' : player.id === hostId ? 'Host' : 'Player'}
              </span>
            </li>
          ))}
        </ul>
        {failed && (
          <p className="text-soft">
            Could not refresh game details.{' '}
            <button className="underline" type="button" onClick={() => setRetry((r) => r + 1)}>
              Retry
            </button>
          </p>
        )}
        {invite && !leaving && (
          <div className="space-y-2 rounded-xl bg-ground p-3">
            <h2 className="text-lg">Invite a player</h2>
            <p className="select-all break-all text-soft">
              {window.location.origin}/join/{encodeURIComponent(invite)}
            </p>
            <CopyInviteLinkButton inviteCode={invite} />
          </div>
        )}
        {host && !alone && (
          <p className="mt-4 text-soft">If you leave, the next player becomes host.</p>
        )}
        {error && (
          <p role="alert" className="mt-3 text-red-300">
            {error}
          </p>
        )}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <Link to="/lobby" className="inline-flex min-h-11 items-center underline">
            Back to lobby
          </Link>
          {member && (
            <Button type="button" variant="outline" disabled={leaving} onClick={leave}>
              {leaving ? 'Leaving…' : alone ? 'Cancel game' : 'Leave game'}
            </Button>
          )}
        </div>
      </div>
    </section>
  );
}
