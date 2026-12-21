import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import type { Game, Player } from '../../../shared/types/game';
import { InviteCodeSchema } from '../../../shared/validation/schemas';
import { gameApi } from '../../services/api';
import { extractErrorMessage } from '../../utils/errorReporting';
import { Button } from '../ui/Button';
import { CopyInviteLinkButton } from '../CopyInviteLinkButton';

const DETAIL_TIMEOUT_MS = 15_000;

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

  // A successful departure may arrive after the player has opened a different room.
  useLayoutEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  const [details, setDetails] = useState<Game>();
  const [failed, setFailed] = useState(false);
  const [retry, setRetry] = useState(0);
  const [leaving, setLeaving] = useState(false);
  const [error, setError] = useState('');
  const humans = players.filter((p) => p.type === 'human');
  const hostId = humans.find((p) => p.playerNumber === 1)?.id;
  const member = humans.some((p) => p.id === userId);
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
    }, DETAIL_TIMEOUT_MS);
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
    if (leaving) return;
    setLeaving(true);
    setError('');
    try {
      await gameApi.leaveGame(gameId, 'waiting');
      if (active.current) navigate('/lobby', { replace: true });
    } catch (reason) {
      if (!active.current) return;
      setError(
        extractErrorMessage(reason, 'Could not leave. Check the game status and try again.')
      );
      setLeaving(false);
    }
  }

  return (
    <section
      data-testid="waiting-room"
      aria-labelledby="waiting-heading"
      className="mx-auto max-w-lg px-4 py-6 sm:py-12"
    >
      <div className="rounded-2xl border border-slate-700 bg-slate-900 p-5 shadow-lg sm:p-7">
        <p className="text-sm font-medium text-emerald-300">
          {boardLabel}
          {current && (current.allowSpectators ? ' · Public game' : ' · Private game')}
        </p>
        <h1 id="waiting-heading" className="mt-1 text-2xl font-bold text-slate-100">
          Waiting for players
        </h1>
        <p role="status" className="mt-2 text-sm text-slate-300">
          {current && (
            <>
              {players.length} of {current.maxPlayers} seats filled.{' '}
            </>
          )}
          Play starts when all seats are filled.
        </p>
        <ul className="my-4 divide-y divide-slate-700 rounded-lg bg-slate-800 px-3">
          {players.map((player) => (
            <li key={player.id} className="flex items-center justify-between gap-2 py-3 text-sm">
              <span className="min-w-0 break-words text-slate-100">
                {player.username}
                {player.id === userId ? ' (you)' : ''}
              </span>
              <span className="shrink-0 text-slate-300">
                {player.type === 'ai' ? 'AI' : player.id === hostId ? 'Host' : 'Player'}
              </span>
            </li>
          ))}
        </ul>
        {failed && (
          <p className="text-sm text-amber-200">
            Could not refresh game details.{' '}
            <button className="underline" type="button" onClick={() => setRetry((r) => r + 1)}>
              Retry
            </button>
          </p>
        )}
        {invite && (
          <div className="space-y-2 rounded-lg border border-slate-700 p-3">
            <h2 className="text-sm font-semibold text-slate-200">Invite a player</h2>
            <p className="select-all break-all text-sm text-slate-300">
              {window.location.origin}/join/{encodeURIComponent(invite)}
            </p>
            <CopyInviteLinkButton inviteCode={invite} />
          </div>
        )}
        {host && !alone && (
          <p className="mt-4 text-sm text-slate-300">If you leave, the next player becomes host.</p>
        )}
        {error && (
          <p role="alert" className="mt-3 text-sm text-amber-200">
            {error}
          </p>
        )}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <Link to="/lobby" className="text-sm text-sky-300 underline">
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
