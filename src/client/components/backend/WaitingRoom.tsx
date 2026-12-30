import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import type { Game, Player } from '../../../shared/types/game';
import { InviteCodeSchema } from '../../../shared/validation/schemas';
import { gameApi, UnconfirmedSeatChange } from '../../services/api';
import { useLobbyFocus } from '../../hooks/useLobbyFocus';
import { hasMatchingJoinSeat, roomSeats } from '../../utils/roomSeats';
import { storedAccount, subscribeToStoredAccount } from '../../utils/tokenAccount';
import { extractErrorMessage, isUnconfirmed } from '../../utils/errorReporting';
import { Button } from '../ui/Button';
import { checkInviteOwner, CopyInviteLinkButton } from '../CopyInviteLinkButton';

const ROOM_WAIT_MS = 15_000;

const roomHeadings = {
  active: 'Game in progress',
  paused: 'Game paused',
  completed: 'Game ended',
  finished: 'Game ended',
  closed: 'Room closed',
  unavailable: 'Room unavailable',
  changed: 'Room changed',
  unseated: 'You no longer have a seat',
};

function roomFailure(reason: unknown, action: 'refresh' | 'leave') {
  const status = (reason as { response?: { status?: number } } | null)?.response?.status;
  if (status === 401 || status === 403 || status === 404) return 'unavailable';
  if (action === 'leave' && status === 409) return 'changed';
  return undefined;
}

type WaitingRoomProps = {
  gameId: string;
  players: Player[];
  userId: string | undefined;
  boardLabel: string;
  connected?: boolean;
};

export function WaitingRoom(props: WaitingRoomProps) {
  return <RoomSession key={JSON.stringify([props.gameId, props.userId])} {...props} />;
}

function RoomSession({ gameId, players, userId, boardLabel, connected = true }: WaitingRoomProps) {
  const navigate = useNavigate();
  // A refreshed room can replace its heading along with the focused control.
  const { roomFocus } = useLobbyFocus();
  const { titleRef, trackAction } = roomFocus(gameId);
  const location = useLocation();
  const account = useSyncExternalStore(subscribeToStoredAccount, storedAccount);
  const changed = !!userId && userId !== account;
  const [notice, setNotice] = useState<keyof typeof roomHeadings>();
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
  // A refused lookup hides the roster until a fresh read confirms access.
  // Unlike a completed game or a refused departure, it can recover on rejoin.
  const [access, setAccess] = useState<'denied' | 'checking'>();
  const [seatMissing, setSeatMissing] = useState(false);
  // Reconnecting restores the transport before it confirms the game is still waiting.
  const [needsRoomCheck, setNeedsRoomCheck] = useState(!connected);
  const recheckingRoom = !!userId && (!connected || needsRoomCheck);
  const [failed, setFailed] = useState(false);
  const [retry, setRetry] = useState(0);
  const unconfirmedLeave = useRef(false);
  const [leaving, setLeaving] = useState(false);
  const [error, setError] = useState('');
  // A different guest can take the same seat between two socket updates.
  // Key the lookup and the departure button by seat so display order is irrelevant.
  const humans = players
    .filter((p) => p.type === 'human')
    .sort((a, b) => a.playerNumber - b.playerNumber);
  const liveSeats = JSON.stringify(humans.map(({ playerNumber, id }) => [playerNumber, id]));
  const hostId = humans.find((p) => p.playerNumber === 1)?.id;
  const member = !!userId && humans.some((p) => p.id === userId);
  const host = member && hostId === userId;
  useEffect(() => {
    if (leaving || notice || access) return;
    // Cancelling from another tab can also remove this tab from the socket room.
    const onVisibility = () => {
      if (document.visibilityState === 'visible' && leaveNotice.current === undefined) {
        setRetry((n) => n + 1);
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, [leaving, notice, access]);

  const lastRetry = useRef(retry);
  // Seats arrive live. Fetch the invite and capacity separately so a reload
  // or a change of host works without relying on the create-game route.
  useEffect(() => {
    const requested = lastRetry.current !== retry;
    lastRetry.current = retry;
    // A disconnect can happen while another tab has changed the stored account.
    if (!connected) setNeedsRoomCheck(true);
    if (!userId || changed) {
      setDetails(undefined);
      return;
    }
    // The socket keeps the previous roster during a reconnect. A game may
    // have started or closed even if the same seats come back.
    if (!connected) {
      setDetails(undefined);
      setFailed(false);
      // An explicit retry or tab return can still discover a start over HTTP.
      if (!requested) return;
    }
    if (notice || leaving) return;
    setAccess((previous) => previous && 'checking');
    const controller = new AbortController();
    const { signal } = controller;
    setFailed(false);
    const timer = setTimeout(() => {
      // Show Retry even if a transport ignores cancellation.
      controller.abort();
      setFailed(true);
    }, ROOM_WAIT_MS);
    gameApi
      .getGame(gameId, signal, userId)
      .then((game) => {
        if (signal.aborted) return;
        // GET /games/:id also returns the database-only 'cancelled' status.
        // A closed room may no longer have a roster to check.
        const status: unknown = game?.id === gameId ? game.status : undefined;
        if (status === 'cancelled' || status === 'abandoned') {
          setNotice('closed');
          return;
        }
        // A game that started in another tab can also be ahead of the socket.
        if (
          status === 'completed' ||
          status === 'finished' ||
          status === 'active' ||
          status === 'paused'
        ) {
          setNotice(status);
          return;
        }
        const roster = game && roomSeats(game);
        // A public game still loads for spectators after leaving in another
        // tab. A new host can confirm departure, never grant invite rights.
        const unseated =
          member &&
          userId &&
          game?.allowSpectators === true &&
          !!roster?.hostId &&
          roster.complete &&
          !roster.humanIds.includes(userId);
        if (
          game?.id !== gameId ||
          game.status !== 'waiting' ||
          !Number.isInteger(game.maxPlayers) ||
          game.maxPlayers < Math.max(2, players.length) ||
          game.maxPlayers > 4 ||
          typeof game.allowSpectators !== 'boolean' ||
          (game.inviteCode != null && !InviteCodeSchema.safeParse(game.inviteCode).success) ||
          !roster ||
          (roster.hostId !== hostId && !unseated) ||
          // A partial roster can still describe this room after we left it.
          (unconfirmedLeave.current && !unseated && !hasMatchingJoinSeat(game, userId))
        ) {
          setDetails(undefined);
          setFailed(true);
          return;
        }
        if (unseated) setSeatMissing(true);
        else if (userId && roster.humanIds.includes(userId)) setSeatMissing(false);
        if (connected) {
          if (unconfirmedLeave.current) {
            unconfirmedLeave.current = false;
            setError('');
          }
          setNeedsRoomCheck(false);
          setAccess(undefined);
          setDetails(unseated ? undefined : game);
        }
      })
      .catch((reason: unknown) => {
        if (signal.aborted) return;
        if (roomFailure(reason, 'refresh') === 'unavailable') {
          setDetails(undefined);
          setAccess('denied');
        } else {
          setFailed(true);
        }
      })
      .finally(() => clearTimeout(timer));
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [
    gameId,
    userId,
    changed,
    hostId,
    member,
    liveSeats,
    players.length,
    retry,
    notice,
    connected,
    leaving,
  ]);

  if (changed) {
    return (
      <section className="mx-auto max-w-lg px-4 py-6">
        <p role="alert" ref={titleRef} tabIndex={-1}>
          Your sign-in changed. Check your games in the lobby.
        </p>
        <Link to="/lobby" className="inline-flex min-h-11 items-center underline">
          Back to lobby
        </Link>
      </section>
    );
  }

  const seats = details && roomSeats(details, players);
  const current =
    details?.id === gameId &&
    details.maxPlayers >= players.length &&
    seats &&
    seats.hostId === hostId
      ? details
      : undefined;
  const filled = seats?.filled ?? players.length;
  const alone = humans.length === 1 && !(current && seats && seats.humanIds.length > 1);
  // A guest joining or leaving can turn cancellation into a host transfer
  // or change who takes over. Do not carry a held press across that change.
  const departureKey = JSON.stringify([
    alone,
    liveSeats,
    current ? seats?.humanIds.filter((id) => !humans.some((player) => player.id === id)) : [],
  ]);
  const full = current && filled >= current.maxPlayers;
  const invite = host && current && !full ? current.inviteCode : undefined;
  async function leave() {
    if (!active.current || !member || seatMissing || !userId || recheckingRoom) return;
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
      const change = roomFailure(reason, 'leave');
      if (change) {
        setNotice(change);
        return;
      }
      if (reason instanceof UnconfirmedSeatChange || isUnconfirmed(reason)) {
        // The write may have succeeded. Keep the old invite and leave action
        // hidden while the normal room refresh checks the current seat.
        unconfirmedLeave.current = true;
        setNeedsRoomCheck(true);
        setDetails(undefined);
        setError('Could not confirm you left. Check your games in the lobby.');
      } else {
        setError(
          extractErrorMessage(reason, 'Could not leave. Check the game status and try again.')
        );
      }
      setLeaving(false);
    } finally {
      window.clearTimeout(leaveNotice.current);
      leaveNotice.current = undefined;
    }
  }

  const retryDetails = failed && !leaving && (
    <p className="text-soft">
      Could not refresh game details.{' '}
      <button
        ref={trackAction}
        className="underline"
        type="button"
        onClick={() => setRetry((r) => r + 1)}
      >
        {connected && !access ? 'Retry' : 'Retry game details'}
      </button>
    </p>
  );

  const update =
    notice ?? (access ? 'unavailable' : member && seatMissing ? 'unseated' : undefined);
  if (update) {
    const checking = !notice && connected && access === 'checking' && !failed;
    return (
      <section className="mx-auto max-w-lg px-4 py-6" aria-labelledby="room-update">
        <h1
          id="room-update"
          ref={titleRef}
          tabIndex={-1}
          className="text-2xl font-bold"
          aria-live="polite"
        >
          {checking ? 'Checking room access…' : roomHeadings[update]}
        </h1>
        {!notice && retryDetails}
        {notice === 'changed' && <p>Your request did not go through. Reload to check your seat.</p>}
        <div className="mt-4 flex flex-wrap gap-4">
          {update !== 'unavailable' && update !== 'closed' && (
            <Link
              reloadDocument
              to={location}
              className="inline-flex min-h-11 items-center underline"
            >
              Reload game
            </Link>
          )}
          <Link to="/lobby" className="inline-flex min-h-11 items-center underline">
            Back to lobby
          </Link>
        </div>
      </section>
    );
  }

  const roomTitle = full ? 'Waiting for the game to start' : 'Waiting for players';
  const reconnectTitle = connected && !failed ? 'Checking game status…' : 'Game status unknown';
  return (
    <section
      data-testid="waiting-room"
      aria-labelledby="waiting-heading"
      className="mx-auto max-w-lg px-4 py-6 sm:py-12"
    >
      <div className="rounded-2xl bg-raised p-5 sm:p-7">
        <h1 id="waiting-heading" ref={titleRef} tabIndex={-1} className="text-3xl">
          {recheckingRoom ? reconnectTitle : roomTitle}
        </h1>
        <p role="status" className="mt-2 text-soft">
          {current && (
            <>
              {filled} of {current.maxPlayers} seats filled.{' '}
            </>
          )}
          {recheckingRoom && 'Showing the last known players.'}
          {!recheckingRoom && !full && 'Play starts when all seats are filled.'}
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
        {retryDetails}
        {connected && invite && hostId && !leaving && (
          <div
            key={invite}
            ref={trackAction}
            onClickCapture={(event) => checkInviteOwner(hostId, event)}
            onCopyCapture={(event) => checkInviteOwner(hostId, event)}
            className="space-y-2 rounded-xl bg-ground p-3"
          >
            <h2 className="text-lg">Invite a player</h2>
            <p className="select-all break-all text-soft">
              {window.location.origin}/join/{encodeURIComponent(invite)}
            </p>
            <CopyInviteLinkButton inviteCode={invite} hostId={hostId} />
          </div>
        )}
        {host && !alone && !recheckingRoom && (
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
          {member && (leaving || !recheckingRoom) && (
            <Button
              key={departureKey}
              ref={trackAction}
              type="button"
              variant="outline"
              disabled={leaving}
              onClick={leave}
            >
              {leaving ? 'Leaving…' : alone ? 'Cancel game' : 'Leave game'}
            </Button>
          )}
        </div>
      </div>
    </section>
  );
}
