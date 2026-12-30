import { z } from 'zod';
import { InviteCodeSchema } from '../../shared/validation/schemas';
import {
  useEffect,
  useEffectEvent,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type RefObject,
} from 'react';
import { useLocation, useParams, useNavigate } from 'react-router-dom';
import { gameApi } from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import LoadingSpinner from '../components/LoadingSpinner';
import { AccountPage } from '../components/AccountPage';
import { BOARD_CHOICES } from '../components/BoardPicker';
import { Button } from '../components/ui/Button';
import { ButtonLink } from '../components/ui/ButtonLink';
import { extractErrorMessage } from '../utils/errorReporting';

const INVITE_READ_TIMEOUT_MS = 15_000;
const INVITE_JOIN_TIMEOUT_MS = 30_000;

// Validate every seat before using membership to join or navigate. The
// player count includes reserved AI seats in addition to the human roster.
const inviteDetails = z
  .object({
    id: z.string().regex(/^[A-Za-z0-9._~-]{3,64}$/),
    inviteCode: InviteCodeSchema,
    boardType: z.enum(['square8', 'square19', 'hex8', 'hexagonal']),
    // The invite endpoint returns the database status, including cancelled rooms.
    status: z.enum([
      'waiting',
      'active',
      'completed',
      'finished',
      'cancelled',
      'paused',
      'abandoned',
    ]),
    maxPlayers: z.number().int().min(2).max(4),
    playerCount: z.number().int().nonnegative(),
    allowSpectators: z.boolean(),
    // A missing rating must not prevent recovery of an existing seat.
    isRated: z.boolean().optional().catch(undefined),
    players: z
      .array(
        z.object({
          id: z
            .string()
            .min(1)
            .refine((id) => id === id.trim()),
        })
      )
      .max(4)
      .refine((players) => new Set(players.map((player) => player.id)).size === players.length),
  })
  .refine(
    ({ players, playerCount, maxPlayers }) =>
      players.length <= playerCount && playerCount <= maxPlayers
  );
type InviteInfo = z.infer<typeof inviteDetails>;
// Only a confirmation of an open seat accepts a specific count. A full
// room must lose a player before a retry can succeed.
type SeatTerms = Pick<InviteInfo, 'isRated' | 'allowSpectators'> & { playerCount?: number };

function seatSettings(info: InviteInfo) {
  const rating =
    info.isRated === undefined ? 'Rating unknown.' : info.isRated ? 'Rated.' : 'Unrated.';
  return rating + (info.allowSpectators ? ' Spectators allowed.' : ' Spectators not allowed.');
}

type InviteRoom = Pick<InviteInfo, 'id' | 'inviteCode' | 'boardType' | 'maxPlayers'>;

// Keep room identity stable even when occupancy or spectator access changes.
function matchesRoom(expected: InviteRoom, reply: { id: string } & Partial<InviteRoom>) {
  return (
    reply.id === expected.id &&
    (reply.inviteCode === undefined || reply.inviteCode === expected.inviteCode) &&
    (reply.boardType === undefined || reply.boardType === expected.boardType) &&
    (reply.maxPlayers === undefined || reply.maxPlayers === expected.maxPlayers)
  );
}

// An already-seated join may return just the ID. If the server also
// sends settings or status, check them before opening the board.
function matchesJoin(info: InviteInfo, reply: { id: string } & Partial<InviteInfo>) {
  return (
    matchesRoom(info, reply) &&
    (reply.isRated === undefined || reply.isRated === info.isRated) &&
    (reply.allowSpectators === undefined || reply.allowSpectators === info.allowSpectators) &&
    (reply.status === undefined || reply.status === 'waiting' || reply.status === 'active')
  );
}

export default function JoinByInvitePage() {
  const { inviteCode } = useParams<{ inviteCode: string }>();
  return <Invitation key={inviteCode} inviteCode={inviteCode} />;
}

function Invitation({ inviteCode }: { inviteCode: string | undefined }) {
  const { user } = useAuth();
  const userId = user?.id;
  const [attempt, setAttempt] = useState(0);
  // The link owns the room identity. Only the current viewer owns the
  // seat terms they accepted, which we compare against a fresh lookup.
  const expectedRoom = useRef<InviteRoom | null>(null);
  const focusFor = useRef<string | null>(null);
  const location = useLocation();
  const navigate = useNavigate();
  const marked = location.state?.confirmInvitation === true;

  // A storage event can briefly sign a tab out while the new profile loads.
  // Don't send that tab through login and automatically seat a different account.
  // Keep the settings the viewer actually accepted across a failed lookup.
  const [joinAs, setJoinAs] = useState<{ userId: string | undefined; terms?: SeatTerms } | null>(
    marked ? null : { userId }
  );
  const needsConfirmation = !joinAs || joinAs.userId !== userId;
  useLayoutEffect(() => {
    if (needsConfirmation) setJoinAs(null);
    // The account can change while this page is unmounted. Mark the first
    // signed-in visit so Back and reload ask before taking a new seat.
    // Store only the flag, never an account or credential.
    if (userId && !marked) {
      const { pathname, search, hash } = location;
      navigate(
        { pathname, search, hash },
        {
          replace: true,
          state: { ...location.state, confirmInvitation: true },
        }
      );
    }
  }, [needsConfirmation, location, marked, navigate, userId]);

  if (
    needsConfirmation &&
    !userId &&
    inviteCode &&
    InviteCodeSchema.safeParse(inviteCode).success
  ) {
    // A delayed profile or a login reload can redirect without a form submission.
    // Keep the invitation mounted and omit the navigation bar’s return link too.
    return (
      <main id="main-content" className="mx-auto max-w-md p-6 text-ink">
        <h1 className="text-3xl font-extrabold">Check your account</h1>
        <p role="status" className="my-4 text-soft">
          You can choose whether to join once your account loads. If you’re signed out, sign in and
          return to this invitation.
        </p>
        <ButtonLink to="/login" variant="secondary">
          Sign in separately
        </ButtonLink>
      </main>
    );
  }

  // Replace the old error, room details and Spectate action on the first
  // render for a new invitation or viewer, before request effects run.
  return (
    <InviteAttempt
      key={JSON.stringify([userId, needsConfirmation, attempt])}
      needsConfirmation={needsConfirmation}
      confirmJoin={({ isRated, allowSpectators, playerCount }) => {
        setJoinAs({ userId, terms: { isRated, allowSpectators, playerCount } });
        setAttempt(attempt + 1);
      }}
      confirmedTerms={needsConfirmation ? undefined : joinAs.terms}
      username={user?.username}
      expectedRoom={expectedRoom}
      focusFor={focusFor}
      onRetry={(info) => {
        if (!needsConfirmation && !joinAs.terms && info) {
          const { isRated, allowSpectators } = info;
          setJoinAs(isRated === undefined ? null : { userId, terms: { isRated, allowSpectators } });
        }
        setAttempt(attempt + 1);
      }}
      inviteCode={inviteCode}
      userId={userId}
    />
  );
}

function InviteAttempt({
  expectedRoom,
  focusFor,
  needsConfirmation,
  confirmJoin,
  confirmedTerms,
  username,
  inviteCode,
  userId,
  onRetry,
}: {
  expectedRoom: RefObject<InviteRoom | null>;
  focusFor: RefObject<string | null>;
  needsConfirmation: boolean;
  confirmJoin: (terms: SeatTerms) => void;
  confirmedTerms: SeatTerms | undefined;
  username: string | undefined;
  onRetry: (info: InviteInfo | null) => void;
  inviteCode: string | undefined;
  userId: string | undefined;
}) {
  const navigate = useNavigate();
  // An equivalent path (e.g. a trailing slash) changes navigate's identity.
  // Use the current router without restarting a possibly committed join.
  const redirect = useEffectEvent((to: string, state?: { from: string }) =>
    navigate(to, { replace: true, state })
  );
  const retryId = useId();
  const [seatsChanged, setSeatsChanged] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [gameInfo, setGameInfo] = useState<InviteInfo | null>(null);
  const [retry, setRetry] = useState<'join' | 'check' | null>(null);
  const [seatChecks, setSeatChecks] = useState(0);
  const [isJoining, setIsJoining] = useState(false);
  useEffect(() => {
    if (!inviteCode || !InviteCodeSchema.safeParse(inviteCode).success) {
      setError('Invalid invitation link.');
      return;
    }
    if (!userId) {
      redirect('/login', { from: '/join/' + inviteCode });
      return;
    }

    let cancelled = false;
    // The initial read, single submission and any recovery read are sequential.
    // Each needs its own deadline, even if the transport ignores cancellation.
    let cancelRequest: (() => void) | undefined;
    async function bounded<T>(
      send: (signal: AbortSignal) => Promise<T>,
      timeout: number,
      message: string
    ) {
      const controller = new AbortController();
      let timer: ReturnType<typeof setTimeout> | undefined;
      const stopped = new Promise<never>((_, reject) => {
        cancelRequest = () => {
          clearTimeout(timer);
          reject(new Error(message));
          controller.abort();
        };
        timer = setTimeout(cancelRequest, timeout);
      });
      try {
        return await Promise.race([send(controller.signal), stopped]);
      } finally {
        clearTimeout(timer);
        cancelRequest = undefined;
      }
    }

    async function lookup(code: string) {
      const reply = await bounded(
        (signal) => gameApi.getGameByInvite(code, signal, userId),
        INVITE_READ_TIMEOUT_MS,
        seatChecks > 0
          ? 'The seat check timed out. You can check again without requesting another seat.'
          : 'The invitation took too long to load. Check your connection and reopen the link.'
      );
      const parsed = inviteDetails.safeParse(reply);
      if (!parsed.success) {
        throw new Error('Could not verify the invitation. Please reopen the link.');
      }
      return parsed.data;
    }

    function resolveSeat(info: InviteInfo) {
      if (cancelled) return true;
      const { id, boardType, maxPlayers } = info;
      const room = expectedRoom.current;
      if (info.inviteCode !== inviteCode || (room && !matchesRoom(room, info))) {
        throw new Error('The invitation changed. Please reopen the link.');
      }
      expectedRoom.current ??= { id, inviteCode: info.inviteCode, boardType, maxPlayers };
      // A cancelled room can still list the viewer, but has no game to reopen.
      if (info.status === 'cancelled') {
        setError('This game was cancelled.');
        return true;
      }
      setGameInfo(info);
      if (info.players.some((p) => p.id === userId)) {
        redirect('/game/' + info.id);
        return true;
      }
      if (info.status === 'waiting') return false;
      setError(
        info.status === 'active'
          ? 'This game is already in progress.'
          : 'This game is no longer accepting players.'
      );
      return true;
    }

    // A write may have committed even if the automatic read failed. All
    // further checks for this attempt are reads, even when a seat is open.
    async function checkSeat(code: string, failed?: { id: string; error: unknown }) {
      const latest = await lookup(code).catch((error) => {
        if (!cancelled) setRetry('check');
        throw failed ? failed.error : error;
      });
      if (cancelled) return;
      if (failed && latest.id !== failed.id) throw failed.error;
      if (resolveSeat(latest)) return;
      setRetry('check');
      if (failed) throw failed.error;
      throw new Error('Your name isn’t on the player list yet.');
    }

    async function join(code: string) {
      setIsJoining(true);
      // Only the initial lookup can lead to a new join. A failed read may
      // follow a committed seat request, so never restart the flow from there.
      const info = await lookup(code).catch((error) => {
        if (!cancelled) setRetry('join');
        throw error;
      });
      if (resolveSeat(info)) return;
      if (
        confirmedTerms &&
        ((info.isRated !== undefined && info.isRated !== confirmedTerms.isRated) ||
          info.allowSpectators !== confirmedTerms.allowSpectators)
      ) {
        throw new Error(
          'The invitation changed. Check the rating and spectator settings with the host before joining.'
        );
      }
      // playerCount includes reserved AI seats. Only this initial read can
      // offer another attempt, never the recovery after an uncertain write.
      if (info.playerCount === info.maxPlayers) {
        setIsJoining(false);
        setRetry('join');
        setError('This game is full. Try again if a seat opens up.');
        return;
      }
      if (info.isRated === undefined) {
        setIsJoining(false);
        setRetry('join');
        setError('Could not verify whether this game is rated. Please try again.');
        return;
      }
      if (needsConfirmation) {
        setIsJoining(false);
        return;
      }
      // Taking the last seat can start play. Let the viewer decide again
      // before a write, never from a recovery read after a lost reply.
      if (
        confirmedTerms?.playerCount !== undefined &&
        info.playerCount !== confirmedTerms.playerCount
      ) {
        setSeatsChanged(true);
        setIsJoining(false);
        return;
      }
      try {
        const result = await bounded(
          (signal) => gameApi.joinByInvite(code, signal, userId),
          INVITE_JOIN_TIMEOUT_MS,
          'Could not confirm your seat. Check your games in the lobby.'
        );
        if (!cancelled && result && matchesJoin(info, result)) {
          redirect('/game/' + info.id);
        } else if (!cancelled)
          throw new Error('The invitation changed. Check your seat before trying to join again.');
      } catch (error) {
        if (cancelled) return;
        setGameInfo(null);
        return checkSeat(code, { id: info.id, error });
      }
    }
    const request = seatChecks > 0 ? checkSeat(inviteCode) : join(inviteCode);
    void request.catch((err) => {
      if (!cancelled) {
        setIsJoining(false);
        setError(extractErrorMessage(err, 'Failed to join game'));
      }
    });
    return () => {
      cancelled = true;
      cancelRequest?.();
    };
  }, [inviteCode, userId, needsConfirmation, confirmedTerms, expectedRoom, seatChecks]);

  // The focused button disappears while loading, sometimes across a new
  // attempt. Put the answer before the next action in the keyboard path.
  function requestFrom(action: () => void) {
    return (event: React.MouseEvent<HTMLButtonElement>) => {
      focusFor.current = event.currentTarget === document.activeElement ? (userId ?? null) : null;
      action();
    };
  }

  function focusAnswer(node: HTMLParagraphElement | null) {
    if (!node || !focusFor.current) return;
    const sameViewer = focusFor.current === userId;
    focusFor.current = null;
    if (sameViewer && document.activeElement === document.body) node.focus();
  }

  function recheck() {
    setRetry(null);
    setError(null);
    setGameInfo(null);
    setIsJoining(true);
    setSeatChecks((n) => n + 1);
  }
  const checkOnly = retry === 'check';
  const retryLabel = checkOnly ? 'Check my seat' : 'Try again';
  const reviewFirst =
    needsConfirmation || (!confirmedTerms && gameInfo && gameInfo.isRated === undefined);
  const retryDescription = checkOnly
    ? 'Check for your seat without requesting another.'
    : (gameInfo ? seatSettings(gameInfo) + ' ' : '') +
      (reviewFirst
        ? 'We’ll ask before taking a seat.'
        : 'Trying again can take an open seat and start the game.');
  const retryAction = checkOnly ? recheck : () => onRetry(gameInfo);

  const askToJoin =
    !isJoining && !error && gameInfo && (needsConfirmation || seatsChanged)
      ? () => confirmJoin(gameInfo)
      : undefined;
  if (!error && !askToJoin) {
    return (
      <AccountPage
        title={
          seatChecks > 0
            ? 'Checking your seat…'
            : isJoining && !needsConfirmation
              ? 'Joining the game…'
              : 'Opening the invitation…'
        }
      >
        <LoadingSpinner size="lg" />
      </AccountPage>
    );
  }

  const board = BOARD_CHOICES.find(({ value }) => value === gameInfo?.boardType);
  return (
    <AccountPage
      title={
        askToJoin
          ? 'Confirm your seat'
          : checkOnly
            ? 'Seat not confirmed'
            : 'You can’t join this game'
      }
      intro={
        <p ref={focusAnswer} tabIndex={-1} className="break-words">
          {askToJoin ? (
            <>
              {seatsChanged && 'The seat count changed. '}Join this game as{' '}
              {username || 'the current player'}?
            </>
          ) : (
            error
          )}
        </p>
      }
    >
      {gameInfo && (
        <p className="text-soft">
          {board?.name ?? gameInfo.boardType} board, {gameInfo.playerCount} of {gameInfo.maxPlayers}{' '}
          seats taken
          {askToJoin &&
            gameInfo.playerCount + 1 === gameInfo.maxPlayers &&
            '. Joining can start the game.'}
        </p>
      )}
      {askToJoin && gameInfo && <p>{seatSettings(gameInfo)}</p>}
      {retry && <p id={retryId}>{retryDescription}</p>}
      <div className="flex flex-wrap gap-3">
        {(askToJoin || retry) && (
          <Button
            type="button"
            aria-describedby={retry ? retryId : undefined}
            onClick={requestFrom(askToJoin ?? retryAction)}
          >
            {askToJoin ? 'Join this game' : retryLabel}
          </Button>
        )}
        <ButtonLink to="/lobby" variant={askToJoin || retry ? 'secondary' : 'primary'}>
          Go to the lobby
        </ButtonLink>
        {gameInfo?.allowSpectators && gameInfo.status === 'active' && (
          <Button
            type="button"
            variant="secondary"
            onClick={() => navigate(`/spectate/${gameInfo.id}`)}
          >
            Watch this game
          </Button>
        )}
      </div>
    </AccountPage>
  );
}
