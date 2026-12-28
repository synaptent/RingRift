import { z } from 'zod';
import { InviteCodeSchema } from '../../shared/validation/schemas';
import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react';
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
type InviteRoom = Pick<InviteInfo, 'id' | 'inviteCode' | 'boardType' | 'maxPlayers'>;

// An already-seated join can return just the ID. A full reply must agree
// with the preview on every room field it supplies.
function matchesRoom(expected: InviteRoom, reply: { id: string } & Partial<InviteRoom>) {
  return (
    reply.id === expected.id &&
    (reply.inviteCode === undefined || reply.inviteCode === expected.inviteCode) &&
    (reply.boardType === undefined || reply.boardType === expected.boardType) &&
    (reply.maxPlayers === undefined || reply.maxPlayers === expected.maxPlayers)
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
  // The link owns the room across retries and confirmations. Never carry
  // players, occupancy or spectator permissions across attempts.
  const expectedRoom = useRef<InviteRoom | null>(null);
  const location = useLocation();
  const navigate = useNavigate();
  const marked = location.state?.confirmInvitation === true;

  // A storage event can briefly sign a tab out while the new profile loads.
  // Don't send that tab through login and automatically seat a different account.
  const [joinAs, setJoinAs] = useState<string | null | undefined>(marked ? null : userId);
  const needsConfirmation = joinAs !== userId;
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
      confirmJoin={needsConfirmation ? () => setJoinAs(userId) : undefined}
      username={user?.username}
      expectedRoom={expectedRoom}
      onRetry={() => setAttempt(attempt + 1)}
      inviteCode={inviteCode}
      userId={userId}
    />
  );
}

function InviteAttempt({
  expectedRoom,
  confirmJoin,
  username,
  inviteCode,
  userId,
  onRetry,
}: {
  expectedRoom: RefObject<InviteRoom | null>;
  confirmJoin: (() => void) | undefined;
  username: string | undefined;
  onRetry: () => void;
  inviteCode: string | undefined;
  userId: string | undefined;
}) {
  const navigate = useNavigate();
  const needsConfirmation = !!confirmJoin;
  const [error, setError] = useState<string | null>(null);
  const [gameInfo, setGameInfo] = useState<InviteInfo | null>(null);
  const [canRetry, setCanRetry] = useState(false);
  const [isJoining, setIsJoining] = useState(false);
  useEffect(() => {
    if (!inviteCode || !InviteCodeSchema.safeParse(inviteCode).success) {
      setError('Invalid invitation link.');
      return;
    }
    if (!userId) {
      navigate('/login', { replace: true, state: { from: '/join/' + inviteCode } });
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
        'The invitation took too long to load. Check your connection and reopen the link.'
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
      setGameInfo(info);
      if (info.players.some((p) => p.id === userId)) {
        navigate('/game/' + info.id, { replace: true });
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

    async function join(code: string) {
      setIsJoining(true);
      // Only the initial lookup can be retried. A failed recovery read may
      // follow a committed seat request, so never restart the flow from there.
      const info = await lookup(code).catch((error) => {
        if (!cancelled) setCanRetry(true);
        throw error;
      });
      if (resolveSeat(info)) return;
      // playerCount includes reserved AI seats. Only this initial read can
      // offer another attempt, never the recovery after an uncertain write.
      if (info.playerCount === info.maxPlayers) {
        setIsJoining(false);
        setCanRetry(true);
        setError('This game is full. Try again if a seat opens up.');
        return;
      }
      if (needsConfirmation) {
        setIsJoining(false);
        return;
      }
      try {
        const result = await bounded(
          (signal) => gameApi.joinByInvite(code, signal, userId),
          INVITE_JOIN_TIMEOUT_MS,
          'Could not confirm your seat. Check your games in the lobby.'
        );
        if (!cancelled && result && matchesRoom(info, result)) {
          navigate('/game/' + info.id, { replace: true });
        } else if (!cancelled) throw new Error('The invitation changed. Please reopen the link.');
      } catch (error) {
        if (cancelled) return;
        // A different tab may have taken this seat, or the server may have
        // committed the join before losing its reply. Never post a second time.
        // Only a verified recovery read can describe the seats after a join.
        setGameInfo(null);
        const latest = await lookup(code).catch(() => null);
        if (latest?.id === info.id && resolveSeat(latest)) return;
        throw error;
      }
    }
    void join(inviteCode).catch((err) => {
      if (!cancelled) {
        setIsJoining(false);
        setError(extractErrorMessage(err, 'Failed to join game'));
      }
    });
    return () => {
      cancelled = true;
      cancelRequest?.();
    };
  }, [inviteCode, userId, navigate, needsConfirmation, expectedRoom]);

  const askToJoin = !isJoining && !error && gameInfo ? confirmJoin : undefined;
  if (!error && !askToJoin) {
    return (
      <AccountPage
        title={isJoining && !needsConfirmation ? 'Joining the game…' : 'Opening the invitation…'}
      >
        <LoadingSpinner size="lg" />
      </AccountPage>
    );
  }

  const board = BOARD_CHOICES.find(({ value }) => value === gameInfo?.boardType);
  return (
    <AccountPage
      title={askToJoin ? 'Confirm your seat' : 'You can’t join this game'}
      intro={
        askToJoin ? (
          <p className="break-words">Join this game as {username || 'the current player'}?</p>
        ) : (
          error
        )
      }
    >
      {gameInfo && (
        <p className="text-soft">
          {board?.name ?? gameInfo.boardType} board, {gameInfo.playerCount} of {gameInfo.maxPlayers}{' '}
          seats taken
        </p>
      )}
      <div className="flex flex-wrap gap-3">
        {(askToJoin || canRetry) && (
          <Button type="button" onClick={askToJoin ?? onRetry}>
            {askToJoin ? 'Join this game' : 'Try again'}
          </Button>
        )}
        <ButtonLink to="/lobby" variant={askToJoin || canRetry ? 'secondary' : 'primary'}>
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
