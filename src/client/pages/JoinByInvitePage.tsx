import { z } from 'zod';
import { InviteCodeSchema } from '../../shared/validation/schemas';
import { useEffect, useLayoutEffect, useState } from 'react';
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
    status: z.string().min(1),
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
      .max(4),
  })
  .refine(
    ({ players, playerCount, maxPlayers }) =>
      players.length <= playerCount && playerCount <= maxPlayers
  );
type InviteInfo = z.infer<typeof inviteDetails>;

export default function JoinByInvitePage() {
  const { inviteCode } = useParams<{ inviteCode: string }>();
  return <Invitation key={inviteCode} inviteCode={inviteCode} />;
}

function signedOutOfStorage(): boolean {
  try {
    return !localStorage.getItem('token');
  } catch {
    return false;
  }
}

function Invitation({ inviteCode }: { inviteCode: string | undefined }) {
  const { user } = useAuth();
  const userId = user?.id;
  const [attempt, setAttempt] = useState(0);
  const location = useLocation();
  const navigate = useNavigate();
  const marked = location.state?.confirmInvitation === true;

  // A storage event can briefly sign a tab out while the new profile loads.
  // Don't send that tab through login and automatically seat a different account.
  const [joinAs, setJoinAs] = useState<string | null | undefined>(marked ? null : userId);
  const changed = joinAs !== userId;
  useLayoutEffect(() => {
    if (!changed) return;
    setJoinAs(null);
    // Back or reload must still ask after a switch. Remember the decision on
    // this history entry without putting an account or credential in it.
    if (!marked) {
      const { pathname, search, hash } = location;
      navigate(
        { pathname, search, hash },
        {
          replace: true,
          state: { ...location.state, confirmInvitation: true },
        }
      );
    }
  }, [changed, location, marked, navigate]);

  if (changed && !userId && inviteCode && InviteCodeSchema.safeParse(inviteCode).success) {
    // A pending profile can complete a login redirect without a form submission.
    // Keep the invitation mounted and omit the navigation bar's return link too.
    if (!signedOutOfStorage()) {
      return (
        <main id="main-content" className="mx-auto max-w-md p-6 text-ink">
          <h1 className="text-3xl font-extrabold">Your sign-in changed</h1>
          <p role="status" className="my-4 text-soft">
            You can choose whether to join once your account loads. If it doesn’t load, sign in
            again and reopen the invitation.
          </p>
          <ButtonLink to="/login" variant="secondary">
            Sign in separately
          </ButtonLink>
        </main>
      );
    }
    return (
      <AccountPage title="Your sign-in changed" intro="Sign in to continue with this invitation.">
        <ButtonLink to="/login" state={{ from: '/join/' + inviteCode }}>
          Sign in to join
        </ButtonLink>
      </AccountPage>
    );
  }

  // Replace the old error, room details and Spectate action on the first
  // render for a new invitation or viewer, before request effects run.
  return (
    <InviteAttempt
      key={JSON.stringify([userId, changed, attempt])}
      confirmJoin={changed ? () => setJoinAs(userId) : undefined}
      username={user?.username}
      onRetry={() => setAttempt(attempt + 1)}
      inviteCode={inviteCode}
      userId={userId}
    />
  );
}

function InviteAttempt({
  confirmJoin,
  username,
  inviteCode,
  userId,
  onRetry,
}: {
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
      if (info.inviteCode !== inviteCode) {
        throw new Error('The invitation changed. Please reopen the link.');
      }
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
        if (!cancelled && result?.id === info.id) {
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
  }, [inviteCode, userId, navigate, needsConfirmation]);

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
      title={askToJoin ? 'Your sign-in changed' : 'You can’t join this game'}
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
