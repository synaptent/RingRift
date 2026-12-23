import { z } from 'zod';
import { InviteCodeSchema } from '../../shared/validation/schemas';
import { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { gameApi } from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import LoadingSpinner from '../components/LoadingSpinner';
import { Button } from '../components/ui/Button';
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
  const { user } = useAuth();
  const userId = user?.id;
  const [attempt, setAttempt] = useState(0);

  // Replace the old error, room details and Spectate action on the first
  // render for a new invitation or viewer, before request effects run.
  return (
    <InviteAttempt
      key={JSON.stringify([inviteCode, userId, attempt])}
      onRetry={() => setAttempt(attempt + 1)}
      inviteCode={inviteCode}
      userId={userId}
    />
  );
}

function InviteAttempt({
  inviteCode,
  userId,
  onRetry,
}: {
  onRetry: () => void;
  inviteCode: string | undefined;
  userId: string | undefined;
}) {
  const navigate = useNavigate();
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
        (signal) => gameApi.getGameByInvite(code, signal),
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
      try {
        const result = await bounded(
          (signal) => gameApi.joinByInvite(code, signal),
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
  }, [inviteCode, userId, navigate]);

  if (isJoining && !error) {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center gap-4">
        <LoadingSpinner size="lg" />
        <p className="text-slate-300 text-lg">Joining game...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center px-4">
        <div className="bg-slate-800/70 rounded-xl border border-slate-700 p-8 max-w-md w-full text-center space-y-4">
          <div className="text-5xl">
            {error.includes('full') ? '🚫' : error.includes('progress') ? '🎮' : '⚠️'}
          </div>
          <h2 className="text-xl font-semibold text-white">Cannot Join Game</h2>
          <p className="text-slate-300">{error}</p>
          {gameInfo && (
            <div className="text-sm text-slate-400 space-y-1">
              <p>
                Board: {gameInfo.boardType} | Players: {gameInfo.playerCount}/{gameInfo.maxPlayers}
              </p>
            </div>
          )}
          <div className="flex gap-3 justify-center pt-2">
            {canRetry && (
              <Button type="button" onClick={onRetry}>
                Try again
              </Button>
            )}
            <Button type="button" onClick={() => navigate('/lobby')}>
              Go to Lobby
            </Button>
            {gameInfo?.allowSpectators && gameInfo.status === 'active' && (
              <Button
                type="button"
                variant="secondary"
                onClick={() => navigate(`/spectate/${gameInfo.id}`)}
              >
                Spectate
              </Button>
            )}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex items-center justify-center">
      <LoadingSpinner size="lg" />
    </div>
  );
}
