import { InviteCodeSchema } from '../../shared/validation/schemas';
import { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { gameApi } from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import LoadingSpinner from '../components/LoadingSpinner';
import { Button } from '../components/ui/Button';
import { extractErrorMessage } from '../utils/errorReporting';

export default function JoinByInvitePage() {
  const { inviteCode } = useParams<{ inviteCode: string }>();
  const { user } = useAuth();
  const userId = user?.id;

  // Replace the old error, room details and Spectate action on the first
  // render for a new invitation or viewer, before request effects run.
  return (
    <InviteAttempt
      key={JSON.stringify([inviteCode, userId])}
      inviteCode={inviteCode}
      userId={userId}
    />
  );
}

function InviteAttempt({
  inviteCode,
  userId,
}: {
  inviteCode: string | undefined;
  userId: string | undefined;
}) {
  const navigate = useNavigate();
  const [error, setError] = useState<string | null>(null);
  type InviteInfo = Awaited<ReturnType<typeof gameApi.getGameByInvite>>;
  const [gameInfo, setGameInfo] = useState<InviteInfo | null>(null);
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
      const info = await gameApi.getGameByInvite(code);
      if (resolveSeat(info)) return;
      try {
        const result = await gameApi.joinByInvite(code);
        if (!cancelled && result.id === info.id) {
          navigate('/game/' + info.id, { replace: true });
        } else if (!cancelled) throw new Error('The invitation changed. Please reopen the link.');
      } catch (error) {
        if (cancelled) return;
        // A different tab may have taken this seat, or the server may have
        // committed the join before losing its reply. Never post a second time.
        const latest = await gameApi.getGameByInvite(code).catch(() => null);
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
