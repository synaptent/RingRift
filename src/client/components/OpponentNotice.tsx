import React from 'react';
import type { AIFallbackStatus } from '../contexts/GameContext';
import type { AIFallbackMeta } from '../../shared/types/websocket';
import { describeAiFallback } from '../../shared/utils/aiFallbackText';
import { Button } from './ui/Button';
import { StatusBanner } from './ui/StatusBanner';

interface Props {
  fallback: AIFallbackMeta;
  /** Who the notice is about, as the page names them. */
  name: string;
  status?: AIFallbackStatus;
  hostName?: string | undefined;
  userId: string | undefined;
  respond: (offerId: string, action: 'retry' | 'local') => void;
}

export function OpponentNotice({ fallback, name, hostName, userId, respond, status }: Props) {
  const { offerId, hostId, aiTier, reason } = fallback;
  if (!offerId) {
    return (
      <StatusBanner variant="warning" title={`${name} is weaker than usual`}>
        {describeAiFallback(aiTier, reason)}
      </StatusBanner>
    );
  }
  return (
    <StatusBanner variant="warning" title={`${name} can't move yet`}>
      <p>
        The level {aiTier} computer is not answering.
        {(!status || status === 'idle') && ' Nothing has been played in its place.'}
      </p>
      {hostId && userId === hostId ? (
        <div className="mt-3 flex flex-wrap gap-3">
          {status === 'sending' && <p className="w-full">Sending your choice…</p>}
          {status === 'failed' && (
            <p className="w-full">
              Your choice may not have gone through. Try again, or reload the page to check the
              game.
            </p>
          )}
          <Button
            size="sm"
            disabled={status === 'sending'}
            onClick={() => respond(offerId, 'retry')}
          >
            Try level {aiTier} again
          </Button>
          {fallback.retryOnly ? (
            <p>This game only counts at the level you chose.</p>
          ) : (
            <Button
              size="sm"
              variant="outline"
              disabled={status === 'sending'}
              onClick={() => respond(offerId, 'local')}
            >
              Play a weaker opponent
            </Button>
          )}
        </div>
      ) : (
        <p>Waiting for {hostName || 'the host'} to choose what to do.</p>
      )}
    </StatusBanner>
  );
}
