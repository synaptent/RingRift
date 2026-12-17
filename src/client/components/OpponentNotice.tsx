import React from 'react';
import type { AIFallbackMeta } from '../../shared/types/websocket';
import { describeAiFallback } from '../../shared/utils/aiFallbackText';
import { StatusBanner } from './ui/StatusBanner';

interface Props {
  fallback: AIFallbackMeta;
  userId: string | undefined;
  respond: (offerId: string, action: 'retry' | 'local') => void;
}

export function OpponentNotice({ fallback, userId, respond }: Props) {
  const { offerId, hostId, aiTier, reason } = fallback;
  if (!offerId) {
    return (
      <StatusBanner variant="warning" title="Weaker AI opponent" className="mb-4">
        {describeAiFallback(aiTier, reason)}
      </StatusBanner>
    );
  }
  return (
    <StatusBanner variant="warning" title="AI turn paused" className="mb-4">
      <p>Level {aiTier} is unavailable. No substitute move has been played.</p>
      {hostId && userId === hostId ? (
        <div className="mt-3 flex flex-wrap gap-3">
          <button
            type="button"
            className="rounded bg-amber-100 px-3 py-2 font-medium text-slate-900"
            onClick={() => respond(offerId, 'retry')}
          >
            Retry level {aiTier}
          </button>
          {fallback.retryOnly ? (
            <p>Calibration requires the selected level.</p>
          ) : (
            <button
              type="button"
              className="rounded border border-current px-3 py-2"
              onClick={() => respond(offerId, 'local')}
            >
              Switch to weaker local AI for this game
            </button>
          )}
        </div>
      ) : (
        <p>Waiting for the host to choose an opponent.</p>
      )}
    </StatusBanner>
  );
}
