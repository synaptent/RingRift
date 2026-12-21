import React from 'react';
import { OpponentNotice } from '../../../src/client/components/OpponentNotice';
import { act, render, renderHook, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useSandboxAIServiceStatus } from '../../../src/client/hooks/useSandboxAIServiceStatus';
import { AIServiceStatusBanner } from '../../../src/client/components/AIServiceStatusBanner';
import {
  describeSandboxAiFallback,
  recordSandboxAiDiagnostics,
  type SandboxAiDiagnosticEntry,
} from '../../../src/client/sandbox/sandboxAiDiagnostics';

function entry(overrides: Partial<SandboxAiDiagnosticEntry>): SandboxAiDiagnosticEntry {
  return {
    timestamp: Date.now(),
    gameId: 'g1',
    boardType: 'hex8',
    numPlayers: 2,
    playerNumber: 2,
    requestedDifficulty: 8,
    source: 'service',
    ...overrides,
  };
}

describe('AI engine downgrade warning', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    delete window.__RINGRIFT_SANDBOX_AI_META__;
  });
  afterEach(() => jest.useRealTimers());

  describe('hosted fallback notice', () => {
    const offer = { playerNumber: 2, aiTier: 7, reason: 'timeout', offerId: 'one', hostId: 'host' };

    it('distinguishes same-level players when the next seat pauses', () => {
      const respond = jest.fn();
      const view = render(<OpponentNotice fallback={offer} userId="host" respond={respond} />);
      expect(screen.getByText(/level 7.*player 2/i)).toBeInTheDocument();
      expect(screen.getByText(/no substitute move/i)).toBeInTheDocument();
      view.rerender(
        <OpponentNotice
          fallback={{ ...offer, playerNumber: 4, offerId: 'two' }}
          userId="host"
          respond={respond}
          status="idle"
        />
      );
      expect(screen.queryByText(/player 2/i)).toBeNull();
      expect(screen.getByText(/level 7.*player 4/i)).toBeInTheDocument();
      expect(screen.getByText(/no substitute move/i)).toBeInTheDocument();
      expect(respond).not.toHaveBeenCalled();
    });

    it.each(['sending', 'failed'] as const)(
      'does not promise that no substitute played while %s',
      (status) => {
        const respond = jest.fn();
        render(<OpponentNotice fallback={offer} userId="host" respond={respond} status={status} />);
        expect(screen.queryByText(/no substitute move/i)).toBeNull();
        expect(screen.getByText(/level 7.*player 2/i)).toBeInTheDocument();
        expect(
          screen.getByText(status === 'sending' ? /sending your choice/i : /could not confirm/i)
        ).toBeInTheDocument();
        const actions = screen.getAllByRole('button');
        expect(actions).toHaveLength(2);
        for (const action of actions) {
          if (status === 'sending') expect(action).toBeDisabled();
          else expect(action).toBeEnabled();
        }
        expect(respond).not.toHaveBeenCalled();
      }
    );

    it('shows spectators which seat is affected without offering an action', () => {
      const respond = jest.fn();
      const view = render(<OpponentNotice fallback={offer} userId="spectator" respond={respond} />);
      expect(screen.getByText(/level 7.*player 2/i)).toBeInTheDocument();
      expect(screen.getByText(/waiting for the host/i)).toBeInTheDocument();
      expect(screen.queryByRole('button')).toBeNull();
      view.rerender(
        <OpponentNotice
          fallback={{ playerNumber: 4, aiTier: 7, reason: 'timeout' }}
          userId="host"
          respond={respond}
        />
      );
      expect(screen.getByText(/player 4/i)).toBeInTheDocument();
      expect(screen.getByText(/level 7 AI is playing/i)).toBeInTheDocument();
      expect(screen.queryByRole('button')).toBeNull();
    });
  });

  it('only offers the host a retry in calibration games', () => {
    const offer = { playerNumber: 2, aiTier: 10, reason: 'timeout', offerId: 'o', hostId: 'h' };
    const respond = jest.fn();
    const { rerender } = render(
      <OpponentNotice fallback={{ ...offer, retryOnly: true }} userId="h" respond={respond} />
    );
    expect(screen.getByRole('button', { name: 'Retry level 10' })).toBeInTheDocument();
    expect(screen.queryByText(/Switch to weaker/)).toBeNull();
    rerender(<OpponentNotice fallback={offer} userId="h" respond={respond} />);
    expect(screen.getByText(/Switch to weaker/)).toBeInTheDocument();
    rerender(<OpponentNotice fallback={offer} userId="spectator" respond={respond} />);
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('describes a service-side downgrade and ignores normal service moves', () => {
    expect(
      describeSandboxAiFallback(entry({ fallbackReason: 'requested_neural_net_unavailable' }))
    ).toMatch(/level 8 AI is playing without its full engine/);
    expect(describeSandboxAiFallback(entry({ fallbackReason: null }))).toBeNull();
  });

  it('switches to degraded when the service reports a fallback reason', () => {
    const { result } = renderHook(() => useSandboxAIServiceStatus());

    act(() => {
      recordSandboxAiDiagnostics(entry({ fallbackReason: 'requested_neural_net_unavailable' }));
      jest.advanceTimersByTime(600);
    });

    expect(result.current.state.status).toBe('degraded');
    expect(result.current.state.message).toMatch(/neural network could not be loaded/);
  });

  it('stays connected for a normal service move', () => {
    const { result } = renderHook(() => useSandboxAIServiceStatus());

    act(() => {
      recordSandboxAiDiagnostics(entry({ fallbackReason: null }));
      jest.advanceTimersByTime(600);
    });

    expect(result.current.state.status).toBe('connected');
    expect(result.current.state.message).toBeNull();
  });

  it("clears the previous game's warning when a new game starts", () => {
    const { result } = renderHook(() => useSandboxAIServiceStatus());

    act(() => {
      recordSandboxAiDiagnostics(entry({ source: 'unavailable', error: 'service_unavailable' }));
      jest.advanceTimersByTime(600);
    });
    expect(result.current.state.status).toBe('fallback');
    expect(result.current.state.message).toMatch(/AI service unavailable/);

    act(() => {
      result.current.actions.resetForNewGame();
    });
    expect(result.current.state.message).toBeNull();
    expect(result.current.state.status).not.toBe('fallback');
  });

  it('renders a "Weaker AI opponent" banner for the degraded state', () => {
    render(
      <AIServiceStatusBanner
        status="degraded"
        message="The level 8 AI is playing without its full engine."
        isServiceConfigured
        onRetry={async () => true}
        onDismiss={() => undefined}
      />
    );
    expect(screen.getByText('Weaker AI opponent')).toBeInTheDocument();
    expect(screen.queryByText('Retry')).not.toBeInTheDocument();
  });
});
