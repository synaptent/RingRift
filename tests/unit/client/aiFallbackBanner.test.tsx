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

  describe('mixed AI seat diagnostics', () => {
    const weak = 'requested_neural_net_unavailable';
    function move(playerNumber: number, fallbackReason?: string) {
      return entry({
        numPlayers: 3,
        playerNumber,
        requestedDifficulty: playerNumber + 5,
        fallbackReason: fallbackReason ?? null,
      });
    }
    function poll(...entries: SandboxAiDiagnosticEntry[]) {
      act(() => {
        entries.forEach(recordSandboxAiDiagnostics);
        jest.advanceTimersByTime(500);
      });
    }

    it.each([
      [2, 3],
      [3, 2],
    ])('keeps P%i visible despite a healthy P%i in the same poll', (weakSeat, other) => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      poll(move(other), move(weakSeat, weak));
      expect(result.current.state.status).toBe('degraded');
      expect(result.current.state.message).toContain('neural network');
      poll(move(other));
      expect(result.current.state.status).toBe('degraded');
      expect(result.current.state.message).toContain('neural network');
      poll(move(weakSeat));
      expect(result.current.state).toMatchObject({ status: 'connected', message: null });
    });

    it('reports both weaker seats, then clears only the one that recovers', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      poll(move(2, weak));
      poll(move(3, 'configured_model_not_active'));
      expect(result.current.state.message).toMatch(/Player 2.*level 7.*neural network/);
      expect(result.current.state.message).toMatch(/Player 3.*level 8.*configured model/);
      poll(move(2));
      expect(result.current.state.message).toContain('configured model');
      expect(result.current.state.message).not.toContain('neural network');
      poll(move(3));
      expect(result.current.state.status).toBe('connected');
      expect(result.current.state.message).toBeNull();
    });

    it('keeps dismissals per seat and reason until recovery', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      poll(move(2, weak));
      act(() => result.current.actions.dismissMessage());
      poll(move(3));
      poll(move(2, weak));
      expect(result.current.state).toMatchObject({ status: 'degraded', message: null });
      poll(move(3, weak));
      expect(result.current.state.message).toContain('level 8');
      expect(result.current.state.message).not.toContain('level 7');
      act(() => result.current.actions.dismissMessage());
      poll(move(2, 'timeout'));
      expect(result.current.state.message).toContain('too long');
      expect(result.current.state.message).not.toContain('level 8');
      act(() => result.current.actions.dismissMessage());
      poll(move(2));
      poll(move(2, 'timeout'));
      expect(result.current.state.message).toContain('too long');
    });

    it('distinguishes a successful health check from the affected seat recovering', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      poll(move(2, weak));
      poll(entry({ numPlayers: 3, playerNumber: 3, source: 'unavailable' }));
      expect(result.current.state.status).toBe('fallback');
      act(() => result.current.actions.recordSuccess());
      expect(result.current.state.status).toBe('degraded');
      expect(result.current.state.message).toContain('neural network');
      expect(result.current.state.failureCount).toBe(0);
    });

    it('resets active and dismissed downgrades between games', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      poll(move(2, weak));
      act(() => result.current.actions.dismissMessage());
      poll(move(3, 'timeout'));
      act(() => result.current.actions.resetForNewGame());
      poll(move(3));
      expect(result.current.state).toMatchObject({ status: 'connected', message: null });
      poll(move(2, weak));
      expect(result.current.state.message).toContain('neural network');
    });

    it('does not let a local decision hide an unrelated outage', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      poll({ ...move(3), source: 'unavailable' });
      poll({ ...move(2), source: 'local' });
      expect(result.current.state).toMatchObject({ status: 'fallback', failureCount: 1 });
      act(() => result.current.actions.recordSuccess());
      expect(result.current.state.message).toMatch(/Player 2: .*local AI/i);
    });

    it('uses the latest service result when local and service moves are reported together', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      poll({ ...move(3), source: 'local' }, { ...move(2, weak), timestamp: Date.now() + 1 });
      expect(result.current.state).toMatchObject({ status: 'degraded', failureCount: 0 });
      expect(result.current.state.message).toContain('neural network');
      poll({ ...move(2), source: 'unavailable' }, { ...move(3), timestamp: Date.now() + 1 });
      expect(result.current.state).toMatchObject({
        status: 'connected',
        failureCount: 0,
        message: null,
      });
    });
  });

  describe('sandbox status lifetime', () => {
    const originalFetch = global.fetch;
    const originalTimeout = Object.getOwnPropertyDescriptor(AbortSignal, 'timeout');

    beforeEach(() => {
      Object.defineProperty(AbortSignal, 'timeout', {
        configurable: true,
        value: () => new AbortController().signal,
      });
    });

    afterEach(() => {
      global.fetch = originalFetch;
      if (originalTimeout) Object.defineProperty(AbortSignal, 'timeout', originalTimeout);
      else Reflect.deleteProperty(AbortSignal, 'timeout');
    });

    function pendingHealth() {
      let finish!: (result: { ok: boolean }) => void;
      let fail!: (error: Error) => void;
      const pending = new Promise<{ ok: boolean }>((resolve, reject) => {
        finish = resolve;
        fail = reject;
      });
      global.fetch = jest.fn().mockReturnValue(pending);
      return { finish, fail };
    }

    it.each(['rejected', 'offline'] as const)(
      'does not warn about a previous %s retry',
      async (kind) => {
        const { result } = renderHook(useSandboxAIServiceStatus);
        const { finish, fail } = pendingHealth();
        const retry = result.current.actions.retryConnection();
        expect(global.fetch).toHaveBeenCalledTimes(1);
        act(() => result.current.actions.resetForNewGame());
        await act(async () => {
          if (kind === 'rejected') fail(new Error('old service failure'));
          else finish({ ok: false });
          expect(await retry).toBe(false);
        });
        expect(result.current.state).toMatchObject({
          status: 'unknown',
          message: null,
          failureCount: 0,
          lastFailureAt: null,
        });
      }
    );

    it('keeps a downgrade visible after a previous game health check succeeds', async () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      const { finish } = pendingHealth();
      const retry = result.current.actions.retryConnection();
      act(() => result.current.actions.resetForNewGame());
      act(() => {
        recordSandboxAiDiagnostics(
          entry({ gameId: 'new', fallbackReason: 'requested_neural_net_unavailable' })
        );
        jest.advanceTimersByTime(500);
      });
      const before = result.current.state;
      expect(before.status).toBe('degraded');
      let accepted = true;
      await act(async () => {
        finish({ ok: true });
        accepted = await retry;
      });
      expect(result.current.state).toEqual(before);
      expect(accepted).toBe(false);
    });

    it('keeps newer move evidence ahead of an older health result', async () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      const { finish } = pendingHealth();
      const retry = result.current.actions.retryConnection();
      act(() => {
        recordSandboxAiDiagnostics(entry({ fallbackReason: 'requested_neural_net_unavailable' }));
        jest.advanceTimersByTime(500);
      });
      await act(async () => {
        finish({ ok: true });
        await retry;
      });
      expect(result.current.state.status).toBe('degraded');
    });

    it('ignores a late diagnostic dated before the game reset', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      const old = entry({ source: 'unavailable' });
      act(() => jest.advanceTimersByTime(10));
      act(() => result.current.actions.resetForNewGame());
      act(() => {
        recordSandboxAiDiagnostics(old);
        jest.advanceTimersByTime(500);
      });
      expect(result.current.state.status).toBe('unknown');
    });

    it('records only the latest overlapping retry in the current game', async () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      const first = pendingHealth();
      const oldRetry = result.current.actions.retryConnection();
      const second = pendingHealth();
      const currentRetry = result.current.actions.retryConnection();
      await act(async () => {
        second.finish({ ok: false });
        expect(await currentRetry).toBe(false);
        first.finish({ ok: true });
        expect(await oldRetry).toBe(false);
      });
      expect(result.current.state.status).toBe('fallback');
      expect(result.current.state.failureCount).toBe(1);
      expect(result.current.state.lastFailureAt).toEqual(expect.any(Number));
    });

    it('keeps a local opponent visible across health checks and other seats until that seat returns', async () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      const report = (playerNumber: number, source: 'local' | 'service') =>
        act(() => {
          recordSandboxAiDiagnostics(entry({ numPlayers: 3, playerNumber, source }));
          jest.advanceTimersByTime(500);
        });
      report(2, 'local');
      const { finish } = pendingHealth();
      const retry = result.current.actions.retryConnection();
      await act(async () => {
        finish({ ok: true });
        expect(await retry).toBe(true);
      });
      expect(result.current.state.status).toBe('degraded');
      report(3, 'service');
      expect(result.current.state.message).toMatch(/Player 2: .*local AI/i);
      act(() => result.current.actions.dismissMessage());
      report(2, 'local');
      expect(result.current.state).toMatchObject({
        status: 'degraded',
        message: null,
        failureCount: 0,
      });
      report(2, 'service');
      expect(result.current.state).toMatchObject({ status: 'connected', message: null });
      report(2, 'local');
      expect(result.current.state.message).toMatch(/Player 2: .*local AI/i);
      act(() => result.current.actions.resetForNewGame());
      report(3, 'service');
      expect(result.current.state).toMatchObject({ status: 'connected', message: null });
    });

    it('keeps a successful retry for the current game', async () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      act(() => result.current.actions.recordFailure());
      const { finish } = pendingHealth();
      const retry = result.current.actions.retryConnection();
      await act(async () => {
        finish({ ok: true });
        expect(await retry).toBe(true);
      });
      expect(result.current.state).toMatchObject({
        status: 'connected',
        message: null,
        failureCount: 0,
      });
    });

    it('resets timestamps and ignores a diagnostic waiting for the next poll', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      act(() => result.current.actions.recordSuccess());
      act(() => result.current.actions.recordFailure());
      recordSandboxAiDiagnostics(entry({ source: 'unavailable' }));
      act(() => result.current.actions.resetForNewGame());
      act(() => jest.advanceTimersByTime(500));
      expect(result.current.state).toMatchObject({
        status: 'unknown',
        message: null,
        failureCount: 0,
        lastFailureAt: null,
        lastSuccessAt: null,
      });
    });

    it('sees a new game event for the same seat in the same millisecond', () => {
      const { result } = renderHook(useSandboxAIServiceStatus);
      act(() => {
        recordSandboxAiDiagnostics(entry({ source: 'unavailable', timestamp: Date.now() + 500 }));
        jest.advanceTimersByTime(500);
      });
      expect(result.current.state.status).toBe('fallback');
      act(() => result.current.actions.resetForNewGame());
      act(() => {
        recordSandboxAiDiagnostics(entry({ gameId: 'new', source: 'service' }));
        jest.advanceTimersByTime(500);
      });
      expect(result.current.state.status).toBe('connected');
    });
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
