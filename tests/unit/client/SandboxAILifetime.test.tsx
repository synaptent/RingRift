/** @jest-environment jsdom */
import { renderHook, waitFor } from '@testing-library/react';
import { useSandboxAILoop } from '../../../src/client/hooks/useSandboxAILoop';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';

let mockGame: ClientSandboxEngine;
const mockProgress = jest.fn();
jest.mock('../../../src/client/contexts/SandboxContext', () => ({
  useSandbox: () => ({
    sandboxEngine: mockGame,
    setSandboxLastProgressAt: mockProgress,
    setSandboxStallWarning: jest.fn(),
    setSandboxStateVersion: jest.fn(),
  }),
}));

function game() {
  const engine = new ClientSandboxEngine({
    config: {
      boardType: 'hex8',
      numPlayers: 2,
      playerKinds: ['ai', 'human'],
      aiDifficulties: [9, 1],
    },
    interactionHandler: { requestChoice: jest.fn() },
  });
  engine.configureOpponents(false);
  return engine;
}
const mountLoop = () =>
  renderHook(() =>
    useSandboxAILoop({
      setSelected: jest.fn(),
      setValidTargets: jest.fn(),
    })
  );

describe('sandbox AI ownership', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    mockGame = game();
    mockProgress.mockClear();
    jest.spyOn(window, 'confirm').mockReturnValue(true);
  });
  afterEach(() => {
    global.fetch = originalFetch;

    jest.restoreAllMocks();
  });

  it.each(['unmount', 'replace'])(
    'releases a pending turn on %s and ignores a late failure',
    async (how) => {
      const engine = mockGame;
      let release!: (value: Response) => void;
      const response = new Promise<Response>((resolve) => {
        release = resolve;
      });
      const fetchMove = jest.fn((_url: RequestInfo | URL, _init?: RequestInit) => response);
      global.fetch = fetchMove;
      const host = mountLoop();
      const turn = host.result.current.runSandboxAiTurnLoop();
      await waitFor(() => expect(fetchMove).toHaveBeenCalledTimes(1));
      const signal = fetchMove.mock.calls[0][1]?.signal;
      expect(signal?.aborted).toBe(false);
      if (how === 'unmount') host.unmount();
      else {
        mockGame = game();
        host.rerender();
      }
      release({ ok: false } as Response);
      await turn;
      expect(signal?.aborted).toBe(true);
      expect(window.confirm).not.toHaveBeenCalled();
      expect(engine.getGameState().moveHistory).toHaveLength(0);
      expect(mockProgress).not.toHaveBeenCalled();
      if (how === 'replace') host.unmount();
    }
  );

  it('a superseded loop cannot block a new board or continue after its delay', async () => {
    const first = mockGame;
    const firstCall = jest.spyOn(first, 'maybeRunAITurn').mockResolvedValue();
    const host = mountLoop();
    const pending = host.result.current.runSandboxAiTurnLoop();
    await waitFor(() => expect(firstCall).toHaveBeenCalledTimes(1));
    mockGame = game();
    const secondCall = jest.spyOn(mockGame, 'maybeRunAITurn').mockResolvedValue();
    host.rerender();
    const second = host.result.current.runSandboxAiTurnLoop();
    await waitFor(() => expect(secondCall).toHaveBeenCalledTimes(1));
    host.unmount();
    // Bound the old implementation as well.
    jest.spyOn(first, 'getGameState').mockImplementation(() => {
      throw new Error('retired engine read');
    });
    const results = await Promise.allSettled([pending, second]);
    expect(secondCall).toHaveBeenCalledTimes(1);
    expect(firstCall).toHaveBeenCalledTimes(1);
    expect(results.map((r) => r.status)).toEqual(['fulfilled', 'fulfilled']);
  });

  it.each([{ fallbackUsed: true }, { difficulty: 2 }])(
    'dismisses a paused downgrade on navigation and retries on return (%j)',
    async (fault) => {
      const engine = mockGame;
      const move = engine.getValidMoves(1)[0];
      const original = Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, 'showModal');
      Object.defineProperty(HTMLDialogElement.prototype, 'showModal', {
        configurable: true,
        value() {
          this.setAttribute('open', '');
        },
      });
      const fetchMove = jest.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ move, ...fault }),
      });
      global.fetch = fetchMove;
      try {
        const host = mountLoop();
        const pending = host.result.current.runSandboxAiTurnLoop();
        await waitFor(() => expect(document.querySelector('dialog[open]')).not.toBeNull());
        host.unmount();
        await pending;
        expect(document.querySelector('dialog')).toBeNull();
        expect(engine.getGameState().players[0].aiProfile?.mode).toBe('service');
        expect(engine.getGameState().moveHistory).toHaveLength(0);
        expect(fetchMove).toHaveBeenCalledTimes(1);
        const returning = mountLoop();
        const retry = returning.result.current.runSandboxAiTurnLoop();
        await waitFor(() => expect(fetchMove).toHaveBeenCalledTimes(2));
        expect(fetchMove.mock.calls[1][1].signal.aborted).toBe(false);
        returning.unmount();
        await retry;
        expect(document.querySelector('dialog')).toBeNull();
      } finally {
        if (original) Object.defineProperty(HTMLDialogElement.prototype, 'showModal', original);
        else Reflect.deleteProperty(HTMLDialogElement.prototype, 'showModal');
      }
    }
  );
});
