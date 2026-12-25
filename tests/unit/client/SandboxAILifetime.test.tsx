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
const mountLoop = (whenShown?: (moves: number) => Promise<void>) =>
  renderHook(() =>
    useSandboxAILoop({
      setSelected: jest.fn(),
      setValidTargets: jest.fn(),
      whenShown,
    })
  );

describe('debugger storage', () => {
  const key = 'ringrift_freeze_debug_enabled';
  const previous = Object.getOwnPropertyDescriptor(window, '__FREEZE_DEBUGGER__');
  const denied = () => {
    throw new DOMException('Storage denied', 'SecurityError');
  };

  beforeEach(() => {
    jest.spyOn(console, 'log').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });

  afterEach(() => {
    jest.restoreAllMocks();
    jest.useRealTimers();
    localStorage.removeItem(key);
    localStorage.removeItem('ringrift_freeze_debug_state');
    localStorage.removeItem('ringrift_freeze_debug_history');
    if (previous) Object.defineProperty(window, '__FREEZE_DEBUGGER__', previous);
    else Reflect.deleteProperty(window, '__FREEZE_DEBUGGER__');
  });

  it('loads the sandbox loop and permits a session-only toggle when storage is denied', async () => {
    jest.spyOn(window, 'localStorage', 'get').mockImplementation(denied);
    await jest.isolateModulesAsync(async () => {
      const loop = await import('../../../src/client/hooks/useSandboxAILoop');
      const { FreezeDebugger } = await import('../../../src/client/utils/freezeDebugger');
      expect(loop.useSandboxAILoop).toEqual(expect.any(Function));
      expect(FreezeDebugger.isEnabled()).toBe(false);
      FreezeDebugger.enable();
      expect(FreezeDebugger.isEnabled()).toBe(true);
      FreezeDebugger.disable();
      expect(FreezeDebugger.isEnabled()).toBe(false);
    });
  });

  it('restores an enabled debugger on read-only storage without rewriting the flag', async () => {
    localStorage.setItem(key, 'true');
    const writes = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(denied);
    await jest.isolateModulesAsync(async () => {
      const { FreezeDebugger } = await import('../../../src/client/utils/freezeDebugger');
      expect(FreezeDebugger.isEnabled()).toBe(true);
      expect(writes).not.toHaveBeenCalled();
    });
  });

  async function readDownload(download: () => void) {
    const OriginalURL = globalThis.URL;
    const read = new FileReader();
    const clicked = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    try {
      globalThis.URL = class extends OriginalURL {
        static createObjectURL(blob: Blob) {
          read.readAsText(blob);
          return 'blob:debug';
        }
        static revokeObjectURL() {}
      };
      download();
      expect(clicked).toHaveBeenCalledTimes(1);
      await new Promise<void>((resolve, reject) => {
        read.onload = () => resolve();
        read.onerror = () => reject(read.error);
      });
      return JSON.parse(String(read.result)) as unknown;
    } finally {
      globalThis.URL = OriginalURL;
    }
  }

  it('snapshot persistence keeps the latest turn available for export after a quota error', async () => {
    await jest.isolateModulesAsync(async () => {
      const { FreezeDebugger } = await import('../../../src/client/utils/freezeDebugger');
      FreezeDebugger.enable();
      const state = game().getGameState();
      const snapshot = 'ringrift_freeze_debug_state';
      FreezeDebugger.beforeAITurn(state, 1);
      FreezeDebugger.afterAITurn();
      const older = localStorage.getItem(snapshot);
      expect(older).not.toBeNull();
      jest.spyOn(Storage.prototype, 'setItem').mockImplementationOnce(() => {
        throw new DOMException('Full', 'QuotaExceededError');
      });
      FreezeDebugger.beforeAITurn(state, 2);
      FreezeDebugger.afterAITurn();
      expect(localStorage.getItem(snapshot)).toBe(older);
      expect(FreezeDebugger.getLastState()?.turnNumber).toBe(2);
      expect(await readDownload(() => FreezeDebugger.exportState())).toMatchObject({
        turnNumber: 2,
      });
      FreezeDebugger.beforeAITurn(state, 3);
      FreezeDebugger.afterAITurn();
      expect(FreezeDebugger.getLastState()?.turnNumber).toBe(3);
      expect(localStorage.getItem(snapshot)).not.toBe(older);
    });
  });

  it('snapshot persistence only recommends recovery in a new tab after a successful write', async () => {
    jest.useFakeTimers();
    const critical = jest.spyOn(console, 'error').mockImplementation(() => {});
    await jest.isolateModulesAsync(async () => {
      const { FreezeDebugger } = await import('../../../src/client/utils/freezeDebugger');
      FreezeDebugger.enable();
      const state = game().getGameState();
      jest.spyOn(Storage.prototype, 'setItem').mockImplementationOnce(denied);
      FreezeDebugger.beforeAITurn(state, 1);
      jest.advanceTimersByTime(5000);
      expect(console.warn).not.toHaveBeenCalledWith(expect.stringMatching(/state has been saved/i));
      expect(critical).not.toHaveBeenCalledWith(expect.stringMatching(/state saved|force quit/i));
      for (const output of [console.warn, critical]) {
        expect(output).toHaveBeenCalledWith(expect.stringMatching(/not saved.*this tab/i));
      }
      FreezeDebugger.beforeAITurn(state, 2);
      jest.advanceTimersByTime(5000);
      expect(console.warn).toHaveBeenCalledWith(expect.stringMatching(/state has been saved/i));
      expect(critical).toHaveBeenCalledWith(expect.stringMatching(/state saved to localStorage/i));
      FreezeDebugger.afterAITurn();
    });
  });

  it.each([0, 5])(
    'history persistence keeps ten turns exportable with a %i-entry write limit',
    async (limit) => {
      const historyKey = 'ringrift_freeze_debug_history';
      const store = Storage.prototype.setItem;
      const turns = (records: { turnNumber: number }[]) =>
        records.map((record) => record.turnNumber);
      const recent = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
      const backup = limit ? recent.slice(-limit) : [1];
      await jest.isolateModulesAsync(async () => {
        const { FreezeDebugger } = await import('../../../src/client/utils/freezeDebugger');
        const state = game().getGameState();
        FreezeDebugger.enable();
        FreezeDebugger.beforeAITurn(state, 1);
        FreezeDebugger.afterAITurn();
        jest.spyOn(Storage.prototype, 'setItem').mockImplementation(function (
          this: Storage,
          name,
          value
        ) {
          if (name === historyKey && JSON.parse(value).states.length > limit) {
            throw new DOMException('Full', 'QuotaExceededError');
          }
          store.call(this, name, value);
        });
        for (let turn = 2; turn <= 12; turn++) {
          FreezeDebugger.beforeAITurn(state, turn);
          FreezeDebugger.afterAITurn();
        }
        expect(turns(FreezeDebugger.getHistory())).toEqual(recent);
        expect(await readDownload(() => FreezeDebugger.exportHistory())).toEqual(
          FreezeDebugger.getHistory()
        );
        expect(console.warn).toHaveBeenCalledWith(expect.stringMatching(/history.*this tab/i));
        const stats = jest.spyOn(console, 'log');
        FreezeDebugger.getStats();
        expect(stats).toHaveBeenCalledWith('  States in memory: 10');
        expect(stats).toHaveBeenCalledWith('  States in localStorage history: ' + backup.length);
        FreezeDebugger.getHistory().pop();
        expect(turns(FreezeDebugger.getHistory())).toEqual(recent);
      });
      await jest.isolateModulesAsync(async () => {
        const { FreezeDebugger } = await import('../../../src/client/utils/freezeDebugger');
        expect(turns(FreezeDebugger.getHistory())).toEqual(backup);
      });
    }
  );

  it('history persistence restores full disk backups on the next successful write', async () => {
    await jest.isolateModulesAsync(async () => {
      const { FreezeDebugger } = await import('../../../src/client/utils/freezeDebugger');
      FreezeDebugger.enable();
      const state = game().getGameState();
      const blocked = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(denied);
      for (let turn = 1; turn <= 9; turn++) {
        FreezeDebugger.beforeAITurn(state, turn);
        FreezeDebugger.afterAITurn();
      }
      blocked.mockRestore();
      FreezeDebugger.beforeAITurn(state, 10);
      FreezeDebugger.afterAITurn();
      expect(FreezeDebugger.getHistory()).toHaveLength(10);
      localStorage.removeItem('ringrift_freeze_debug_history');
      expect(FreezeDebugger.getHistory()).toEqual([]);
    });
  });

  it('cancels both watchdogs even if removing the preference fails', async () => {
    jest.useFakeTimers();
    await jest.isolateModulesAsync(async () => {
      const { FreezeDebugger } = await import('../../../src/client/utils/freezeDebugger');
      FreezeDebugger.enable();
      expect(localStorage.getItem(key)).toBe('true');
      const state = game().getGameState();
      const before = jest.getTimerCount();
      FreezeDebugger.beforeAITurn(state);
      expect(jest.getTimerCount()).toBe(before + 2);
      jest.spyOn(Storage.prototype, 'removeItem').mockImplementation(denied);
      FreezeDebugger.disable();
      expect(FreezeDebugger.isEnabled()).toBe(false);
      expect(jest.getTimerCount()).toBe(before);
    });
  });
});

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

  it('waits until the board has shown a move before the computer plays the next one', async () => {
    mockGame = new ClientSandboxEngine({
      config: { boardType: 'hex8', numPlayers: 2, playerKinds: ['ai', 'ai'] },
      interactionHandler: { requestChoice: jest.fn() },
    });
    const turn = jest.spyOn(mockGame, 'maybeRunAITurn').mockResolvedValue();
    let shown!: () => void;
    const whenShown = jest.fn(() => new Promise<void>((resolve) => (shown = resolve)));
    const host = mountLoop(whenShown);
    const pending = host.result.current.runSandboxAiTurnLoop();
    await waitFor(() => expect(whenShown).toHaveBeenCalledTimes(1));
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(turn).toHaveBeenCalledTimes(1);
    shown();
    await waitFor(() => expect(turn).toHaveBeenCalledTimes(2));
    host.unmount();
    await pending;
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
