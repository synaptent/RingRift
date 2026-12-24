/** @jest-environment jsdom */
import type { CreateGameRequest } from '../../../src/shared/types/game';
import {
  SandboxOpponents,
  SandboxTurnCancelled,
  checkOpponents,
  prepareAIRequest,
} from '../../../src/client/utils/aiOpponent';

describe('Opponent consent', () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  describe('opponent choice dialogs', () => {
    const prototype = HTMLDialogElement.prototype;
    const original = Object.getOwnPropertyDescriptor(prototype, 'showModal');
    const fallback = () =>
      document.querySelector<HTMLElement>('[role="dialog"][aria-label="Choose your opponent"]');
    const unavailable = () => {
      throw new DOMException('Blocked', 'InvalidStateError');
    };

    beforeEach(() => {
      jest.useFakeTimers();
      Object.defineProperty(prototype, 'showModal', { configurable: true, value: unavailable });
    });
    afterEach(() => {
      if (original) Object.defineProperty(prototype, 'showModal', original);
      else Reflect.deleteProperty(prototype, 'showModal');
      document.body.replaceChildren();
      jest.useRealTimers();
    });

    test('removes the failed dialog and allows an explicit service retry without downgrading', async () => {
      const policy = new SandboxOpponents();
      const remove = jest.spyOn(policy.signal, 'removeEventListener');
      const request = jest.fn().mockResolvedValueOnce(null).mockResolvedValue({ move: 'original' });
      const pending = policy
        .request('one', 9, request, () => true)
        .catch((error: unknown) => error);
      await jest.advanceTimersByTimeAsync(0);
      expect(document.querySelector('dialog')).toBeNull();
      expect(request).toHaveBeenCalledTimes(1);
      expect(fallback()?.textContent).toContain('Try level 9 again');
      fallback()?.querySelector('button')?.click();
      await expect(pending).resolves.toEqual({ move: 'original' });
      expect(remove).toHaveBeenCalledWith('abort', expect.any(Function));
      expect(policy.localAfterMove('one')).toBeUndefined();
      expect(fallback()).toBeNull();
    });

    test('a suppressed native confirmation cannot produce an automatic request loop', async () => {
      Reflect.deleteProperty(prototype, 'showModal');
      const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
      const request = jest
        .fn()
        .mockResolvedValueOnce(null)
        .mockResolvedValueOnce(null)
        .mockRejectedValue(new Error('unexpected third request'));
      const policy = new SandboxOpponents();
      const pending = policy
        .request('one', 9, request, () => false)
        .catch((error: unknown) => error);
      await jest.advanceTimersByTimeAsync(0);
      expect(request).toHaveBeenCalledTimes(2);
      expect(confirm).toHaveBeenCalledTimes(1);
      expect(policy.localAfterMove('one')).toBeUndefined();
      expect(fallback()?.textContent).toContain('Play a weaker opponent');
      fallback()?.querySelectorAll('button')[1].click();
      await expect(pending).resolves.toBeNull();
      expect(policy.localAfterMove('one')).toBe(0);
      expect(fallback()).toBeNull();
    });

    test('leaving cancels an in-page decision after native confirmation throws', async () => {
      Reflect.deleteProperty(prototype, 'showModal');
      jest.spyOn(window, 'confirm').mockImplementation(unavailable);
      const policy = new SandboxOpponents();
      const pending = policy
        .request(
          'one',
          9,
          async () => null,
          () => false
        )
        .catch((error: unknown) => error);
      await jest.advanceTimersByTimeAsync(0);
      const oldChoice = fallback()?.querySelectorAll('button')[1];
      expect(oldChoice).toBeDefined();
      policy.cancelPending();
      oldChoice?.click();
      await expect(pending).resolves.toBeInstanceOf(SandboxTurnCancelled);
      expect(policy.localAfterMove('one')).toBeUndefined();
      expect(fallback()).toBeNull();
    });

    test('an abort during a failed open leaves no fallback control or consent behind', async () => {
      const policy = new SandboxOpponents();
      Object.defineProperty(prototype, 'showModal', {
        configurable: true,
        value: () => {
          policy.cancelPending();
          unavailable();
        },
      });
      const request = jest.fn().mockResolvedValue(null);
      await expect(policy.request('one', 9, request, () => false)).rejects.toBeInstanceOf(
        SandboxTurnCancelled
      );
      expect(request).toHaveBeenCalledTimes(1);
      expect(policy.localAfterMove('one')).toBeUndefined();
      expect(document.querySelector('dialog')).toBeNull();
      expect(fallback()).toBeNull();
    });

    it.each(['offline', '502', '503', '504'])(
      'offers an explicit retry first after %s and checks every distinct level again',
      async (failure) => {
        const request = jest.fn().mockImplementation(async (url: string) => {
          const difficulty = Number(
            new URL(url, 'https://example.test').searchParams.get('difficulty')
          );
          if (difficulty === 10 && request.mock.calls.length <= 2) {
            if (failure === 'offline') throw new TypeError('network');
            return { ok: false, status: Number(failure) };
          }
          return {
            ok: true,
            json: async () => ({
              tiers: [
                { board_type: 'square8', num_players: 4, difficulty, availability: 'available' },
              ],
            }),
          };
        });
        global.fetch = request;
        const pending = checkOpponents('square8', 4, [4, 10, 10]);
        await jest.advanceTimersByTimeAsync(0);
        const panel = fallback();
        // The service for the computer players may be down while our server answers,
        // so the text must not blame the connection. Nothing is decided yet either.
        expect(panel?.querySelector('p')?.textContent).toBe(
          "Couldn't check whether the computer players can play right now. Try again in a moment. If that doesn't help, check your connection. You can switch all 3 computer players to simpler play for this game, even those whose levels are available. They would play without a trained model and might be weaker."
        );
        const retry = panel?.querySelector('button');
        expect(retry?.textContent).toBe('Try again');
        expect(document.activeElement).toBe(retry);
        expect(request).toHaveBeenCalledTimes(2);
        retry?.click();
        await expect(pending).resolves.toBe('service');
        expect(request).toHaveBeenCalledTimes(4);
        expect(request.mock.calls.map(([url]) => url)).toEqual([
          request.mock.calls[0][0],
          request.mock.calls[1][0],
          request.mock.calls[0][0],
          request.mock.calls[1][0],
        ]);
        expect(fallback()).toBeNull();
      }
    );

    test('a confirmed unavailable level still offers setup without a connection warning', async () => {
      global.fetch = jest.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          tiers: [
            {
              board_type: 'hex8',
              num_players: 2,
              difficulty: 9,
              availability: 'missing_checkpoint',
            },
          ],
        }),
      });
      const pending = checkOpponents('hex8', 2, [9]);
      await jest.advanceTimersByTimeAsync(0);
      expect(fallback()?.textContent).toContain("Level 9 can't play");
      expect(fallback()?.textContent).not.toContain('Try again');
      fallback()?.querySelector('button')?.click();
      await expect(pending).resolves.toBeNull();
    });

    test('closing a retry dialog after another outage stops setup without a third request', async () => {
      Object.defineProperty(prototype, 'showModal', {
        configurable: true,
        value(this: HTMLDialogElement) {
          this.close = (value = '') => {
            this.returnValue = value;
            this.dispatchEvent(new Event('close'));
          };
        },
      });
      global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
      const pending = checkOpponents('hex8', 2, [10]);
      await jest.advanceTimersByTimeAsync(0);
      const first = document.querySelector('dialog');
      expect(first?.querySelector('p')?.textContent).toBe(
        "Couldn't check whether the computer player can play right now. Try again in a moment. If that doesn't help, check your connection. You can play against a much simpler opponent instead."
      );
      expect(first?.querySelector('button')?.textContent).toBe('Try again');
      first?.querySelector('button')?.click();
      await jest.advanceTimersByTimeAsync(0);
      const next = document.querySelector('dialog');
      expect(next).not.toBeNull();
      expect(next).not.toBe(first);
      expect(global.fetch).toHaveBeenCalledTimes(2);
      next?.close();
      await expect(pending).resolves.toBeNull();
      expect(document.querySelector('dialog')).toBeNull();
      expect(global.fetch).toHaveBeenCalledTimes(2);
    });

    test('cancelling a connection prompt never retries or switches seats', async () => {
      const controller = new AbortController();
      global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
      const pending = checkOpponents('hex8', 2, [10], false, controller.signal);
      await jest.advanceTimersByTimeAsync(0);
      const retry = fallback()?.querySelector('button');
      expect(retry?.textContent).toBe('Try again');
      controller.abort();
      retry?.click();
      await expect(pending).resolves.toBeNull();
      expect(global.fetch).toHaveBeenCalledTimes(1);
      expect(fallback()).toBeNull();
    });

    it.each([false, true])(
      'asks before switching all three computer players at the same level (accepted %s)',
      async (accept) => {
        global.fetch = jest.fn().mockResolvedValue({ ok: false });
        const request: CreateGameRequest = {
          boardType: 'square8',
          maxPlayers: 4,
          isRated: false,
          isPrivate: true,
          timeControl: { type: 'rapid', initialTime: 600, increment: 15 },
          aiOpponents: { count: 3, difficulty: [8, 8, 8], mode: 'service' },
        };
        const pending = prepareAIRequest(request).catch((error: unknown) => error);
        await jest.advanceTimersByTimeAsync(0);
        const prompt = fallback();
        expect(prompt?.textContent).toContain('You can switch all 3 computer players');
        expect(request.aiOpponents?.mode).toBe('service');
        expect(prompt?.textContent).toContain('without a trained model');
        if (!prompt) throw new Error('Missing setup decision');
        const buttons = prompt.querySelectorAll('button');
        expect(buttons[1].textContent).toBe('Switch all computer players');
        expect(buttons[0].textContent).toBe('Try again');
        expect(buttons[2].textContent).toBe('Back to setup');
        buttons[accept ? 1 : 2].click();
        if (accept) await expect(pending).resolves.toBeUndefined();
        else await expect(pending).resolves.toBeInstanceOf(Error);
        expect(request.aiOpponents).toEqual({
          count: 3,
          difficulty: [8, 8, 8],
          mode: accept ? 'local_heuristic' : 'service',
        });
        expect(global.fetch).toHaveBeenCalledTimes(1);
        expect(fallback()).toBeNull();
      }
    );

    test('a mixed setup discloses that even the available opponent would switch', async () => {
      Reflect.deleteProperty(prototype, 'showModal');
      const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
      global.fetch = jest
        .fn()
        .mockResolvedValueOnce({
          ok: true,
          json: async () => ({
            tiers: [
              { board_type: 'hex8', num_players: 4, difficulty: 4, availability: 'available' },
            ],
          }),
        })
        .mockResolvedValueOnce({
          ok: true,
          json: async () => ({
            tiers: [
              {
                board_type: 'hex8',
                num_players: 4,
                difficulty: 9,
                availability: 'missing_checkpoint',
              },
            ],
          }),
        });
      await expect(checkOpponents('hex8', 4, [4, 9])).resolves.toBeNull();
      expect(confirm).toHaveBeenCalledTimes(1);
      const message = confirm.mock.calls[0][0];
      expect(message).toContain('You can switch both computer players');
      expect(message).toContain('even those whose levels are available');
      expect(message).toContain('Switch all computer players?');
    });

    test('setup can return to the board picker without authorizing a weaker opponent', async () => {
      global.fetch = jest.fn().mockResolvedValue({ ok: false });
      const pending = checkOpponents('hex8', 2, [9]).catch((error: unknown) => error);
      await jest.advanceTimersByTimeAsync(0);
      expect(fallback()?.textContent).toContain('Back to setup');
      expect(fallback()?.textContent).not.toContain('Switch all computer players');
      fallback()?.querySelector<HTMLButtonElement>('button[value=back]')?.click();
      await expect(pending).resolves.toBeNull();
      expect(document.querySelector('dialog')).toBeNull();
      expect(fallback()).toBeNull();
    });
  });

  describe('availability deadline', () => {
    const panel = () =>
      document.querySelector<HTMLElement>('[role="dialog"][aria-label="Choose your opponent"]');
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      document.body.replaceChildren();
      jest.useRealTimers();
    });

    const ready = (difficulty: number) => ({
      tiers: [{ board_type: 'hex8', num_players: 3, difficulty, availability: 'available' }],
    });

    it.each(['fetch', 'body'])(
      'asks once before switching seats when the %s stalls',
      async (stage) => {
        let finish!: (value: unknown) => void;
        const pending = new Promise((resolve) => {
          finish = resolve;
        });
        const request = jest
          .fn()
          .mockResolvedValueOnce({ ok: true, json: async () => ready(4) })
          .mockImplementationOnce(() =>
            stage === 'fetch'
              ? pending
              : new Promise((done) =>
                  setTimeout(() => done({ ok: true, json: () => pending }), 15_000)
                )
          );
        global.fetch = request;
        const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
        const settled = jest.fn();
        void checkOpponents('hex8', 3, [4, 9]).then(settled);
        await jest.advanceTimersByTimeAsync(19_999);
        expect(confirm).not.toHaveBeenCalled();
        expect(settled).not.toHaveBeenCalled();
        await jest.advanceTimersByTimeAsync(1);
        expect(request.mock.calls[0][1].signal.aborted).toBe(false);
        expect(request.mock.calls[1][1].signal.aborted).toBe(true);
        expect(panel()?.textContent).toContain("Couldn't check whether the computer players");
        expect(panel()?.textContent).not.toContain("Level 9 can't play");
        panel()?.querySelector<HTMLButtonElement>('button[value=back]')?.click();
        await jest.advanceTimersByTimeAsync(0);
        expect(settled).toHaveBeenCalledWith(null);
        finish(stage === 'fetch' ? { ok: true, json: async () => ready(9) } : ready(9));
        await jest.advanceTimersByTimeAsync(1);
        expect(settled).toHaveBeenCalledTimes(1);
        expect(confirm).not.toHaveBeenCalled();
        expect(jest.getTimerCount()).toBe(0);
      }
    );

    it.each([true, false])(
      'preserves calibration and consent on timeout (calibration %s)',
      async (calibration) => {
        global.fetch = jest.fn().mockReturnValue(new Promise(() => {}));
        const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);
        const request: CreateGameRequest = {
          boardType: 'hex8',
          maxPlayers: 3,
          isRated: false,
          isPrivate: true,
          isCalibrationGame: calibration,
          timeControl: { type: 'rapid', initialTime: 600, increment: 15 },
          aiOpponents: { count: 2, difficulty: [8, 8], mode: 'service' },
        };
        const done = jest.fn(),
          failed = jest.fn();
        void prepareAIRequest(request).then(done, failed);
        await jest.advanceTimersByTimeAsync(20_000);
        expect(global.fetch).toHaveBeenCalledTimes(1);
        if (calibration) {
          expect(failed).toHaveBeenCalledWith(
            expect.objectContaining({
              message:
                "Couldn't check whether the computer players can play right now. Try again in a moment. If that doesn't help, check your connection. This kind of game needs the chosen level at full strength.",
            })
          );
          expect(request.aiOpponents?.mode).toBe('service');
          expect(confirm).not.toHaveBeenCalled();
        } else {
          expect(confirm).not.toHaveBeenCalled();
          expect(done).not.toHaveBeenCalled();
          expect(request.aiOpponents?.mode).toBe('service');
          panel()?.querySelector<HTMLButtonElement>('button[value=local]')?.click();
          await jest.advanceTimersByTimeAsync(0);
          expect(done).toHaveBeenCalledTimes(1);
          expect(request.aiOpponents?.mode).toBe('local_heuristic');
        }
      }
    );

    it('releases every pending tier on cancellation without asking or waiting for the timer', async () => {
      const controller = new AbortController();
      const request = jest.fn().mockReturnValue(new Promise(() => {}));
      global.fetch = request;
      const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);
      const done = jest.fn();
      void checkOpponents('hex8', 3, [6, 7], false, controller.signal).then(done);
      controller.abort();
      await jest.advanceTimersByTimeAsync(0);
      expect(done).toHaveBeenCalledWith(null);
      expect(request).toHaveBeenCalledTimes(2);
      for (const [, options] of request.mock.calls) expect(options.signal.aborted).toBe(true);
      expect(jest.getTimerCount()).toBe(0);
      expect(confirm).not.toHaveBeenCalled();
    });
  });

  test('does not treat conflicting health rows as an available selection', async () => {
    const selection = { board_type: 'hex8', num_players: 2, difficulty: 7 };
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        tiers: [
          { ...selection, availability: 'missing_checkpoint' },
          { ...selection, availability: 'available' },
        ],
      }),
    });
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
    expect(await checkOpponents('hex8', 2, [7])).toBeNull();
    expect(confirm).toHaveBeenCalledTimes(1);
  });

  test('cannot silently substitute an unconfigured board or another player count', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        tiers: [{ board_type: 'hex8', num_players: 2, difficulty: 9, availability: 'available' }],
      }),
    });
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
    expect(await checkOpponents('hex8', 3, [9])).toBeNull();
    expect(confirm).toHaveBeenCalledTimes(1);
    confirm.mockReturnValue(true);
    expect(await checkOpponents('hex8', 3, [9])).toBe('local_heuristic');
    await expect(checkOpponents('hex8', 3, [9], true)).rejects.toThrow(
      "That level can't play right now. This kind of game needs it at full strength."
    );
    expect(confirm).toHaveBeenCalledTimes(2);
  });

  test('requires a successful load of the exact requested tier before starting', async () => {
    const tier = { board_type: 'hex8', num_players: 2, difficulty: 9, availability: 'unverified' };
    global.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => ({ tiers: [tier] }) });
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
    expect(await checkOpponents('hex8', 2, [9])).toBeNull();
    tier.availability = 'available';
    expect(await checkOpponents('hex8', 2, [9, 9])).toBe('service');
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(global.fetch).toHaveBeenCalledTimes(2);
  });

  test('retry discards a degraded reply and consent stays with one opponent', async () => {
    const policy = new SandboxOpponents();
    const confirm = jest.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValue(true);
    const request = jest
      .fn()
      .mockResolvedValueOnce({ fallbackReason: 'missing' })
      .mockResolvedValueOnce({ fallbackReason: null, move: 'good' })
      .mockResolvedValue(null);
    const ask = (id: string) => policy.request(id, 10, request, () => true);
    expect(await ask('one')).toMatchObject({ move: 'good' });
    expect(await ask('one')).toBeNull();
    expect(await ask('one')).toBeNull();
    expect(request).toHaveBeenCalledTimes(3);
    await ask('two');
    expect(confirm).toHaveBeenCalledTimes(3);
  });
});
