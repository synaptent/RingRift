/** @jest-environment jsdom */
import { SandboxOpponents, checkOpponents } from '../../../src/client/utils/aiOpponent';

describe('Opponent consent', () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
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
    await expect(checkOpponents('hex8', 3, [9], true)).rejects.toThrow('Calibration');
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
