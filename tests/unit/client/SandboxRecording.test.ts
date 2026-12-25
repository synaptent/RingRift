import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { ReplayService } from '../../../src/client/services/ReplayService';

const newGame = () =>
  new ClientSandboxEngine({
    config: {
      boardType: 'hex8',
      numPlayers: 2,
      playerKinds: ['human', 'ai'],
      aiDifficulties: [1, 9],
    },
    interactionHandler: { requestChoice: jest.fn() },
  });

describe('sandbox recording identity and storage', () => {
  const originalFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  describe('stalled uploads and replay receipts', () => {
    const service = new ReplayService('http://127.0.0.1:8001');
    const request = () => {
      const state = newGame().getGameState();
      return { gameId: state.id, initialState: state, finalState: state, moves: [] };
    };
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    it.each(['headers', 'body'])(
      'stops waiting for stalled %s on the same deadline',
      async (phase) => {
        const stalled = new Promise<never>(() => {});
        const json = jest.fn().mockReturnValue(stalled);
        const send = jest
          .fn()
          .mockImplementation(() =>
            phase === 'headers'
              ? stalled
              : new Promise((resolve) => setTimeout(() => resolve({ ok: true, json }), 12_000))
          );
        globalThis.fetch = send;
        const failed = jest.fn();
        const done = service.storeGame(request()).catch(failed);
        await jest.advanceTimersByTimeAsync(29_999);
        expect(failed).not.toHaveBeenCalled();
        expect(json).toHaveBeenCalledTimes(phase === 'headers' ? 0 : 1);
        await jest.advanceTimersByTimeAsync(1);
        expect(failed).toHaveBeenCalledWith(
          expect.objectContaining({ message: expect.stringMatching(/timed out/i) })
        );
        expect(send).toHaveBeenCalledTimes(1);
        expect(send.mock.calls[0][1].signal.aborted).toBe(true);
        await done;
        expect(jest.getTimerCount()).toBe(0);
      }
    );

    it.each([null, 'ok', [], {}, { success: 0 }])(
      'rejects a malformed receipt %j',
      async (payload) => {
        globalThis.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => payload });
        await expect(service.storeGame(request())).rejects.toThrow(/acknowledgement/i);
        expect(jest.getTimerCount()).toBe(0);
      }
    );

    describe('receipt integrity', () => {
      it.each([
        { deduplicated: 'false', matchedContent: true },
        { deduplicated: 0 },
        { deduplicated: null },
        { deduplicated: false, matchedContent: true },
        { matchedContent: true },
        { matchedContent: 'false' },
        { matchedContent: null },
        { acceptedForTraining: 'false' },
        { parityStatus: { status: 'pending' } },
        { parityStatus: 0 },
        { message: ['saved'] },
      ])('rejects invalid fields even on a matching success %j', async (fields) => {
        const upload = request();
        globalThis.fetch = jest.fn().mockResolvedValue({
          ok: true,
          json: async () => ({
            success: true,
            gameId: upload.gameId,
            totalMoves: 0,
            ...fields,
          }),
        });
        await expect(service.storeGame(upload)).rejects.toThrow(/acknowledgement/i);
        expect(globalThis.fetch).toHaveBeenCalledTimes(1);
        expect(jest.getTimerCount()).toBe(0);
      });

      it.each(
        [{ detail: 'broken' }, ['retry'], 12, null, undefined].map((message) => ({ message }))
      )('never passes a non-text failure message to the review panel %j', async ({ message }) => {
        globalThis.fetch = jest
          .fn()
          .mockResolvedValue({ ok: true, json: async () => ({ success: false, message }) });
        await expect(service.storeGame(request())).resolves.toStrictEqual({ success: false });
        expect(jest.getTimerCount()).toBe(0);
      });

      it('retains legacy success, fresh save, confirmed retry and explicit failure receipts', async () => {
        const upload = request();
        const saved = { gameId: upload.gameId, totalMoves: 0, success: true };
        const responses = [
          saved,
          {
            ...saved,
            parityStatus: null,
            deduplicated: false,
            matchedContent: false,
            acceptedForTraining: false,
          },
          {
            ...saved,
            deduplicated: true,
            matchedContent: true,
            message: 'Already saved',
            parityStatus: 'pending',
          },
          { success: false },
          { success: false, message: 'Rejected' },
        ];
        for (const receipt of responses) {
          globalThis.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => receipt });
          await expect(service.storeGame(upload)).resolves.toStrictEqual(receipt);
        }
        globalThis.fetch = jest
          .fn()
          .mockResolvedValue({ ok: true, json: async () => ({ ...saved, message: null }) });
        await expect(service.storeGame(upload)).resolves.toStrictEqual(saved);
        expect(jest.getTimerCount()).toBe(0);
      });
    });

    it('reports invalid JSON as a missing acknowledgement', async () => {
      globalThis.fetch = jest.fn().mockResolvedValue({
        ok: true,
        json: jest.fn().mockRejectedValue(new SyntaxError('invalid JSON')),
      });
      await expect(service.storeGame(request())).rejects.toThrow(/acknowledgement/i);
      expect(jest.getTimerCount()).toBe(0);
    });

    it('matches the recording as sent even if the caller reuses its request object', async () => {
      const recording = request();
      globalThis.fetch = jest.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ success: true, gameId: 'another-game', totalMoves: 0 }),
      });
      const result = service.storeGame(recording);
      recording.gameId = 'another-game';
      await expect(result).rejects.toThrow(/acknowledgement/i);
    });

    it('clears the deadline for a matching deduplicated receipt and explicit failure', async () => {
      const recording = request();
      const success = {
        success: true,
        gameId: recording.gameId,
        totalMoves: 0,
        deduplicated: true,
        matchedContent: true,
      };
      const failure = { success: false, message: 'not saved' };
      globalThis.fetch = jest
        .fn()
        .mockResolvedValueOnce({ ok: true, json: async () => success })
        .mockResolvedValueOnce({ ok: true, json: async () => failure })
        .mockResolvedValueOnce({ ok: false, status: 409, statusText: 'Conflict' });
      await expect(service.storeGame(recording)).resolves.toEqual(success);
      await expect(service.storeGame(recording)).resolves.toEqual(failure);
      await expect(service.storeGame(recording)).rejects.toThrow(/409 Conflict/);
      expect(jest.getTimerCount()).toBe(0);
    });
  });

  it('keeps one stable identity per game and never reuses it for the rematch', () => {
    const game = newGame();
    const first = game.getGameState().id;
    expect(game.getGameState().id).toBe(first);
    expect(newGame().getGameState().id).not.toBe(first);
  });

  it('sends actual stack and marker maps and retains the full seat identity on the wire', async () => {
    const game = newGame();
    const initialState = game.getGameState();
    await game.handleHumanCellClick({ x: 0, y: 0, z: 0 });
    const finalState = game.getGameState();
    expect(finalState.board.stacks.size).toBe(1);
    const fetchStub = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        gameId: finalState.id,
        success: true,
        totalMoves: finalState.moveHistory.length,
      }),
    });
    globalThis.fetch = fetchStub;
    const service = new ReplayService('http://127.0.0.1:8001');
    await service.storeGame({
      gameId: finalState.id,
      initialState,
      finalState,
      moves: finalState.moveHistory.map((m) => ({ ...m })),
    });
    const sent = JSON.parse(fetchStub.mock.calls[0][1].body);
    expect(sent.finalState.board.stacks).toEqual(Object.fromEntries(finalState.board.stacks));
    expect(sent.finalState.players[1]).toMatchObject({
      id: 'sandbox-2',
      aiDifficulty: 9,
      type: 'ai',
    });
    expect(sent.finalState.history).toBeUndefined();
    expect(sent.moves).toHaveLength(finalState.moveHistory.length);
  });

  it('converts a mixed stack exactly once in each direction and keeps the live board intact', async () => {
    const game = newGame();
    await game.handleHumanCellClick({ x: 0, y: 0, z: 0 });
    const state = game.getGameState();
    const key = '0,0,0';
    const stack = state.board.stacks.get(key)!;
    const rings = [1, 1, 2, 1];
    state.board.stacks.set(key, { ...stack, rings, stackHeight: 4, capHeight: 2 });
    state.board.collapsedSpaces.set('1,0,-1', 2);
    const service = new ReplayService('http://127.0.0.1:8001');
    const send = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ gameId: state.id, success: true, totalMoves: 0 }),
    });
    globalThis.fetch = send;
    await service.storeGame({
      gameId: state.id,
      initialState: state,
      finalState: state,
      moves: [],
    });
    const sent = JSON.parse(send.mock.calls[0][1].body);
    for (const wire of [sent.initialState, sent.finalState]) {
      expect(wire.board.stacks[key].rings).toEqual([1, 2, 1, 1]);
      expect(wire.board.collapsedSpaces).toEqual({ '1,0,-1': 2 });
    }
    expect(state.board.stacks.get(key)?.rings).toEqual([1, 1, 2, 1]);
    globalThis.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ gameState: sent.finalState, moveNumber: 0, totalMoves: 0 }),
    });
    const received = (await service.getStateAtMove(state.id, 0)).gameState;
    expect(received.board.stacks.get(key)).toEqual(state.board.stacks.get(key));
    expect(received.board.collapsedSpaces.get('1,0,-1')).toBe(2);
    expect(received.createdAt).toBeInstanceOf(Date);
    expect(received.history).toEqual([]);
  });

  it.each([
    { gameId: 'wrong-id' },
    { totalMoves: 8 },
    { deduplicated: true },
    { deduplicated: true, matchedContent: false },
  ])('rejects an ambiguous acknowledgement %j', async (extra) => {
    const state = newGame().getGameState();
    const service = new ReplayService('http://127.0.0.1:8001');
    globalThis.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ gameId: state.id, success: true, totalMoves: 0, ...extra }),
    });
    await expect(
      service.storeGame({ gameId: state.id, initialState: state, finalState: state, moves: [] })
    ).rejects.toThrow(/acknowledg/i);
  });
});
