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
    const send = jest
      .fn()
      .mockResolvedValue({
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
    globalThis.fetch = jest
      .fn()
      .mockResolvedValue({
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
