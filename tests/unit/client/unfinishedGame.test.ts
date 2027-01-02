import {
  dropUnfinishedGame,
  keepUnfinishedGame,
  readUnfinishedGame,
} from '../../../src/client/sandbox/unfinishedGame';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import type { BoardType, GameState } from '../../../src/shared/types/game';

const KEY = 'ringrift:unfinished-game';
const handler = { requestChoice: jest.fn() };

async function startedGame(boardType: BoardType = 'square8') {
  const engine = new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers: 2,
      playerKinds: ['human', 'ai'],
      aiDifficulties: [4, 3],
      rulesOptions: rulesForNewGame(boardType, 2, undefined),
    },
    interactionHandler: handler as never,
  });
  const opening = structuredClone(engine.getGameState()) as GameState;
  await engine.tryPlaceRings({ x: 0, y: 0, ...(boardType === 'hex8' && { z: 0 }) }, 2);
  return { engine, opening, state: engine.getGameState() };
}

beforeEach(() => localStorage.clear());

describe('the unfinished local game', () => {
  it.each(['square8', 'hex8'] as const)('comes back with moves and Undo on %s', async (board) => {
    const { engine, opening, state } = await startedGame(board);
    expect(state.moveHistory.length).toBeGreaterThan(0);
    const clock = {
      initialTimeMs: 900_000,
      incrementMs: 10_000,
      times: { 1: 871_500, 2: 900_000 },
    };
    expect(
      keepUnfinishedGame(state, opening, {
        board: engine,
        accountId: null,
        clock,
        levelOf: (n) => engine.getAIDifficulty(n),
      })
    ).toBe(true);

    const kept = readUnfinishedGame(null)!;
    expect(kept).toMatchObject({
      gameId: state.id,
      boardType: board,
      clock,
      seats: [{ type: 'human' }, { type: 'ai', aiDifficulty: 3 }],
    });

    const next = new ClientSandboxEngine({
      config: { boardType: board, numPlayers: 2, playerKinds: ['human', 'ai'] },
      interactionHandler: handler as never,
    });
    next.initFromSerializedState(
      kept.state,
      kept.seats.map((seat) => seat.type),
      handler as never,
      kept.seats.map((seat) => seat.aiDifficulty ?? 4),
      undefined,
      kept.opening,
      true
    );
    const back = next.getGameState();
    expect(back.id).toBe(state.id);
    expect(back.moveHistory).toHaveLength(state.moveHistory.length);
    expect([...back.board.stacks.keys()]).toEqual([...state.board.stacks.keys()]);
    expect(back.currentPhase).toBe(state.currentPhase);
    expect(back.rulesOptions).toEqual(state.rulesOptions);
    expect(next.getUndoIndex()).toBe(engine.getUndoIndex());
  });

  it('is only offered to the person who played it', async () => {
    const { opening, state } = await startedGame();
    keepUnfinishedGame(state, opening, { board: {}, accountId: 'a' });
    expect(readUnfinishedGame(null)).toBeNull();
    expect(readUnfinishedGame('b')).toBeNull();
    expect(readUnfinishedGame('a')?.gameId).toBe(state.id);
  });

  it('is not kept before a person has moved or after the end', async () => {
    const { opening, state } = await startedGame();
    expect(keepUnfinishedGame(opening, opening, { board: {}, accountId: null })).toBe(false);
    expect(
      keepUnfinishedGame({ ...state, gameStatus: 'completed' }, opening, {
        board: {},
        accountId: null,
      })
    ).toBe(false);
    expect(localStorage.getItem(KEY)).toBeNull();
  });

  it('forgets only the named game', async () => {
    const { opening, state } = await startedGame();
    keepUnfinishedGame(state, opening, { board: {}, accountId: null });
    dropUnfinishedGame('another game');
    expect(readUnfinishedGame(null)).not.toBeNull();
    dropUnfinishedGame(state.id);
    expect(localStorage.getItem(KEY)).toBeNull();
  });

  it('ignores damaged data and drops the old position when storage is full', async () => {
    const { opening, state } = await startedGame();
    keepUnfinishedGame(state, opening, { board: {}, accountId: null });
    const good = localStorage.getItem(KEY)!;
    for (const bad of ['{', 'null', '{"version":9}', good.replace('"active"', '"completed"')]) {
      localStorage.setItem(KEY, bad);
      expect(readUnfinishedGame(null)).toBeNull();
    }
    localStorage.setItem(KEY, good);
    const full = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });
    expect(keepUnfinishedGame(state, opening, { board: {}, accountId: null })).toBe(false);
    full.mockRestore();
    expect(localStorage.getItem(KEY)).toBeNull();
  });

  describe('with a second tab', () => {
    const entry = () => localStorage.getItem(KEY);

    it('an idle tab updates its own clock but never an entry of another tab', async () => {
      const { opening, state } = await startedGame();
      const clock = (ms: number) => ({ initialTimeMs: 9, incrementMs: 1, times: { 1: ms, 2: 9 } });
      const idle = { board: {}, accountId: null };
      keepUnfinishedGame(state, opening, { ...idle, clock: clock(8) });
      expect(keepUnfinishedGame(state, opening, { ...idle, clock: clock(5) })).toBe(true);
      expect(readUnfinishedGame(null)?.clock?.times[1]).toBe(5);

      // The other tab goes on with the same game.
      const other = { board: {}, accountId: null };
      keepUnfinishedGame({ ...state, currentPlayer: 2 }, opening, other);
      const newer = entry();
      expect(keepUnfinishedGame(state, opening, { ...idle, clock: clock(4) })).toBe(false);
      expect(entry()).toBe(newer);

      // It ends the game.
      dropUnfinishedGame(state.id);
      expect(keepUnfinishedGame(state, opening, idle)).toBe(false);
      expect(entry()).toBeNull();

      // A step in the first tab is worth keeping again.
      expect(keepUnfinishedGame({ ...state, currentPlayer: 2 }, opening, idle)).toBe(true);
    });
  });
});
