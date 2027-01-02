import { act, renderHook } from '@testing-library/react';
import { restoreRecording } from '../../../src/client/hooks/useSandboxPersistence';
import { useUnfinishedGame } from '../../../src/client/hooks/useUnfinishedGame';
import {
  dropUnfinishedGame,
  keepUnfinishedGame,
  readUnfinishedGame,
} from '../../../src/client/sandbox/unfinishedGame';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { getSerializedState } from '../../../src/client/sandbox/sandboxStateManager';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import type { BoardType, GameState } from '../../../src/shared/types/game';

const KEY = 'ringrift:unfinished-game';
const handler = { requestChoice: jest.fn() };

async function startedGame(boardType: BoardType = 'square8', level = 3) {
  const engine = new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers: 2,
      playerKinds: ['human', 'ai'],
      aiDifficulties: [4, level],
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
  it.each([
    ['square8', 17],
    ['hex8', 11],
    ['square8', 20],
  ] as const)('can reopen a %s game at level %i', async (board, level) => {
    const { engine, opening, state } = await startedGame(board, level);
    expect(keepUnfinishedGame(state, opening, { board: engine, accountId: null })).toBe(true);
    expect(readUnfinishedGame(null)?.seats[1]).toEqual({ type: 'ai', aiDifficulty: level });
  });

  it.each([0, 11.5, 21, '17'])('rejects a malformed saved level %p', async (level) => {
    const { engine, opening, state } = await startedGame();
    expect(keepUnfinishedGame(state, opening, { board: engine, accountId: null })).toBe(true);
    const saved = JSON.parse(localStorage.getItem(KEY) ?? '{}');
    saved.game.seats[1].aiDifficulty = level;
    localStorage.setItem(KEY, JSON.stringify(saved));
    expect(readUnfinishedGame(null)).toBeNull();
  });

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

  it.each(['square8', 'hex8'] as const)(
    'keeps an empty-hand turn and reopens earlier saves on %s',
    async (board) => {
      const { engine, opening, state } = await startedGame(board);
      opening.players[0].ringsInHand = 0;
      opening.board.stacks = state.board.stacks;
      engine.initFromSerializedState(
        getSerializedState(opening),
        ['human', 'ai'],
        handler as never
      );
      // Pick the existing two-ring stack, then move it before the automatic step fires.
      const hex = board === 'hex8';
      await engine.handleHumanCellClick({ x: 0, y: 0, ...(hex && { z: 0 }) });
      await engine.handleHumanCellClick({ x: 2, y: 0, ...(hex && { z: -2 }) });
      const after = engine.getGameState();
      expect(after.moveHistory.slice(0, 2).map((move) => move.type)).toEqual([
        'no_placement_action',
        'move_stack',
      ]);
      expect(keepUnfinishedGame(after, opening, { board: engine, accountId: null })).toBe(true);
      const saved = JSON.parse(localStorage.getItem(KEY) ?? 'null');
      const [empty, movement] = saved.game.state.moveHistory;
      expect(empty.to).toEqual({ x: 0, y: 0 });
      const current = readUnfinishedGame(null);
      expect(current).not.toBeNull();

      // The previous writer omitted the non-spatial target on this step alone.
      delete empty.to;
      const old = JSON.stringify(saved);
      localStorage.setItem(KEY, old);
      expect(readUnfinishedGame(null)).toEqual(current);
      expect(localStorage.getItem(KEY)).toBe(old);
      expect(readUnfinishedGame('another player')).toBeNull();

      const originalId = empty.id;
      empty.id = 'another-writer';
      localStorage.setItem(KEY, JSON.stringify(saved));
      expect(readUnfinishedGame(null)).toBeNull();
      empty.id = originalId;
      empty.to = null;
      localStorage.setItem(KEY, JSON.stringify(saved));
      expect(readUnfinishedGame(null)).toBeNull();
      delete empty.to;
      delete movement.to;
      localStorage.setItem(KEY, JSON.stringify(saved));
      expect(readUnfinishedGame(null)).toBeNull();
    }
  );

  it.each([0, 500])(
    'keeps the playable step and current times during a decision (after %i ms)',
    async (delay) => {
      const { engine, opening, state } = await startedGame();
      restoreRecording(engine, opening, null);
      const clock = { initialTimeMs: 900_000, incrementMs: 0, times: { 1: 890_000, 2: 900_000 } };
      const options = {
        engine,
        version: 1,
        account: null,
        choosing: false,
        position: state,
        clock,
        check: jest.fn(),
        setConfig: jest.fn(),
        createHandler: jest.fn(),
        createEngine: jest.fn(),
        onOpen: jest.fn(),
      };
      jest.useFakeTimers();
      const hook = renderHook((props) => useUnfinishedGame(props), { initialProps: options });
      try {
        // A prompt can arrive before the preceding placement reaches storage.
        act(() => {
          jest.advanceTimersByTime(delay);
        });
        const asking = { ...state, currentPhase: 'line_processing' as const };
        const now = { ...clock, times: { 1: 872_000, 2: 900_000 } };
        jest.spyOn(engine, 'getGameState').mockReturnValue(asking);
        hook.rerender({ ...options, position: asking, choosing: true, clock: now });
        act(() => {
          window.dispatchEvent(new Event('pagehide'));
        });
        const saved = readUnfinishedGame(null);
        expect(saved?.state.currentPhase).toBe('movement');
        expect(saved?.state.moveHistory).toHaveLength(state.moveHistory.length);
        expect(saved?.clock).toEqual(now);
      } finally {
        hook.unmount();
        jest.useRealTimers();
      }
    }
  );

  it('keeps the step before a turn that asks twice', async () => {
    const { engine, opening, state } = await startedGame();
    restoreRecording(engine, opening, null);
    const settled = {
      engine,
      version: 1,
      account: null,
      choosing: false,
      position: state,
      clock: undefined,
      check: jest.fn(),
      setConfig: jest.fn(),
      createHandler: jest.fn(),
      createEngine: jest.fn(),
      onOpen: jest.fn(),
    };
    const hook = renderHook((props) => useUnfinishedGame(props), { initialProps: settled });
    // The page also draws between the two questions, in the middle of the turn.
    const halfway = { ...state, currentPhase: 'line_processing' as const };
    jest.spyOn(engine, 'getGameState').mockReturnValue(halfway);
    hook.rerender({ ...settled, position: halfway, choosing: true });
    hook.rerender({ ...settled, position: halfway });
    hook.rerender({ ...settled, position: { ...halfway }, choosing: true });
    act(() => {
      window.dispatchEvent(new Event('pagehide'));
    });
    expect(readUnfinishedGame(null)?.state.currentPhase).toBe('movement');
    hook.unmount();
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
