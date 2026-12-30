/**
 * The clock increment is added once per turn, when play passes to another
 * player, not after every step (placement, movement, decisions) of a turn.
 */
import { GameEngine } from '../../src/server/game/GameEngine';
import { ClockManager } from '../../src/server/game/managers/ClockManager';
import { departureRulesForNewGame } from '../../src/shared/engine/departures';
import type { Player, TimeControl } from '../../src/shared/types/game';

describe('clock increment once per turn', () => {
  const timeControl: TimeControl = { initialTime: 600, increment: 10, type: 'rapid' };
  const players: Player[] = [1, 2].map((n) => ({
    id: `p${n}`,
    username: `Player${n}`,
    type: 'human',
    playerNumber: n,
    isReady: true,
    timeRemaining: 600_000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));

  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  function timedGame(count = 2, swapRuleEnabled = false) {
    const seats = Array.from({ length: count }, (_, i) => ({
      ...players[0],
      id: 'p' + (i + 1),
      playerNumber: i + 1,
    }));
    const engine = new GameEngine(
      'finish',
      'square8',
      seats,
      timeControl,
      false,
      undefined,
      undefined,
      { ...departureRulesForNewGame(count), swapRuleEnabled }
    );
    const clocks = new ClockManager({ onTimeout: () => undefined, disableTimers: false });
    Object.assign(engine, { clockManager: clocks });
    expect(engine.startGame()).toBe(true);
    const balances = (liveClocks = true) =>
      engine.getGameState({ liveClocks }).players.map((p) => p.timeRemaining);
    return { engine, clocks, balances };
  }

  it.each(['active resignation', 'opponent resignation', 'abandonment', 'draw'] as const)(
    'freezes the live clock without an increment on %s',
    (reason) => {
      const { engine, clocks, balances } = timedGame();
      jest.advanceTimersByTime(4200);
      const before = balances();
      expect(before).toEqual([595800, 600000]);
      expect(balances(false)).toEqual([600000, 600000]);
      const result =
        reason === 'draw'
          ? engine.abandonGameAsDraw()
          : reason === 'abandonment'
            ? engine.abandonPlayer(2)
            : engine.resignPlayer(reason === 'active resignation' ? 1 : 2);
      expect(result.success).toBe(true);
      expect(clocks.activeTimerCount).toBe(0);
      expect(balances(false)).toEqual(before);
      jest.advanceTimersByTime(500);
      expect(engine.resignPlayer(1).success).toBe(false);
      expect(balances()).toEqual(before);
    }
  );

  it('keeps the active clock running across departures and settles it once on the last exit', async () => {
    const { engine, clocks, balances } = timedGame(3);
    jest.advanceTimersByTime(1200);
    expect((await engine.playOnWithout(2)).success).toBe(true);
    expect(clocks.hasActiveTimer(1)).toBe(true);
    jest.advanceTimersByTime(3000);
    expect(balances()).toEqual([595800, 600000, 600000]);
    expect((await engine.playOnWithout(3)).gameResult).toMatchObject({
      winner: 1,
      reason: 'resignation',
    });
    expect(clocks.activeTimerCount).toBe(0);
    expect(balances(false)).toEqual([595800, 600000, 600000]);
  });

  it('preserves both colour clocks across an enabled swap and restarts only the continuing seat', async () => {
    const { engine, clocks, balances } = timedGame(2, true);
    for (const type of ['place_ring', 'move_stack']) {
      const move = engine.getValidMoves(1).find((candidate) => candidate.type === type);
      if (!move) throw new Error('Missing ' + type);
      jest.advanceTimersByTime(1000);
      expect((await engine.makeMove(move)).success).toBe(true);
    }
    const swap = engine.getValidMoves(2).find((move) => move.type === 'swap_sides');
    if (!swap) throw new Error('Missing swap after opening turn');
    jest.advanceTimersByTime(4200);
    expect(balances()).toEqual([608000, 595800]);
    expect((await engine.makeMove(swap)).success).toBe(true);
    expect(engine.getGameState().players.map((p) => p.id)).toEqual(['p2', 'p1']);
    expect(balances(false)).toEqual([608000, 595800]);
    expect(clocks.activeTimerCount).toBe(1);
    expect(clocks.hasActiveTimer(2)).toBe(true);
    jest.advanceTimersByTime(300);
    expect(balances()).toEqual([608000, 595500]);
    engine.stopClocks();
  });

  it('charges the last departing player only once when leaving on turn', async () => {
    const { engine, balances, clocks } = timedGame(3);
    expect((await engine.playOnWithout(3)).success).toBe(true);
    jest.advanceTimersByTime(4200);
    expect((await engine.playOnWithout(1)).gameResult).toMatchObject({
      winner: 2,
      reason: 'resignation',
    });
    expect(clocks.activeTimerCount).toBe(0);
    expect(balances(false)).toEqual([595800, 600000, 600000]);
  });

  it('leaves a rejected exit alone and keeps a real timeout at zero', () => {
    const { engine, balances, clocks } = timedGame();
    jest.advanceTimersByTime(4200);
    expect(engine.resignPlayer(99).success).toBe(false);
    expect(clocks.hasActiveTimer(1)).toBe(true);
    expect(balances()).toEqual([595800, 600000]);
    expect(engine.forfeitGame('1').gameResult?.reason).toBe('timeout');
    expect(balances(false)).toEqual([0, 600000]);
  });

  it.each(['1', 'p1'])('identifies the actual loser on expiry for %s', (loser) => {
    const engine = new GameEngine('expired', 'square8', players, timeControl, false);
    engine.startGame();
    const result = engine.forfeitGame(loser);
    expect(result.gameResult).toMatchObject({ winner: 2, reason: 'timeout' });
    expect(engine.getGameState().players[0].timeRemaining).toBe(0);
    expect(engine.forfeitGame('2').success).toBe(false);
    expect(engine.getGameState().winner).toBe(2);
  });

  it('never invents a winner from an unknown clock owner', () => {
    const engine = new GameEngine('unknown', 'square8', players, timeControl, false);
    engine.startGame();
    expect(engine.forfeitGame('someone-else').success).toBe(false);
    expect(engine.getGameState().gameStatus).toBe('active');
  });

  it.each(['hex8', 'square8'] as const)(
    'projects elapsed time on %s rejoin without changing stored clocks',
    (board) => {
      jest.setSystemTime(0);
      const engine = new GameEngine(
        'rejoin',
        board,
        players.map((p) => ({ ...p })),
        timeControl,
        false
      );
      const live = () =>
        engine.getGameState({ liveClocks: true }).players.map((p) => p.timeRemaining);
      const clocks = new ClockManager({ onTimeout: () => undefined, disableTimers: false });
      Object.assign(engine, { clockManager: clocks });
      engine.startGame();
      try {
        const original = engine.getGameState().players.map((p) => p.timeRemaining);
        jest.advanceTimersByTime(4200);
        expect(live()).toEqual([original[0] - 4200, original[1]]);
        expect(live()).toEqual([original[0] - 4200, original[1]]);
        expect(engine.getGameState().players.map((p) => p.timeRemaining)).toEqual(original);
        expect(clocks.hasActiveTimer(1)).toBe(true);
        jest.advanceTimersByTime(1200);
        engine.pauseGame();
        expect(live()).toEqual([original[0] - 5400, original[1]]);
        jest.advanceTimersByTime(2000);
        expect(live()).toEqual([original[0] - 5400, original[1]]);
        engine.resumeGame();
        jest.advanceTimersByTime(350);
        expect(live()).toEqual([original[0] - 5750, original[1]]);
      } finally {
        engine.stopClocks();
      }
    }
  );

  it('does not expose negative time when a timer waits on a lock or add time on a backwards clock change', () => {
    const engine = new GameEngine(
      'held',
      'hex8',
      players.map((p) => ({ ...p })),
      timeControl,
      false
    );
    const manager = new ClockManager({
      onTimeout: () => undefined,
      disableTimers: false,
      withLock: async () => {},
    });
    Object.assign(engine, { clockManager: manager });
    const at = Date.now();
    engine.startGame();
    const remaining = () => engine.getGameState({ liveClocks: true }).players[0].timeRemaining;
    try {
      jest.setSystemTime(at - 1000);
      expect(remaining()).toBe(600_000);
      jest.setSystemTime(at);
      jest.advanceTimersByTime(600_200);
      expect(remaining()).toBe(0);
      expect(manager.hasActiveTimer(1)).toBe(true);
    } finally {
      engine.stopClocks();
    }
  });

  it.each([
    ['two timed steps', 1000, 2000, 607_000],
    ['instant turn', 0, 0, 610_000],
    ['instant last step', 4200, 0, 605_800],
    ['stopped clock', 4200, 0, 595_800],
  ] as const)(
    'credits only a completed timed turn with %s',
    async (scenario, placementMs, movementMs, expected) => {
      const { engine, clocks, balances } = timedGame();
      try {
        jest.advanceTimersByTime(placementMs);
        const placement = engine.getValidMoves(1).find((move) => move.type === 'place_ring');
        if (!placement) throw new Error('Missing opening placement');
        expect((await engine.makeMove(placement)).success).toBe(true);
        expect(balances(false)).toEqual([600_000 - placementMs, 600_000]);

        if (scenario === 'stopped clock') engine.stopClocks();
        if (movementMs) jest.advanceTimersByTime(movementMs);
        const movement = engine.getValidMoves(1).find((move) => move.type === 'move_stack');
        if (!movement) throw new Error('Missing opening movement');
        expect((await engine.makeMove(movement)).success).toBe(true);
        expect(clocks.hasActiveTimer(2)).toBe(true);
        expect(balances(false)).toEqual([expected, 600_000]);
      } finally {
        engine.stopClocks();
      }
    }
  );

  it('does not revive a zero balance when settling a completed turn', () => {
    const { engine, balances } = timedGame();
    try {
      const saved = engine.getGameState().players;
      saved[0].timeRemaining = 0;
      engine.restorePlayerClocks(saved);
      engine['settlePlayerClock'](1, true);
      expect(balances(false)).toEqual([0, 600_000]);
    } finally {
      engine.stopClocks();
    }
  });
});
