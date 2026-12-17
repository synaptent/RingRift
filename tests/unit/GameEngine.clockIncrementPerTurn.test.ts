/**
 * The clock increment is added once per turn, when play passes to another
 * player, not after every step (placement, movement, decisions) of a turn.
 */
import { GameEngine } from '../../src/server/game/GameEngine';
import { ClockManager } from '../../src/server/game/managers/ClockManager';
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

  it('adds no increment between steps of one player turn, one when the turn passes', () => {
    const engine = new GameEngine('clock-inc', 'square8', players, timeControl, false);
    const e = engine as any;
    // Timers are off in the test environment; use a live clock for this test.
    e.clockManager = new ClockManager({ onTimeout: () => undefined, disableTimers: false });
    const p1 = () => e.gameState.players.find((p: Player) => p.playerNumber === 1);
    const start = p1().timeRemaining;
    e.startPlayerTimer(1);

    jest.advanceTimersByTime(1_000);
    e.transitionPlayerTimer(1, 1); // placement -> movement, same player
    expect(p1().timeRemaining).toBe(start - 1_000);

    jest.advanceTimersByTime(2_000);
    e.transitionPlayerTimer(1, 2); // turn passes to player 2
    expect(p1().timeRemaining).toBe(start - 3_000 + 10_000);
    e.clockManager.stopAllTimers();
  });
});
