/** Whole games with the rules of a new game, on the server engine and the shared rules side by side. */
import { BoardManager } from '../../src/server/game/BoardManager';
import { GameEngine } from '../../src/server/game/GameEngine';
import { RuleEngine } from '../../src/server/game/RuleEngine';
import { hashGameState, pointsOf, pointsTarget } from '../../src/shared/engine';
import { processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { rulesForNewGame, type RulesChoice } from '../../src/shared/engine/standardRules';
import type { BoardType, GameState, Move, Player } from '../../src/shared/types/game';
import { SeededRNG } from '../../src/shared/utils/rng';

const copy = (state: GameState): GameState => ({
  ...state,
  players: state.players.map((p) => ({ ...p })),
});

async function play(boardType: BoardType, count: number, seed: number, choice?: RulesChoice) {
  const rules = rulesForNewGame(boardType, count, choice);
  const rings = rules.ringsPerPlayer ?? 18;
  const players = Array.from(
    { length: count },
    (_, i) =>
      ({
        id: `p${i + 1}`,
        username: `Player ${i + 1}`,
        playerNumber: i + 1,
        type: 'human',
        isReady: true,
        timeRemaining: 600000,
        ringsInHand: rings,
        eliminatedRings: 0,
        territorySpaces: 0,
      }) as Player
  );
  const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
  const engine = new GameEngine(
    `s${seed}`,
    boardType,
    players,
    time,
    false,
    undefined,
    seed,
    rules
  );
  engine.startGame();
  const ruleEngine = new RuleEngine(new BoardManager(boardType), boardType);
  const rng = new SeededRNG(seed);
  let shared = copy(engine.getGameState());
  let seen = 0;
  let mostRings = 0;
  let steps = 0;
  try {
    for (; steps < 1500 && engine.getGameState().gameStatus === 'active'; steps++) {
      const moves = engine.getValidMoves(engine.getGameState().currentPlayer);
      if (moves.length === 0) throw new Error(`no moves in ${engine.getGameState().currentPhase}`);
      if (engine.getGameState().currentPhase === 'ring_placement') {
        const places = (list: Move[]) => list.filter((m) => m.type === 'place_ring').length;
        expect(places(ruleEngine.getValidMoves(engine.getGameState()))).toBe(places(moves));
      }
      // Three rings at a time where possible, so that more than 18 rings get on the board.
      const big = moves.filter((m) => m.placementCount === 3);
      const pool = big.length ? big : moves;
      const move = pool[Math.floor(rng.next() * pool.length)];
      const { id: _id, timestamp: _time, moveNumber: _number, ...plain } = move;
      const made = await engine.makeMove(plain as Move);
      if (!made.success) throw new Error(`${made.error}: ${JSON.stringify(plain)}`);
      const now = engine.getGameState();
      // The server also records the steps it takes by itself.
      for (let at = seen; at < now.moveHistory.length; at++) {
        shared = {
          ...processTurn(shared, now.moveHistory[at]).nextState,
          moveHistory: now.moveHistory.slice(0, at + 1),
        };
      }
      seen = now.moveHistory.length;
      expect(pointsOf(shared)).toEqual(pointsOf(now));
      expect(shared.board.stacks.size).toBe(now.board.stacks.size);
      expect(shared.currentPlayer).toBe(now.currentPlayer);
      if (now.gameStatus === 'active') expect(hashGameState(shared)).toBe(hashGameState(now));
      const own = [...now.board.stacks.values()].flatMap((s) => s.rings).filter((r) => r === 1);
      mostRings = Math.max(mostRings, own.length);
    }
  } finally {
    (
      engine as unknown as { clockManager?: { stopAllTimers?: () => void } }
    ).clockManager?.stopAllTimers?.();
  }
  return { state: engine.getGameState(), mostRings, steps };
}

describe('server games with the rules of a new game', () => {
  it.each([
    ['square8', 2, undefined],
    ['square8', 2, { claim: 'last-stack' }],
    ['square8', 3, undefined],
    ['square8', 4, undefined],
    ['square8', 3, { landTarget: true }],
    ['square8', 4, { claimStacks: true }],
    ['hex8', 4, { landTarget: true, claimStacks: true }],
    ['square8', 2, { realMoves: true }],
    ['square8', 2, { leaveRing: true }],
    ['hex8', 2, undefined],
    ['hex8', 2, { claim: 'last-stack' }],
    ['hex8', 3, undefined],
    ['hex8', 4, undefined],
  ] as const)(
    '%s with %i players and %j end as the shared rules say',
    async (board, n, choice) => {
      let scored = 0;
      let most = 0;
      for (const seed of [1, 2]) {
        const { state, mostRings } = await play(board, n, seed, choice);
        expect(state.gameStatus).toBe('completed');
        const points = pointsOf(state);
        const winnerAt = points.findIndex((p) => p >= pointsTarget(state));
        if (winnerAt >= 0) expect(state.winner).toBe(winnerAt + 1);
        scored += Math.max(...points);
        most = Math.max(most, mostRings);
      }
      expect(scored).toBeGreaterThan(0);
      if (n === 2 && board === 'square8') expect(most).toBeGreaterThan(18);
    },
    120000
  );
});
