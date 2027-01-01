/** @jest-environment jsdom */
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { BestOfTwo } from '../../../src/client/sandbox/bestOfTwo';
import { getSandboxAiDiagnostics } from '../../../src/client/sandbox/sandboxAiDiagnostics';
import { rulesForNewGame, type RulesChoice } from '../../../src/shared/engine/standardRules';
import type { BoardType } from '../../../src/shared/types/game';

const boards: BoardType[] = ['square8', 'square10', 'square19', 'hex8', 'hexagonal'];
const cases: [BoardType, number, RulesChoice][] = boards.flatMap((board) =>
  [2, 3, 4].map((n) => [board, n, {}] as [BoardType, number, RulesChoice])
);
cases.push(
  ['square8', 2, { edges: 'sides' }],
  ['square8', 2, { edges: 'corners' }],
  ['square8', 2, { leaveRing: true }]
);
function make(boardType: BoardType, numPlayers: number, rules: RulesChoice) {
  return new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers,
      playerKinds: Array(numPlayers).fill('ai'),
      aiDifficulties: Array(numPlayers).fill(7),
      rulesOptions: rulesForNewGame(boardType, numPlayers, rules),
    },
    interactionHandler: {
      requestChoice: async () => {
        throw Error('unexpected human choice');
      },
    },
  });
}
it.each(cases)(
  'Best of two plays a legal opening turn for each seat on %s with %i players %j',
  async (board, n, rules) => {
    const engine = make(board, n, rules);
    engine.configureOpponents(true, 'best_of_2');
    const seen = new Set<number>();
    for (let i = 0; i < n * 12 && seen.size < n; i++) {
      const start = engine.getGameState();
      const player = start.players[start.currentPlayer - 1];
      expect(player.username).toBe('Best of two');
      expect(player.aiProfile?.mode).toBe('local_heuristic');
      expect(player.aiDifficulty).toBe(7);
      await engine.maybeRunAITurn();
      const after = engine.getGameState();
      expect(after.moveHistory.length).toBeGreaterThan(start.moveHistory.length);
      if (after.currentPlayer !== start.currentPlayer) seen.add(start.currentPlayer);
    }
    expect(seen.size).toBe(n);
    // A diagnostic would tell the newcomer that the opponent is weaker than usual.
    expect(getSandboxAiDiagnostics()).toEqual({});
  },
  15000
);
it('uses two candidate turns and keeps the live position untouched', () => {
  const engine = make('square8', 2, {});
  const s = engine.getGameState();
  const choices = engine.getValidMoves(1);
  const before = new Map(s.board.stacks);
  const random = jest.fn(() => 0.35);
  const plan = new BestOfTwo(random);
  const m = plan.choose(s, choices);
  expect(choices).toContain(m);
  expect(random.mock.calls.length).toBeGreaterThanOrEqual(4);
  expect(engine.getGameState().moveHistory).toHaveLength(0);
  expect(s.board.stacks).toEqual(before);
});

it.each([
  [1, 4, 1],
  [4, 1, 0],
])(
  'compares exactly two possible gains %i and %i and chooses the better one',
  (left, right, chosen) => {
    const e = make('square8', 2, {});
    const state = e.getGameState();
    const choices = e.getValidMoves(1).slice(0, 2);
    const orchestrator = jest.requireActual(
      '../../../src/shared/engine/orchestration/turnOrchestrator'
    );
    const play = jest.spyOn(orchestrator, 'processTurn').mockImplementation((_, m) => ({
      nextState: {
        ...state,
        currentPlayer: 2,
        turnPoints: { points: [m === choices[0] ? left : right, 0], ringsAtTurnStart: 0 },
      },
    }));
    try {
      const random = jest.fn().mockReturnValueOnce(0).mockReturnValueOnce(0.9);
      const bot = new BestOfTwo(random);
      expect(bot.choose(state, choices)).toBe(choices[chosen]);
      expect(play).toHaveBeenCalledTimes(2);
      expect(play.mock.calls.map((c) => c[0])).toEqual([state, state]);
    } finally {
      play.mockRestore();
    }
  }
);
