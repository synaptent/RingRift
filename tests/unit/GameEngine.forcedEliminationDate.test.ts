/** A forced elimination was saved with the date 1 January 1970. */
import { GameEngine } from '../../src/server/game/GameEngine';
import { addStack, createTestGameState, pos } from '../utils/fixtures';

it('records a forced elimination with the time it was played', async () => {
  // Player 1 has no rings in hand, and one stack too tall to move on this board.
  const state = createTestGameState({
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'territory_processing',
    gameStatus: 'active',
  });
  state.players = state.players.map((p) => ({
    ...p,
    isReady: true,
    ringsInHand: p.playerNumber === 1 ? 0 : p.ringsInHand,
  }));
  addStack(state.board, pos(3, 3), 1, 8);
  addStack(state.board, pos(6, 6), 2, 2);

  const engine = new GameEngine('forced-elimination-date', 'square8', state.players, {
    type: 'classical',
    initialTime: 600000,
    increment: 0,
  });
  Object.assign(engine, { gameState: state });

  const start = Date.now();
  const result = await engine.makeMove({
    type: 'no_territory_action',
    player: 1,
    to: pos(0, 0),
    thinkTime: 0,
  });
  const end = Date.now();

  expect(result.error).toBeUndefined();
  const dates = engine
    .getGameState()
    .moveHistory.filter((m) => m.type === 'forced_elimination')
    .map((m) => m.timestamp.getTime());
  expect(dates).toHaveLength(1);
  expect(dates[0]).toBeGreaterThanOrEqual(start);
  expect(dates[0]).toBeLessThanOrEqual(end);
});
