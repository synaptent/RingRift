import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import { startsNextTurn } from '../../src/shared/engine/turnStartLps';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import type { Move } from '../../src/shared/types/game';

const [game] = JSON.parse(
  readFileSync(resolve(__dirname, '../fixtures/search-qualification/lone-seat.json'), 'utf8')
) as { moves: Move[]; after_terminal: Move[]; seed: number }[];
function revive(move: Move): Move {
  return { ...move, id: String(move.moveNumber), timestamp: new Date(0), thinkTime: 0 };
}
const interactionHandler: SandboxInteractionHandler = {
  async requestChoice() {
    throw new Error('unexpected automatic choice');
  },
};

test('a new turn for the same seat counts, a swap and a host notification do not', () => {
  const state = new CanonicalReplayEngine({
    gameId: 'sole',
    boardType: 'square8',
    numPlayers: 4,
  }).getState();
  expect(startsNextTurn(state, { type: 'swap_sides', player: state.currentPlayer })).toBe(false);
  expect(startsNextTurn(state, { type: 'timeout', player: 2 })).toBe(false);
  expect(
    startsNextTurn(
      { ...state, currentPhase: 'chain_capture' },
      { type: 'overtaking_capture', player: 1 }
    )
  ).toBe(false);
  expect(startsNextTurn(state, { type: 'forced_elimination', player: 1 })).toBe(true);
});

test('server replay and a sandbox reloaded with only seat 3 left agree when it runs out of rings', async () => {
  expect(game.seed).toBe(54004);
  const reader = new CanonicalReplayEngine({
    gameId: 'sole',
    boardType: 'square8',
    numPlayers: 4,
    strictReplay: true,
  });
  for (const m of game.moves.slice(0, 225)) {
    const result = await reader.applyMove(revive(m));
    if (!result.success) throw new Error('Move ' + m.moveNumber + ': ' + result.error);
  }
  expect(reader.getState()).toMatchObject({
    currentPlayer: 3,
    currentPhase: 'ring_placement',
    gameStatus: 'active',
  });
  const engine = new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 4,
      playerKinds: ['human', 'human', 'human', 'human'],
    },
    interactionHandler,
    traceMode: false,
  });
  engine.initFromSerializedState(
    serializeGameState(reader.getState()),
    ['human', 'human', 'human', 'human'],
    interactionHandler
  );
  expect(engine.getLpsTrackingState().consecutiveExclusiveRounds).toBe(1);
  // The recording stopped at action 229 with a win for seat 3. That seat still owed
  // a third round (R172), and has no ring left to start the turn after it. Player 1
  // then wins the tie-break on territory (R173).
  const lastRounds = [...game.moves.slice(225), ...game.after_terminal];
  expect(lastRounds).toHaveLength(8);
  for (const m of lastRounds) {
    expect(reader.getVictoryResult()).toBeNull();
    expect((await reader.applyMove(revive(m))).success).toBe(true);
    // The sandbox records the empty line and territory steps itself.
    if (!m.type.startsWith('no_')) await engine.applyCanonicalMove(revive(m));
  }
  expect(reader.getVictoryResult()).toMatchObject({ winner: 1, reason: 'territory_control' });
  expect(engine.getGameState()).toMatchObject({ winner: 1, gameStatus: 'completed' });
  const extra = { ...revive(game.after_terminal[0]), moveNumber: 234 };
  expect((await reader.applyMove(extra)).success).toBe(false);
});
