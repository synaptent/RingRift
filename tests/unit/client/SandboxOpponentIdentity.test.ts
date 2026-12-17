/** @jest-environment jsdom */
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import type { SandboxOpponents } from '../../../src/client/utils/aiOpponent';

const handler = { requestChoice: jest.fn() };
function makeGame() {
  return new ClientSandboxEngine({
    config: { boardType: 'hex8', numPlayers: 2, playerKinds: ['ai', 'ai'], aiDifficulties: [9, 8] },
    interactionHandler: handler,
  });
}

describe('consent and displayed sandbox opponent identity', () => {
  afterEach(() => jest.restoreAllMocks());
  it('keeps the requested level separate from the agreed local opponent', () => {
    const game = makeGame();
    game.configureOpponents(true);
    expect(game.getGameState().players[0].aiProfile).toEqual({
      mode: 'local_heuristic',
      difficulty: 9,
      localAfterMove: 0,
    });
    expect(game.getGameState().players[1].aiProfile).toEqual({
      mode: 'local_heuristic',
      difficulty: 8,
      localAfterMove: 0,
    });
  });
  it('never shows a service strength badge alongside a local AI label', () => {
    const state = makeGame().getGameState();
    state.players[0].aiProfile = { mode: 'local_heuristic', difficulty: 9 };
    const { players } = toHUDViewModel(state, {
      connectionStatus: 'connected',
      lastHeartbeatAt: null,
      isSpectator: false,
    });
    expect(players[0].aiInfo.aiTypeLabel).toBe('Weaker local AI');
    expect(players[0].aiInfo.difficulty).toBeUndefined();
    expect(players[0].aiInfo.difficultyLabel).toBeUndefined();
    expect(players[1].aiInfo.difficulty).toBe(8);
  });
  it('retains the first accepted boundary by identity without changing the opening or other AI', async () => {
    const game = makeGame();
    game.configureOpponents(false);
    const start = game.getGameState();
    const policy = (game as unknown as { opponents: SandboxOpponents }).opponents;
    const ask = () =>
      policy.request(
        start.players[1].id,
        8,
        async () => null,
        () => false
      );
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);
    const state = (game as unknown as { gameState: typeof start }).gameState;
    state.moveHistory.push({ type: 'place_ring' } as (typeof state.moveHistory)[number]);
    await ask();
    state.moveHistory.push({ type: 'move_stack' } as (typeof state.moveHistory)[number]);
    await ask();
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(start.players[1].aiProfile?.mode).toBe('service');
    const end = game.getGameState();
    expect(end.players[0].aiProfile?.mode).toBe('service');
    expect(end.players[1].aiProfile).toEqual({
      mode: 'local_heuristic',
      difficulty: 8,
      localAfterMove: 1,
    });
  });
  it('does not inherit a stale service profile into the human seat in a scenario', () => {
    const game = makeGame();
    const snapshot = game.getSerializedState();
    game.initFromSerializedState(snapshot, ['human', 'ai'], handler, [4, 3]);
    const state = game.getGameState();
    expect(state.players[0].aiProfile).toBeUndefined();
    expect(state.players[1].aiProfile).toEqual({ mode: 'service', difficulty: 3 });
  });
});
