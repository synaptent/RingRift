/**
 * Resuming a saved sandbox game keeps last-player-standing progress.
 * initFromSerializedState used to reset the round tracker, so a player one
 * round from an LPS win had to earn all three rounds again after a reload
 * (15 Dec rules survey R5). The tracker is rebuilt from the saved history.
 */
import {
  ClientSandboxEngine,
  type SandboxConfig,
  type SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import type { PlayerChoice, PlayerChoiceResponseFor } from '../../src/shared/types/game';
import { ZodSerializedGameStateSchema } from '../../src/shared/engine/contracts/validators';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';

const firstOption: SandboxInteractionHandler = {
  async requestChoice<TChoice extends PlayerChoice>(
    choice: TChoice
  ): Promise<PlayerChoiceResponseFor<TChoice>> {
    const c = choice as any;
    return {
      choiceId: c.id,
      playerNumber: c.playerNumber,
      choiceType: c.type,
      selectedOption: (c.options ?? [])[0],
    } as PlayerChoiceResponseFor<TChoice>;
  },
};

function makeEngine(config: SandboxConfig) {
  return new ClientSandboxEngine({ config, interactionHandler: firstOption, traceMode: false });
}

/** Deterministic pseudo-random choice. */
function lcg(seed: number) {
  let s = seed >>> 0;
  return (n: number) => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s % n;
  };
}

describe('ClientSandboxEngine resume keeps LPS round tracking', () => {
  beforeEach(() => {
    jest.spyOn(console, 'log').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => jest.restoreAllMocks());

  it.each([
    ['square8', 2, 7],
    ['square8', 3, 11],
    ['hex8', 2, 8],
    ['hex8', 3, 9],
  ] as const)('%s %ip', async (boardType, numPlayers, seed) => {
    const config: SandboxConfig = {
      boardType,
      numPlayers,
      playerKinds: Array.from({ length: numPlayers }, () => 'human' as const),
    };
    const engine = makeEngine(config);
    const pick = lcg(seed);
    for (let i = 0; i < 60; i++) {
      const state = engine.getGameState();
      if (state.gameStatus !== 'active') break;
      const moves = engine.getValidMoves(state.currentPlayer);
      if (moves.length === 0) break;
      await engine.applyCanonicalMove(moves[pick(moves.length)]);
    }
    const live = engine.getLpsTrackingState();
    expect(live.roundIndex).toBeGreaterThan(2);

    const resumed = makeEngine(config);
    resumed.initFromSerializedState(
      serializeGameState(engine.getGameState()),
      config.playerKinds,
      firstOption
    );
    expect(resumed.getLpsTrackingState()).toEqual(live);
    expect((resumed as any)._lpsState).toEqual((engine as any)._lpsState);
    const snapshots = (resumed as any)._stateSnapshots;
    expect(snapshots).toHaveLength(engine.getGameState().moveHistory.length);
    expect(
      snapshots.map((snapshot: { moveHistory: unknown[] }) => snapshot.moveHistory.length)
    ).toEqual(snapshots.map((_: unknown, i: number) => i + 1));
  });
});

it('retains a pending line payment across serialization and interactive reload', () => {
  const config: SandboxConfig = {
    boardType: 'square8',
    numPlayers: 2,
    playerKinds: ['human', 'human'],
  };
  const state = makeEngine(config).getGameState();
  state.currentPhase = 'line_processing';
  state.pendingLineRewardElimination = true;
  const wire = JSON.parse(JSON.stringify(serializeGameState(state)));
  const loaded = makeEngine(config);
  loaded.initFromSerializedState(wire, config.playerKinds, firstOption);
  expect(loaded.getGameState().pendingLineRewardElimination).toBe(true);
  expect((loaded as any)._pendingLineRewardElimination).toBe(true);
});

it('accepts a winner only on a terminal game_over snapshot in this round trip', () => {
  const state = makeEngine({
    boardType: 'square8',
    numPlayers: 2,
    playerKinds: ['human', 'human'],
  }).getGameState();
  const wire = serializeGameState({
    ...state,
    gameStatus: 'completed',
    currentPhase: 'game_over',
    winner: 2,
  });
  expect(ZodSerializedGameStateSchema.parse(wire)).toMatchObject({
    winner: 2,
    currentPhase: 'game_over',
  });
  expect(ZodSerializedGameStateSchema.safeParse({ ...wire, gameStatus: 'active' }).success).toBe(
    false
  );
});
