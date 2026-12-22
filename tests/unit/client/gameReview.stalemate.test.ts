import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadGuestReview } from '../../../src/client/services/gameReview';
import { getGuestGame, type LocalGameRecord } from '../../../src/client/services/LocalGameStorage';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { processTurn } from '../../../src/shared/engine/orchestration/turnOrchestrator';
import {
  createTestGameState,
  createTestPlayer,
  addStack,
  addCollapsedSpace,
} from '../../utils/fixtures';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({ getGuestGame: jest.fn() }));

// One legal action left. Territory and elimination totals tie for seats 1 and 4,
// and seat 4 acts last, so RR-CANON-R173 decides it. There is no seat-number
// fallback. The control reaches the ring target.
async function finalAction(ringWin = false) {
  const eliminated = ringWin ? [13, 13, 13, 29] : [17, 17, 17, 17];
  const playerKinds: ('human' | 'ai')[] = ['human', 'human', 'human', 'human'];
  const players = [1, 2, 3, 4].map((n) =>
    createTestPlayer(n, {
      type: 'human',
      ringsInHand: n === 4 ? 0 : 1,
      eliminatedRings: eliminated[n - 1],
      territorySpaces: n === 1 || n === 4 ? 31 : n === 3 ? 1 : 0,
    })
  );
  const state = createTestGameState({
    players,
    maxPlayers: 4,
    boardType: 'square8',
    currentPlayer: 4,
    currentPhase: 'forced_elimination',
    totalRingsInPlay: 72,
    totalRingsEliminated: 68,
    victoryThreshold: 30,
    territoryVictoryThreshold: 17,
  });
  state.board.eliminatedRings = Object.fromEntries(
    players.map((p) => [p.playerNumber, p.eliminatedRings])
  );
  for (let i = 0; i < 63; i++)
    addCollapsedSpace(state.board, { x: i % 8, y: Math.floor(i / 8) }, i < 31 ? 1 : i < 62 ? 4 : 3);
  addStack(state.board, { x: 7, y: 7 }, 4);
  const interactionHandler = {
    requestChoice: async () => {
      throw new Error('No choice expected');
    },
  };
  const sandbox = new ClientSandboxEngine({
    config: { boardType: 'square8', numPlayers: 4, playerKinds },
    interactionHandler,
  });
  sandbox.initFromSerializedState(serializeGameState(state), playerKinds, interactionHandler);
  const initialState = sandbox.getGameState();
  const actions = sandbox.getValidMoves(4);
  expect(actions.map((m) => m.type)).toEqual(['forced_elimination']);
  const action = actions[0];
  const raw = processTurn(initialState, action, {
    skipAutoLineProcessing: true,
    skipSingleTerritoryAutoProcess: true,
  });
  await sandbox.applyCanonicalMove(action);
  const finalState = sandbox.getGameState();
  const result = sandbox.getVictoryResult();
  if (!result) throw new Error('missing sandbox result');
  const saved: LocalGameRecord = {
    id: 'fixture',
    initialState,
    finalState,
    moves: finalState.moveHistory,
    synced: false,
    createdAt: new Date(0).toISOString(),
    metadata: {
      source: 'sandbox',
      boardType: 'square8',
      numPlayers: 4,
      playerTypes: playerKinds,
      gameId: initialState.id,
      localOnly: true,
      skipServerSync: true,
      syncPolicy: 'local_only',
      victoryReason: result.reason,
      winnerPlayerNumber: result.winner ?? null,
    },
  };
  expect(raw.nextState.winner).toBe(finalState.winner);
  expect(finalState.winner).toBe(4);
  expect(finalState.moveHistory).toHaveLength(1);
  expect(finalState.board.stacks.size).toBe(0);
  return { saved, rawReason: raw.victoryResult?.reason };
}
describe('guest stalemate', () => {
  it('replays the exact terminal board through the guest reader', async () => {
    const { saved, rawReason } = await finalAction();
    expect(saved.metadata.victoryReason).toBe('last_player_standing');
    expect(saved.finalState.gameStatus).toBe('completed');
    jest.mocked(getGuestGame).mockResolvedValue(saved);
    const review = await loadGuestReview(saved.id);
    expect(review.boardAt(1)).toEqual(saved.finalState.board);
    expect(rawReason).toBe('last_player_standing');
  });

  it.each(['draw', 'ring_elimination', 'game_completed'])(
    'rejects a tiebreak mislabeled as %s',
    async (victoryReason) => {
      const { saved } = await finalAction();
      jest
        .mocked(getGuestGame)
        .mockResolvedValue({ ...saved, metadata: { ...saved.metadata, victoryReason } });
      await expect(loadGuestReview(saved.id)).rejects.toThrow(/outcome reason disagrees/);
    }
  );

  it('rejects an ordinary ring win mislabeled as game_completed', async () => {
    const { saved } = await finalAction(true);
    expect(saved.metadata.victoryReason).toBe('ring_elimination');
    jest.mocked(getGuestGame).mockResolvedValue(saved);
    await expect(loadGuestReview(saved.id)).resolves.toBeDefined();
    jest.mocked(getGuestGame).mockResolvedValue({
      ...saved,
      metadata: { ...saved.metadata, victoryReason: 'game_completed' },
    });
    await expect(loadGuestReview(saved.id)).rejects.toThrow(/outcome reason disagrees/);
  });

  it('checks a matching recorded winner and metadata against the replay', async () => {
    const { saved } = await finalAction();
    jest.mocked(getGuestGame).mockResolvedValue({
      ...saved,
      metadata: { ...saved.metadata, winnerPlayerNumber: 2 },
      finalState: { ...saved.finalState, winner: 2 },
    });
    await expect(loadGuestReview(saved.id)).rejects.toThrow(/winner disagrees/);
  });

  it('rejects a changed final score', async () => {
    const { saved } = await finalAction();
    saved.finalState.players[0].territorySpaces++;
    jest.mocked(getGuestGame).mockResolvedValue(saved);
    await expect(loadGuestReview(saved.id)).rejects.toThrow(/score disagrees/);
  });
});
