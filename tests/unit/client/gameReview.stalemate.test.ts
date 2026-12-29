import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadGuestReview, loadSandboxReview } from '../../../src/client/services/gameReview';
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
  return { saved, rawReason: raw.victoryResult?.reason, sandbox };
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

describe('forced payment in practice review', () => {
  it('verifies the forced payment against the actual sandbox snapshots', async () => {
    const { saved, sandbox } = await finalAction();
    const frame = (index: number) => sandbox.getStateAtMoveIndex(index);
    expect(frame(0)?.currentPhase).toBe('forced_elimination');
    const review = await loadSandboxReview(saved.finalState, frame, sandbox.getVictoryResult());
    expect(review.boardAt(1)).toEqual(saved.finalState.board);
  });

  it.each(['[null]', '{"0":{"player":4,"count":1},"length":1}'])(
    'rejects a malformed payment %s at the original move number',
    async (json) => {
      const { saved } = await finalAction();
      const { initialState, finalState } = saved;
      const entry = finalState.history[0];
      const action = { ...entry.action, eliminatedRings: JSON.parse(json) };
      finalState.history = [{ ...entry, action }];
      await expect(
        loadSandboxReview(finalState, (step) => (step ? finalState : initialState))
      ).rejects.toThrow(/move 1.*forced elimination/i);
      jest.mocked(getGuestGame).mockResolvedValue(saved);
      await expect(loadGuestReview(saved.id)).rejects.toThrow(/move 1.*forced elimination/i);
    }
  );

  it.each(['moves', 'history', 'both'])(
    'rejects a two-ring payment from a one-ring stack in %s',
    async (list) => {
      const { saved } = await finalAction();
      const { initialState, finalState } = saved;
      const payment = { eliminatedRings: [{ player: 4, count: 2 }] };
      const entry = finalState.history[0];
      const changed = {
        ...finalState,
        moveHistory:
          list === 'history'
            ? finalState.moveHistory
            : [{ ...finalState.moveHistory[0], ...payment }],
        history:
          list === 'moves'
            ? finalState.history
            : [{ ...entry, action: { ...entry.action, ...payment } }],
      };
      await expect(
        loadSandboxReview(changed, (step) => (step ? finalState : initialState))
      ).rejects.toThrow(/move 1.*forced elimination/i);
    }
  );

  it.each(['stored moves', 'final moves', 'history'])(
    'rejects an impossible stack height in %s when reopening a guest game',
    async (list) => {
      const { saved } = await finalAction();
      const { finalState } = saved;
      const move = finalState.moveHistory[0];
      const source = { eliminationFromStack: { position: move.to, capHeight: 1, totalHeight: 3 } };
      const badMove = { ...move, ...source };
      if (list === 'stored moves') saved.moves = [badMove];
      if (list === 'final moves') finalState.moveHistory = [badMove];
      if (list === 'history') {
        const entry = finalState.history[0];
        finalState.history = [{ ...entry, action: { ...entry.action, ...source } }];
      }
      jest.mocked(getGuestGame).mockResolvedValue(saved);
      await expect(loadGuestReview(saved.id)).rejects.toThrow(/move 1.*forced elimination/i);
    }
  );

  it('permits an omitted payment in one list when the other matches the opening stack', async () => {
    const { saved } = await finalAction();
    const { initialState, finalState } = saved;
    const move = { ...finalState.moveHistory[0] };
    delete move.eliminatedRings;
    const entry = finalState.history[0];
    finalState.history = [
      { ...entry, action: { ...entry.action, eliminatedRings: [{ player: 4, count: 1 }] } },
    ];
    finalState.moveHistory = [move];
    saved.moves = finalState.moveHistory;
    const review = await loadSandboxReview(finalState, (step) =>
      step ? finalState : initialState
    );
    expect(review.boardAt(1)).toEqual(finalState.board);
    jest.mocked(getGuestGame).mockResolvedValue(saved);
    expect((await loadGuestReview(saved.id)).boardAt(1)).toEqual(finalState.board);
  });
});
