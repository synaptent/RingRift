import { loadGuestReview, loadSandboxReview } from '../../../src/client/services/gameReview';
import { getGuestGame } from '../../../src/client/services/LocalGameStorage';
import { reconstructStateAtMoveWithOptions } from '../../../src/shared/engine/replayHelpers';
import { createHistoryEntry } from '../../../src/shared/engine/historyHelpers';
import { scorePosition } from '../../../src/shared/engine/finalScore';
import type { GameState } from '../../../src/shared/types/game';
import type { GameRecord } from '../../../src/shared/types/gameRecord';
import source from '../../fixtures/hosted-recovery-712.json';
jest.mock('../../../src/client/services/LocalGameStorage', () => ({ getGuestGame: jest.fn() }));
const record = source as unknown as GameRecord;

// A restored game keeps the moves but restarts its structured history.
// Seat 2 pays a four-ring cap on the first move after this reload.
it('checks a resumed forced payment at its original move number', async () => {
  const frames: GameState[] = [];
  const end = reconstructStateAtMoveWithOptions(record, record.totalMoves, {
    onBeforeMove: (state) => frames.push(state),
  });
  frames.push(end);
  const history = end.moveHistory
    .map((move, i) => createHistoryEntry(frames[i], frames[i + 1], move))
    .slice(130);
  const read = (i: number) => frames[i];
  const result = {
    reason: 'last_player_standing' as const,
    winner: 1,
    finalScore: scorePosition(end),
  };
  const game = { ...end, history };
  const saved = {
    id: 'reload',
    initialState: frames[0],
    finalState: game,
    moves: game.moveHistory,
    synced: false,
    createdAt: source.startedAt,
    metadata: {
      source: 'sandbox',
      boardType: source.boardType,
      numPlayers: 2,
      playerTypes: frames[0].players.map((p) => p.type),
      victoryReason: result.reason,
      winnerPlayerNumber: result.winner,
    },
  };
  expect(history[0].action.eliminatedRings).toEqual([{ player: 2, count: 4 }]);
  jest.mocked(getGuestGame).mockResolvedValue(saved);
  expect((await loadGuestReview(saved.id)).boardAt(131)).toEqual(frames[131].board);
  expect((await loadSandboxReview(game, read, result)).boardAt(131)).toEqual(frames[131].board);
  // Reloading after this payment removes its structured entry. The source
  // in the complete move list must still agree with the pre-move frame.
  const changed = game.moveHistory.slice();
  const payment = changed[130];
  changed[130] = {
    ...payment,
    eliminationFromStack: { position: payment.to, capHeight: 1, totalHeight: 1 },
  };
  const late = { ...game, moveHistory: changed, history: history.slice(1) };
  jest.mocked(getGuestGame).mockResolvedValueOnce({ ...saved, moves: changed, finalState: late });
  await expect(loadGuestReview(saved.id)).rejects.toThrow(/move 131.*forced elimination/i);
  await expect(loadSandboxReview(late, read, result)).rejects.toThrow(
    /move 131.*forced elimination/i
  );

  history[0] = {
    ...history[0],
    action: { ...history[0].action, eliminatedRings: [{ player: 2, count: 1 }] },
  };
  await expect(loadSandboxReview(game, read, result)).rejects.toThrow(
    /move 131.*forced elimination/i
  );
  await expect(loadGuestReview(saved.id)).rejects.toThrow(/move 131.*forced elimination/i);
});
