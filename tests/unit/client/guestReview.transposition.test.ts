import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadGuestReview } from '../../../src/client/services/gameReview';
import { getGuestGame, type LocalGameRecord } from '../../../src/client/services/LocalGameStorage';
import { summarizeBoard } from '../../../src/shared/engine/core';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({ getGuestGame: jest.fn() }));

async function recording(
  boardType: 'square8' | 'hex8',
  reverse: boolean
): Promise<LocalGameRecord> {
  const engine = new ClientSandboxEngine({
    config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: {
      requestChoice: async () => {
        throw new Error('Unexpected choice');
      },
    },
  });
  const initialState = engine.getGameState();
  const cell = (x: number, y: number) =>
    boardType === 'hex8' ? { x: x - 4, y, z: 4 - x - y } : { x, y };
  // Player one can visit the two origins in either order. Both ways leave
  // the same two markers and the same two stacks. Player two stays clear.
  const first = cell(0, 0);
  const second = cell(1, 1);
  for (const point of [
    reverse ? second : first,
    cell(0, 1),
    cell(6, 0),
    cell(6, boardType === 'hex8' ? -1 : 1),
    reverse ? first : second,
    cell(1, 0),
  ]) {
    await engine.handleHumanCellClick(point);
  }
  expect(engine.forfeitOnTime(2)).toBe(true);
  const finalState = engine.getGameState();
  expect(finalState.moveHistory).toHaveLength(12);
  expect(finalState.history).toHaveLength(12);
  return {
    id: 'local-game',
    initialState,
    finalState,
    moves: finalState.moveHistory,
    synced: false,
    createdAt: new Date(0).toISOString(),
    metadata: {
      gameId: finalState.id,
      boardType,
      playerTypes: ['human', 'human'],
      localOnly: true,
      numPlayers: 2,
      source: 'sandbox',
      victoryReason: 'timeout',
      winnerPlayerNumber: 1,
    },
  };
}

describe.each(['square8', 'hex8'] as const)('guest %s review', (boardType) => {
  it('rejects a different path to the same ending, even when both move lists agree', async () => {
    const original = await recording(boardType, false);
    const alternate = await recording(boardType, true);
    const firstBoard = async (saved: LocalGameRecord) => {
      jest.mocked(getGuestGame).mockResolvedValue(saved);
      const review = await loadGuestReview(saved.id);
      return review.boardAt(1)?.stacks;
    };
    expect(summarizeBoard(original.finalState.board)).toEqual(
      summarizeBoard(alternate.finalState.board)
    );
    expect(await firstBoard(original)).not.toEqual(await firstBoard(alternate));

    // Guest saves use the very same move array in both places.
    const moves = alternate.finalState.moveHistory;
    const crossed = {
      ...original,
      moves,
      finalState: { ...original.finalState, moveHistory: moves },
    };
    await expect(firstBoard(crossed)).rejects.toThrow(/replay move 1/i);
  });

  it('accepts regenerated action IDs and recordings with only a resumed history', async () => {
    const saved = await recording(boardType, false);
    const finalState = saved.finalState;
    const renamed = finalState.history.map((entry, i) => ({
      ...entry,
      action: { ...entry.action, id: 'regenerated-' + i },
    }));
    for (const history of [renamed, renamed.slice(8), []]) {
      jest
        .mocked(getGuestGame)
        .mockResolvedValue({ ...saved, finalState: { ...finalState, history } });
      const review = await loadGuestReview(saved.id);
      expect(review.boardAt(review.moves.length)?.stacks).toEqual(finalState.board.stacks);
    }
  });
});
