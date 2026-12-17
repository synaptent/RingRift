import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadGuestReview } from '../../../src/client/services/gameReview';
import { getGuestGame, type LocalGameRecord } from '../../../src/client/services/LocalGameStorage';
import { SeededRNG } from '../../../src/shared/utils/rng';
import { summarizeBoard } from '../../../src/shared/engine/core';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({ getGuestGame: jest.fn() }));

describe('offline replay through the production sandbox', () => {
  afterEach(() => jest.restoreAllMocks());
  it.each(['hex8', 'square8'] as const)(
    'reconstructs every action of a complete local %s game',
    async (boardType) => {
      const rng = new SeededRNG(8126);
      jest.spyOn(Math, 'random').mockImplementation(() => rng.next());
      const engine = new ClientSandboxEngine({
        config: { boardType, numPlayers: 2, playerKinds: ['ai', 'ai'], aiDifficulties: [2, 2] },
        interactionHandler: {
          requestChoice: async () => {
            throw new Error('No human in this game');
          },
        },
      });
      engine.configureOpponents(true);
      const initialState = engine.getGameState();
      let state = initialState;
      const boards = new Map([[0, summarizeBoard(state.board)]]);
      for (let step = 0; step < 500 && state.gameStatus === 'active'; step++) {
        const previous = state.moveHistory.length;
        await engine.maybeRunAITurn(() => rng.next());
        state = engine.getGameState();
        expect(state.moveHistory.length).toBeGreaterThan(previous);
        boards.set(state.moveHistory.length, summarizeBoard(state.board));
      }
      expect(state.gameStatus).toBe('completed');
      const { reason, winner } = engine.getVictoryResult()!;
      const saved: LocalGameRecord = {
        id: 'local-game',
        initialState,
        finalState: state,
        moves: state.moveHistory,
        synced: false,
        createdAt: new Date(0).toISOString(),
        metadata: {
          gameId: state.id,
          boardType,
          playerTypes: ['ai', 'ai'],
          localOnly: true,
          numPlayers: 2,
          source: 'sandbox',
          victoryReason: reason,
          winnerPlayerNumber: winner ?? null,
        },
      };
      jest.mocked(getGuestGame).mockResolvedValue(saved);
      const review = await loadGuestReview(saved.id);
      for (const [index, expected] of boards)
        expect(summarizeBoard(review.boardAt(index)!)).toEqual(expected);
      for (let i = 0; i <= review.moves.length; i++) {
        const snapshot = engine.getStateAtMoveIndex(i);
        expect({ i, board: summarizeBoard(review.boardAt(i)!) }).toEqual({
          i,
          board: snapshot && summarizeBoard(snapshot.board),
        });
      }
      expect(review.moves).toHaveLength(state.moveHistory.length);
      expect(review.boardAt(review.moves.length + 1)).toBeNull();

      const mismatch = {
        ...state,
        moveHistory: state.moveHistory.map((move, i) => (i === 0 ? { ...move, player: 2 } : move)),
      };
      jest.mocked(getGuestGame).mockResolvedValue({ ...saved, finalState: mismatch });
      await expect(loadGuestReview(saved.id)).rejects.toThrow(/move 1/);
      const wrongSeats = {
        ...state,
        players: state.players.map((player, i) => ({ ...player, id: state.players[1 - i].id })),
      };
      jest.mocked(getGuestGame).mockResolvedValue({ ...saved, finalState: wrongSeats });
      await expect(loadGuestReview(saved.id)).rejects.toThrow(/recorded/);
      jest.mocked(getGuestGame).mockResolvedValue({ ...saved, moves: saved.moves.slice(1) });
      await expect(loadGuestReview(saved.id)).rejects.toThrow(/incomplete/);
      const altered = saved.moves.map((move, i) =>
        i === 0 ? { ...(move as object), player: 2 } : move
      );
      jest.mocked(getGuestGame).mockResolvedValue({ ...saved, moves: altered });
      await expect(loadGuestReview(saved.id)).rejects.toThrow(/move 1/);
    },
    20000
  );
});
