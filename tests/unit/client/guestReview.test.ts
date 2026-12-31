import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadGuestReview, loadSandboxReview } from '../../../src/client/services/gameReview';
import { getGuestGame, type LocalGameRecord } from '../../../src/client/services/LocalGameStorage';
import { SeededRNG } from '../../../src/shared/utils/rng';
import { pointsTarget } from '../../../src/shared/engine/multiplierScoring';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import { summarizeBoard } from '../../../src/shared/engine/core';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({ getGuestGame: jest.fn() }));

describe('offline replay through the production sandbox', () => {
  afterEach(() => jest.restoreAllMocks());
  it.each([
    ['hex8', true],
    ['square8', true],
    ['hex8', false],
    ['square8', false],
  ] as const)(
    'reconstructs every action of a complete local %s game (classic %s)',
    async (boardType, classic) => {
      const rng = new SeededRNG(8126);
      jest.spyOn(Math, 'random').mockImplementation(() => rng.next());
      const engine = new ClientSandboxEngine({
        config: {
          boardType,
          numPlayers: 2,
          playerKinds: ['ai', 'ai'],
          aiDifficulties: [2, 2],
          ...(classic ? {} : { rulesOptions: rulesForNewGame(boardType, 2) }),
        },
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
      const result = engine.getVictoryResult();
      if (!result) throw new Error('Expected a completed game');
      const { reason, winner } = result;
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
      const immediate = await loadSandboxReview(
        state,
        (step) => engine.getStateAtMoveIndex(step),
        result
      );
      expect([immediate.localReason, review.localReason]).toEqual([reason, reason]);
      const frame = (index: number) => {
        const board = review.boardAt(index);
        if (!board) throw new Error(`Missing board at action ${index}`);
        return summarizeBoard(board);
      };
      for (const [index, expected] of boards) expect(frame(index)).toEqual(expected);
      for (let i = 0; i <= review.moves.length; i++) {
        const snapshot = engine.getStateAtMoveIndex(i);
        expect({ i, board: frame(i) }).toEqual({
          i,
          board: snapshot && summarizeBoard(snapshot.board),
        });
      }
      expect(review.moves).toHaveLength(state.moveHistory.length);
      expect(review.boardAt(review.moves.length + 1)).toBeNull();

      if (!classic) {
        const points = state.turnPoints;
        if (!points) throw new Error('Missing multiplier score');
        expect(review.stateAt?.(review.moves.length)?.turnPoints?.points).toEqual(points.points);

        // The score array follows the player array. Moving only the players
        // credits the other seat even though the list of numbers is unchanged.
        expect(points.points[0]).not.toBe(points.points[1]);
        const reversed = { ...state, players: [...state.players].reverse() };
        jest.mocked(getGuestGame).mockResolvedValue({ ...saved, finalState: reversed });
        await expect(loadGuestReview(saved.id)).rejects.toThrow(/recorded/);
        jest.mocked(getGuestGame).mockResolvedValue({
          ...saved,
          finalState: {
            ...reversed,
            turnPoints: { ...points, points: [...points.points].reverse() },
          },
        });
        expect((await loadGuestReview(saved.id)).moves).toHaveLength(saved.moves.length);

        jest.mocked(getGuestGame).mockResolvedValue({
          ...saved,
          finalState: {
            ...state,
            rulesOptions: { ...state.rulesOptions, pointsTarget: pointsTarget(state) + 1 },
          },
        });
        await expect(loadGuestReview(saved.id)).rejects.toThrow(/recorded/);

        const wrongScore = {
          ...points,
          points: points.points.map((value, i) => (i === 0 ? value + 1 : value)),
        };
        jest.mocked(getGuestGame).mockResolvedValue({
          ...saved,
          finalState: { ...state, turnPoints: wrongScore },
        });
        await expect(loadGuestReview(saved.id)).rejects.toThrow(/recorded/);
        const missing = { ...state };
        delete missing.turnPoints;
        jest.mocked(getGuestGame).mockResolvedValue({ ...saved, finalState: missing });
        await expect(loadGuestReview(saved.id)).rejects.toThrow(/recorded/);
      }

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
