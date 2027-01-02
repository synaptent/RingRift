import React from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { GameResult } from '../../../src/shared/types/game';
import {
  addStack,
  addMarker,
  addCollapsedSpace,
  createTestGameState,
  createTestMove,
} from '../../utils/fixtures';
import { BackendGameTools } from '../../../src/client/components/backend/BackendGameTools';
import { Dialog } from '../../../src/client/components/ui/Dialog';
import { GameHistoryPanel } from '../../../src/client/components/GameHistoryPanel';
import type {
  GameHistoryResponse,
  GameHistoryMove,
  GameDetailsResponse,
} from '../../../src/client/services/api';

// Mock the game API so we can control the history payload returned to the panel
const mockGetGameHistory = jest.fn<Promise<GameHistoryResponse>, [string, AbortSignal?, string?]>();
const mockGetGameDetails = jest.fn<Promise<GameDetailsResponse>, [string, AbortSignal?, string?]>();

jest.mock('../../../src/client/services/api', () => {
  const actual = jest.requireActual('../../../src/client/services/api');
  return {
    ...actual,
    gameApi: {
      ...actual.gameApi,
      getGameHistory: (...args: [string, AbortSignal?, string?]) => mockGetGameHistory(...args),
      getGameDetails: (...args: [string, AbortSignal?, string?]) => mockGetGameDetails(...args),
    },
  };
});

describe('GameHistoryPanel', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  function createMove(overrides: Partial<GameHistoryMove> = {}): GameHistoryMove {
    return {
      moveNumber: 1,
      playerId: 'player-1',
      playerName: 'Player One',
      moveType: 'place_ring',
      moveData: {
        type: 'place_ring',
        player: 1,
        to: { x: 3, y: 3 },
      },
      timestamp: new Date('2024-01-15T10:05:30Z').toISOString(),
      ...overrides,
    };
  }

  function createGameDetails(overrides: Partial<GameDetailsResponse> = {}): GameDetailsResponse {
    const baseTimestamp = new Date('2024-01-15T10:00:00Z').toISOString();
    return {
      id: 'game-1',
      status: 'completed',
      boardType: 'square8',
      maxPlayers: 2,
      isRated: true,
      allowSpectators: true,
      players: [
        { id: 'player-1', username: 'Player One', rating: 1500 },
        { id: 'player-2', username: 'Player Two', rating: 1500 },
      ],
      winner: null,
      createdAt: baseTimestamp,
      updatedAt: baseTimestamp,
      startedAt: baseTimestamp,
      endedAt: baseTimestamp,
      moveCount: 2,
      ...overrides,
    };
  }

  // addStack changes the board only. The opening placement also spends
  // rings from seat one's hand, including in the 24-ring fixtures.
  function openingHands(game: ReturnType<typeof createTestGameState>, supply = 18, placed = 1) {
    return game.players.map((player) => ({
      ...player,
      ringsInHand: player.playerNumber === 1 ? supply - placed : supply,
    }));
  }

  describe('hosted action history', () => {
    async function fixture() {
      const { loadOnlineReview } = await import('../../../src/client/services/gameReview');
      const { createTestGameState, addStack, pos } = await import('../../utils/fixtures');
      const state = createTestGameState({ id: 'game-1', gameStatus: 'completed', winner: 1 });
      addStack(state.board, pos(3, 3), 1, 1);
      state.players = openingHands(state);
      const placed = {
        id: 'live-id',
        type: 'place_ring' as const,
        moveNumber: 1,
        player: 1,
        to: pos(3, 3),
        placementCount: 1,
        thinkTime: 500,
        timestamp: new Date(0),
      };
      state.moveHistory = [placed];
      mockGetGameHistory.mockResolvedValue({
        gameId: state.id,
        moves: [createMove()],
        totalMoves: 1,
        result: { winner: 1, reason: 'resignation' },
      });
      mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
      return { state, placed, load: (signal?: AbortSignal) => loadOnlineReview(state, signal) };
    }

    it('rejects the right total in the wrong hands with no announced score', async () => {
      const { state, load } = await fixture();
      const [first, second] = state.players;
      const original = state.players;
      state.players = [
        { ...first, ringsInHand: second.ringsInHand },
        { ...second, ringsInHand: first.ringsInHand },
      ];
      await expect(load()).rejects.toThrow(/rings in hand/i);
      state.players = original;
      await expect(load()).resolves.toMatchObject({ resignationWinner: 1 });
    });

    it('refuses an old ring score on retry even if the winner and all stacks still match', async () => {
      const { state, load } = await fixture();
      const seats = [...state.players];
      state.players.reverse();
      await expect(load()).resolves.toMatchObject({ resignationWinner: 1 });
      seats[1].eliminatedRings = 1;
      await expect(load()).rejects.toThrow(/recorded ring credits or markers/i);
      seats[1].eliminatedRings = 0;
      await expect(load()).resolves.toMatchObject({ resignationWinner: 1 });
    });

    it('distinguishes a corrected marker from a recorded regular marker on the same cell', async () => {
      const { state, placed, load } = await fixture();
      const { addStack, addMarker, pos } = await import('../../utils/fixtures');
      const moved = {
        ...placed,
        id: 'second',
        moveNumber: 2,
        type: 'move_stack' as const,
        from: placed.to,
        to: pos(4, 3),
      };
      state.board.stacks.clear();
      addStack(state.board, moved.to, 1, 1);
      addMarker(state.board, placed.to, 1);
      state.moveHistory = [placed, moved];
      mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 2 }));
      mockGetGameHistory.mockResolvedValue({
        gameId: state.id,
        moves: [
          createMove(),
          createMove({
            moveNumber: 2,
            moveType: moved.type,
            moveData: { type: moved.type, player: 1, from: moved.from, to: moved.to },
          }),
        ],
        totalMoves: 2,
        result: { winner: 1, reason: 'resignation' },
      });
      await expect(load()).resolves.toMatchObject({ resignationWinner: 1 });
      addMarker(state.board, placed.to, 1, 'collapsed');
      await expect(load()).rejects.toThrow(/recorded ring credits or markers/i);
    });

    it('rejects a matching board recorded with different scoring rules', async () => {
      const { state, load } = await fixture();
      Object.assign(state, {
        rulesOptions: { scoring: 'multiplier', pointsTarget: 36 },
        turnPoints: { points: [0, 0], ringsAtTurnStart: 0 },
      });
      await expect(load()).rejects.toThrow(/recorded scoring/i);
    });

    it('rejects a corrected points total without discarding a verified zero', async () => {
      const { state, load } = await fixture();
      const rulesOptions = { scoring: 'multiplier' as const, pointsTarget: 36 };
      state.rulesOptions = rulesOptions;
      state.turnPoints = { points: [0, 0], ringsAtTurnStart: 0 };
      mockGetGameHistory.mockResolvedValue({
        gameId: state.id,
        moves: [createMove()],
        totalMoves: 1,
        result: { winner: 1, reason: 'resignation' },
        rulesOptions,
      });
      await expect(load()).resolves.toMatchObject({ moves: [expect.anything()] });
      state.turnPoints.points[0] = 5;
      await expect(load()).rejects.toThrow(/recorded points/i);
    });

    it.each(['active', 'missing', 'unknown'])(
      'rejects %s status even when the moves reproduce the resignation board',
      async (status) => {
        const { load } = await fixture();
        const details = createGameDetails({ status, moveCount: 1 });
        if (status === 'missing') Reflect.deleteProperty(details, 'status');
        mockGetGameDetails.mockResolvedValueOnce(details);
        await expect(load()).rejects.toThrow(/no completed move record/i);
        expect((await load()).moves).toHaveLength(1);
      }
    );

    it.each(['square8', 'hex8'] as const)(
      'reviews a hosted %s opening timeout',
      async (boardType) => {
        const { loadOnlineReview } = await import('../../../src/client/services/gameReview');
        const { createTestGameState } = await import('../../utils/fixtures');
        const game = createTestGameState({
          id: 'game-1',
          boardType,
          currentPlayer: 1,
          gameStatus: 'completed',
          winner: 2,
        });
        mockGetGameHistory.mockResolvedValue({
          gameId: game.id,
          moves: [],
          totalMoves: 0,
          result: { winner: 2, reason: 'timeout' },
        });
        const details = createGameDetails({ boardType, moveCount: 0 });
        mockGetGameDetails.mockResolvedValue(details);
        const load = () => loadOnlineReview(game, undefined, 'timeout');
        const review = await load();
        expect(review.moves).toHaveLength(0);
        expect(review.boardAt(0)?.type).toBe(boardType);
        expect(review.boardAt(1)).toBeNull();
        expect(review.clockEnding).toEqual({ expiredSeat: 1, winner: 2 });

        await expect(loadOnlineReview({ ...game, currentPlayer: 2 })).rejects.toThrow();
        await expect(loadOnlineReview({ ...game, gameStatus: 'active' })).rejects.toThrow();
        mockGetGameDetails.mockResolvedValueOnce({ ...details, status: 'active' });
        await expect(load()).rejects.toThrow();
        mockGetGameDetails.mockResolvedValueOnce({ ...details, moveCount: 1 });
        await expect(load()).rejects.toThrow();
        mockGetGameHistory.mockResolvedValueOnce({
          gameId: game.id,
          moves: [],
          totalMoves: 0,
          result: { winner: 2, reason: 'resignation' },
        });
        await expect(loadOnlineReview(game)).rejects.toThrow();
      }
    );

    it.each(['square8', 'hex8'] as const)(
      'reviews a confirmed %s resignation before placement only when the ending agrees',
      async (boardType) => {
        const { canOfferReview, loadOnlineReview } =
          await import('../../../src/client/services/gameReview');
        const { createTestGameState } = await import('../../utils/fixtures');
        const game = createTestGameState({
          id: 'game-1',
          boardType,
          currentPlayer: 1,
          gameStatus: 'completed',
          winner: 1,
        });
        mockGetGameHistory.mockResolvedValue({
          gameId: game.id,
          moves: [],
          totalMoves: 0,
          result: { winner: 1, reason: 'resignation' },
        });
        const details = createGameDetails({ boardType, moveCount: 0 });
        mockGetGameDetails.mockResolvedValue(details);
        const load = () => loadOnlineReview(game, undefined, 'resignation');
        expect(canOfferReview(game, { reason: 'resignation' })).toBe(false);
        expect(canOfferReview(game, { reason: 'resignation' }, 'hosted')).toBe(true);
        expect(
          canOfferReview(
            { ...game, rulesOptions: { departureProtocol: 'r185-v1' } },
            { reason: 'resignation' },
            'hosted'
          )
        ).toBe(false);
        const review = await load();
        expect(review.moves).toHaveLength(0);
        expect(review.boardAt(0)?.type).toBe(boardType);
        expect(review.boardAt(1)).toBeNull();
        expect(review.resignationWinner).toBe(1);
        expect(review.clockEnding).toBeUndefined();
        await expect(loadOnlineReview(game)).rejects.toThrow();
        await expect(
          loadOnlineReview({ ...game, gameStatus: 'active' }, undefined, 'resignation')
        ).rejects.toThrow();
        await expect(
          loadOnlineReview(
            { ...game, rulesOptions: { departureProtocol: 'r185-v1' } },
            undefined,
            'resignation'
          )
        ).rejects.toThrow(/rules differ/);

        await expect(loadOnlineReview(game, undefined, 'timeout')).rejects.toThrow();
        await expect(
          loadOnlineReview({ ...game, winner: 2 }, undefined, 'resignation')
        ).rejects.toThrow();
        mockGetGameDetails.mockResolvedValueOnce({ ...details, status: 'active' });
        await expect(load()).rejects.toThrow();
        mockGetGameDetails.mockResolvedValueOnce({ ...details, moveCount: 1 });
        await expect(load()).rejects.toThrow();
      }
    );

    it('identifies the hosted clock after a placement and rejects a win by the expired seat', async () => {
      const { state, load } = await fixture();
      state.currentPlayer = 1;
      state.winner = 2;
      const history = {
        gameId: state.id,
        moves: [createMove()],
        totalMoves: 1,
        result: { winner: 2, reason: 'timeout' as const },
      };
      mockGetGameHistory.mockResolvedValue(history);
      const review = await load();
      expect(review.moves).toHaveLength(1);
      expect(review.clockEnding).toEqual({ expiredSeat: 1, winner: 2 });
      state.winner = 1;
      mockGetGameHistory.mockResolvedValue({
        ...history,
        result: { winner: 1, reason: 'timeout' },
      });
      await expect(load()).rejects.toThrow(/clock/i);
    });

    it('checks the winning seat in an older three-player game without recorded departures', async () => {
      const { state, load } = await fixture();
      const { createTestPlayer } = await import('../../utils/fixtures');
      state.players.push(createTestPlayer(3));
      state.maxPlayers = 3;
      state.currentPlayer = 1;
      const details = createGameDetails({ maxPlayers: 3, moveCount: 1 });
      details.players.push({ id: 'player-3', username: 'Three', rating: 1500 });
      mockGetGameDetails.mockResolvedValue(details);
      const savedWinner = (winner: number) => {
        state.winner = winner;
        mockGetGameHistory.mockResolvedValue({
          gameId: state.id,
          moves: [createMove()],
          totalMoves: 1,
          result: { winner, reason: 'timeout' },
        });
      };
      savedWinner(3);
      await expect(load()).rejects.toThrow(/clock/i);
      savedWinner(2);
      expect((await load()).clockEnding).toEqual({ expiredSeat: 1, winner: 2 });
    });

    it.each(['computer', 'live board', 'unfinished record'])(
      'rejects a hosted timeout after placement with a conflicting %s',
      async (conflict) => {
        const { state, load } = await fixture();
        state.currentPlayer = 1;
        state.winner = 2;
        if (conflict === 'computer') state.players[0].type = 'ai';
        if (conflict === 'live board') state.gameStatus = 'active';
        if (conflict === 'unfinished record') {
          mockGetGameDetails.mockResolvedValue(
            createGameDetails({ status: 'active', moveCount: 1 })
          );
        }
        mockGetGameHistory.mockResolvedValue({
          gameId: state.id,
          moves: [createMove()],
          totalMoves: 1,
          result: { winner: 2, reason: 'timeout' },
        });
        await expect(load()).rejects.toThrow();
      }
    );

    it('does not repeat recorded departures as a timeout for the surviving seat', async () => {
      const { ClientSandboxEngine } =
        await import('../../../src/client/sandbox/ClientSandboxEngine');
      const { loadOnlineReview } = await import('../../../src/client/services/gameReview');
      const engine = new ClientSandboxEngine({
        config: { boardType: 'square8', numPlayers: 3, playerKinds: ['human', 'human', 'human'] },
        interactionHandler: { requestChoice: jest.fn() },
      });
      expect(engine.forfeitOnTime(1)).toBe(true);
      expect(engine.forfeitOnTime(2)).toBe(true);
      const game = engine.getGameState();
      const moves = game.moveHistory.map((move) =>
        createMove({
          playerId: game.players[move.player - 1].id,
          moveNumber: move.moveNumber,
          moveType: move.type,
          moveData: { ...move },
        })
      );
      mockGetGameHistory.mockResolvedValue({
        gameId: game.id,
        moves,
        totalMoves: moves.length,
        rulesOptions: { departureProtocol: 'play-on-v1' },
        result: { winner: 3, reason: 'timeout' },
      });
      mockGetGameDetails.mockResolvedValue(
        createGameDetails({
          id: game.id,
          maxPlayers: 3,
          moveCount: moves.length,
          players: game.players.map(({ id, username }) => ({ id, username, rating: 1500 })),
        })
      );
      const review = await loadOnlineReview(game, undefined, 'timeout');
      expect(review.moves.map((move) => move.type)).toEqual(['timeout', 'timeout']);
      expect(review.clockEnding).toBeUndefined();
      render(<GameHistoryPanel gameId={game.id} roomState={game} />);
      fireEvent.click(await screen.findByTestId('open-replay-button'));
      expect(await screen.findByLabelText('Move scrubber')).toBeEnabled();
      expect(screen.getByText('Won by player 3')).toBeVisible();
      await expect(loadOnlineReview({ ...game, rulesOptions: {} })).rejects.toThrow(/clock/i);
    });

    it.each([{ ringsPerPlayer: 24 }, { swapRuleEnabled: true }])(
      'blocks stale opening rules after a room correction to %j and accepts the refreshed record',
      async (rulesOptions) => {
        const { state, load } = await fixture();
        state.rulesOptions = rulesOptions;
        state.players = openingHands(state, rulesOptions.ringsPerPlayer);
        await expect(load()).rejects.toThrow(/opening rules/i);
        mockGetGameHistory.mockResolvedValue({
          gameId: state.id,
          moves: [createMove()],
          totalMoves: 1,
          result: { winner: 1, reason: 'resignation' },
          rulesOptions,
        });
        const review = await load();
        expect(review.resignationWinner).toBe(1);
        const opening = review.stateAt?.(0);
        expect(opening?.rulesOptions).toMatchObject(rulesOptions);
        expect(opening?.players[0].ringsInHand).toBe(rulesOptions.ringsPerPlayer ?? 18);
      }
    );

    it.each(['square8', 'hex8'] as const)(
      'keeps the %s claim rule on retry even when the board, target and result agree',
      async (boardType) => {
        const { loadOnlineReview, sameReviewPosition } =
          await import('../../../src/client/services/gameReview');
        const { rulesForNewGame } = await import('../../../src/shared/engine/standardRules');
        const { createTestGameState, addStack } = await import('../../utils/fixtures');
        const state = createTestGameState({
          id: 'game-1',
          boardType,
          gameStatus: 'completed',
          winner: 1,
        });
        const to = boardType === 'hex8' ? { x: 0, y: 0, z: 0 } : { x: 3, y: 3 };
        addStack(state.board, to, 1, 1);
        state.turnPoints = { points: [0, 0], ringsAtTurnStart: 0 };
        const standard = rulesForNewGame(boardType, 2, { leaveRing: false });
        state.players = openingHands(state, standard.ringsPerPlayer);
        const sudden = rulesForNewGame(boardType, 2, { claim: 'last-stack' });
        expect(standard).toEqual({ ...sudden, territoryClaim: 'keep-a-stack' });
        const save = (rulesOptions: typeof standard) =>
          mockGetGameHistory.mockResolvedValue({
            gameId: state.id,
            moves: [
              createMove({ moveData: { type: 'place_ring', player: 1, to, placementCount: 1 } }),
            ],
            totalMoves: 1,
            rulesOptions,
            result: { winner: 1, reason: 'resignation' },
          });
        mockGetGameDetails.mockResolvedValue(createGameDetails({ boardType, moveCount: 1 }));
        save(standard);
        const room = (await loadOnlineReview({ ...state, rulesOptions: standard })).stateAt?.(1);
        if (!room) throw new Error('Missing standard result');
        const changed = { ...room, rulesOptions: sudden };
        expect(sameReviewPosition(room, changed)).toBe(false);
        await expect(loadOnlineReview(changed)).rejects.toThrow(/rules differ/);
        save(sudden);
        await expect(loadOnlineReview(room)).rejects.toThrow(/rules differ/);
        expect((await loadOnlineReview(changed)).stateAt?.(0)?.rulesOptions).toEqual(sudden);
      }
    );

    function recordRounds(gameId: string, lpsRoundsRequired: number) {
      mockGetGameHistory.mockResolvedValue({
        gameId,
        moves: [createMove()],
        totalMoves: 1,
        result: { winner: 1, reason: 'resignation' },
        rulesOptions: { lpsRoundsRequired },
      });
    }

    it('requires both room round counts to agree with the recording, including on retry', async () => {
      const { state, load } = await fixture();
      state.lpsRoundsRequired = 5;
      await expect(load()).rejects.toThrow(/last.player.standing/i);
      recordRounds(state.id, 5);
      expect((await load()).stateAt?.(0)?.lpsRoundsRequired).toBe(5);
      state.rulesOptions = { lpsRoundsRequired: 3 };
      await expect(load()).rejects.toThrow(/last.player.standing/i);
      state.lpsRoundsRequired = 3;
      state.rulesOptions = { lpsRoundsRequired: 5 };
      await expect(load()).rejects.toThrow(/last.player.standing/i);
      delete state.lpsRoundsRequired;
      expect((await load()).stateAt?.(1)?.lpsRoundsRequired).toBe(5);
      delete state.rulesOptions;
      await expect(load()).rejects.toThrow(/last.player.standing/i);
    });

    it('keeps the review open when a five-round room fills in its matching rules option', async () => {
      const { sameReviewPosition } = await import('../../../src/client/services/gameReview');
      const { state, load } = await fixture();
      recordRounds(state.id, 5);
      state.lpsRoundsRequired = 5;
      const before = { ...state };
      expect((await load()).stateAt?.(0)?.lpsRoundsRequired).toBe(5);
      state.rulesOptions = { ...state.rulesOptions, lpsRoundsRequired: 5 };
      expect((await load()).stateAt?.(0)?.lpsRoundsRequired).toBe(5);
      expect(sameReviewPosition(before, state)).toBe(true);
      expect(sameReviewPosition(state, before)).toBe(true);
      state.rulesOptions.lpsRoundsRequired = 3;
      expect(sameReviewPosition(before, state)).toBe(false);
    });

    it('accepts omitted and explicit three-round defaults interchangeably', async () => {
      const { state, load } = await fixture();
      state.rulesOptions = { lpsRoundsRequired: 3 };
      expect((await load()).stateAt?.(0)?.lpsRoundsRequired).toBe(3);
      delete state.rulesOptions;
      delete state.lpsRoundsRequired;
      recordRounds(state.id, 3);
      expect((await load()).stateAt?.(0)?.lpsRoundsRequired).toBe(3);
    });

    it.each([0, -1, 1.5])(
      'rejects even a matching invalid round count of %s',
      async (lpsRoundsRequired) => {
        const { state, load } = await fixture();
        state.lpsRoundsRequired = lpsRoundsRequired;
        recordRounds(state.id, lpsRoundsRequired);
        await expect(load()).rejects.toThrow(/last.player.standing/i);
      }
    );

    it('checks how the room ended even when the board, moves and winner agree', async () => {
      const { state } = await fixture();
      const { loadOnlineReview } = await import('../../../src/client/services/gameReview');
      await expect(loadOnlineReview(state, undefined, 'timeout')).rejects.toThrow(/ending/i);
      await expect(loadOnlineReview(state, undefined, 'resignation')).resolves.toMatchObject({
        resignationWinner: 1,
        moves: [expect.objectContaining({ type: 'place_ring' })],
      });
    });

    it.each([
      ['game_completed', 'draw'],
      ['draw', 'game_completed'],
    ] as const)(
      'matches %s with %s but still requires a terminal board',
      async (announced, recorded) => {
        const { state } = await fixture();
        const { loadOnlineReview } = await import('../../../src/client/services/gameReview');
        mockGetGameHistory.mockResolvedValueOnce({
          gameId: state.id,
          moves: [createMove()],
          totalMoves: 1,
          result: { winner: 1, reason: recorded },
        });
        // The legacy labels agree, but one placement cannot end a game in stalemate.
        await expect(loadOnlineReview(state, undefined, announced)).rejects.toThrow(
          /game is still active/i
        );
      }
    );

    describe('hosted review cancellation', () => {
      it.each(['history', 'details'])(
        'aborts the other read and preserves the %s error',
        async (part) => {
          const { load } = await fixture();
          const failure = new Error('Recording unavailable');
          if (part === 'history') {
            mockGetGameHistory.mockRejectedValueOnce(failure);
            mockGetGameDetails.mockReturnValueOnce(new Promise(() => {}));
          } else {
            mockGetGameDetails.mockRejectedValueOnce(failure);
            mockGetGameHistory.mockReturnValueOnce(new Promise(() => {}));
          }
          await expect(load()).rejects.toBe(failure);
          const signal = mockGetGameHistory.mock.calls[0][1];
          expect(signal?.aborted).toBe(true);
          expect(mockGetGameDetails.mock.calls[0][1] === signal).toBe(true);
        }
      );

      it('releases stalled reads when the attempt is abandoned, then starts a fresh pair', async () => {
        const { load } = await fixture();
        const attempt = new AbortController();
        mockGetGameHistory.mockReturnValueOnce(new Promise(() => {}));
        mockGetGameDetails.mockReturnValueOnce(new Promise(() => {}));
        const read = load(attempt.signal);
        const first = mockGetGameHistory.mock.calls[0][1];
        expect(first?.aborted).toBe(false);
        expect(mockGetGameDetails.mock.calls[0][1] === first).toBe(true);
        attempt.abort();
        expect(first?.aborted).toBe(true);
        await expect(read).rejects.toMatchObject({ name: 'AbortError' });
        expect((await load()).moves).toHaveLength(1);
        expect(mockGetGameHistory.mock.calls[1][1] === first).toBe(false);
      });

      it('does not read a game after the caller has already cancelled', async () => {
        const { load } = await fixture();
        const parent = new AbortController();
        parent.abort();
        await expect(load(parent.signal)).rejects.toMatchObject({ name: 'AbortError' });
        expect(mockGetGameHistory).not.toHaveBeenCalled();
        expect(mockGetGameDetails).not.toHaveBeenCalled();
      });
    });

    it('accepts a regenerated ID, different timing and implicit single placement', async () => {
      const { load } = await fixture();
      const review = await load();
      expect(review.moves).toHaveLength(1);
      expect(review.moves[0]).toMatchObject({ player: 1, type: 'place_ring', to: { x: 3, y: 3 } });
      expect(review.boardAt(1)?.stacks.get('3,3')?.rings).toEqual([1]);
    });

    it.each([
      ['actor', { player: 2 }],
      ['action', { type: 'skip_placement' as const }],
      ['square', { to: { x: 4, y: 3 } }],
      ['quantity', { placementCount: 2 }],
      ['sequence', { moveNumber: 2 }],
    ] as const)(
      'rejects a different live %s even when winner and final board match',
      async (_label, patch) => {
        const { load, state, placed } = await fixture();
        state.moveHistory = [{ ...placed, ...patch }];
        await expect(load()).rejects.toThrow(/Cannot replay move 1/);
      }
    );

    it('rejects a missing last action even when it would leave the board unchanged', async () => {
      const { load, state, placed } = await fixture();
      state.moveHistory.push({
        ...placed,
        id: 'live-2',
        moveNumber: 2,
        type: 'no_movement_action',
      });
      await expect(load()).rejects.toThrow(/recorded.*length/i);
    });

    it('rejects a recording for a different player count', async () => {
      const { load } = await fixture();
      mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: 1, maxPlayers: 3 }));
      await expect(load()).rejects.toThrow(/recorded.*player count/i);
    });
  });

  it('verifies finished online replays against the host and keeps ring order', async () => {
    const { loadOnlineReview } = await import('../../../src/client/services/gameReview');
    const { createTestGameState, addStack, pos } = await import('../../utils/fixtures');
    const state = createTestGameState({ id: 'game-1', gameStatus: 'completed', winner: 1 });
    addStack(state.board, pos(3, 3), 1, 2);
    state.players = openingHands(state, 18, 2);
    const moves = [
      createMove({
        moveData: { type: 'place_ring', player: 1, to: { x: 3, y: 3 }, placementCount: 2 },
      }),
    ];
    const history = {
      gameId: 'game-1',
      moves,
      totalMoves: 1,
      result: { winner: 1, reason: 'resignation' },
    } as GameHistoryResponse;
    mockGetGameHistory.mockResolvedValue(history);
    mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
    const review = await loadOnlineReview(state);
    expect(review.boardAt(0)?.stacks.size).toBe(0);
    expect(review.boardAt(1)?.stacks.get('3,3')?.rings).toEqual([1, 1]);
    expect(review.boardAt(2)).toBeNull();
    state.board.stacks.get('3,3')!.rings[1] = 2;
    await expect(loadOnlineReview(state)).rejects.toThrow(/final board/i);
    state.board.stacks.get('3,3')!.rings[1] = 1;
    mockGetGameHistory.mockResolvedValueOnce({
      ...history,
      result: { ...history.result!, winner: 2 },
    });
    await expect(loadOnlineReview(state)).rejects.toThrow(/winner/i);
    mockGetGameHistory.mockResolvedValueOnce({
      ...history,
      result: { ...history.result!, reason: 'ring_elimination' },
    });
    await expect(loadOnlineReview(state)).rejects.toThrow(/still active/i);
  });

  it('renders an auto-resolve badge for moves with autoResolved metadata', async () => {
    const autoResolvedMove = createMove({
      moveNumber: 1,
      autoResolved: {
        reason: 'timeout',
        choiceKind: 'line',
        choiceType: 'reward',
      },
    });

    const normalMove = createMove({
      moveNumber: 2,
      playerId: 'player-2',
      playerName: 'Player Two',
    });

    const history: GameHistoryResponse = {
      gameId: 'game-1',
      moves: [autoResolvedMove, normalMove],
      totalMoves: 2,
    };

    mockGetGameHistory.mockResolvedValue(history);

    render(<GameHistoryPanel gameId="game-1" />);

    // Wait for history to load and the badge to appear
    const badge = await waitFor(() => screen.getByTestId('auto-resolved-badge'));

    expect(badge).toBeInTheDocument();
    expect(badge).toHaveTextContent('Chosen by the game: time ran out');

    // There should be exactly one auto-resolve badge even though we have two moves
    const allBadges = screen.getAllByTestId('auto-resolved-badge');
    expect(allBadges).toHaveLength(1);
  });

  it.each([
    { reason: 'timeout', expected: 'Chosen by the game: time ran out' },
    { reason: 'disconnected', expected: 'Chosen by the game: connection lost' },
    { reason: 'fallback', expected: 'Chosen by the game' },
    // Unknown reasons should be surfaced verbatim.
    { reason: 'custom_reason' as any, expected: 'Chosen by the game' },
  ])('maps auto-resolve reason %s to a readable label', async ({ reason, expected }) => {
    const move = createMove({
      autoResolved: {
        reason,
        choiceKind: 'line',
        choiceType: 'reward',
      } as any,
    });

    const history: GameHistoryResponse = {
      gameId: 'game-auto-reasons',
      moves: [move],
      totalMoves: 1,
    };

    mockGetGameHistory.mockResolvedValue(history);

    render(<GameHistoryPanel gameId="game-auto-reasons" />);

    const badge = await waitFor(() => screen.getByTestId('auto-resolved-badge'));
    expect(badge).toHaveTextContent(expected);
  });

  it('includes choiceKind and choiceType details in the auto-resolve badge aria-label when present', async () => {
    const autoResolvedMove = createMove({
      autoResolved: {
        reason: 'timeout',
        choiceKind: 'line',
        choiceType: 'reward',
      } as any,
    });

    const history: GameHistoryResponse = {
      gameId: 'game-aria-auto-resolve',
      moves: [autoResolvedMove],
      totalMoves: 1,
    };

    mockGetGameHistory.mockResolvedValue(history);

    render(<GameHistoryPanel gameId="game-aria-auto-resolve" />);

    const badge = await waitFor(() => screen.getByTestId('auto-resolved-badge'));
    expect(badge).toHaveTextContent('Chosen by the game: time ran out');
    expect(badge).toHaveAttribute('aria-label', expect.stringContaining('line reward'));
  });

  it('does not render an auto-resolve badge when no moves are auto-resolved', async () => {
    const normalMove = createMove({
      moveNumber: 1,
    });

    const history: GameHistoryResponse = {
      gameId: 'game-2',
      moves: [normalMove],
      totalMoves: 1,
    };

    mockGetGameHistory.mockResolvedValue(history);

    render(<GameHistoryPanel gameId="game-2" />);

    // Wait for loading to complete by asserting that the move row appears
    await waitFor(() => {
      expect(screen.getByText('Player One')).toBeInTheDocument();
    });

    expect(screen.queryByTestId('auto-resolved-badge')).not.toBeInTheDocument();
  });

  describe('legacy results without a winner seat', () => {
    afterEach(() => {
      mockGetGameHistory.mockReset();
      mockGetGameDetails.mockReset();
    });

    function legacyHistory(
      result: NonNullable<GameHistoryResponse['result']> = { reason: 'draw' }
    ): GameHistoryResponse {
      // All five steps matter. The original first account owns seat two at the end.
      const moves = [
        { type: 'place_ring', player: 1, to: { x: 4, y: 6 }, placementCount: 1 },
        { type: 'move_stack', player: 1, from: { x: 4, y: 6 }, to: { x: 2, y: 4 } },
        { type: 'no_line_action', player: 1 },
        { type: 'no_territory_action', player: 1 },
        { type: 'swap_sides', player: 2 },
      ].map((moveData, index) =>
        createMove({
          moveNumber: index + 1,
          playerId: 'player-' + moveData.player,
          playerName: moveData.player === 1 ? 'Player One' : 'Player Two',
          moveType: moveData.type,
          moveData,
        })
      );
      return {
        gameId: 'game-1',
        moves,
        totalMoves: moves.length,
        rulesOptions: { swapRuleEnabled: true },
        result,
      };
    }

    it.each([4, 5])(
      'withdraws a timeout winner contradicted by the reconstructed turn after %i actions',
      async (count) => {
        const record = legacyHistory();
        const history = { ...record, moves: record.moves.slice(0, count), totalMoves: count };
        mockGetGameHistory.mockResolvedValueOnce({
          ...history,
          result: { reason: 'timeout', winner: 2 },
        });
        mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: count }));
        render(<GameHistoryPanel gameId="game-1" />);
        fireEvent.click(await screen.findByTestId('open-replay-button'));
        expect(await screen.findByText(/Replay unavailable/i)).toBeVisible();
        expect(screen.queryByTestId('board-view')).toBeNull();
        expect(screen.queryByText('Won by player 2')).toBeNull();
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();

        mockGetGameHistory.mockResolvedValueOnce({
          ...history,
          result: { reason: 'timeout', winner: 1 },
        });
        mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: count }));
        fireEvent.click(screen.getByRole('button', { name: 'Reload history' }));
        fireEvent.click(await screen.findByTestId('open-replay-button'));
        expect(await screen.findByTestId('board-view')).toBeVisible();
        expect(screen.getByText('Won by player 1')).toBeVisible();
        fireEvent.click(screen.getByLabelText('Jump to start'));
        expect(screen.getByTestId('board-view')).toBeVisible();
        expect(screen.queryByText(/Replay unavailable/i)).toBeNull();
      }
    );

    function won(winnerSeat = 2) {
      return createGameDetails({
        moveCount: 5,
        // P2 still has the turn after swapping. The second account now owns P1.
        winner:
          winnerSeat === 1
            ? { id: 'player-2', username: 'Player Two' }
            : { id: 'player-1', username: 'Player One' },
      });
    }

    it.each([
      ['resignation', 'Result: Resignation', 2],
      ['timeout', 'Result: Timeout', 1],
    ] as const)(
      'shows the final seat for %s once the replay resolves it',
      async (reason, label, winner) => {
        mockGetGameHistory.mockResolvedValueOnce(legacyHistory({ reason }));
        mockGetGameDetails.mockResolvedValueOnce(won(winner));
        render(<GameHistoryPanel gameId="game-1" />);
        const open = await screen.findByTestId('open-replay-button');
        expect(mockGetGameDetails).not.toHaveBeenCalled();

        fireEvent.click(open);
        expect(await screen.findByTestId('board-view')).toBeVisible();
        expect(screen.queryByText('Result: Draw')).not.toBeInTheDocument();
        expect(screen.getByText('Won by player ' + winner)).toBeVisible();
        expect(screen.getByText(label)).toBeVisible();

        fireEvent.click(open);
        expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
        expect(screen.getByText('Won by player ' + winner)).toBeVisible();
        expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
      }
    );

    it('withdraws the points target as well as the winner when the accounts disagree', async () => {
      mockGetGameHistory.mockResolvedValueOnce({
        ...legacyHistory({ reason: 'ring_elimination', winner: 1 }),
        rulesOptions: { swapRuleEnabled: true, scoring: 'multiplier', pointsTarget: 24 },
      });
      mockGetGameDetails.mockResolvedValueOnce(won(2));
      render(<GameHistoryPanel gameId="game-1" />);
      expect(await screen.findByText('Result: Points or ring tiebreak (target 24)')).toBeVisible();
      fireEvent.click(screen.getByTestId('open-replay-button'));
      expect(await screen.findByText('Result: Unconfirmed')).toBeVisible();
      expect(screen.queryByText(/Points|Won by player /)).toBeNull();
    });

    it.each(['wrong account', 'abandoned'] as const)(
      'withdraws a reported winner on %s until a corrected retry succeeds',
      async (problem) => {
        mockGetGameHistory.mockResolvedValueOnce(legacyHistory({ reason: 'timeout', winner: 1 }));
        mockGetGameDetails.mockResolvedValueOnce(
          problem === 'wrong account' ? won(2) : { ...won(1), status: 'abandoned' }
        );
        render(<GameHistoryPanel gameId="game-1" />);
        const open = await screen.findByTestId('open-replay-button');
        expect(screen.getByText('Won by player 1')).toBeVisible();
        await act(async () => {
          fireEvent.click(open);
        });
        expect(screen.queryByTestId('board-view')).toBeNull();
        expect(screen.queryByText(/Won by player /)).toBeNull();
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
        expect(screen.getByText(/Replay unavailable/)).toBeVisible();

        let finish!: (details: GameDetailsResponse) => void;
        const delayed = new Promise<GameDetailsResponse>((resolve) => {
          finish = resolve;
        });
        mockGetGameDetails.mockReturnValueOnce(delayed);
        fireEvent.click(screen.getByRole('button', { name: 'Retry replay' }));
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
        expect(screen.queryByText(/Won by player /)).toBeNull();
        await act(async () => {
          finish({ ...won(1), status: 'finished' });
          await delayed;
        });
        expect(screen.getByTestId('board-view')).toBeVisible();
        expect(screen.getByText('Won by player 1')).toBeVisible();
        expect(screen.getByText('Result: Timeout')).toBeVisible();
        expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
      }
    );

    it.each([false, true])(
      'does not reinstate a disputed winner on reload (failed read: %s)',
      async (failedRead) => {
        const disputed = legacyHistory({ reason: 'timeout', winner: 1 });
        mockGetGameHistory.mockResolvedValueOnce(disputed);
        if (failedRead) mockGetGameHistory.mockRejectedValueOnce(new Error('History unavailable'));
        mockGetGameHistory.mockResolvedValueOnce({ ...disputed });
        mockGetGameDetails.mockResolvedValueOnce(won(2)).mockResolvedValueOnce(won(1));
        render(<GameHistoryPanel gameId="game-1" />);
        fireEvent.click(await screen.findByTestId('open-replay-button'));
        expect(await screen.findByText(/Inconsistent replay winner/)).toBeVisible();

        fireEvent.click(screen.getByRole('button', { name: 'Reload history' }));
        if (failedRead) {
          const retry = await screen.findByRole('button', { name: 'Retry' });
          expect(screen.queryByTestId('open-replay-button')).toBeNull();
          expect(screen.queryByText(/Won by player /)).toBeNull();
          fireEvent.click(retry);
        }
        const reopen = await screen.findByTestId('open-replay-button');
        expect(screen.queryByText(/Won by player /)).toBeNull();
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
        fireEvent.click(reopen);
        expect(await screen.findByTestId('board-view')).toBeVisible();
        expect(screen.getByText('Won by player 1')).toBeVisible();
        expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
      }
    );

    it('does not treat a failed details read as evidence for or against the winner', async () => {
      mockGetGameHistory.mockResolvedValueOnce(legacyHistory({ reason: 'timeout', winner: 1 }));
      mockGetGameDetails
        .mockRejectedValueOnce(new Error('Offline'))
        .mockResolvedValueOnce(won(2))
        .mockRejectedValueOnce(new Error('Offline again'))
        .mockResolvedValueOnce(won(1));
      render(<GameHistoryPanel gameId="game-1" />);
      fireEvent.click(await screen.findByTestId('open-replay-button'));
      expect(await screen.findByText(/Replay unavailable: Offline/)).toBeVisible();
      expect(screen.getByText('Won by player 1')).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Retry replay' }));
      expect(await screen.findByText(/Inconsistent replay winner/)).toBeVisible();
      expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Retry replay' }));
      expect(await screen.findByText(/Offline again/)).toBeVisible();
      expect(screen.queryByText(/Won by player /)).toBeNull();
      expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Retry replay' }));
      expect(await screen.findByTestId('board-view')).toBeVisible();
      expect(screen.getByText('Won by player 1')).toBeVisible();
    });

    it('withdraws a reported territory winner if the final board is still active', async () => {
      mockGetGameHistory.mockResolvedValueOnce(
        legacyHistory({ reason: 'territory_control', winner: 2 })
      );
      mockGetGameDetails.mockResolvedValueOnce(won(2));
      render(<GameHistoryPanel gameId="game-1" />);
      const open = await screen.findByTestId('open-replay-button');
      const log = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        fireEvent.click(open);
        expect(await screen.findByText(/Replay unavailable/)).toBeVisible();
        expect(screen.queryByText(/Won by player /)).toBeNull();
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
        fireEvent.click(open);
        expect(screen.queryByText(/Won by player /)).toBeNull();
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
      } finally {
        log.mockRestore();
      }
    });

    it('keeps a draw category unconfirmed when the recording is only a prefix', async () => {
      mockGetGameHistory.mockResolvedValueOnce(legacyHistory());
      mockGetGameDetails.mockResolvedValueOnce(won());
      render(<GameHistoryPanel gameId="game-1" />);
      const open = await screen.findByTestId('open-replay-button');
      const beforeReplay = screen.queryByText('Result: Draw');

      // These five moves leave the board active. Even a known account cannot
      // confirm a tiebreak if the moves do not reproduce a terminal board.
      const log = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        fireEvent.click(open);
        expect(await screen.findByText(/Replay unavailable/)).toBeVisible();
        expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
        expect(screen.queryByText(/Won by player /)).not.toBeInTheDocument();
        expect(beforeReplay).toBeNull();
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
        // The remaining move rows expand details only. A legal prefix must
        // not unlock playback or confirm the rejected final result.
        expect(screen.queryByTestId('move-history')).not.toBeInTheDocument();
        fireEvent.click(screen.getByText('1.'));
        expect(screen.getByText(/Replay unavailable/)).toBeVisible();
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
        expect(screen.queryByText(/Won by player /)).not.toBeInTheDocument();
        fireEvent.click(open);
        expect(screen.queryByText(/Won by player /)).not.toBeInTheDocument();
        expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
      } finally {
        log.mockRestore();
      }
    });

    it('does not use a conflicting account to overwrite an explicit no-winner result', async () => {
      mockGetGameHistory.mockResolvedValueOnce(legacyHistory({ reason: 'draw', winner: null }));
      mockGetGameDetails.mockResolvedValueOnce(won());
      render(<GameHistoryPanel gameId="game-1" />);
      expect(await screen.findByText('Result: Draw')).toBeVisible();
      fireEvent.click(screen.getByTestId('open-replay-button'));
      expect(await screen.findByText(/Inconsistent replay winner/)).toBeVisible();
      expect(screen.queryByText('Result: Draw')).toBeNull();
      expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
      expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
      expect(screen.queryByText(/Won by player /)).not.toBeInTheDocument();
    });

    it('checks a recovered seat after the swap against the room before opening a legacy replay', async () => {
      mockGetGameHistory.mockResolvedValueOnce(legacyHistory({ reason: 'resignation' }));
      mockGetGameDetails.mockResolvedValueOnce(won(1)).mockResolvedValueOnce(won(2));
      render(<GameHistoryPanel gameId="game-1" roomWinner={2} roomReason="resignation" />);
      fireEvent.click(await screen.findByTestId('open-replay-button'));
      await waitFor(() => expect(screen.getByTestId('open-replay-button')).toBeEnabled());
      expect(screen.queryByTestId('board-view')).toBeNull();
      expect(screen.queryByText('Won by player 1')).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Retry replay' }));
      expect(await screen.findByText('Won by player 2')).toBeVisible();
      expect(screen.getByTestId('board-view')).toBeVisible();
      expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
      expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
    });

    it('retires a recovered seat when only the expected room winner changes', async () => {
      mockGetGameHistory.mockResolvedValue(legacyHistory({ reason: 'resignation' }));
      mockGetGameDetails.mockResolvedValueOnce(won(2)).mockResolvedValueOnce(won(1));
      const panel = (winner: number) => <GameHistoryPanel gameId="game-1" roomWinner={winner} />;
      const view = render(panel(2));
      fireEvent.click(await screen.findByTestId('open-replay-button'));
      expect(await screen.findByText('Won by player 2')).toBeVisible();
      view.rerender(panel(1));
      await screen.findByTestId('open-replay-button');
      expect(screen.queryByText('Won by player 2')).toBeNull();
      expect(screen.queryByTestId('board-view')).toBeNull();
      fireEvent.click(screen.getByTestId('open-replay-button'));
      expect(await screen.findByText('Won by player 1')).toBeVisible();
    });

    it('discards a recovered winner when the history is revised', async () => {
      mockGetGameHistory
        .mockResolvedValueOnce(legacyHistory({ reason: 'timeout' }))
        .mockResolvedValueOnce(legacyHistory({ reason: 'draw', winner: null }));
      mockGetGameDetails.mockResolvedValueOnce(won(1));
      const { rerender } = render(<GameHistoryPanel gameId="game-1" historyRevision="old" />);
      fireEvent.click(await screen.findByTestId('open-replay-button'));
      expect(await screen.findByTestId('board-view')).toBeVisible();
      expect(screen.getByText('Won by player 1')).toBeVisible();
      rerender(<GameHistoryPanel gameId="game-1" historyRevision="new" />);
      expect(await screen.findByText('Result: Draw')).toBeVisible();
      expect(screen.queryByText(/Won by player /)).not.toBeInTheDocument();
      expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
    });

    it('ignores late winning details after an equal-length replacement loses the winner', async () => {
      let finish!: (details: GameDetailsResponse) => void;
      const delayed = new Promise<GameDetailsResponse>((resolve) => {
        finish = resolve;
      });
      mockGetGameHistory
        .mockResolvedValueOnce(legacyHistory({ reason: 'timeout' }))
        .mockResolvedValueOnce(legacyHistory({ reason: 'draw' }));
      mockGetGameDetails.mockReturnValueOnce(delayed);
      const { rerender } = render(<GameHistoryPanel gameId="game-1" historyRevision="old" />);
      fireEvent.click(await screen.findByTestId('open-replay-button'));
      expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
      rerender(<GameHistoryPanel gameId="game-1" historyRevision="new" />);
      await screen.findByTestId('open-replay-button');
      await act(async () => {
        finish(won());
        await delayed;
      });
      expect(screen.queryByText(/Won by player /)).not.toBeInTheDocument();
      expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
      expect(screen.getByText('Result: Unconfirmed')).toBeVisible();
    });
  });

  it.each([
    [[47, 48], 'completed', 'Points (target 48)'],
    [[47, 36], 'completed', 'Ring elimination tiebreak'],
    [[47], 'completed', 'Points or ring tiebreak (target 48)'],
    [[48, 36], 'completed', 'Points or ring tiebreak (target 48)'],
    [[47, 48], 'active', 'Points or ring tiebreak (target 48)'],
  ] as const)(
    'keeps the result for totals %j and status %s while scrubbing and hiding the board',
    async (points, gameStatus, label) => {
      const { createTestGameState } = await import('../../utils/fixtures');
      const helpers = await import('../../../src/shared/engine/replayHelpers');
      const rulesOptions = {
        swapRuleEnabled: false,
        scoring: 'multiplier',
        pointsTarget: 48,
      } as const;
      const final = {
        ...createTestGameState({ gameStatus, winner: 2, currentPhase: 'game_over' }),
        rulesOptions,
        turnPoints: { points: [...points], ringsAtTurnStart: 0 },
      };
      const reconstruct = jest
        .spyOn(helpers, 'reconstructStateAtMove')
        .mockImplementation((_record, index) =>
          index === 1 ? final : createTestGameState({ rulesOptions })
        );
      try {
        mockGetGameHistory.mockResolvedValueOnce({
          gameId: 'game-1',
          moves: [createMove()],
          totalMoves: 1,
          rulesOptions,
          result: { reason: 'ring_elimination', winner: 2 },
        });
        mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: 1 }));
        render(<GameHistoryPanel gameId="game-1" />);
        expect(
          await screen.findByText('Result: Points or ring tiebreak (target 48)')
        ).toBeVisible();
        fireEvent.click(screen.getByTestId('open-replay-button'));
        const slider = await screen.findByLabelText('Move scrubber');
        const result = `Result: ${label}`;
        expect(screen.getByText(result)).toBeVisible();
        fireEvent.change(slider, { target: { value: '0' } });
        expect(slider).toHaveValue('0');
        expect(screen.getByText(result)).toBeVisible();
        fireEvent.click(screen.getByTestId('open-replay-button'));
        expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
        expect(screen.getByText(result)).toBeVisible();
      } finally {
        reconstruct.mockRestore();
      }
    }
  );

  it.each([
    [{ scoring: 'multiplier', pointsTarget: 24 }, 'Points or ring tiebreak (target 24)'],
    [{ scoring: 'multiplier', pointsTarget: 144 }, 'Points or ring tiebreak (target 144)'],
    [{ scoring: 'multiplier', pointsTarget: 0 }, 'Points or ring tiebreak'],
    [{ scoring: 'multiplier', pointsTarget: -1 }, 'Points or ring tiebreak'],
    [
      { scoring: 'multiplier', pointsTarget: Number.MAX_SAFE_INTEGER + 1 },
      'Points or ring tiebreak',
    ],
    [{ scoring: 'multiplier', pointsTarget: 2.5 }, 'Points or ring tiebreak'],
    [{ scoring: 'multiplier' }, 'Points or ring tiebreak'],
    [{ pointsTarget: 48 }, 'Ring Elimination'],
  ] as const)('uses the saved scoring rule for a ring result with %j', async (options, label) => {
    const rulesOptions = { swapRuleEnabled: false, ...options };
    mockGetGameHistory.mockResolvedValueOnce({
      gameId: 'game-terminal',
      moves: [createMove()],
      totalMoves: 1,
      rulesOptions,
      result: { reason: 'ring_elimination', winner: 2 },
    });

    render(<GameHistoryPanel gameId="game-terminal" />);

    expect(await screen.findByText(`Result: ${label}`)).toBeVisible();
    expect(screen.getByText('Won by player 2')).toBeVisible();
  });

  it('shows only the winning seat when a legacy draw category lacks the tiebreak reason', async () => {
    mockGetGameHistory.mockResolvedValue({
      gameId: 'game-terminal',
      moves: [createMove()],
      totalMoves: 1,
      result: { reason: 'draw', winner: 2 },
    });

    render(<GameHistoryPanel gameId="game-terminal" />);

    expect(await screen.findByText('Won by player 2')).toBeVisible();
    expect(screen.queryByText('Result: Draw')).not.toBeInTheDocument();
    expect(screen.queryByText('Result: Structural Stalemate')).not.toBeInTheDocument();
  });

  it.each([
    { reason: 'draw', winner: null, expectedLabel: 'Result: Draw', expectWinner: false },
    {
      reason: 'game_completed',
      winner: 1,
      expectedLabel: 'Result: Structural Stalemate',
      expectWinner: true,
    },
    { reason: 'timeout', winner: 1, expectedLabel: 'Result: Timeout', expectWinner: true },
    {
      reason: 'resignation',
      winner: 2,
      expectedLabel: 'Result: Resignation',
      expectWinner: true,
    },
    {
      reason: 'abandonment',
      winner: null,
      expectedLabel: 'Result: Abandonment',
      expectWinner: false,
    },
  ] as const)(
    'renders terminal result banner for $reason games',
    async ({ reason, winner, expectedLabel, expectWinner }) => {
      const history: GameHistoryResponse = {
        gameId: 'game-terminal',
        moves: [createMove()],
        totalMoves: 1,
        result: {
          // Cast needed because reason is a narrowed string literal in this test
          reason: reason as GameHistoryResponse['result'] extends { reason: infer R } ? R : never,
          winner,
        },
      };

      mockGetGameHistory.mockResolvedValue(history);

      render(<GameHistoryPanel gameId="game-terminal" />);

      await waitFor(() => {
        expect(screen.getByText('Player One')).toBeInTheDocument();
      });

      expect(screen.getByText(expectedLabel)).toBeInTheDocument();

      const winnerText = screen.queryByText(/Won by player/);
      if (expectWinner) {
        expect(winnerText).toBeInTheDocument();
      } else {
        expect(winnerText).not.toBeInTheDocument();
      }
    }
  );

  it('formats unknown move types using fallback spacing', async () => {
    const history: GameHistoryResponse = {
      gameId: 'game-custom-move',
      moves: [
        createMove({
          moveType: 'custom_move_type',
          moveData: {
            type: 'custom_move_type',
            player: 1,
            to: { x: 1, y: 2 },
          },
        }),
      ],
      totalMoves: 1,
    };

    mockGetGameHistory.mockResolvedValue(history);

    render(<GameHistoryPanel gameId="game-custom-move" />);

    await waitFor(() => {
      // formatMoveType should fall back to replacing underscores with spaces.
      expect(screen.getByText('custom move type')).toBeInTheDocument();
    });
  });

  describe('invalid history', () => {
    const row = createMove({ playerName: 'Invalid page' });
    const valid = { gameId: 'mine', moves: [createMove()], totalMoves: 1 };

    it.each([
      ['missing list', { moves: undefined }],
      ['null list', { moves: null }],
      ['non-array', { moves: {} }],
      ['null row', { moves: [null] }],
      ['non-object row', { moves: [3] }],
      ['null data', { moves: [{ ...row, moveData: null }] }],
      ['array data', { moves: [{ ...row, moveData: [] }] }],
      ['bad coordinate', { moves: [{ ...row, moveData: { to: { x: 1, y: {} } } }] }],
      ['inherited label', { moves: [{ ...row, moveType: '__proto__' }] }],
      ['bad action', { moves: [{ ...row, moveType: {} }] }],
      ['bad actor', { moves: [{ ...row, playerName: {} }] }],
      ['partial list', { totalMoves: 2 }],
      ['invalid result', { result: { reason: 'timeout', winner: {} } }],
      ['invalid badge', { moves: [{ ...row, autoResolved: { reason: {} } }] }],
    ] as const)(
      'offers a fresh read for %s without publishing partial data',
      async (_problem, patch) => {
        const onError = jest.fn();
        const invalid: unknown = {
          ...valid,
          moves: [row],
          result: { reason: 'timeout', winner: 1 },
          ...patch,
        };
        mockGetGameHistory
          .mockReset()
          .mockResolvedValueOnce(invalid as GameHistoryResponse)
          .mockResolvedValueOnce(valid);
        await act(async () => {
          render(<GameHistoryPanel gameId="mine" onError={onError} />);
        });
        expect(onError).toHaveBeenCalledTimes(1);
        expect(screen.getByText(/move history is incomplete or invalid/i)).toBeVisible();
        expect(screen.queryByText('Invalid page')).toBeNull();
        expect(screen.queryByTestId('open-replay-button')).toBeNull();
        expect(screen.queryByText(/Won by player 1/)).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
        expect(await screen.findByText('Player One')).toBeVisible();
        expect(mockGetGameHistory.mock.calls).toEqual([
          ['mine', expect.any(AbortSignal)],
          ['mine', expect.any(AbortSignal)],
        ]);
        expect(onError).toHaveBeenCalledTimes(1);
      }
    );

    it('still displays an unfamiliar legacy action without optional coordinates', async () => {
      mockGetGameHistory.mockReset().mockResolvedValueOnce({
        ...valid,
        moves: [createMove({ moveType: 'older_action', moveData: {} })],
      });
      render(<GameHistoryPanel gameId="mine" />);
      expect(await screen.findByText('older action')).toBeVisible();
    });
  });

  describe('history response identity', () => {
    const foreign: GameHistoryResponse = {
      gameId: 'other-game',
      moves: [createMove({ playerName: 'Other room' })],
      totalMoves: 1,
      result: { reason: 'timeout', winner: 2 },
    };
    const own: GameHistoryResponse = { gameId: 'mine', moves: [createMove()], totalMoves: 1 };

    beforeEach(() => {
      mockGetGameHistory.mockReset();
    });

    it.each(['different', 'missing'])(
      'rejects a %s game id before showing any details',
      async (problem) => {
        const onError = jest.fn();
        const wrong = { ...foreign };
        if (problem === 'missing') Reflect.deleteProperty(wrong, 'gameId');
        mockGetGameHistory.mockResolvedValueOnce(wrong).mockResolvedValueOnce(own);
        await act(async () => {
          render(<GameHistoryPanel gameId="mine" onError={onError} />);
        });
        expect(screen.queryByText('Other room')).not.toBeInTheDocument();
        expect(screen.queryByText(/Won by player 2/)).not.toBeInTheDocument();
        expect(screen.queryByText(/Result: Timeout/)).not.toBeInTheDocument();
        expect(screen.queryByText(/\(1 moves\)/)).not.toBeInTheDocument();
        expect(screen.queryByTestId('open-replay-button')).not.toBeInTheDocument();
        expect(onError).toHaveBeenCalledTimes(1);
        expect(onError).toHaveBeenCalledWith(expect.any(Error));
        expect(screen.getByText(/does not match this game/)).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: /Retry/i }));
        await screen.findByText('Player One');
        expect(mockGetGameHistory.mock.calls).toEqual([
          ['mine', expect.any(AbortSignal)],
          ['mine', expect.any(AbortSignal)],
        ]);
        expect(onError).toHaveBeenCalledTimes(1);
      }
    );

    it('never commits old rows under a new game id, even before passive effects reset', async () => {
      mockGetGameHistory.mockResolvedValueOnce(foreign).mockResolvedValueOnce(own);
      const frames: string[] = [];
      function panel(id: string) {
        return (
          <React.Profiler
            id={id}
            onRender={(game) => {
              if (game === 'mine') frames.push(document.body.textContent ?? '');
            }}
          >
            <GameHistoryPanel gameId={id} />
          </React.Profiler>
        );
      }
      const view = render(panel('other-game'));
      await screen.findByText('Other room');
      view.rerender(panel('mine'));
      await screen.findByText('Player One');
      expect(frames.join(' ')).toContain('Player One');
      expect(frames.join(' ')).not.toContain('Other room');
    });

    it('ignores an expired request without reporting a mismatch to the current room', async () => {
      let finish!: (response: GameHistoryResponse) => void;
      mockGetGameHistory
        .mockReturnValueOnce(
          new Promise((resolve) => {
            finish = resolve;
          })
        )
        .mockResolvedValueOnce(own);
      const onError = jest.fn();
      const view = render(<GameHistoryPanel gameId="old" onError={onError} />);
      view.rerender(<GameHistoryPanel gameId="mine" onError={onError} />);
      await screen.findByText('Player One');
      await act(async () => finish(foreign));
      expect(screen.getByText('Player One')).toBeInTheDocument();
      expect(onError).not.toHaveBeenCalled();
    });
  });

  describe('history request lifetime', () => {
    beforeEach(() => {
      mockGetGameHistory.mockReset();
      mockGetGameDetails.mockReset();
    });

    const history = (name = 'Player One'): GameHistoryResponse => ({
      gameId: 'game-1',
      moves: [createMove({ playerName: name })],
      totalMoves: 1,
    });

    function deferred<T>() {
      let resolve!: (value: T) => void;
      let reject!: (reason: Error) => void;
      const promise = new Promise<T>((yes, no) => {
        resolve = yes;
        reject = no;
      });
      return { promise, resolve, reject };
    }

    describe('refreshed recording identity', () => {
      const timeline = (x = 3): GameHistoryResponse => ({
        ...history(),
        moves: [createMove({ moveData: { type: 'place_ring', player: 1, to: { x, y: 3 } } })],
        result: { reason: 'resignation', winner: 1 },
      });
      const click = async (button: HTMLElement) => {
        await act(async () => {
          fireEvent.click(button);
        });
      };
      const toggle = () => click(screen.getByRole('button', { name: /Every move, with times/ }));
      const play = () => click(screen.getByTestId('open-replay-button'));
      async function open() {
        mockGetGameHistory.mockResolvedValueOnce(timeline());
        mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
        const view = render(<GameHistoryPanel gameId="game-1" />);
        await playAfterLoad();
        return view;
      }
      async function playAfterLoad() {
        await click(await screen.findByTestId('open-replay-button'));
        expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
      }
      it.each(['before loading', 'during loading', 'after opening'])(
        'rejects a replay on the wrong board when the room board is known %s',
        async (when) => {
          // The same placement is legal on both square boards, but the rank is different.
          mockGetGameHistory.mockResolvedValueOnce(timeline());
          const details = deferred<GameDetailsResponse>();
          mockGetGameDetails.mockReturnValueOnce(details.promise);
          const room = <GameHistoryPanel gameId="game-1" boardType="square8" />;
          const view = render(
            when === 'before loading' ? room : <GameHistoryPanel gameId="game-1" />
          );
          await click(await screen.findByTestId('open-replay-button'));
          if (when === 'during loading') view.rerender(room);
          await act(async () => {
            details.resolve(createGameDetails({ boardType: 'square19', moveCount: 1 }));
          });
          if (when === 'after opening') {
            expect(screen.getByTestId('board-view')).toBeInTheDocument();
            view.rerender(room);
          }
          expect(screen.queryAllByTestId('board-view')).toHaveLength(0);
          expect(screen.queryByLabelText('Move scrubber')).toBeNull();
          expect(screen.getByText(/board does not match/i)).toBeInTheDocument();
          mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: 1 }));
          await click(screen.getByRole('button', { name: 'Retry replay' }));
          const board = screen.getByTestId('board-view');
          expect(board.querySelectorAll('button[data-x]')).toHaveLength(64);
          expect(
            board.querySelector('[data-x="3"][data-y="3"]')?.getAttribute('aria-label')
          ).toMatch(/d5.*Stack height/i);
          expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
          expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
        }
      );
      describe('rejoining the same finished room', () => {
        const room = (x = 3) => {
          const game = createTestGameState({
            id: 'game-1',
            gameStatus: 'completed',
            winner: 1,
            moveHistory: [
              { ...createTestMove(1, { id: 'same', to: { x, y: 3 } }), type: 'place_ring' },
            ],
          });
          addStack(game.board, { x, y: 3 }, 1);
          game.players = openingHands(game);
          return game;
        };
        const ending: GameResult = {
          winner: 1,
          reason: 'resignation',
          finalScore: {
            ringsEliminated: { 1: 0, 2: 0 },
            territorySpaces: { 1: 0, 2: 0 },
            ringsRemaining: { 1: 18, 2: 18 },
          },
        };
        const panel = (
          game: ReturnType<typeof room>,
          result: GameResult | null = game.winner === undefined ? ending : null
        ) => (
          <BackendGameTools
            open
            onToggle={jest.fn()}
            gameId={game.id}
            gameState={game}
            victoryState={result}
            ringGoal={18}
            pointsGoal={undefined}
            territoryGoal={33}
            boardOptions={[]}
            eventLog={{ entries: [], hasContent: false }}
            showTechnicalNotes={false}
            onToggleTechnicalNotes={jest.fn()}
            evaluationHistory={null}
          />
        );
        async function showHistory(game: ReturnType<typeof room>) {
          mockGetGameHistory.mockResolvedValueOnce(timeline());
          const view = render(panel(game));
          await toggle();
          await screen.findByTestId('open-replay-button');
          return view;
        }

        describe('announced score', () => {
          it.each(['ringsEliminated', 'territorySpaces', 'ringsRemaining'] as const)(
            'refuses the old replay when only %s changed and accepts the corrected score',
            async (field) => {
              const game = room();
              const finalScore = {
                ...ending.finalScore,
                [field]: { ...ending.finalScore[field], 1: ending.finalScore[field][1] + 1 },
              };
              mockGetGameHistory.mockResolvedValue({ ...timeline(), result: ending });
              mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
              const view = render(panel(game, ending));
              await toggle();
              await playAfterLoad();
              await act(async () => view.rerender(panel(game, { ...ending, finalScore })));
              expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
              await play();
              expect(screen.queryByLabelText('Move scrubber')).toBeNull();
              expect(screen.queryByText('Won by player 1')).toBeNull();
              expect(screen.getByText(/Replay unavailable.*announced score/i)).toBeVisible();
              expect(screen.getByRole('button', { name: 'Reload history' })).toBeEnabled();
              await act(async () => view.rerender(panel(game, ending)));
              await playAfterLoad();
              expect(screen.getByText('Won by player 1')).toBeVisible();
            }
          );
          it('checks an announcement even when the recording has no saved score or replacement board', async () => {
            const game = room();
            game.gameStatus = 'active';
            delete game.winner;
            const finalScore = { ...ending.finalScore, ringsEliminated: { 1: 2, 2: 0 } };
            mockGetGameHistory.mockResolvedValue(timeline());
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            render(panel(game, { ...ending, finalScore }));
            await toggle();
            await play();
            expect(screen.getByText(/Replay unavailable.*announced score/i)).toBeVisible();
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
          });
          it('does not treat missing seats as zeros or merge an incomplete announcement with the recording', async () => {
            const game = room();
            const finalScore = { ...ending.finalScore, ringsRemaining: { 1: 3 } };
            mockGetGameHistory.mockResolvedValue({ ...timeline(), result: ending });
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            render(panel(game, { ...ending, finalScore }));
            await toggle();
            await playAfterLoad();
          });
        });

        describe('final room board', () => {
          const save = () => {
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            mockGetGameHistory.mockResolvedValue(timeline());
          };
          describe('replay focus during a board correction', () => {
            const conflict = () => {
              const game = room();
              addMarker(game.board, { x: 2, y: 1 }, 2);
              return panel(game);
            };
            const openReplay = async () => {
              save();
              const view = render(panel(room()));
              await toggle();
              await playAfterLoad();
              return view;
            };
            const reload = () => screen.getByRole('button', { name: 'Reload history' });
            const scrubber = () => screen.getByLabelText('Move scrubber');

            it('moves from the withdrawn timeline to the explained retry and back at the same move', async () => {
              const view = await openReplay();
              fireEvent.change(scrubber(), { target: { value: '0' } });
              scrubber().focus();
              view.rerender(conflict());
              expect(reload()).toHaveFocus();
              expect(reload()).toHaveAccessibleDescription(/Replay unavailable.*final board/i);
              expect(fireEvent.keyDown(reload(), { key: 'Enter', repeat: true })).toBe(false);
              view.rerender(panel(room()));
              expect(scrubber()).toHaveFocus();
              expect(scrubber()).toHaveValue('0');
              expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
              expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
            });

            it('returns from a dialog to the replacement action without taking focus inside it', async () => {
              const view = await openReplay();
              scrubber().focus();
              const help = render(
                <Dialog isOpen ariaLabel="Help" onClose={jest.fn()}>
                  <button>Got it</button>
                </Dialog>
              );
              view.rerender(conflict());
              expect(screen.getByRole('button', { name: 'Got it' })).toHaveFocus();
              help.unmount();
              expect(reload()).toHaveFocus();
            });

            it.each(['timeline', 'toggle'])(
              'parks focus on the heading while a room update replaces the %s',
              async (control) => {
                const view = await openReplay();
                const next = deferred<GameHistoryResponse>();
                mockGetGameHistory.mockReturnValueOnce(next.promise);
                const origin =
                  control === 'timeline' ? scrubber() : screen.getByTestId('open-replay-button');
                origin.focus();
                const corrected = room();
                corrected.players[0].eliminatedRings = 1;
                view.rerender(panel(corrected));
                const heading = screen.getByRole('button', { name: /Every move, with times/i });
                expect(heading).toHaveFocus();
                await act(async () => next.resolve(timeline()));
                expect(heading).toHaveFocus();
                expect(screen.getByTestId('open-replay-button')).toBeEnabled();
              }
            );

            it('does not carry focus to a different room', async () => {
              const view = await openReplay();
              scrubber().focus();
              mockGetGameHistory.mockResolvedValueOnce({ ...timeline(), gameId: 'new' });
              await act(async () => view.rerender(panel({ ...room(), id: 'new' })));
              expect(document.body).toHaveFocus();
            });

            it('leaves focus on surviving controls and discards a return after closing', async () => {
              const view = await openReplay();
              const toggleReplay = screen.getByTestId('open-replay-button');
              toggleReplay.focus();
              view.rerender(conflict());
              expect(toggleReplay).toHaveFocus();
              view.rerender(panel(room()));
              expect(toggleReplay).toHaveFocus();
              scrubber().focus();
              await play();
              await play();
              expect(scrubber()).not.toHaveFocus();
            });
          });

          it('refuses stale ring credits on a fresh read and accepts a correction', async () => {
            save();
            const game = room();
            const view = render(panel(game));
            await toggle();
            await playAfterLoad();
            const disputed = room();
            disputed.players[0].eliminatedRings = 1;
            await act(async () => view.rerender(panel(disputed)));
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            await play();
            expect(screen.getByText(/Replay unavailable.*ring credits/i)).toBeVisible();
            expect(screen.queryByText('Won by player 1')).toBeNull();
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            expect(screen.getByRole('button', { name: 'Reload history' })).toBeEnabled();
            await act(async () => view.rerender(panel(game)));
            await playAfterLoad();
            expect(screen.getByText('Won by player 1')).toBeVisible();
          });
          it.each(['marker', 'territory', 'stack'] as const)(
            'checks the final %s while viewing an earlier move',
            async (kind) => {
              save();
              const game = room();
              const view = render(panel(game));
              await toggle();
              await playAfterLoad();
              const slider = screen.getByLabelText('Move scrubber');
              fireEvent.change(slider, { target: { value: '0' } });
              expect(slider).toHaveValue('0');
              const changed = room();
              const cell = { x: 2, y: 1 };
              if (kind === 'marker') addMarker(changed.board, cell, 2);
              if (kind === 'territory') addCollapsedSpace(changed.board, cell, 2);
              if (kind === 'stack') addStack(changed.board, { x: 3, y: 3 }, 2);
              view.rerender(panel(changed));
              expect(screen.queryByLabelText('Move scrubber')).toBeNull();
              expect(screen.queryByText('Won by player 1')).toBeNull();
              expect(screen.getByText(/Replay unavailable.*final board/i)).toBeVisible();
              view.rerender(panel({ ...game, players: [...game.players].reverse() }));
              expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
              expect(screen.getByText('Won by player 1')).toBeVisible();
              expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
              expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
            }
          );
          it('uses the latest snapshot even without its move list during a details read', async () => {
            save();
            const pending = deferred<GameDetailsResponse>();
            mockGetGameDetails.mockReturnValueOnce(pending.promise);
            const game = { ...room(), moveHistory: [] };
            const view = render(panel(game));
            await toggle();
            await play();
            const changed = { ...room(4), moveHistory: [] };
            view.rerender(panel(changed));
            await act(async () => pending.resolve(createGameDetails({ moveCount: 1 })));
            expect(screen.getByText(/Replay unavailable.*final board/i)).toBeVisible();
            expect(screen.queryByText('Won by player 1')).toBeNull();
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            view.rerender(panel(game));
            expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
          });
          it('keeps the moves available if the restored marker map is unreadable', async () => {
            save();
            const game = room();
            const view = render(panel(game));
            await toggle();
            await playAfterLoad();
            const invalid = room();
            Reflect.deleteProperty(invalid.board, 'markers');
            view.rerender(panel(invalid));
            expect(screen.getByText(/Replay unavailable.*verify the final board/i)).toBeVisible();
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            expect(screen.getByRole('button', { name: 'Reload history' })).toBeEnabled();
            view.rerender(panel(game));
            expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
          });
          it('allows an ending announced before the last board arrives', async () => {
            save();
            const game = room(4);
            game.gameStatus = 'active';
            game.moveHistory = [];
            delete game.winner;
            render(panel(game, ending));
            await toggle();
            await playAfterLoad();
          });
          it('refuses stale multiplier totals even when the winner, stacks and rules agree', async () => {
            const rulesOptions = {
              scoring: 'multiplier' as const,
              ringsPerPlayer: 24,
              pointsTarget: 36,
            };
            const game = room();
            const final = (points: number) => ({
              ...game,
              players: openingHands(game, rulesOptions.ringsPerPlayer),
              rulesOptions,
              turnPoints: { points: [points, 0], ringsAtTurnStart: 0 },
            });
            mockGetGameHistory.mockResolvedValue({ ...timeline(), rulesOptions });
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            const view = render(panel(final(1)));
            await toggle();
            await play();
            expect(screen.getByText(/Replay unavailable.*recorded points/i)).toBeVisible();
            expect(screen.queryByText('Won by player 1')).toBeNull();
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            await act(async () => view.rerender(panel(final(0))));
            await playAfterLoad();
          });
        });

        describe('room timeout', () => {
          const timeoutRoom = () => ({ ...room(), currentPlayer: 1, winner: 2 });
          const result = { ...ending, reason: 'timeout' as const, winner: 2 };
          const save = () => {
            mockGetGameHistory.mockResolvedValue({
              ...timeline(),
              result: { reason: 'timeout', winner: 2 },
            });
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
          };
          it.each(['active', 'abandoned'] as const)(
            'withholds an opening timeout in an %s room until the final board arrives',
            async (gameStatus) => {
              const game = createTestGameState({
                id: 'game-1',
                gameStatus,
                currentPlayer: 1,
                winner: 2,
                moveHistory: [],
              });
              mockGetGameHistory.mockResolvedValue({
                gameId: game.id,
                totalMoves: 0,
                moves: [],
                result: { reason: 'timeout', winner: 2 },
              });
              mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 0 }));
              const view = render(panel(game, result));
              await toggle();
              expect(screen.queryByText('Won by player 2')).toBeNull();
              expect(screen.queryByTestId('open-replay-button')).toBeNull();
              expect(screen.getByText(/room has not confirmed a timeout/i)).toBeVisible();
              expect(mockGetGameDetails).not.toHaveBeenCalled();

              // A saved clock can still be checked when the announcement was lost on rejoin.
              const status = gameStatus === 'active' ? 'completed' : 'finished';
              await act(async () => view.rerender(panel({ ...game, gameStatus: status }, null)));
              await play();
              expect(screen.getByText('Won by player 2')).toBeVisible();
              expect(screen.getByText('The game ended before the first move.')).toBeVisible();
              expect(screen.queryByRole('slider')).toBeNull();
            }
          );

          it('checks the opening clock before a replay click and on seat corrections', async () => {
            const game = createTestGameState({
              id: 'game-1',
              gameStatus: 'completed',
              currentPlayer: 1,
              winner: 2,
              moveHistory: [],
            });
            mockGetGameHistory.mockResolvedValue({
              gameId: game.id,
              totalMoves: 0,
              moves: [],
              result: { reason: 'timeout', winner: 2 },
            });
            const view = render(panel(game, result));
            await toggle();
            expect(screen.getByText('Won by player 2')).toBeVisible();
            view.rerender(panel({ ...game, currentPlayer: 2 }, result));
            expect(screen.queryByText('Won by player 2')).toBeNull();
            expect(screen.getByText(/Unconfirmed/)).toBeVisible();
            view.rerender(panel(game, result));
            expect(screen.getByText('Won by player 2')).toBeVisible();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
            expect(mockGetGameDetails).not.toHaveBeenCalled();
          });

          it.each(['missing', 'superseded'] as const)(
            'opens a confirmed timeout with a %s winner on the last board',
            async (previous) => {
              save();
              const game = { ...room(), currentPlayer: 1 };
              if (previous === 'missing') delete game.winner;
              const view = render(panel(game, result));
              await toggle();
              await playAfterLoad();
              expect(screen.getByText('Won by player 2')).toBeVisible();

              // The announcement changes the result, never whose clock was running.
              view.rerender(panel({ ...game, currentPlayer: 2 }, result));
              expect(screen.queryByLabelText('Move scrubber')).toBeNull();
              expect(screen.queryByText('Won by player 2')).toBeNull();
              expect(screen.getByText(/Replay unavailable.*timeout/i)).toBeVisible();
            }
          );

          it('withdraws a timeout when the corrected expired seat won, even on an earlier frame', async () => {
            save();
            const game = timeoutRoom();
            const view = render(panel(game, result));
            await toggle();
            await playAfterLoad();
            const slider = screen.getByLabelText('Move scrubber');
            await act(async () => {
              fireEvent.change(slider, { target: { value: '0' } });
            });
            expect(slider).toHaveValue('0');
            const tick = {
              ...game,
              players: game.players.map((p) => ({ ...p, timeRemaining: 0 })),
            };
            view.rerender(panel(tick, result));
            expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
            view.rerender(panel({ ...tick, currentPlayer: 2 }, result));
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            expect(screen.queryByText('Won by player 2')).toBeNull();
            expect(screen.getByText(/Replay unavailable.*timeout/i)).toBeVisible();
            view.rerender(panel(game, result));
            expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
            expect(screen.getByText('Won by player 2')).toBeVisible();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
            expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
          });

          it.each(['winner to move', 'computer', 'unfinished room'] as const)(
            'blocks fresh playback with a conflicting %s',
            async (conflict) => {
              save();
              const game = timeoutRoom();
              if (conflict === 'winner to move') game.currentPlayer = 2;
              if (conflict === 'computer') game.players[0].type = 'ai';
              if (conflict === 'unfinished room') game.gameStatus = 'active';
              render(panel(game, result));
              await toggle();
              await play();
              expect(screen.queryByLabelText('Move scrubber')).toBeNull();
              expect(screen.queryByText('Won by player 2')).toBeNull();
              expect(screen.getByText(/Replay unavailable.*timeout/i)).toBeVisible();
            }
          );

          it('compares the expired seat even when the same legacy winner could follow either timeout', async () => {
            save();
            const players = openingHands(createTestGameState({ numPlayers: 3 }));
            // With seat 2 first in roster order it is awarded the game if either 1 or 3 expires.
            const game = {
              ...timeoutRoom(),
              players: [players[1], players[0], players[2]],
              maxPlayers: 3,
            };
            mockGetGameDetails.mockResolvedValue(
              createGameDetails({
                maxPlayers: 3,
                moveCount: 1,
                players: players.map(({ id, username, playerNumber }) => ({
                  id,
                  username,
                  playerNumber,
                  rating: 1500,
                })),
              })
            );
            const view = render(panel(game, result));
            await toggle();
            await playAfterLoad();
            view.rerender(panel({ ...game, currentPlayer: 3 }, result));
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            expect(screen.getByText(/Replay unavailable.*timeout/i)).toBeVisible();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
          });

          it('checks the latest board if the expired seat changes during a details read', async () => {
            save();
            const game = timeoutRoom();
            const pending = deferred<GameDetailsResponse>();
            mockGetGameDetails.mockReturnValueOnce(pending.promise);
            const view = render(panel(game, result));
            await toggle();
            await play();
            view.rerender(panel({ ...game, currentPlayer: 2 }, result));
            await act(async () => pending.resolve(createGameDetails({ moveCount: 1 })));
            expect(screen.getByText(/Replay unavailable.*timeout/i)).toBeVisible();
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            view.rerender(panel(game, result));
            expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
          });
        });

        it.each(['active', 'abandoned', 'missing announcement'] as const)(
          'requires room confirmation of an opening resignation (%s)',
          async (scenario) => {
            const game = createTestGameState({
              id: 'game-1',
              gameStatus: scenario === 'missing announcement' ? 'completed' : scenario,
              winner: 1,
              moveHistory: [],
            });
            mockGetGameHistory.mockResolvedValue({
              gameId: game.id,
              totalMoves: 0,
              moves: [],
              result: ending,
            });
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 0 }));
            const disputed = panel(game, scenario === 'missing announcement' ? null : ending);
            const view = render(disputed);
            await toggle();
            expect(screen.queryByText('Won by player 1')).toBeNull();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(screen.getByText(/room has not confirmed a resignation/i)).toBeVisible();
            expect(mockGetGameDetails).not.toHaveBeenCalled();

            const gameStatus = scenario === 'active' ? 'finished' : 'completed';
            await act(async () => view.rerender(panel({ ...game, gameStatus }, ending)));
            await play();
            expect(screen.getByText('Won by player 1')).toBeVisible();
            expect(screen.getByText('The game ended before the first move.')).toBeVisible();
            expect(screen.queryByRole('slider')).toBeNull();
            await act(async () => view.rerender(disputed));
            expect(screen.queryByText('The game ended before the first move.')).toBeNull();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
          }
        );

        it.each(['timeout', 'resignation'] as const)(
          'rejects an opening %s missing its required recorded departure',
          async (reason) => {
            const rulesOptions = { departureProtocol: 'play-on-v1' as const };
            const game = createTestGameState({
              id: 'game-1',
              gameStatus: 'completed',
              numPlayers: 3,
              currentPlayer: 1,
              winner: 2,
              moveHistory: [],
              rulesOptions,
            });
            mockGetGameHistory.mockResolvedValue({
              gameId: game.id,
              totalMoves: 0,
              moves: [],
              rulesOptions,
              result: { reason, winner: 2 },
            });
            render(
              panel(game, {
                reason,
                winner: 2,
                finalScore: {
                  ringsEliminated: { 1: 0, 2: 0, 3: 0 },
                  territorySpaces: { 1: 0, 2: 0, 3: 0 },
                  ringsRemaining: { 1: 18, 2: 18, 3: 18 },
                },
              })
            );
            await toggle();
            expect(screen.queryByText('Won by player 2')).toBeNull();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(screen.getByText(/missing the recorded departure/i)).toBeVisible();
            expect(mockGetGameDetails).not.toHaveBeenCalled();
          }
        );

        describe('recorded player count', () => {
          // A hosted game with bots may list only the two human accounts in details.
          const forSeats = (count: number) => {
            const players = openingHands(createTestGameState({ numPlayers: count })).map(
              (player, i) => (i < 2 ? player : { ...player, type: 'ai' as const })
            );
            return { ...room(), players, maxPlayers: count };
          };
          const detailsFor = (count: number) =>
            createGameDetails({ moveCount: 1, maxPlayers: count });
          const retry = () => click(screen.getByRole('button', { name: 'Retry replay' }));

          it.each([
            [2, 3],
            [3, 2],
            [4, 3],
          ])(
            'refuses %i live seats with %i recorded and retries only details',
            async (seats, stale) => {
              mockGetGameDetails
                .mockResolvedValueOnce(detailsFor(stale))
                .mockResolvedValueOnce(detailsFor(seats));
              await showHistory(forSeats(seats));
              await play();
              expect(screen.queryByLabelText('Move scrubber')).toBeNull();
              expect(screen.getByText(/recorded player count differs/i)).toBeVisible();
              expect(screen.queryByText('Won by player 1')).toBeNull();
              await retry();
              expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
              expect(screen.getByText('Won by player 1')).toBeVisible();
              expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
              expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
            }
          );

          it('rechecks a corrected seat count even after playback succeeded', async () => {
            mockGetGameDetails
              .mockResolvedValueOnce(detailsFor(3))
              .mockResolvedValueOnce(detailsFor(3))
              .mockResolvedValueOnce(detailsFor(2));
            const view = await showHistory(forSeats(3));
            await playAfterLoad();
            mockGetGameHistory.mockResolvedValueOnce(timeline());
            await act(async () => view.rerender(panel(forSeats(2))));
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            await play();
            expect(screen.getByText(/recorded player count differs/i)).toBeVisible();
            await retry();
            expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
          });

          it('ignores the earlier details request when the room gains a bot seat', async () => {
            const pending = deferred<GameDetailsResponse>();
            mockGetGameDetails
              .mockReturnValueOnce(pending.promise)
              .mockResolvedValueOnce(detailsFor(3));
            const view = await showHistory(forSeats(2));
            await play();
            const signal = mockGetGameDetails.mock.calls[0][1];
            mockGetGameHistory.mockResolvedValueOnce(timeline());
            await act(async () => view.rerender(panel(forSeats(3))));
            expect(signal?.aborted).toBe(true);
            await playAfterLoad();
            await act(async () => pending.resolve(detailsFor(2)));
            expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
            expect(screen.queryByText(/recorded player count differs/i)).toBeNull();
          });
        });

        describe('recorded opening rules', () => {
          it.each([
            { swapRuleEnabled: true },
            { ringsPerPlayer: 24 },
            { territoryClaim: 'keep-a-stack' },
          ] as const)(
            'rejects stale rules on rejoin and accepts %j on Retry',
            async (rulesOptions) => {
              const game = room();
              mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
              const view = await showHistory(game);
              await playAfterLoad();
              mockGetGameHistory.mockResolvedValueOnce(timeline());
              await act(async () =>
                view.rerender(
                  panel({
                    ...game,
                    rulesOptions,
                    players: openingHands(
                      game,
                      'ringsPerPlayer' in rulesOptions ? rulesOptions.ringsPerPlayer : undefined
                    ),
                  })
                )
              );
              expect(screen.queryByLabelText('Move scrubber')).toBeNull();
              expect(screen.queryByTestId('open-replay-button')).toBeNull();
              expect(screen.getByText(/recorded opening rules differ/i)).toBeVisible();
              expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
              mockGetGameHistory.mockResolvedValueOnce({ ...timeline(), rulesOptions });
              await click(screen.getByRole('button', { name: 'Retry' }));
              await playAfterLoad();
              expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
            }
          );

          it('leaves an open replay alone when a rejoin makes legacy defaults explicit', async () => {
            const game = room();
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            const view = await showHistory(game);
            await playAfterLoad();
            view.rerender(
              panel({ ...game, rulesOptions: { ringsPerPlayer: 18, swapRuleEnabled: false } })
            );
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
            expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
          });

          it('refuses a recorded swap option even when the players never used it', async () => {
            mockGetGameHistory.mockResolvedValueOnce({
              ...timeline(),
              rulesOptions: { swapRuleEnabled: true },
            });
            render(panel(room()));
            await toggle();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(screen.getByRole('button', { name: 'Retry' })).toBeVisible();
          });

          it('rejects an invalid opening without crashing the room or accepting two bad supplies', async () => {
            const rulesOptions = { ringsPerPlayer: 0 };
            mockGetGameHistory.mockResolvedValueOnce({ ...timeline(), rulesOptions });
            render(panel({ ...room(), rulesOptions }));
            await toggle();
            expect(screen.getByText(/recorded opening rules differ/i)).toBeVisible();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
          });

          it('accepts the default multiplier target but refuses the old game after a target correction', async () => {
            const options = { scoring: 'multiplier' as const, ringsPerPlayer: 24 };
            const game = { ...room(), rulesOptions: options };
            const recording = { ...timeline(), rulesOptions: { ...options, pointsTarget: 36 } };
            mockGetGameHistory.mockResolvedValue(recording);
            const view = render(panel(game));
            await toggle();
            expect(screen.getByTestId('open-replay-button')).toBeVisible();
            view.rerender(panel({ ...game, rulesOptions: recording.rulesOptions }));
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
            await act(async () =>
              view.rerender(panel({ ...game, rulesOptions: { ...options, pointsTarget: 48 } }))
            );
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(screen.getByText(/recorded opening rules differ/i)).toBeVisible();
          });

          it('keeps moves readable until a result arrives with the rule information', async () => {
            const moves = timeline();
            delete moves.result;
            mockGetGameHistory.mockResolvedValueOnce(moves);
            render(panel({ ...room(), rulesOptions: { ringsPerPlayer: 24 } }));
            await toggle();
            expect(screen.getByRole('button', { name: 'Reload history' })).toBeVisible();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
          });
        });

        describe('sidebar round requirements', () => {
          const fiveRounds = { lpsRoundsRequired: 5 };
          const fiveRoundHistory = () => ({ ...timeline(), rulesOptions: fiveRounds });

          it('retires a three-round board and waits for a matching recording on Retry', async () => {
            const game = room();
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            const view = await showHistory(game);
            await playAfterLoad();
            mockGetGameHistory.mockResolvedValueOnce(timeline());
            await act(async () => view.rerender(panel({ ...game, ...fiveRounds })));
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(screen.getByText(/last-player-standing rules differ/i)).toBeVisible();
            expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
            mockGetGameHistory.mockResolvedValueOnce(fiveRoundHistory());
            await click(screen.getByRole('button', { name: 'Retry' }));
            await playAfterLoad();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(3);
          });

          it('keeps playback when the same requirement moves into rulesOptions', async () => {
            const game = room();
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            mockGetGameHistory.mockResolvedValueOnce(fiveRoundHistory());
            const view = render(panel({ ...game, ...fiveRounds }));
            await toggle();
            await playAfterLoad();
            await act(async () => view.rerender(panel({ ...game, rulesOptions: fiveRounds })));
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
            expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
          });

          it.each([
            ['default', {}],
            ['invalid', { lpsRoundsRequired: 0 }],
            ['contradictory', { ...fiveRounds, rulesOptions: { lpsRoundsRequired: 3 } }],
          ] as const)('refuses five recorded rounds for a %s room', async (_, options) => {
            mockGetGameHistory.mockResolvedValueOnce(fiveRoundHistory());
            render(panel({ ...room(), ...options }));
            await toggle();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(screen.getByRole('button', { name: 'Retry' })).toBeVisible();
            expect(mockGetGameDetails).not.toHaveBeenCalled();
          });
        });

        describe('corrected room actions', () => {
          const reland = (game: ReturnType<typeof room>) => ({
            ...game,
            board: room(4).board,
            moveHistory: game.moveHistory.map((move, i) =>
              i === 0 ? { ...move, to: { x: 4, y: 3 } } : move
            ),
          });

          it('retires the old board when the same move ID gets a new landing', async () => {
            const game = room();
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            const view = await showHistory(game);
            await playAfterLoad();
            view.rerender(
              panel({
                ...game,
                moveHistory: game.moveHistory.map((move) => ({
                  ...move,
                  thinkTime: 50,
                  timestamp: new Date(),
                  placementCount: 1,
                })),
              })
            );
            expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);

            const pending = deferred<GameHistoryResponse>();
            mockGetGameHistory.mockReturnValueOnce(pending.promise);
            view.rerender(panel(reland(game)));
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            await act(async () => pending.resolve(timeline(4)));
            await playAfterLoad();
            expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
          });

          it('rejects a fresh recording with the old landing until the list catches up', async () => {
            mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
            await showHistory(reland(room()));
            await play();
            expect(screen.queryByLabelText('Move scrubber')).toBeNull();
            expect(screen.getByText(/recorded actions disagree/i)).toBeVisible();
            mockGetGameHistory.mockResolvedValueOnce(timeline(4));
            await click(screen.getByRole('button', { name: 'Reload history' }));
            await playAfterLoad();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
          });

          it.each(['earlier landing', 'placement count', 'forced payment'] as const)(
            'drops a late response when the %s changes under an unchanged final move ID',
            async (change) => {
              const game = room();
              if (change === 'forced payment') {
                game.moveHistory[0] = {
                  ...game.moveHistory[0],
                  type: 'forced_elimination',
                  eliminatedRings: [{ player: 1, count: 2 }],
                };
              }
              game.moveHistory.push({
                ...createTestMove(1, { id: 'unchanged', moveNumber: 2 }),
                type: 'no_movement_action',
              });
              const pending = deferred<GameHistoryResponse>();
              mockGetGameHistory.mockReturnValueOnce(pending.promise);
              const view = render(panel(game));
              await toggle();
              const signal = mockGetGameHistory.mock.calls[0][1];
              const corrected =
                change === 'earlier landing'
                  ? reland(game)
                  : {
                      ...game,
                      moveHistory: game.moveHistory.map((move, i) =>
                        i !== 0
                          ? move
                          : change === 'placement count'
                            ? { ...move, placementCount: 2 }
                            : { ...move, eliminatedRings: [{ player: 1, count: 1 }] }
                      ),
                    };
              mockGetGameHistory.mockResolvedValueOnce(history('Updated player'));
              await act(async () => view.rerender(panel(corrected)));
              expect(signal?.aborted).toBe(true);
              await act(async () => pending.resolve(history('Earlier player')));
              expect(screen.getByText('Updated player')).toBeVisible();
              expect(screen.queryByText('Earlier player')).toBeNull();
            }
          );
        });

        describe('final room move count', () => {
          const secondMove = {
            ...createTestMove(1, { moveNumber: 2, from: { x: 3, y: 3 }, to: { x: 3, y: 4 } }),
            type: 'move_stack' as const,
          };

          it.each(['resignation', 'timeout', 'territory_control'] as const)(
            'rejects an empty %s recording after a move and recovers on retry',
            async (reason) => {
              const result = { reason, winner: 1 };
              mockGetGameHistory
                .mockResolvedValueOnce({ gameId: 'game-1', moves: [], totalMoves: 0, result })
                .mockResolvedValueOnce({ ...timeline(), result });
              render(panel(room(), { ...ending, reason }));
              await toggle();
              expect(screen.queryByTestId('open-replay-button')).toBeNull();
              expect(screen.queryByText('No moves recorded yet.')).toBeNull();
              expect(screen.queryByText('Won by player 1')).toBeNull();
              const retry = screen.getByRole('button', { name: 'Retry' });
              retry.focus();
              await click(retry);
              expect(screen.getByTestId('open-replay-button')).toHaveFocus();
              expect(screen.getByText('Won by player 1')).toBeVisible();
              expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
              expect(mockGetGameDetails).not.toHaveBeenCalled();
            }
          );

          it.each(['finished', 'abandoned'] as const)(
            'rejects a legal prefix for a %s board with a longer history',
            async (gameStatus) => {
              const game = room();
              game.moveHistory.push(secondMove);
              mockGetGameHistory.mockResolvedValueOnce(timeline());
              render(panel({ ...game, gameStatus }));
              await toggle();
              expect(screen.queryByTestId('open-replay-button')).toBeNull();
              expect(screen.getByRole('button', { name: 'Retry' })).toBeVisible();
            }
          );

          it('rechecks an announcement once the final board replaces an older one', async () => {
            const game = room();
            const longer = {
              ...timeline(),
              moves: [
                ...timeline().moves,
                createMove({ moveNumber: 2, moveType: secondMove.type, moveData: secondMove }),
              ],
              totalMoves: 2,
            };
            mockGetGameHistory.mockResolvedValue(longer);
            const view = render(panel({ ...game, gameStatus: 'active' }, ending));
            await toggle();
            expect(screen.getByTestId('open-replay-button')).toBeVisible();
            await act(async () => view.rerender(panel(game, ending)));
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(screen.getByRole('button', { name: 'Retry' })).toBeVisible();
          });

          it('allows a saved history when the final snapshot omits its moves', async () => {
            await showHistory({ ...room(), moveHistory: [] });
            expect(screen.getByTestId('open-replay-button')).toBeVisible();
          });

          it('keeps a partial list readable while the result is still missing', async () => {
            const game = room();
            game.moveHistory.push(secondMove);
            mockGetGameHistory.mockResolvedValueOnce(history());
            render(panel(game));
            await toggle();
            expect(screen.getByText('Player One')).toBeVisible();
            expect(screen.getByRole('button', { name: 'Reload history' })).toBeVisible();
          });
        });

        it('keeps the moves and offers a reload when the room ends ahead of its recording', async () => {
          const game = room();
          game.gameStatus = 'active';
          delete game.winner;
          mockGetGameHistory
            .mockResolvedValueOnce(history())
            .mockResolvedValueOnce(history())
            .mockResolvedValueOnce(history())
            .mockResolvedValueOnce(timeline());
          const view = render(panel(game, null));
          await toggle();
          const reload = () => screen.getByRole('button', { name: 'Reload history' });
          expect(screen.queryByRole('button', { name: 'Reload history' })).toBeNull();

          // An announcement can finish the game without sending a new board.
          await act(async () => view.rerender(panel(game, ending)));
          expect(screen.getByText('Player One')).toBeVisible();
          expect(screen.queryByTestId('open-replay-button')).toBeNull();
          expect(screen.queryByText('Won by player 1')).toBeNull();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
          reload().focus();
          await click(reload());
          expect(reload()).toHaveFocus();
          expect(fireEvent.keyDown(reload(), { key: 'Enter', repeat: true })).toBe(false);
          expect(mockGetGameHistory).toHaveBeenCalledTimes(3);
          await click(reload());
          expect(screen.getByTestId('open-replay-button')).toHaveFocus();
          expect(screen.getByText('Won by player 1')).toBeVisible();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(4);
          expect(mockGetGameDetails).not.toHaveBeenCalled();
        });

        it.each(['completed', 'finished', 'abandoned'] as const)(
          'allows a fresh read of an empty %s recording without guessing a winner',
          async (gameStatus) => {
            const game = room();
            game.gameStatus = gameStatus;
            game.moveHistory = [];
            delete game.winner;
            mockGetGameHistory.mockResolvedValueOnce({ gameId: game.id, moves: [], totalMoves: 0 });
            render(panel(game, null));
            await toggle();
            expect(screen.queryByText('No moves recorded yet.')).toBeNull();
            expect(screen.getByRole('button', { name: 'Reload history' })).toBeVisible();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
          }
        );

        it.each([
          'territory_control',
          'ring_elimination',
          'last_player_standing',
          'draw',
          'game_completed',
        ] as const)(
          'offers a manual reload for missing moves after %s without inventing a replay',
          async (reason) => {
            const game = room();
            game.moveHistory = [];
            const saved = {
              gameId: game.id,
              moves: [],
              totalMoves: 0,
              result: { reason, winner: 1 },
            };
            mockGetGameHistory.mockResolvedValue(saved);
            render(panel(game, null));
            await toggle();

            expect(screen.getByText(/Player 1 won.*recording has no moves/i)).toBeVisible();
            expect(screen.queryByText('No moves were recorded.')).toBeNull();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
            const reload = () => screen.getByRole('button', { name: 'Reload history' });
            reload().focus();
            await click(reload());
            expect(reload()).toHaveFocus();
            expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
            expect(mockGetGameDetails).not.toHaveBeenCalled();
          }
        );

        it('does not award a win for missing moves while the room is still active', async () => {
          const game = createTestGameState({ id: 'game-1', gameStatus: 'active', moveHistory: [] });
          const empty = { gameId: game.id, totalMoves: 0, moves: [] };
          mockGetGameHistory
            .mockResolvedValueOnce({ ...empty, result: { reason: 'territory_control', winner: 1 } })
            .mockResolvedValueOnce(empty);
          render(panel(game, null));
          await toggle();
          expect(screen.queryByText('Won by player 1')).toBeNull();
          expect(screen.getByText('This recording has no moves.')).toBeVisible();
          await click(screen.getByRole('button', { name: 'Reload history' }));
          expect(screen.getByText('No moves recorded yet.')).toBeVisible();
          expect(screen.queryByRole('button', { name: 'Reload history' })).toBeNull();
          expect(mockGetGameDetails).not.toHaveBeenCalled();
        });

        it('preserves an empty abandonment without offering a replay or reload', async () => {
          const game = createTestGameState({
            id: 'game-1',
            gameStatus: 'abandoned',
            moveHistory: [],
          });
          mockGetGameHistory.mockResolvedValue({
            gameId: game.id,
            totalMoves: 0,
            moves: [],
            result: { reason: 'abandonment', winner: null },
          });
          render(panel(game, null));
          await toggle();
          expect(screen.getByText('No moves were recorded.')).toBeVisible();
          expect(screen.queryByRole('button', { name: 'Reload history' })).toBeNull();
          expect(screen.queryByTestId('open-replay-button')).toBeNull();
          expect(mockGetGameDetails).not.toHaveBeenCalled();
        });

        it('can retry after an offline refresh before the first move', async () => {
          mockGetGameHistory
            .mockResolvedValueOnce({ gameId: 'game-1', moves: [], totalMoves: 0 })
            .mockRejectedValueOnce(new Error('Offline'))
            .mockResolvedValueOnce({
              gameId: 'game-1',
              moves: [],
              totalMoves: 0,
              result: { reason: 'resignation', winner: 1 },
            });
          const game = room();
          game.moveHistory = [];
          // The room has announced the resignation. Only the saved result is delayed.
          render(panel(game, ending));
          await toggle();
          await click(screen.getByRole('button', { name: 'Reload history' }));
          expect(screen.getByText(/Offline/)).toBeVisible();
          await click(screen.getByRole('button', { name: 'Retry' }));
          expect(screen.getByText('Won by player 1')).toBeVisible();
          expect(screen.getByTestId('open-replay-button')).toBeVisible();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(3);
        });

        it('retires a cached board on a corrected winner but leaves it open on clock updates', async () => {
          const game = room();
          mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 1 }));
          const view = await showHistory(game);
          await playAfterLoad();
          view.rerender(
            panel({
              ...game,
              players: game.players.map((p) => ({ ...p, timeRemaining: 5 })).reverse(),
            })
          );
          expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(1);

          const next = deferred<GameHistoryResponse>();
          mockGetGameHistory.mockReturnValueOnce(next.promise);
          view.rerender(panel({ ...game, winner: 2 }));
          expect(screen.queryByLabelText('Move scrubber')).toBeNull();
          expect(screen.queryByText('Won by player 1')).toBeNull();
          await act(async () =>
            next.resolve({ ...timeline(), result: { reason: 'resignation', winner: 2 } })
          );
          expect(screen.getByText('Won by player 2')).toBeVisible();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
        });

        it('rejects a stale winner in the new read after a rejoin and lets the player retry', async () => {
          const game = room();
          const view = await showHistory(game);
          const pending = deferred<GameHistoryResponse>();
          mockGetGameHistory.mockReturnValueOnce(pending.promise);
          view.rerender(panel({ ...game, winner: 2 }));
          await act(async () => pending.resolve(timeline()));
          expect(screen.queryByText('Won by player 1')).toBeNull();
          expect(screen.queryByTestId('open-replay-button')).toBeNull();
          expect(mockGetGameDetails).not.toHaveBeenCalled();
          mockGetGameHistory.mockResolvedValueOnce({
            ...timeline(),
            result: { reason: 'resignation', winner: 2 },
          });
          await click(screen.getByRole('button', { name: 'Retry' }));
          expect(screen.getByText('Won by player 2')).toBeVisible();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(3);
        });

        it.each([
          ['wrong reason', ending, { reason: 'timeout', winner: 1 }],
          ['explicitly no winner', { ...ending, reason: 'draw' }, { reason: 'draw', winner: null }],
          [
            'award after draw correction',
            { reason: 'draw', finalScore: ending.finalScore },
            { reason: 'game_completed', winner: 1 },
          ],
        ] as const)(
          'rejects a conflicting announcement and recording (%s)',
          async (_label, result, saved) => {
            mockGetGameHistory.mockResolvedValueOnce({ ...timeline(), result: saved });
            render(panel(room(), result));
            await toggle();
            expect(screen.queryByTestId('open-replay-button')).toBeNull();
            expect(screen.getByRole('button', { name: 'Retry' })).toBeVisible();
            expect(mockGetGameDetails).not.toHaveBeenCalled();
          }
        );

        it.each([
          ['game_completed', 'draw', 2],
          ['draw', 'game_completed', 2],
          ['draw', 'draw', null],
        ] as const)(
          'honors result-only %s over the old board for a compatible %s ending with winner %s',
          async (reason, saved, winner) => {
            const result = {
              reason,
              finalScore: ending.finalScore,
              ...(winner === null ? {} : { winner }),
            };
            mockGetGameHistory.mockResolvedValueOnce({
              ...timeline(),
              result: { reason: saved, winner },
            });
            render(panel(room(), result));
            await toggle();
            expect(screen.getByTestId('open-replay-button')).toBeVisible();
            expect(
              screen.getByText(winner === null ? 'Result: Draw' : 'Won by player 2')
            ).toBeVisible();
          }
        );

        it('refreshes an announced ending without a replacement board', async () => {
          const game = room();
          delete game.winner;
          const view = await showHistory(game);
          mockGetGameHistory.mockResolvedValueOnce({
            ...timeline(),
            result: { reason: 'timeout', winner: 2 },
          });
          view.rerender(panel(game, { ...ending, winner: 2, reason: 'timeout' }));
          expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
          await screen.findByText('Won by player 2');
        });

        it('keeps equivalent rules but ignores a late history after a seed correction', async () => {
          const game = {
            ...room(),
            rngSeed: 4,
            rulesOptions: { ringsPerPlayer: 18, swapRuleEnabled: false },
          };
          const old = deferred<GameHistoryResponse>();
          mockGetGameHistory.mockReturnValueOnce(old.promise);
          const view = render(panel(game));
          await toggle();
          const signal = mockGetGameHistory.mock.calls[0][1];
          view.rerender(
            panel({ ...game, rulesOptions: { swapRuleEnabled: false, ringsPerPlayer: 18 } })
          );
          expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
          expect(signal?.aborted).toBe(false);

          mockGetGameHistory.mockResolvedValueOnce(history('Corrected'));
          view.rerender(panel({ ...game, rngSeed: 5 }));
          expect(signal?.aborted).toBe(true);
          await screen.findByText('Corrected');
          await act(async () => old.resolve(history('Outdated')));
          expect(screen.queryByText('Outdated')).toBeNull();
          expect(screen.getByText('Corrected')).toBeVisible();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
        });

        it.each([
          { seat: 1, expected: 'Player 1' },
          { seat: 3, expected: 'Player' },
          { seat: undefined, expected: 'Player' },
        ])(
          'uses $expected for seat $seat after a roster correction before the result is saved',
          async ({ seat, expected }) => {
            const game = room();
            const view = await showHistory(game);
            const replacement = { ...game.players[0], id: 'new-owner', username: 'New owner' };
            const pending = history('Previous owner');
            if (seat === undefined) delete pending.moves[0].moveData.player;
            else pending.moves[0].moveData.player = seat;
            mockGetGameHistory.mockResolvedValueOnce(pending);
            await act(async () =>
              view.rerender(panel({ ...game, players: [game.players[1], replacement] }))
            );

            expect(await screen.findByText('This recording has no final result.')).toBeVisible();
            expect(screen.queryByText('Previous owner')).toBeNull();
            expect(screen.queryByTitle('Previous owner')).toBeNull();
            expect(screen.getByTitle(expected)).toHaveTextContent(expected);
            expect(screen.queryByTestId('open-replay-button')).toBeNull();

            const corrected = history('New owner');
            corrected.moves[0].playerId = replacement.id;
            mockGetGameHistory.mockResolvedValueOnce(corrected);
            await click(screen.getByRole('button', { name: 'Reload history' }));
            expect(await screen.findByText('New owner')).toBeVisible();
            expect(mockGetGameDetails).not.toHaveBeenCalled();
          }
        );

        it('rejects a stale human account on fresh reads and recovers with the corrected history', async () => {
          const game = room();
          const replacement = { ...game.players[0], id: 'new-owner', username: 'New owner' };
          const rejoined = { ...game, players: [game.players[1], replacement] };
          const details = createGameDetails({ moveCount: 1 });
          mockGetGameDetails.mockResolvedValue(details);
          mockGetGameHistory.mockResolvedValue(timeline());
          const view = render(panel(game));
          await toggle();
          await playAfterLoad();
          await act(async () => view.rerender(panel(rejoined)));
          await play();
          expect(screen.queryByLabelText('Move scrubber')).toBeNull();
          expect(screen.getByText(/Replay unavailable.*recorded players/i)).toBeVisible();
          expect(screen.queryByText('Won by player 1')).toBeNull();
          expect(screen.queryByText('Player One')).toBeNull();
          expect(screen.queryByTitle('Player One')).toBeNull();

          const corrected = timeline();
          corrected.moves[0] = {
            ...corrected.moves[0],
            playerId: replacement.id,
            playerName: replacement.username,
          };
          mockGetGameHistory.mockResolvedValueOnce(corrected);
          mockGetGameDetails.mockResolvedValueOnce({
            ...details,
            players: [
              { ...details.players[1], playerNumber: 2 },
              { ...details.players[0], playerNumber: 1, id: replacement.id, username: 'Renamed' },
            ],
          });
          await click(screen.getByRole('button', { name: 'Reload history' }));
          await playAfterLoad();
          expect(screen.getByText('New owner')).toBeVisible();
          expect(screen.getByText('Won by player 1')).toBeVisible();
        });

        it('discards a pending replay read when the same seat has a new owner', async () => {
          const game = room();
          const pending = deferred<GameDetailsResponse>();
          mockGetGameDetails.mockReturnValueOnce(pending.promise);
          const view = await showHistory(game);
          await play();
          const signal = mockGetGameDetails.mock.calls[0][1];
          const players = game.players.map((p) =>
            p.playerNumber === 1 ? { ...p, id: 'replacement' } : p
          );
          const updated = history('Updated player');
          updated.moves[0].playerId = 'replacement';
          mockGetGameHistory.mockResolvedValueOnce(updated);
          view.rerender(panel({ ...game, players }));
          expect(signal?.aborted).toBe(true);
          await screen.findByText('Updated player');
          await act(async () => pending.resolve(createGameDetails({ moveCount: 1 })));
          expect(screen.queryByLabelText('Move scrubber')).toBeNull();
          expect(screen.queryByText('Player One')).toBeNull();
        });
      });

      describe('keyboard recovery', () => {
        const retry = () => screen.getByRole('button', { name: 'Retry' });
        const replay = () => screen.getByTestId('open-replay-button');
        async function retryList() {
          const next = deferred<GameHistoryResponse>();
          mockGetGameHistory
            .mockRejectedValueOnce(new Error('Offline'))
            .mockReturnValueOnce(next.promise);
          const view = render(<GameHistoryPanel gameId="game-1" />);
          await screen.findByText(/Offline/);
          retry().focus();
          await click(retry());
          return { next, view };
        }

        it('returns to Retry on another failure and Replay on success', async () => {
          const { next } = await retryList();
          await act(async () => next.reject(new Error('Still offline')));
          expect(retry()).toHaveFocus();
          mockGetGameHistory.mockResolvedValueOnce(timeline());
          await click(retry());
          expect(replay()).toHaveFocus();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(3);
          expect(mockGetGameDetails).not.toHaveBeenCalled();
        });

        it('requires a fresh Enter on the restored action', async () => {
          const { next } = await retryList();
          await act(async () => next.reject(new Error('Still offline')));
          const repeat = { key: 'Enter', repeat: true };
          expect(fireEvent.keyDown(retry(), repeat)).toBe(false);
          expect(fireEvent.keyDown(retry(), { key: 'Enter' })).toBe(true);
          mockGetGameHistory.mockResolvedValueOnce(timeline());
          await click(retry());
          expect(fireEvent.keyDown(replay(), repeat)).toBe(false);
          expect(fireEvent.keyDown(replay(), { key: 'Enter' })).toBe(true);
        });

        it('returns to the history heading when there is no recording', async () => {
          const { next } = await retryList();
          await act(async () => next.resolve(history()));
          const heading = screen.getByRole('button', { name: /Every move, with times/i });
          expect(heading).toHaveFocus();
          expect(fireEvent.keyDown(heading, { key: 'Enter', repeat: true })).toBe(false);
        });

        it('keeps the replay action reachable after an interrupted read and a fresh list', async () => {
          const details = deferred<GameDetailsResponse>();
          mockGetGameHistory.mockResolvedValueOnce(timeline()).mockResolvedValueOnce(timeline(4));
          mockGetGameDetails.mockReturnValueOnce(details.promise);
          // JSDOM keeps a disabled button focused. Simulate the browser blur
          // after the panel receives the click but before the disabled render.
          render(
            <div onClick={(event) => (event.target as HTMLElement).blur()}>
              <GameHistoryPanel gameId="game-1" />
            </div>
          );
          const open = await screen.findByTestId('open-replay-button');
          open.focus();
          await click(open);
          expect(open).toBeDisabled();
          expect(document.body).toHaveFocus();
          await act(async () => details.reject(new Error('Replay offline')));
          expect(screen.getByRole('button', { name: 'Retry replay' })).toHaveFocus();
          const reload = screen.getByRole('button', { name: 'Reload history' });
          reload.focus();
          expect(fireEvent.keyDown(reload, { key: 'Enter', repeat: true })).toBe(false);
          await click(reload);
          expect(replay()).toHaveFocus();
          expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
        });

        it('leaves the player on another control during a late reply', async () => {
          const { next } = await retryList();
          const heading = screen.getByRole('button', { name: /Every move, with times/i });
          heading.focus();
          await act(async () => next.resolve(timeline()));
          expect(replay()).toBeEnabled();
          expect(heading).toHaveFocus();
        });

        it('never transfers a retry to a new turn', async () => {
          const { next, view } = await retryList();
          mockGetGameHistory.mockResolvedValueOnce(timeline());
          view.rerender(<GameHistoryPanel gameId="game-1" historyRevision="next" />);
          await screen.findByTestId('open-replay-button');
          await act(async () => next.resolve(history()));
          expect(replay()).not.toHaveFocus();
        });
      });

      it.each(['open', 'hidden'])(
        'retires the %s cached board when only the recorded destination changes',
        async (mode) => {
          await open();
          const original = screen.getByTestId('move-history').textContent;
          if (mode === 'hidden') await play();
          await toggle();
          mockGetGameHistory.mockResolvedValueOnce(timeline(4));
          await toggle();
          expect(screen.queryByTestId('backend-replay-panel')).toBeNull();
          expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
          await play();
          expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
          expect(screen.getByTestId('move-history').textContent).not.toEqual(original);
        }
      );
      it('discards old replay errors when the accepted list changes', async () => {
        mockGetGameHistory.mockResolvedValueOnce(timeline()).mockResolvedValueOnce(timeline(4));
        mockGetGameDetails.mockRejectedValueOnce(new Error('stale replay'));
        render(<GameHistoryPanel gameId="game-1" />);
        await click(await screen.findByTestId('open-replay-button'));
        expect(screen.getByText(/stale replay/)).toBeVisible();
        await toggle();
        await toggle();
        expect(screen.queryByText(/stale replay/)).toBeNull();
        expect(screen.getByTestId('open-replay-button')).toHaveTextContent(/^Replay$/);
      });
      it('preserves a scrubbed position when the server sends an identical copy', async () => {
        await open();
        await click(screen.getByLabelText('Jump to start'));
        await toggle();
        mockGetGameHistory.mockResolvedValueOnce(timeline());
        await toggle();
        expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
        expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
        expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
      });
      it.each([
        ['a revised move list', 'game-1', false],
        ['a revised failure', 'game-1', true],
        ['another room after a failure', 'game-2', true],
      ] as const)('never commits stale history for %s', async (_label, nextGame, failed) => {
        const pending = deferred<GameHistoryResponse>();
        if (failed) mockGetGameHistory.mockRejectedValueOnce(new Error('Old room failure'));
        else mockGetGameHistory.mockResolvedValueOnce(timeline());
        mockGetGameHistory.mockReturnValueOnce(pending.promise);
        mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: 1 }));

        const stale: string[] = [];
        const panel = (id: string, revision: string) => (
          <React.Profiler
            id="history"
            onRender={() => {
              if (revision !== 'new') return;
              if (screen.queryByTestId('backend-replay-panel')) stale.push('board');
              if (screen.queryByText('Player One')) stale.push('move');
              if (screen.queryByText(/Old room failure/)) stale.push('failure');
            }}
          >
            <GameHistoryPanel gameId={id} historyRevision={revision} />
          </React.Profiler>
        );
        const view = render(panel('game-1', 'old'));
        if (failed) {
          expect(await screen.findByText(/Old room failure/)).toBeVisible();
        } else {
          await click(await screen.findByTestId('open-replay-button'));
          expect(await screen.findByTestId('board-view')).toBeVisible();
        }
        view.rerender(panel(nextGame, 'new'));
        expect(screen.getByText(/Loading the moves/)).toBeVisible();
        await act(async () => pending.resolve({ ...history('Updated player'), gameId: nextGame }));
        expect(await screen.findByText('Updated player')).toBeVisible();
        expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
        expect(stale).toEqual([]);
      });

      it('does not reuse a previous room on a collapsed game change', async () => {
        const view = await open();
        await toggle();
        view.rerender(<GameHistoryPanel gameId="other" />);
        mockGetGameHistory.mockResolvedValueOnce({ ...timeline(), gameId: 'other' });
        await toggle();
        expect(screen.queryByTestId('backend-replay-panel')).toBeNull();
        expect(screen.getByTestId('open-replay-button')).toHaveTextContent(/^Replay$/);
        expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
      });
    });

    describe('sidebar recording requests', () => {
      beforeEach(() => {
        jest.useFakeTimers();
      });
      afterEach(() => {
        jest.useRealTimers();
      });

      const finished = (): GameHistoryResponse => ({
        ...history(),
        result: { reason: 'resignation', winner: 1 },
      });
      const replayButton = () => screen.getByTestId('open-replay-button');

      it.each([
        ['active', 1],
        ['active', 2],
        ['paused', 1],
        ['waiting', 0],
        ['unknown', 1],
      ] as const)(
        'keeps a finished history off the board while details say %s with %i moves',
        async (status, moveCount) => {
          mockGetGameHistory.mockResolvedValue(finished());
          mockGetGameDetails
            .mockResolvedValueOnce(createGameDetails({ status, moveCount }))
            .mockResolvedValueOnce(createGameDetails({ status: 'finished', moveCount: 1 }));
          await act(async () => {
            render(<GameHistoryPanel gameId="game-1" />);
          });
          await act(async () => {
            fireEvent.click(replayButton());
          });
          expect(screen.queryByLabelText('Move scrubber')).toBeNull();
          expect(screen.getByText(/game details do not confirm/i)).toBeVisible();
          await act(async () => {
            fireEvent.click(screen.getByRole('button', { name: 'Retry replay' }));
          });
          expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
          expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
          expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
        }
      );

      it('keeps both retries reachable when history and metadata fail without messages', async () => {
        mockGetGameHistory.mockRejectedValueOnce(new Error()).mockResolvedValueOnce(finished());
        mockGetGameDetails
          .mockRejectedValueOnce(new Error('  '))
          .mockResolvedValueOnce(createGameDetails({ moveCount: 1 }));
        await act(async () => {
          render(<GameHistoryPanel gameId="game-1" />);
        });
        expect(screen.getByText(/Failed to load history/)).toBeVisible();
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
        });
        await act(async () => {
          fireEvent.click(replayButton());
        });
        expect(screen.getByText(/Failed to load replay metadata/)).toBeVisible();
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Retry replay' }));
        });
        expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
        expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
        expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
      });

      it('recovers stalled history on explicit Retry and ignores a late list', async () => {
        const slow = deferred<GameHistoryResponse>();
        const error = jest.fn();
        mockGetGameHistory
          .mockReturnValueOnce(slow.promise)
          .mockResolvedValueOnce(history('Current'));
        render(<GameHistoryPanel gameId="game-1" onError={error} />);
        act(() => {
          jest.advanceTimersByTime(14999);
        });
        expect(screen.getByText('Loading the moves…')).toBeVisible();
        await act(async () => {
          jest.advanceTimersByTime(1);
        });
        expect(screen.getByText(/history.*timed out/i)).toBeVisible();
        expect(mockGetGameHistory.mock.calls[0][1]?.aborted).toBe(true);
        expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
        expect(error).toHaveBeenCalledTimes(1);
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
        });
        expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
        await act(async () => {
          slow.resolve(history('Late'));
        });
        expect(screen.getByText('Current')).toBeVisible();
        expect(screen.queryByText('Late')).toBeNull();
      });

      it('allows one explicit metadata retry without reloading the move list', async () => {
        const error = jest.fn();
        const slow = deferred<GameDetailsResponse>();
        mockGetGameHistory.mockResolvedValue(finished());
        mockGetGameDetails
          .mockReturnValueOnce(slow.promise)
          .mockResolvedValueOnce(createGameDetails({ moveCount: 1 }));
        await act(async () => {
          render(<GameHistoryPanel gameId="game-1" onError={error} />);
        });
        fireEvent.click(replayButton());
        expect(replayButton()).toBeDisabled();
        expect(screen.getByText(/Preparing replay/)).toBeVisible();
        await act(async () => {
          jest.advanceTimersByTime(15000);
        });
        expect(screen.getByText(/replay.*timed out/i)).toBeVisible();
        expect(error).toHaveBeenCalledTimes(1);
        expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
        expect(mockGetGameDetails.mock.calls[0][1]?.aborted).toBe(true);
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Retry replay' }));
        });
        expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
        expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
        await act(async () => {
          slow.reject(new Error('late error'));
        });
        expect(error).toHaveBeenCalledTimes(1);
        expect(screen.queryByText(/unavailable/i)).toBeNull();
        expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
      });

      describe.each(['list', 'details'])('%s', (kind) => {
        it.each(['room', 'revision', 'collapse', 'unmount'])(
          'aborts silently on %s',
          async (why) => {
            const error = jest.fn();
            const list = deferred<GameHistoryResponse>();
            const details = deferred<GameDetailsResponse>();
            if (kind === 'list') mockGetGameHistory.mockReturnValueOnce(list.promise);
            else mockGetGameHistory.mockResolvedValueOnce(finished());
            mockGetGameHistory.mockResolvedValue({
              ...history('Fresh'),
              gameId: why === 'room' ? 'other' : 'game-1',
            });
            mockGetGameDetails.mockReturnValueOnce(details.promise);
            const page = render(<GameHistoryPanel gameId="game-1" onError={error} />);
            if (kind === 'details')
              fireEvent.click(await screen.findByTestId('open-replay-button'));
            const signal = (kind === 'list' ? mockGetGameHistory : mockGetGameDetails).mock
              .calls[0][1];
            expect(signal?.aborted).toBe(false);
            await act(async () => {
              if (why === 'unmount') page.unmount();
              else if (why === 'collapse')
                fireEvent.click(screen.getByRole('button', { name: /Every move, with times/ }));
              else
                page.rerender(
                  <GameHistoryPanel
                    gameId={why === 'room' ? 'other' : 'game-1'}
                    historyRevision="changed"
                    onError={error}
                  />
                );
            });
            expect(signal?.aborted).toBe(true);
            await act(async () => {
              if (why === 'collapse')
                fireEvent.click(screen.getByRole('button', { name: /Every move, with times/ }));
              if (kind === 'list') list.resolve(history('Old'));
              else details.reject(new Error('obsolete metadata'));
              jest.advanceTimersByTime(16000);
            });
            expect(error).not.toHaveBeenCalled();
            if (why !== 'unmount') expect(screen.getByText('Fresh')).toBeVisible();
            expect(screen.queryByTestId('backend-replay-panel')).toBeNull();
          }
        );
      });
    });

    it('does not refetch loaded rows on twenty unrelated host renders', async () => {
      mockGetGameHistory.mockResolvedValue(history());
      const panel = () => <GameHistoryPanel gameId="game-1" onError={() => undefined} />;
      const view = render(panel());
      await screen.findByText('Player One');
      for (let i = 0; i < 20; i++) view.rerender(panel());
      expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
      expect(screen.queryByText('Loading the moves…')).not.toBeInTheDocument();
      expect(screen.getByText('Player One')).toBeInTheDocument();
    });

    it('keeps the pending history read alive when the handler changes', async () => {
      const read = deferred<GameHistoryResponse>();
      mockGetGameHistory.mockReturnValue(read.promise);
      const view = render(<GameHistoryPanel gameId="game-1" onError={jest.fn()} />);
      view.rerender(<GameHistoryPanel gameId="game-1" onError={jest.fn()} />);
      await act(async () => read.resolve(history()));
      expect(screen.getByText('Player One')).toBeInTheDocument();
      expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
    });

    it('reports failure to the latest handler without a duplicate fetch', async () => {
      const read = deferred<GameHistoryResponse>();
      const old = jest.fn();
      const latest = jest.fn();
      mockGetGameHistory.mockReturnValue(read.promise);
      const view = render(<GameHistoryPanel gameId="game-1" onError={old} />);
      view.rerender(<GameHistoryPanel gameId="game-1" onError={latest} />);
      const error = new Error('load failed');
      await act(async () => read.reject(error));
      expect(old).not.toHaveBeenCalled();
      expect(latest).toHaveBeenCalledTimes(1);
      expect(latest).toHaveBeenCalledWith(error);
      expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
    });

    it('refreshes for new moves and game end and ignores superseded replies', async () => {
      const pending = deferred<GameHistoryResponse>();
      mockGetGameHistory
        .mockReturnValueOnce(pending.promise)
        .mockResolvedValueOnce(history('Latest'))
        .mockResolvedValueOnce({ ...history('Final'), result: { reason: 'timeout', winner: 2 } });
      const panel = (revision: string) => (
        <GameHistoryPanel gameId="game-1" historyRevision={revision} />
      );
      const view = render(panel('active-1'));
      view.rerender(panel('active-2'));
      expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
      await screen.findByText('Latest');
      await act(async () => pending.resolve(history('Stale')));
      expect(screen.queryByText('Stale')).not.toBeInTheDocument();
      view.rerender(panel('completed-2'));
      await screen.findByText('Final');
      expect(screen.getByTestId('open-replay-button')).toBeInTheDocument();
      expect(mockGetGameHistory).toHaveBeenCalledTimes(3);
    });

    it('keeps a collapsed view lazy through revisions and fetches once on opening', async () => {
      mockGetGameHistory.mockResolvedValue(history());
      const panel = (revision: string) => (
        <GameHistoryPanel gameId="game-1" defaultCollapsed historyRevision={revision} />
      );
      const view = render(panel('1'));
      view.rerender(panel('2'));
      expect(mockGetGameHistory).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: /Every move, with times/ }));
      await screen.findByText('Player One');
      expect(mockGetGameHistory).toHaveBeenCalledTimes(1);
    });

    it('sends replay metadata failures to the current handler', async () => {
      const pending = deferred<GameDetailsResponse>();
      const old = jest.fn();
      const latest = jest.fn();
      mockGetGameHistory.mockResolvedValue({
        ...history(),
        result: { reason: 'timeout', winner: 2 },
      });
      mockGetGameDetails.mockReturnValueOnce(pending.promise);
      const view = render(<GameHistoryPanel gameId="game-1" onError={old} />);
      fireEvent.click(await screen.findByTestId('open-replay-button'));
      view.rerender(<GameHistoryPanel gameId="game-1" onError={latest} />);
      const error = new Error('metadata unavailable');
      await act(async () => pending.reject(error));
      expect(old).not.toHaveBeenCalled();
      expect(latest).toHaveBeenCalledTimes(1);
      expect(latest).toHaveBeenCalledWith(error);
      expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
    });
  });

  it('shows loading spinner and message while fetching history', async () => {
    // Return a promise that we resolve manually so we can observe the loading state.
    let resolveHistory: (value: GameHistoryResponse) => void;
    const historyPromise = new Promise<GameHistoryResponse>((resolve) => {
      resolveHistory = resolve;
    });

    mockGetGameHistory.mockReturnValue(historyPromise);

    render(<GameHistoryPanel gameId="loading-game" />);

    // Immediately after render, the loading state should be visible.
    expect(screen.getByText('Loading the moves…')).toBeInTheDocument();

    // Now resolve the history and wait for the move row to appear.
    resolveHistory!({
      gameId: 'loading-game',
      moves: [createMove()],
      totalMoves: 1,
    } satisfies GameHistoryResponse);

    await waitFor(() => {
      expect(screen.getByText('Player One')).toBeInTheDocument();
    });
  });

  it('renders an error state and allows retry when the history request fails', async () => {
    mockGetGameHistory.mockRejectedValueOnce(new Error('Network failure'));

    render(<GameHistoryPanel gameId="error-game" />);

    await waitFor(() => {
      expect(screen.getByText(/Network failure/)).toBeInTheDocument();
    });

    // Retry button should clear error and trigger a new fetch.
    const retryButton = screen.getByRole('button', { name: /Retry/i });
    expect(retryButton).toBeInTheDocument();

    const successHistory: GameHistoryResponse = {
      gameId: 'error-game',
      moves: [createMove({ moveNumber: 1 })],
      totalMoves: 1,
    };
    mockGetGameHistory.mockResolvedValueOnce(successHistory);

    fireEvent.click(retryButton);

    await waitFor(() => {
      expect(screen.getByText('Player One')).toBeInTheDocument();
    });
  });

  describe('replay before the first move', () => {
    async function show(
      result: GameHistoryResponse['result'],
      details: Partial<GameDetailsResponse> = {},
      rulesOptions?: GameHistoryResponse['rulesOptions']
    ) {
      mockGetGameHistory.mockResolvedValue({
        gameId: 'game-1',
        totalMoves: 0,
        moves: [],
        ...(rulesOptions && { rulesOptions }),
        ...(result && { result }),
      });
      mockGetGameDetails.mockResolvedValue(createGameDetails({ moveCount: 0, ...details }));
      await act(async () => {
        render(<GameHistoryPanel gameId="game-1" />);
      });
    }

    it.each([
      ['square8', 'timeout', 2, 64],
      ['hex8', 'resignation', 1, 61],
    ] as const)(
      'reopens the %s final board for a %s without a fictional move',
      async (boardType, reason, winner, cells) => {
        await show({ reason, winner }, { boardType });
        expect(mockGetGameDetails).not.toHaveBeenCalled();
        expect(screen.queryByRole('grid')).toBeNull();
        const toggle = screen.getByTestId('open-replay-button');
        fireEvent.click(toggle);
        const board = await screen.findByRole('grid');
        expect(within(board).getAllByRole('button')).toHaveLength(cells);
        expect(screen.getByText('The game ended before the first move.')).toBeVisible();
        expect(screen.queryByText(/no moves.*yet/i)).toBeNull();
        expect(screen.queryByTestId('move-history')).toBeNull();
        expect(screen.queryByRole('slider')).toBeNull();
        expect(screen.queryByRole('button', { name: 'Step forward' })).toBeNull();
        fireEvent.click(toggle);
        expect(screen.queryByRole('grid')).toBeNull();
        fireEvent.click(toggle);
        expect(screen.getByRole('grid')).toBeVisible();
        expect(mockGetGameDetails).toHaveBeenCalledTimes(1);
      }
    );

    it('retries a stale opening timeout without inventing a first move', async () => {
      await show({ reason: 'timeout', winner: 2 });
      mockGetGameDetails.mockResolvedValueOnce(
        createGameDetails({ status: 'active', moveCount: 0 })
      );
      fireEvent.click(screen.getByTestId('open-replay-button'));
      const retry = await screen.findByRole('button', { name: 'Retry replay' });
      expect(screen.queryByRole('grid')).toBeNull();
      fireEvent.click(retry);
      expect(await screen.findByRole('grid')).toBeVisible();
      expect(screen.queryByRole('slider')).toBeNull();
      expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
    });

    it.each([
      'active metadata',
      'wrong count',
      'wrong winner',
      'computer clock',
      'missing departure',
    ])('keeps the board hidden on %s', async (problem) => {
      const details = createGameDetails({ moveCount: 0 });
      if (problem === 'active metadata') details.status = 'active';
      if (problem === 'wrong count') details.moveCount = 1;
      if (problem === 'computer clock') details.players = [];
      await show(
        { reason: 'timeout', winner: problem === 'wrong winner' ? 1 : 2 },
        details,
        problem === 'missing departure' ? { departureProtocol: 'r185-v1' } : undefined
      );
      fireEvent.click(screen.getByTestId('open-replay-button'));
      expect(await screen.findByText(/Replay unavailable/i)).toBeVisible();
      expect(screen.queryByRole('grid')).toBeNull();
      expect(screen.queryByText('The game ended before the first move.')).toBeNull();
    });

    it.each([
      [2, true],
      [3, false],
    ] as const)(
      'checks legacy three-player timeout winner %i against the opening',
      async (winner, valid) => {
        await show({ reason: 'timeout', winner }, { maxPlayers: 3 });
        fireEvent.click(screen.getByTestId('open-replay-button'));
        if (valid) {
          expect(await screen.findByRole('grid')).toBeVisible();
        } else {
          expect(await screen.findByText(/Replay unavailable/i)).toBeVisible();
          expect(screen.queryByRole('grid')).toBeNull();
        }
      }
    );

    it('rejects a resignation whose score requires an unrecorded action', async () => {
      await show({
        reason: 'resignation',
        winner: 1,
        finalScore: {
          ringsEliminated: { 1: 0, 2: 0 },
          territorySpaces: { 1: 1, 2: 0 },
          ringsRemaining: { 1: 18, 2: 18 },
        },
      });
      fireEvent.click(screen.getByTestId('open-replay-button'));
      expect(await screen.findByText(/Replay unavailable/i)).toBeVisible();
      expect(screen.queryByRole('grid')).toBeNull();
    });

    it('does not close a three-player play-on game without a departure move', async () => {
      await show(
        { reason: 'timeout', winner: 2 },
        { maxPlayers: 3 },
        { departureProtocol: 'play-on-v1' }
      );
      fireEvent.click(screen.getByTestId('open-replay-button'));
      expect(await screen.findByText(/Replay unavailable/i)).toBeVisible();
      expect(screen.queryByRole('grid')).toBeNull();
    });

    it.each([undefined, 'draw', 'territory_control', 'abandonment'] as const)(
      'does not infer an opening ending from %s',
      async (reason) => {
        await show(reason && { reason });
        expect(screen.queryByTestId('open-replay-button')).toBeNull();
        expect(mockGetGameDetails).not.toHaveBeenCalled();
      }
    );
  });

  it('renders an empty state message when there are no moves', async () => {
    const history: GameHistoryResponse = {
      gameId: 'empty-game',
      moves: [],
      totalMoves: 0,
    };

    mockGetGameHistory.mockResolvedValue(history);

    render(<GameHistoryPanel gameId="empty-game" />);

    await waitFor(() => {
      expect(screen.getByText('No moves recorded yet.')).toBeInTheDocument();
    });
  });

  it('does not fetch history when initially collapsed until expanded', async () => {
    mockGetGameHistory.mockResolvedValue({
      gameId: 'lazy-game',
      moves: [createMove()],
      totalMoves: 1,
    });

    render(<GameHistoryPanel gameId="lazy-game" defaultCollapsed={true} />);

    // Initially collapsed: useEffect early-returns; no fetch yet.
    expect(mockGetGameHistory).not.toHaveBeenCalled();

    // Click header to expand, which should trigger fetch.
    const headerButton = screen.getByRole('button', { name: /Every move, with times/ });
    fireEvent.click(headerButton);

    await waitFor(() => {
      expect(mockGetGameHistory).toHaveBeenCalledWith(
        'lazy-game',
        expect.any(AbortSignal),
        undefined
      );
      expect(screen.getByText('Player One')).toBeInTheDocument();
    });
  });

  describe('holding a key on a history row', () => {
    it.each(['Enter', ' '])('expands once for %j and closes on a fresh press', async (key) => {
      mockGetGameHistory.mockResolvedValueOnce({
        gameId: 'keyboard',
        totalMoves: 1,
        moves: [createMove({ moveData: { type: 'place_ring', player: 1, placementCount: 2 } })],
      });
      render(<GameHistoryPanel gameId="keyboard" />);
      const row = await screen.findByRole('button', { name: /Player One/ });
      row.focus();
      fireEvent.keyDown(row, { key });
      expect(screen.getByText(/"placementCount": 2/)).toBeVisible();
      expect(fireEvent.keyDown(row, { key, repeat: true })).toBe(false);
      expect(screen.getByText(/"placementCount": 2/)).toBeVisible();
      expect(row).toHaveAttribute('aria-expanded', 'true');
      fireEvent.keyUp(row, { key });
      fireEvent.keyDown(row, { key });
      expect(screen.queryByText(/"placementCount": 2/)).toBeNull();
      expect(row).toHaveAttribute('aria-expanded', 'false');
      expect(row).toHaveFocus();
    });

    it('keeps a move with no details out of the button list', async () => {
      mockGetGameHistory.mockResolvedValueOnce({
        gameId: 'plain',
        totalMoves: 1,
        moves: [createMove()],
      });
      render(<GameHistoryPanel gameId="plain" />);
      const player = await screen.findByText('Player One');
      expect(player.closest('[aria-expanded], [role="button"], button')).toBeNull();
    });
  });

  describe('imported move categories', () => {
    it.each([
      ['swap_sides', 'Swap Sides'],
      ['skip_placement', 'Pass'],
      ['no_placement_action', 'No placement action'],
    ])('uses the stored %s action without a placeholder path', async (type, label) => {
      const moveData = { type, player: 2, from: { x: 0, y: 0 }, to: { x: 0, y: 0 } };
      mockGetGameHistory.mockResolvedValueOnce({
        gameId: 'import',
        totalMoves: 1,
        moves: [createMove({ moveType: 'move_stack', moveData })],
      });

      render(<GameHistoryPanel gameId="import" />);

      expect(await screen.findByText(label)).toBeVisible();
      expect(screen.queryByText(/from \(|to \(/)).toBeNull();
    });

    it.each([null, '__proto__'])(
      'keeps the row label for an unusable payload type %s',
      async (type) => {
        mockGetGameHistory.mockResolvedValueOnce({
          gameId: 'older',
          totalMoves: 1,
          moves: [createMove({ moveType: 'skip_capture', moveData: { type } })],
        });
        render(<GameHistoryPanel gameId="older" />);
        expect(await screen.findByText('End Capture')).toBeVisible();
      }
    );

    it('distinguishes a recorded capture from a move in the same category', async () => {
      const moveData = {
        type: 'overtaking_capture',
        player: 1,
        from: { x: 1, y: 2 },
        captureTarget: { x: 2, y: 2 },
        to: { x: 3, y: 2 },
      };
      mockGetGameHistory.mockResolvedValueOnce({
        gameId: 'capture',
        totalMoves: 1,
        moves: [createMove({ moveType: 'move_stack', moveData })],
      });

      render(<GameHistoryPanel gameId="capture" />);

      expect(await screen.findByText('from (1,2) → to (3,2)')).toBeInTheDocument();
      expect(screen.getByText('Capture')).toBeVisible();
    });
  });

  describe('positionless account history', () => {
    it.each([
      ['no_placement_action', 'No placement action'],
      ['no_movement_action', 'No movement action'],
      ['no_line_action', 'No line action'],
      ['no_territory_action', 'No territory action'],
      ['skip_placement', 'Pass'],
      ['skip_capture', 'End Capture'],
      ['skip_recovery', 'Skip Recovery'],
      ['skip_territory_processing', 'Skip Territory'],
      ['swap_sides', 'Swap Sides'],
    ])('describes %s without a false path', async (moveType, label) => {
      const moveData = {
        type: moveType,
        player: 1,
        from: { x: 0, y: 0 },
        to: { x: 0, y: 0 },
        moveNumber: 1,
      };
      mockGetGameHistory.mockResolvedValueOnce({
        gameId: 'actions',
        totalMoves: 1,
        moves: [createMove({ moveType, moveData })],
      });
      render(<GameHistoryPanel gameId="actions" />);
      const row = await screen.findByText('Player One');
      expect(screen.queryByText(/from \(|to \(/)).not.toBeInTheDocument();
      expect(screen.getByText(label)).toBeInTheDocument();
      fireEvent.click(row);
      expect(screen.getByText(/stored coordinates are placeholders/i)).toBeInTheDocument();
      expect(screen.getByText(/"moveNumber": 1/)).toHaveTextContent('"from"');
    });

    it('keeps the path for movement and the stack for forced elimination', async () => {
      mockGetGameHistory.mockResolvedValueOnce({
        gameId: 'positions',
        totalMoves: 2,
        moves: [
          createMove({
            moveType: 'move_stack',
            moveData: { from: { x: 0, y: 0 }, to: { x: 4, y: 2 } },
          }),
          createMove({
            moveNumber: 2,
            moveType: 'forced_elimination',
            moveData: { to: { x: 0, y: 0 } },
          }),
        ],
      });
      render(<GameHistoryPanel gameId="positions" />);
      expect(await screen.findByText('from (0,0) → to (4,2)')).toBeInTheDocument();
      expect(screen.getByText('to (0,0)')).toBeInTheDocument();
    });
  });

  it('renders from/to position description including z-coordinate when present', async () => {
    const history: GameHistoryResponse = {
      gameId: 'game-positions',
      moves: [
        createMove({
          moveData: {
            type: 'move_stack',
            player: 1,
            from: { x: 0, y: 0, z: 0 },
            to: { x: 1, y: -1, z: 0 },
          },
        }),
      ],
      totalMoves: 1,
    };

    mockGetGameHistory.mockResolvedValue(history);

    render(<GameHistoryPanel gameId="game-positions" />);

    await waitFor(() => {
      // getPositionDescription builds a single string with both endpoints and
      // includes z when it is defined.
      expect(screen.getByText('from (0,0,0) → to (1,-1,0)')).toBeInTheDocument();
    });
  });

  function twoMoveRecording() {
    const move1 = createMove({
      moveNumber: 1,
      moveData: {
        type: 'place_ring',
        player: 1,
        to: { x: 3, y: 3 },
        placementCount: 1,
      },
    });

    const move2 = createMove({
      moveNumber: 2,
      playerId: 'player-1',
      playerName: 'Player Two',
      timestamp: new Date('2024-01-15T10:06:00Z').toISOString(),
      moveData: {
        type: 'move_stack',
        player: 1,
        from: { x: 3, y: 3 },
        to: { x: 4, y: 3 },
      },
    });

    const history: GameHistoryResponse = {
      gameId: 'replay-game',
      moves: [move1, move2],
      totalMoves: 2,
      result: {
        // Cast to align with the narrowed GameResult reason type used in the API.
        reason: 'resignation' as GameHistoryResponse['result'] extends { reason: infer R }
          ? R
          : never,
        winner: 1,
      },
    };

    const details = createGameDetails({
      id: 'replay-game',
      moveCount: 2,
      winner: {
        id: 'player-1',
        username: 'Player One',
      },
    });

    return { history, details };
  }

  it('passes the spectator viewer for both replay requests', async () => {
    await openTwoMoveReplay(undefined, 'spectator');
    expect(mockGetGameHistory).toHaveBeenCalledWith(
      'replay-game',
      expect.any(AbortSignal),
      'spectator'
    );
    expect(mockGetGameDetails).toHaveBeenCalledWith(
      'replay-game',
      expect.any(AbortSignal),
      'spectator'
    );
  });

  async function openTwoMoveReplay(onRender?: React.ProfilerOnRenderCallback, viewerId?: string) {
    const { history, details } = twoMoveRecording();
    mockGetGameHistory.mockResolvedValueOnce(history);
    mockGetGameDetails.mockResolvedValueOnce(details);

    const panel = <GameHistoryPanel gameId="replay-game" viewerId={viewerId} />;
    render(
      onRender ? (
        <React.Profiler id="history" onRender={onRender}>
          {panel}
        </React.Profiler>
      ) : (
        panel
      )
    );

    // Wait for history to load (textual list)
    await waitFor(() => {
      expect(screen.getByText('Player One')).toBeInTheDocument();
    });

    // Open the backend replay panel
    const replayButton = await screen.findByTestId('open-replay-button');
    fireEvent.click(replayButton);

    // Ensure we fetched game details to construct the GameRecord adapter
    await waitFor(() => {
      expect(mockGetGameDetails).toHaveBeenCalledWith(
        'replay-game',
        expect.any(AbortSignal),
        viewerId
      );
    });

    // Backend replay panel and playback controls should be visible
    expect(await screen.findByTestId('backend-replay-panel')).toBeInTheDocument();
    expect(screen.getByText('Look back')).toBeInTheDocument();

    // Wait until replay snapshots have been reconstructed so the board + move
    // list are rendered. This implies hasSnapshots === true and the scrubber
    // is wired up.
    await screen.findByTestId('move-history');

    // Initial label should show that we are at the end of the game (move 2 / 2)
    expect(screen.getByText('Move 2 of 2')).toBeInTheDocument();
  }

  it.each([
    ['a different row', 100],
    ['the current row', 200],
  ] as const)('pauses playback when choosing %s and keeps the speed', async (_, elapsed) => {
    jest.useFakeTimers();
    try {
      await openTwoMoveReplay();
      const row = screen.getByTestId('move-history').querySelector('button');
      if (!row) throw new Error('Missing first move in replay');
      const slider = screen.getByLabelText('Move scrubber');
      const tick = (ms: number) =>
        act(() => {
          jest.advanceTimersByTime(ms);
        });
      fireEvent.click(screen.getByText('5x'));
      fireEvent.click(screen.getByLabelText('Play'));
      tick(elapsed);
      expect(slider).toHaveValue(elapsed === 100 ? '0' : '1');
      fireEvent.click(row);
      expect(slider).toHaveValue('1');
      tick(1000);
      expect(slider).toHaveValue('1');
      expect(row).toHaveAttribute('aria-current', 'true');
      fireEvent.click(screen.getByLabelText('Play'));
      tick(199);
      expect(slider).toHaveValue('1');
      tick(1);
      expect(slider).toHaveValue('2');
    } finally {
      jest.useRealTimers();
    }
  });

  it('never commits a board from a different step beside the selected move', async () => {
    const frames = new Set<string>();
    await openTwoMoveReplay(() => {
      const panel = document.querySelector('[data-testid="backend-replay-panel"]');
      const slider = panel?.querySelector<HTMLInputElement>('input[type="range"]');
      const board = panel?.querySelector('[data-testid="board-view"]');
      if (!slider || !board) return;
      const stack = board.querySelector('[data-x][aria-label*="Stack height"]');
      const location = stack
        ? `${stack.getAttribute('data-x')},${stack.getAttribute('data-y')}`
        : 'empty';
      frames.add(`${slider.value} ${location}`);
    });

    // The first action places at (3,3), the second moves that stack to (4,3).
    fireEvent.click(screen.getByLabelText('Jump to start'));
    fireEvent.click(screen.getByLabelText('Step forward'));
    fireEvent.click(screen.getByLabelText('Jump to end'));
    expect([...frames].sort()).toEqual(['0 empty', '1 3,3', '2 4,3']);
  });

  it('clears the opening highlight and follows steps back to the final action', async () => {
    await openTwoMoveReplay();
    const list = screen.getByTestId('move-history');
    const rows = list.querySelectorAll('button');
    const active = () => Array.from(list.querySelectorAll('[aria-current="true"]'));
    expect(rows).toHaveLength(2);
    expect(active()).toEqual([rows[1]]);
    fireEvent.click(screen.getByLabelText('Jump to start'));
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
    expect(active()).toEqual([]);
    fireEvent.click(screen.getByLabelText('Step forward'));
    expect(active()).toEqual([rows[0]]);
    fireEvent.click(screen.getByLabelText('Jump to end'));
    expect(active()).toEqual([rows[1]]);
  });

  it.each(['Play', 'Space'])(
    'restarts a completed recording with %s at the selected speed',
    async (control) => {
      await openTwoMoveReplay();
      jest.useFakeTimers();
      try {
        const slider = screen.getByLabelText('Move scrubber');
        const tick = (ms: number) =>
          act(() => {
            jest.advanceTimersByTime(ms);
          });
        fireEvent.click(screen.getByText('5x'));
        fireEvent.click(screen.getByLabelText('Play'));
        expect(slider).toHaveValue('0');
        tick(200);
        tick(200);
        expect(slider).toHaveValue('2');
        expect(screen.getByLabelText('Play')).toBeInTheDocument();

        if (control === 'Play') fireEvent.click(screen.getByLabelText('Play'));
        else fireEvent.keyDown(window, { key: ' ' });
        expect(slider).toHaveValue('0');
        tick(199);
        expect(slider).toHaveValue('0');
        tick(1);
        expect(slider).toHaveValue('1');
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it('keeps finished sidebar shortcuts behind an open dialog', async () => {
    await openTwoMoveReplay();
    const modal = render(<div role="dialog" aria-modal="true" />);
    fireEvent.keyDown(window, { key: 'Home' });
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('2');
    modal.unmount();
    fireEvent.keyDown(window, { key: 'Home' });
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
    expect(screen.queryByText(/^(Return to Live|Back to the game)$/)).toBeNull();
  });

  it('opens backend replay for a finished game and allows scrubbing through moves', async () => {
    await openTwoMoveReplay();
    // Scrub back to an earlier move and verify the indicator updates
    const scrubber = screen.getByLabelText('Move scrubber') as HTMLInputElement;
    fireEvent.change(scrubber, { target: { value: '1' } });

    await waitFor(() => {
      expect(screen.getByText('Move 1 of 2')).toBeInTheDocument();
    });
  });

  it.each([0, 2])(
    'refuses a one-move history when the completed game details report %i moves',
    async (moveCount) => {
      const { history, details } = twoMoveRecording();
      mockGetGameHistory.mockResolvedValueOnce({
        ...history,
        moves: history.moves.slice(0, 1),
        totalMoves: 1,
      });
      mockGetGameDetails.mockResolvedValueOnce({ ...details, moveCount });
      render(<GameHistoryPanel gameId={history.gameId} />);
      const open = await screen.findByTestId('open-replay-button');
      await act(async () => {
        fireEvent.click(open);
      });
      expect(screen.queryByTestId('board-view')).toBeNull();
      expect(screen.getByText(/move counts disagree/i)).toBeVisible();

      mockGetGameHistory.mockResolvedValueOnce(history);
      mockGetGameDetails.mockResolvedValueOnce(details);
      fireEvent.click(screen.getByRole('button', { name: 'Reload history' }));
      fireEvent.click(await screen.findByTestId('open-replay-button'));
      expect(await screen.findByTestId('board-view')).toBeVisible();
      expect(screen.getByLabelText('Move scrubber')).toHaveValue('2');
      expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
      expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
    }
  );

  it.each([
    ['a gap in action numbers', createMove({ moveNumber: 2 })],
    [
      'a stack movement before placement',
      createMove({
        moveType: 'move_stack',
        moveData: { type: 'move_stack', player: 1, from: { x: 0, y: 0 }, to: { x: 1, y: 0 } },
      }),
    ],
    [
      'an opening action by the wrong player',
      createMove({
        playerId: 'player-2',
        playerName: 'Player Two',
        moveData: { type: 'place_ring', player: 2, to: { x: 3, y: 3 } },
      }),
    ],
  ] as const)('can reload a corrected history after rejecting %s', async (_label, badMove) => {
    const corrected: GameHistoryResponse = {
      gameId: 'game-1',
      moves: [createMove()],
      totalMoves: 1,
      result: { reason: 'timeout', winner: 2 },
    };
    mockGetGameHistory.mockResolvedValueOnce({ ...corrected, moves: [badMove] });
    mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: 1 }));
    render(<GameHistoryPanel gameId="game-1" />);
    fireEvent.click(await screen.findByTestId('open-replay-button'));
    expect(await screen.findByText(/Replay unavailable/i)).toBeVisible();
    expect(screen.queryByTestId('board-view')).toBeNull();
    expect(mockGetGameHistory).toHaveBeenCalledTimes(1);

    const reload = screen.getByRole('button', { name: 'Reload history' });
    mockGetGameHistory.mockResolvedValueOnce(corrected);
    mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: 1 }));
    fireEvent.click(reload);
    fireEvent.click(await screen.findByTestId('open-replay-button'));
    const board = await screen.findByTestId('board-view');
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
    expect(board.querySelector('[data-x="3"][data-y="3"]')).toHaveAttribute(
      'aria-label',
      expect.stringContaining('Stack height')
    );
    expect(screen.queryByText(/Replay unavailable/i)).toBeNull();
    expect(mockGetGameHistory).toHaveBeenCalledTimes(2);
    expect(mockGetGameDetails).toHaveBeenCalledTimes(2);
  });

  it('explains a rejected recording in history without showing a broken board', async () => {
    const move = createMove();
    mockGetGameHistory.mockResolvedValueOnce({
      gameId: 'game-1',
      moves: [{ ...move, moveData: { ...move.moveData, to: { x: 99, y: 99 } } }],
      totalMoves: 1,
      result: { reason: 'timeout', winner: 2 },
    });
    mockGetGameDetails.mockResolvedValueOnce(createGameDetails({ moveCount: 1 }));
    render(<GameHistoryPanel gameId="game-1" />);
    fireEvent.click(await screen.findByTestId('open-replay-button'));
    const failure = await screen.findByText(/Cannot replay move 1/);
    expect(failure).toHaveTextContent('The recorded placement has invalid coordinates.');
    expect(failure).not.toHaveTextContent(/FSM|errorCode/);
    expect(screen.queryByTestId('board-view')).toBeNull();
  });

  it('surfaces the bad move instead of hiding a failed adapter', async () => {
    mockGetGameHistory.mockResolvedValueOnce({
      gameId: 'game-1',
      moves: [createMove({ moveNumber: 2 })],
      totalMoves: 1,
      result: { reason: 'timeout', winner: 2 },
    });
    mockGetGameDetails.mockResolvedValueOnce(createGameDetails());
    render(<GameHistoryPanel gameId="game-1" />);
    fireEvent.click(await screen.findByTestId('open-replay-button'));
    expect(await screen.findByText(/Cannot replay move 1/)).toBeInTheDocument();
  });
});
