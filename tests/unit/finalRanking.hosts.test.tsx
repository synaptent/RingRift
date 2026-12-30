/** Places reach the hosted result, the ratings and the result screen (RR-CANON-R178). */
import { render, screen, within } from '@testing-library/react';
import { VictoryModal } from '../../src/client/components/VictoryModal';
import { toVictoryViewModel } from '../../src/client/adapters/gameViewModels';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { GameEngine } from '../../src/server/game/GameEngine';
import { RatingService } from '../../src/server/services/RatingService';
import { seatPlaces } from '../../src/server/services/ratingEligibility';
import * as connection from '../../src/server/database/connection';
import type { GameResult, GameState, Move } from '../../src/shared/types/game';
import { findEliminationTurns, finalRanking } from '../../src/shared/engine/finalRanking';
import { isLastPlayerWithRings } from '../../src/shared/engine/turnStartLps';
import { games } from '../utils/differentialRecords';
import { pendingRating } from '../fixtures/pendingRating';
import {
  buildPosition,
  cases,
  gameMoves,
  rankingPlayers,
  type SeatRow,
} from '../utils/finalRankingCases';

jest.mock('../../src/server/database/connection');

const result = (winner: number, reason: GameResult['reason'], extra = {}): GameResult => ({
  winner,
  reason,
  finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
  ...extra,
});

describe('hosted game', () => {
  it.each(cases.games.map((g) => [`${g.board} seed ${g.seed} (${g.kind})`, g] as const))(
    'saves the places with the result: %s',
    async (_name, game) => {
      const engine = new GameEngine(
        `hosted-${game.seed}`,
        game.board,
        rankingPlayers(game.ranks.length, game.ringsPerPlayer),
        { initialTime: 600, increment: 0, type: 'blitz' },
        false,
        undefined,
        undefined,
        { ringsPerPlayer: game.ringsPerPlayer }
      );
      const end = await engine.recoverMoves(gameMoves(game));
      expect(end?.winner).toBe(game.winner);
      expect(end?.finalRanking).toEqual({
        ranks: Object.fromEntries(game.ranks.map((rank, i) => [i + 1, rank])),
      });
    }
  );
});

describe('someone leaves', () => {
  const seats: SeatRow[] = [
    [0, 0],
    [2, 0],
    [9, 9],
    [0, 0, 0, 0],
  ];
  const start = () => {
    const engine = new GameEngine(
      'leaver',
      'square8',
      rankingPlayers(4, 5),
      { initialTime: 600, increment: 0, type: 'blitz' },
      false
    );
    const { board, players } = buildPosition(undefined, seats);
    const state = (engine as unknown as { gameState: GameState }).gameState;
    Object.assign(state, { board, players, gameStatus: 'active', currentPlayer: 3 });
    return engine;
  };
  it.each([
    ['resignation', (e: GameEngine) => e.resignPlayer(3)],
    ['timeout', (e: GameEngine) => e.forfeitGame('3')],
    ['abandonment', (e: GameEngine) => e.abandonPlayer(3)],
  ] as const)('is saved in last place after a %s, even when ahead', (reason, leave) => {
    expect(leave(start()).gameResult).toMatchObject({
      reason,
      winner: 1,
      finalRanking: { ranks: { 1: 1, 2: 2, 3: 4, 4: 3 }, left: [3] },
    });
  });
  it('saves no places without a winner', () => {
    expect(start().abandonGameAsDraw().gameResult?.finalRanking).toBeUndefined();
  });
});

describe('sandbox game', () => {
  it.each(
    games
      .filter((g) => g.players > 2 && ['square8', 'hex8'].includes(g.board))
      .map((g) => [`${g.board} ${g.players}p`, g] as const)
  )('gets places from its own moves: %s', async (_name, game) => {
    const engine = new ClientSandboxEngine({
      config: {
        boardType: game.board as 'square8' | 'hex8',
        numPlayers: game.players,
        playerKinds: Array(game.players).fill('human'),
      },
      interactionHandler: { requestChoice: jest.fn() },
      traceMode: true,
    });
    for (const [i, m] of game.moves.entries()) {
      const move = { to: { x: 0, y: 0 }, ...m, id: String(i + 1), thinkTime: 0 };
      await engine.applyCanonicalMove({ ...move, timestamp: new Date(0) } as unknown as Move);
    }
    const state = engine.getGameState();
    const winner = game.states[game.states.length - 1][3]!;
    // An older recording ends as soon as one player has rings. That now takes
    // three more rounds (RR-CANON-R172), so its last position is not an ending.
    if (isLastPlayerWithRings(state, winner)) {
      expect(engine.getVictoryResult()).toBeNull();
      return;
    }
    const vm = toVictoryViewModel(engine.getVictoryResult(), state.players, state)!;
    const { ranks } = finalRanking(state, winner)!;
    expect(vm.finalStats[0]).toMatchObject({ place: 1, player: { playerNumber: winner } });
    expect(vm.finalStats.map((s) => s.place)).toEqual(
      vm.finalStats.map((s) => ranks[s.player.playerNumber])
    );
    // The sandbox keeps every move, so an elimination turn could be found if a tie needed it.
    expect(findEliminationTurns(state, [1, 2, 3])).toBeDefined();
  });
});

describe('ratings', () => {
  const pay = async (count: number, winnerId: string, saved: Partial<GameResult>) => {
    const ids = ['player1', 'player2', 'player3', 'player4'].slice(0, count);
    const db: any = {
      game: {
        findUnique: jest.fn().mockResolvedValue({
          ...pendingRating(winnerId, count),
          player3Id: ids[2] ?? null,
          player4Id: ids[3] ?? null,
          gameState: { result: { winner: Number(winnerId.slice(-1)), ...saved } },
        }),
      },
      user: {
        findMany: jest
          .fn()
          .mockResolvedValue(ids.map((id) => ({ id, rating: 1200, gamesPlayed: 0 }))),
        update: jest.fn(),
      },
      ratingHistory: { count: jest.fn().mockResolvedValue(0), create: jest.fn() },
      gameRatingJob: { deleteMany: jest.fn().mockResolvedValue({ count: 1 }) },
      $transaction: jest.fn((run) => run(db)),
    };
    (connection.getDatabaseClient as jest.Mock).mockReturnValue(db);
    const paid = await RatingService.processGameResult('g', winnerId, ids);
    return { changes: paid.map((r) => r.change), db };
  };

  it('pays by place, and a shared place pays the same', async () => {
    const { changes } = await pay(4, 'player3', {
      reason: 'ring_elimination',
      finalRanking: { ranks: { 1: 2, 2: 4, 3: 1, 4: 2 } },
    });
    expect(changes).toEqual([0, -16, 16, 0]);
  });

  it.each(['resignation', 'timeout', 'last_player_standing'] as const)(
    'without saved places (%s) the others share second, as before',
    async (reason) => {
      expect((await pay(3, 'player1', { reason })).changes).toEqual([16, -8, -8]);
    }
  );

  it('charges the player who left the most', async () => {
    const { changes } = await pay(4, 'player1', {
      reason: 'resignation',
      finalRanking: { ranks: { 1: 1, 2: 2, 3: 4, 4: 3 }, left: [3] },
    });
    expect(changes[2]).toBe(Math.min(...changes));
    expect(changes[2]).toBeLessThan(changes[3]);
    expect(changes[3]).toBeLessThan(changes[1]);
  });

  it('pays two players as before, whatever is saved', async () => {
    const plain = await pay(2, 'player2', { reason: 'ring_elimination' });
    const extra = await pay(2, 'player2', {
      reason: 'ring_elimination',
      finalRanking: { ranks: { 1: 1, 2: 1 } },
    });
    expect(plain.changes).toEqual([-16, 16]);
    expect(extra.changes).toEqual(plain.changes);
  });

  it.each([
    [{ 1: 1, 2: 2, 3: 3 }],
    [{ 1: 2, 2: 1 }],
    [{ 1: 1, 2: 1, 3: 3 }],
    [{ 1: 2, 2: 1, 3: 9 }],
  ])('pays nobody when the places contradict the winner or roster: %j', async (ranks) => {
    const { changes, db } = await pay(3, 'player2', {
      reason: 'ring_elimination',
      finalRanking: { ranks },
    });
    expect(changes).toEqual([]);
    expect(db.user.update).not.toHaveBeenCalled();
    expect(db.gameRatingJob.deleteMany).not.toHaveBeenCalled();
  });

  it.each([
    ['a different result winner', { ranks: { 1: 1, 2: 2, 3: 3, 4: 4 } }, 2],
    ['a fifth seat', { ranks: { 1: 1, 2: 2, 3: 3, 4: 4, 5: 2 } }, 1],
    ['missing ranks', { left: [4] }, 1],
    ['a missing second place', { ranks: { 1: 1, 2: 3, 3: 3, 4: 4 } }, 1],
    ['third after two seconds', { ranks: { 1: 1, 2: 2, 3: 2, 4: 3 } }, 1],
    ['a departing player above a stayer', { ranks: { 1: 1, 2: 2, 3: 3, 4: 4 }, left: [2] }, 1],
    ['a departing player tied with a stayer', { ranks: { 1: 1, 2: 2, 3: 3, 4: 3 }, left: [3] }, 1],
    ['a winner who left', { ranks: { 1: 1, 2: 2, 3: 3, 4: 4 }, left: [1] }, 1],
    ['an unknown departure', { ranks: { 1: 1, 2: 2, 3: 3, 4: 4 }, left: [5] }, 1],
  ] as const)('keeps the pending rating without paying for %s', async (_label, ranking, winner) => {
    const saved = JSON.parse(
      JSON.stringify({ reason: 'ring_elimination', winner, finalRanking: ranking })
    );
    const { changes, db } = await pay(4, 'player1', saved);
    expect(changes).toEqual([]);
    expect(db.user.update).not.toHaveBeenCalled();
    expect(db.ratingHistory.create).not.toHaveBeenCalled();
    expect(db.gameRatingJob.deleteMany).not.toHaveBeenCalled();
  });

  it('accepts simultaneous departures tied behind all remaining players', async () => {
    const { changes } = await pay(4, 'player1', {
      reason: 'resignation',
      finalRanking: { ranks: { 1: 1, 2: 3, 3: 3, 4: 2 }, left: [2, 3] },
    });
    expect(changes).toEqual([16, -11, -11, 5]);
  });

  it('reads places after the result went through JSON', () => {
    const saved = JSON.parse(JSON.stringify({ finalRanking: { ranks: { 1: 3, 2: 1, 3: 2 } } }));
    expect([...seatPlaces(['a', 'b', 'c'], 'b', saved)!]).toEqual([
      ['a', 3],
      ['b', 1],
      ['c', 2],
    ]);
  });
});

describe('result screen', () => {
  // The most eliminated rings used to come second. Territory counts first.
  const seats: SeatRow[] = [
    [1, 9],
    [2, 0],
    [0, 24],
    [2, 0],
  ];
  const show = (winner: number, reason: GameResult['reason'], rows = seats, extra = {}) => {
    const state = buildPosition(winner, rows);
    const vm = toVictoryViewModel(result(winner, reason, extra), state.players, state)!;
    render(<VictoryModal isOpen viewModel={vm} onClose={jest.fn()} onReturnToLobby={jest.fn()} />);
    const [head, ...body] = screen.getAllByRole('row');
    return {
      vm,
      head: within(head)
        .getAllByRole('columnheader')
        .map((c) => c.textContent),
      notes: vm.finalStats.map((s) => s.placeNote),
      firstCells: body.map((row) => within(row).getAllByRole('cell')[0].textContent),
      players: vm.finalStats.map((s) => s.player.playerNumber),
    };
  };

  it('shows places in order, with shared places', () => {
    const { head, firstCells, notes, players } = show(3, 'ring_elimination');
    expect(head[0]).toBe('Place');
    expect(firstCells).toEqual(['1st', '2nd', '2nd', '4th']);
    expect(notes).toEqual([undefined, 'tied', 'tied', undefined]);
    expect(screen.getAllByText('tied')).toHaveLength(2);
    expect(players).toEqual([3, 2, 4, 1]);
  });

  it('says when an old game does not show who was eliminated first', () => {
    const { firstCells, notes } = show(1, 'last_player_standing', [
      [0, 0],
      [0, 5, 0, 0],
      [0, 5, 0, 0],
    ]);
    expect(firstCells).toEqual(['1st', '2nd', '2nd']);
    expect(notes).toEqual([undefined, 'order not recorded', 'order not recorded']);
  });

  it('prefers the places the server sent', () => {
    const finalRanking = { ranks: { 1: 2, 2: 3, 3: 1, 4: 4 } };
    expect(show(3, 'ring_elimination', seats, { finalRanking }).players).toEqual([3, 1, 2, 4]);
  });

  it('marks who left and puts them last', () => {
    const finalRanking = { ranks: { 1: 2, 2: 4, 3: 1, 4: 3 }, left: [2] };
    const { firstCells, notes, players } = show(3, 'resignation', seats, { finalRanking });
    expect(firstCells).toEqual(['1st', '2nd', '3rd', '4th']);
    expect(notes).toEqual([undefined, undefined, undefined, 'left the game']);
    expect(screen.getByText('left the game')).toBeInTheDocument();
    expect(players).toEqual([3, 1, 4, 2]);
  });

  it('tells running out of time from leaving', () => {
    const state = {
      ...buildPosition(3, seats),
      rulesOptions: { departureProtocol: 'play-on-v1' as const },
    };
    state.moveHistory = [
      ...state.moveHistory,
      { id: 'a', type: 'timeout', player: 2 } as Move,
      { id: 'b', type: 'resign', player: 1 } as Move,
    ];
    const finalRanking = { ranks: { 1: 3, 2: 4, 3: 1, 4: 2 }, left: [2, 1] };
    const vm = toVictoryViewModel(
      result(3, 'resignation', { finalRanking }),
      state.players,
      state
    )!;
    expect(vm.finalStats.map((s) => s.placeNote)).toEqual([
      undefined,
      undefined,
      'left the game',
      'ran out of time',
    ]);
  });

  it('keeps the old table for a resignation saved without places', () => {
    const left = show(3, 'resignation');
    expect(left.head).not.toContain('Place');
    expect(left.players).toEqual([3, 1, 2, 4]);
  });

  it('keeps the old table for two players', () => {
    const two = show(2, 'territory_control', [
      [1, 9],
      [40, 0],
    ]);
    expect(two.head).not.toContain('Place');
    expect(two.players).toEqual([2, 1]);
  });
});
