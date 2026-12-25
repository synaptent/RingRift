/** Final ranking, RR-CANON-R175 to R179. */
import {
  finalRanking,
  findEliminationTurns,
  rankingForResult,
} from '../../src/shared/engine/finalRanking';
import { evaluateVictoryDetailed } from '../../src/shared/engine';
import { NEVER_ELIMINATED, rankPlayers } from '../../src/shared/engine/rankPlayers';
import { reconstructStateAtMove } from '../../src/shared/engine/replayHelpers';
import type { GameResult, GameState } from '../../src/shared/types/game';
import type { GameRecord } from '../../src/shared/types/gameRecord';
import {
  buildPosition,
  cases,
  gameMoves,
  type RankedGame,
  type SeatRow,
} from '../utils/finalRankingCases';

/** Territory, eliminated rings, markers, elimination turn. */
type Row = [number, number, number, number | undefined];
const places = (winner: number | undefined, ...rows: Row[]) => {
  const { ranks, eliminationOrderUnknown } = rankPlayers(
    winner,
    rows.map(([territorySpaces, eliminatedRings, markersOnBoard, eliminationTurn], i) => ({
      playerNumber: i + 1,
      territorySpaces,
      eliminatedRings,
      markersOnBoard,
      eliminationTurn,
    }))
  );
  return { ranks: rows.map((_, i) => ranks[i + 1]), unknown: eliminationOrderUnknown ?? [] };
};
const NEVER = NEVER_ELIMINATED;
const inOrder = (state: GameState, ranks: Record<number, number>) =>
  state.players.map((p) => ranks[p.playerNumber]);

function finalStateOf(game: RankedGame): GameState {
  const moves = gameMoves(game);
  const state = reconstructStateAtMove(
    {
      id: `ranking-${game.seed}`,
      boardType: game.board,
      numPlayers: game.ranks.length,
      isRated: false,
      players: [],
      rulesOptions: { ringsPerPlayer: game.ringsPerPlayer },
      outcome: 'last_player_standing',
      finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
      startedAt: new Date(0),
      endedAt: new Date(0),
      totalMoves: moves.length,
      totalDurationMs: 0,
      moves,
      metadata: {
        recordVersion: '1.0',
        createdAt: new Date(0),
        source: 'self_play',
        tags: ['result_unavailable'],
      },
    } as unknown as GameRecord,
    moves.length
  );
  return {
    ...state,
    rulesOptions: { ringsPerPlayer: game.ringsPerPlayer },
    moveHistory: moves,
  };
}

describe('rankPlayers', () => {
  // The worked examples of R179.
  it.each<[string, number, Row[], number[]]>([
    [
      'ring elimination, markers decide second',
      1,
      [
        [0, 24, 0, NEVER],
        [5, 10, 3, NEVER],
        [5, 10, 2, NEVER],
      ],
      [1, 2, 3],
    ],
    [
      'last player standing, elimination turns decide',
      2,
      [
        [0, 5, 0, 20],
        [0, 0, 0, NEVER],
        [0, 5, 0, 15],
        [0, 5, 0, NEVER],
      ],
      [3, 1, 4, 2],
    ],
    [
      'territory win, a full tie shares second',
      3,
      [
        [4, 6, 2, NEVER],
        [4, 6, 2, NEVER],
        [30, 0, 0, NEVER],
      ],
      [2, 2, 1],
    ],
  ])('R179: %s', (_name, winner, rows, expected) => {
    expect(places(winner, ...rows)).toEqual({ ranks: expected, unknown: [] });
  });

  it.each<[string, Row, Row]>([
    ['territory before rings', [2, 0, 0, 1], [1, 9, 9, NEVER]],
    ['rings before markers', [1, 2, 0, 1], [1, 1, 9, NEVER]],
    ['markers before elimination', [1, 1, 2, 1], [1, 1, 1, NEVER]],
    ['never eliminated above eliminated', [1, 1, 1, NEVER], [1, 1, 1, 99]],
    ['never eliminated above an unknown turn', [1, 1, 1, NEVER], [1, 1, 1, undefined]],
    ['later elimination above earlier', [1, 1, 1, 7], [1, 1, 1, 6]],
  ])('%s, whatever the seats', (_name, better, worse) => {
    const winner: Row = [0, 0, 0, 1];
    expect(places(1, winner, better, worse).ranks).toEqual([1, 2, 3]);
    expect(places(1, winner, worse, better).ranks).toEqual([1, 3, 2]);
    expect(places(3, better, worse, winner).ranks).toEqual([2, 3, 1]);
  });

  it('uses standard competition ranking', () => {
    const tie: Row = [1, 1, 1, NEVER];
    const last: Row = [0, 1, 1, NEVER];
    expect(places(4, tie, last, tie, last).ranks).toEqual([2, 4, 2, 1]);
    expect(places(1, last, tie, tie, tie).ranks).toEqual([1, 2, 2, 2]);
    expect(places(1, last, tie, last, last).ranks).toEqual([1, 2, 3, 3]);
  });

  it('puts the winner first and alone, even level with or below the others', () => {
    const row: Row = [1, 1, 1, 5];
    expect(places(2, row, row, row).ranks).toEqual([2, 1, 2]);
    expect(places(2, [9, 9, 9, NEVER], [0, 0, 0, 1]).ranks).toEqual([2, 1]);
  });

  it('puts players who left last, whatever they scored', () => {
    const row = { territorySpaces: 0, eliminatedRings: 0, markersOnBoard: 0 };
    const seat = (playerNumber: number, extra = {}) => ({
      ...row,
      playerNumber,
      eliminationTurn: NEVER as number | undefined,
      ...extra,
    });
    expect(
      rankPlayers(1, [
        seat(1),
        seat(2, { territorySpaces: 30, leftAt: 5 }),
        seat(3, { eliminationTurn: 4 }),
        seat(4, { leftAt: 9 }),
      ])
    ).toEqual({ ranks: { 1: 1, 2: 4, 3: 2, 4: 3 }, left: [2, 4] });
    // The same moment is a shared place, and it is certain.
    expect(
      rankPlayers(1, [
        seat(1),
        seat(2, { territorySpaces: 30, leftAt: 5 }),
        seat(3, { leftAt: 5, eliminationTurn: undefined }),
      ])
    ).toEqual({ ranks: { 1: 1, 2: 2, 3: 2 }, left: [2, 3] });
  });

  it('says so when a shared place comes from a missing elimination turn', () => {
    const w: Row = [0, 0, 0, NEVER];
    expect(places(1, w, [1, 1, 1, undefined], [1, 1, 1, undefined])).toEqual({
      ranks: [1, 2, 2],
      unknown: [2, 3],
    });
    expect(places(1, w, [1, 1, 1, 8], [1, 1, 1, 8])).toEqual({ ranks: [1, 2, 2], unknown: [] });
    // Not needed: the scores already separate them.
    expect(places(1, w, [1, 1, 1, undefined], [0, 1, 1, undefined]).unknown).toEqual([]);
  });
});

describe('finalRanking', () => {
  it('counts rings in hand only when a global stalemate converts them', () => {
    // Every space is territory or a marker, so nobody can place.
    const stalemate: SeatRow[] = [
      [22, 0, 0, 0, 0],
      [20, 1, 1, 0, 2],
      [20, 2, 1, 0, 0],
    ];
    expect(finalRanking(buildPosition(1, stalemate), 1)?.ranks).toEqual({ 1: 1, 2: 2, 3: 3 });
    const running: SeatRow[] = [
      [22, 0, 0, 1, 0],
      [5, 1, 1, 0, 2],
      [5, 2, 1, 0, 0],
    ];
    expect(finalRanking(buildPosition(1, running), 1)?.ranks).toEqual({ 1: 1, 2: 3, 3: 2 });
  });

  it('counts a buried ring as still in the game', () => {
    const state = buildPosition(1, [
      [0, 0],
      [1, 1, 0, 0],
      [1, 1, 0, 0],
    ]);
    const [key, stack] = [...state.board.stacks][0];
    state.board.stacks.set(key, { ...stack, rings: [1, 3], stackHeight: 2 });
    expect(finalRanking(state, 1)).toEqual({ ranks: { 1: 1, 2: 3, 3: 2 } });
  });

  it('agrees with a plain reading of the rule on the shared generated positions', () => {
    expect(cases.positions.length).toBeGreaterThan(200);
    for (const { winner, seats, ranks, unknown } of cases.positions) {
      const state = buildPosition(winner, seats);
      const got = finalRanking(state, winner)!;
      expect(inOrder(state, got.ranks)).toEqual(ranks);
      expect(got.eliminationOrderUnknown ?? []).toEqual(unknown);

      const stalemate = seats.every((s) => s[3] === 0);
      const keys = seats.map(([territory, rings, markers, stacks, hand]) => [
        territory,
        rings + (stalemate ? hand : 0),
        markers,
        stacks + hand > 0 ? 1 : 0,
      ]);
      const above = (a: number[], b: number[]) => {
        const i = a.findIndex((v, n) => v !== b[n]);
        return i >= 0 && a[i] > b[i];
      };
      expect(ranks).toEqual(
        keys.map((key, i) =>
          i + 1 === winner
            ? 1
            : 2 + keys.filter((other, j) => j + 1 !== winner && above(other, key)).length
        )
      );
    }
  });

  it.each(cases.games.map((g) => [`${g.board} seed ${g.seed} (${g.kind})`, g] as const))(
    'ranks a Python game from its moves: %s',
    (_name, game) => {
      const state = finalStateOf(game);
      expect(state.winner).toBe(game.winner);
      const got = finalRanking(state, game.winner)!;
      expect(inOrder(state, got.ranks)).toEqual(game.ranks);
      expect(got.eliminationOrderUnknown ?? []).toEqual(game.unknown);

      const others = state.players.map((p) => p.playerNumber).filter((n) => n !== game.winner);
      const turns = findEliminationTurns(state, others)!;
      for (const seat of others) {
        expect(turns.get(seat)).toBe(game.turns[seat - 1] ?? NEVER_ELIMINATED);
      }
    }
  );

  it('does not guess elimination turns that the record does not prove', () => {
    const game = cases.games.find((g) => g.kind === 'turn')!;
    const state = finalStateOf(game);
    const known = finalRanking(state, game.winner)!;
    expect(known.eliminationOrderUnknown).toBeUndefined();

    const incomplete = [
      { ...state, moveHistory: [] },
      { ...state, moveHistory: state.moveHistory.slice(0, -4) },
      { ...state, moveHistory: state.moveHistory.slice(4) },
      { ...state, rulesOptions: undefined } as unknown as GameState,
    ];
    for (const damaged of incomplete) {
      const got = finalRanking(damaged, game.winner)!;
      expect(got.eliminationOrderUnknown?.length).toBeGreaterThan(1);
      const shared = got.eliminationOrderUnknown!.map((seat) => got.ranks[seat]);
      expect(new Set(shared).size).toBe(1);
    }
  });

  it('gives the same places when a host has already converted rings in hand', () => {
    const seats: SeatRow[] = [
      [22, 0, 0, 0, 0],
      [20, 1, 1, 0, 2],
      [20, 2, 1, 0, 0],
    ];
    const converted = seats.map(([t, e, m, s, h]) => [t, e + h, m, s, 0]);
    expect(finalRanking(buildPosition(1, converted), 1)).toEqual(
      finalRanking(buildPosition(1, seats), 1)
    );
  });

  it('leaves the state untouched', () => {
    const state = finalStateOf(cases.games[0]);
    const flat = () =>
      JSON.stringify(state, (_key, value) => (value instanceof Map ? [...value] : value));
    const before = flat();
    finalRanking(state, cases.games[0].winner);
    expect(flat()).toBe(before);
  });

  it('puts players who left on record last, the first to leave at the bottom', () => {
    const state = buildPosition(1, [
      [3, 0],
      [9, 9],
      [8, 8],
      [0, 0, 0, 0],
    ]);
    const move = gameMoves(cases.games[0])[0];
    state.moveHistory = [
      { ...move, type: 'timeout', player: 2 },
      { ...move, type: 'resign', player: 3 },
    ];
    // Seat 4 has nothing left at all, but played to the end.
    expect(finalRanking(state, 1)).toEqual({ ranks: { 1: 1, 2: 4, 3: 3, 4: 2 }, left: [2, 3] });
  });
});

describe('rankingForResult', () => {
  const three = buildPosition(2, [
    [1, 9],
    [0, 0],
    [2, 0],
  ]);
  it.each([
    'ring_elimination',
    'territory_control',
    'last_player_standing',
    'game_completed',
  ] as const)('gives places after %s', (reason) => {
    expect(rankingForResult(three, { reason, winner: 2 })?.ranks).toEqual({ 1: 3, 2: 1, 3: 2 });
  });
  it.each<GameResult['reason']>(['timeout', 'resignation', 'abandonment'])(
    'puts whoever ended the game by %s last',
    (reason) => {
      expect(rankingForResult(three, { reason, winner: 2 }, 3)).toEqual({
        ranks: { 1: 2, 2: 1, 3: 3 },
        left: [3],
      });
      // Older results do not say who left.
      expect(rankingForResult(three, { reason, winner: 2 })).toBeUndefined();
    }
  );
  it('gives none without a winner or with two players', () => {
    expect(rankingForResult(three, { reason: 'game_completed' })).toBeUndefined();
    const two = buildPosition(1, [
      [1, 0],
      [2, 0],
    ]);
    expect(rankingForResult(two, { reason: 'ring_elimination', winner: 1 })).toBeUndefined();
  });
});

it('evaluateVictoryDetailed lists the winner first and the rest by the same cascade', () => {
  const state = buildPosition(undefined, [
    [5, 3],
    [1, 30],
    [5, 4],
    [6, 0],
  ]);
  const { winner, standings } = evaluateVictoryDetailed(state);
  expect(winner).toBe(2);
  expect(standings?.map((p) => p.playerNumber)).toEqual([2, 4, 3, 1]);
});
