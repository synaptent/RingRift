import { evaluateVictory } from '../../src/shared/engine/aggregates/VictoryAggregate';
import { addCollapsedSpace, createTestGameState, createTestMove, pos } from '../utils/fixtures';
import type { GameResult, GameState, Player } from '../../src/shared/types/game';
import { describeGameResult } from '../../src/client/utils/gameResultText';

const player = (playerNumber: number, ringsInHand = 0) => ({ playerNumber, ringsInHand }) as Player;
const stack = (...rings: number[]) => ({ rings, controllingPlayer: rings[0] });

/** A finished game. Boards hold a stack unless the case needs an empty one. */
function describeEnd(
  reason: GameResult['reason'],
  options: {
    winner?: number | undefined;
    you?: number | undefined;
    names?: string[];
    rings?: number[];
    points?: number[] | undefined;
    land?: number[];
    stacks?: ReturnType<typeof stack>[];
    hands?: number[];
    lpsRoundsRequired?: number;
    rulesOptions?: GameState['rulesOptions'];
    realMoves?: GameState['realMoves'];
  } = {}
) {
  const { names = ['You', 'Computer'], rings = [4, 2], land = [3, 1] } = options;
  const seats = names.map((username, i) => ({ playerNumber: i + 1, username }));
  const bySeat = (values: number[]) => Object.fromEntries(values.map((n, i) => [i + 1, n]));
  const gameState = {
    victoryThreshold: 18,
    territoryVictoryMinimum: 33,
    rulesOptions: options.rulesOptions,
    realMoves: options.realMoves,
    turnPoints: options.points && { points: options.points, ringsAtTurnStart: 0 },
    players: seats.map((_, i) => player(i + 1, options.hands?.[i])),
    board: {
      collapsedSpaces: new Map(),
      stacks: new Map((options.stacks ?? [stack(1, 2), stack(2, 1)]).map((s, i) => [`${i},0`, s])),
    },
  } as unknown as GameState;
  return describeGameResult({
    result: {
      reason,
      ...('winner' in options ? { winner: options.winner } : { winner: 1 }),
      finalScore: {
        ringsEliminated: bySeat(rings),
        territorySpaces: bySeat(land),
        ringsRemaining: {},
      },
    } as GameResult,
    players: seats,
    you: 'you' in options ? options.you : 1,
    gameState,
    ...(options.lpsRoundsRequired && { lpsRoundsRequired: options.lpsRoundsRequired }),
  });
}

describe('describeGameResult', () => {
  it('says who won from where the reader sits', () => {
    expect(describeEnd('timeout').title).toBe('You won');
    expect(describeEnd('timeout', { winner: 2 }).title).toBe('You lost');
    expect(describeEnd('timeout', { winner: 2, you: undefined }).title).toBe('The computer won');
    expect(describeEnd('timeout', { names: ['Alice', 'Bob'], you: undefined }).title).toBe(
      'Alice won'
    );
  });

  it('distinguishes points from an elimination tiebreak under the same scoring rules', () => {
    const rulesOptions = { scoring: 'multiplier', pointsTarget: 48 } as const;
    const end = { rulesOptions, winner: 2, land: [8, 8], rings: [17, 31] };
    expect(describeEnd('ring_elimination', { ...end, points: [7, 50] })).toMatchObject({
      reason: 'The computer scored 50 points. The first to 48 wins.',
      decidedBy: 'points',
    });
    expect(describeEnd('ring_elimination', { ...end, points: [38, 36], stacks: [] })).toMatchObject(
      {
        reason: expect.stringMatching(/^Nobody could play on and territory was level/),
        decidedBy: null,
      }
    );
    expect(
      describeEnd('ring_elimination', {
        ...end,
        rulesOptions: { scoring: 'multiplier' },
        points: [7, 50],
      })
    ).toMatchObject({ decidedBy: null, reason: 'The deciding score could not be confirmed.' });
    for (const points of [undefined, [5], [5, 0], [5, NaN]]) {
      expect(describeEnd('ring_elimination', { ...end, points })).toMatchObject({
        reason: 'The deciding score could not be confirmed.',
        decidedBy: null,
      });
    }
  });

  it('explains the endings that count real moves', () => {
    const end = {
      rulesOptions: { scoring: 'multiplier', pointsTarget: 48, realMoves: 'played' } as const,
      points: [7, 9],
      hands: [1, 1],
    };
    const quiet = { ...end, realMoves: { idle: [1, 2], solo: 0, soloTurns: 0 } };
    expect(describeEnd('territory_control', { ...quiet, land: [12, 9] })).toMatchObject({
      reason:
        'Nobody made a real move for a full round, so the most territory wins. You claimed 12 spaces.',
      decidedBy: 'territory',
    });
    expect(describeEnd('ring_elimination', { ...quiet, land: [9, 9] }).reason).toMatch(
      /^Nobody made a real move for a full round and territory was level/
    );
    const alone = { ...end, realMoves: { idle: [2], solo: 1, soloTurns: 3 } };
    expect(describeEnd('last_player_standing', { ...alone, lpsRoundsRequired: 3 }).reason).toBe(
      'For 3 full rounds, only you made real moves.'
    );
  });

  it('gives the score and the target for a win on rings', () => {
    expect(describeEnd('ring_elimination', { rings: [19, 6] })).toEqual({
      title: 'You won',
      reason: 'You got 19 rings out of the game. The first to 18 wins.',
      decidedBy: 'rings',
    });
    expect(describeEnd('ring_elimination', { winner: 2, rings: [6, 18] }).reason).toBe(
      'The computer got 18 rings out of the game. The first to 18 wins.'
    );
  });

  it('gives the score and the target for a win on territory', () => {
    expect(describeEnd('territory_control', { land: [35, 12] })).toEqual({
      title: 'You won',
      reason: 'You claimed 35 spaces of territory, and 33 wins.',
      decidedBy: 'territory',
    });
    expect(
      describeEnd('territory_control', {
        names: ['You', 'Computer 2', 'Computer 3'],
        rings: [0, 0, 0],
        land: [35, 12, 9],
      }).reason
    ).toBe(
      'You claimed 35 spaces of territory, and 33 wins with more than everyone else together.'
    );
    // With the land target the spaces win alone.
    expect(
      describeEnd('territory_control', {
        names: ['You', 'Computer 2', 'Computer 3'],
        rings: [0, 0, 0],
        land: [33, 20, 14],
        rulesOptions: { territoryRules: 'land-target' },
      })
    ).toMatchObject({
      reason: 'You claimed 33 spaces of territory, and 33 wins.',
      decidedBy: 'territory',
    });
  });

  it('never claims a target was reached when a blocked game was decided on the scores', () => {
    const blocked = { stacks: [] };
    expect(describeEnd('territory_control', { ...blocked, land: [12, 9] })).toMatchObject({
      reason: 'Nobody could play on, so the most territory wins. You claimed 12 spaces.',
      decidedBy: 'territory',
    });
    for (const reason of ['ring_elimination', 'last_player_standing', 'game_completed'] as const) {
      expect(describeEnd(reason, { ...blocked, land: [9, 9] })).toMatchObject({
        reason: expect.stringMatching(/^Nobody could play on and territory was level\./),
        decidedBy: null,
      });
    }
  });

  it('explains a win by being the last able to move', () => {
    expect(describeEnd('last_player_standing').reason).toBe(
      'For 3 full rounds, only you could place, move or capture.'
    );
    expect(describeEnd('last_player_standing', { winner: 2, lpsRoundsRequired: 2 }).reason).toBe(
      'For 2 full rounds, only the computer could place, move or capture.'
    );
  });

  it('counts buried rings and rings in hand before saying a player has none', () => {
    expect(describeEnd('last_player_standing', { stacks: [stack(1, 1)] }).reason).toBe(
      'Your opponent has no rings left.'
    );
    expect(
      describeEnd('last_player_standing', { winner: 2, stacks: [stack(2)], hands: [0, 3] }).reason
    ).toBe('You have no rings left.');
    for (const alive of [{ stacks: [stack(1, 2)] }, { stacks: [stack(1)], hands: [0, 1] }]) {
      expect(describeEnd('last_player_standing', alive).reason).toMatch(/^For 3 full rounds/);
    }
  });

  it.each([
    ['resignation', 'Your opponent resigned.', 'You resigned.', 'A player resigned.'],
    [
      'timeout',
      'Your opponent ran out of time.',
      'You ran out of time.',
      'A player ran out of time.',
    ],
    [
      'abandonment',
      'Your opponent left the game.',
      'You left the game.',
      'A player left the game.',
    ],
  ] as const)('tells each player who ended the game by %s', (reason, won, lost, watching) => {
    expect(describeEnd(reason).reason).toBe(won);
    expect(describeEnd(reason, { winner: 2 }).reason).toBe(lost);
    expect(describeEnd(reason, { you: undefined }).reason).toBe(watching);
    const three = { names: ['You', 'Bob', 'Cleo'], rings: [0, 0, 0], land: [0, 0, 0] };
    // With three players the result does not say who stopped.
    expect(describeEnd(reason, { ...three, winner: 2 }).reason).toBe(watching);
    // The others play on now, so such an ending means that only the winner stayed.
    const rulesOptions = { departureProtocol: 'play-on-v1' } as const;
    expect(describeEnd(reason, { ...three, winner: 2, rulesOptions })).toMatchObject({
      title: 'You lost',
      reason: 'Bob was the last player left.',
    });
    expect(describeEnd(reason, { ...three, rulesOptions })).toMatchObject({
      title: 'You won',
      reason: 'Everyone else left the game or ran out of time.',
    });
  });

  it('names no winner when there is none', () => {
    const none = { winner: undefined };
    expect(describeEnd('draw', none).title).toBe('A draw');
    expect(describeEnd('abandonment', none)).toMatchObject({
      title: 'Game abandoned',
      reason: 'The game was left unfinished, so nobody won.',
    });
    expect(describeEnd('game_completed', none).title).toBe('Game over');
  });
});

describe('territory after a departure (R185)', () => {
  function finish(land: number[], type: 'resign' | 'timeout', tied = false) {
    const state = createTestGameState({
      numPlayers: land.length,
      gameStatus: 'completed',
      territoryVictoryMinimum: Math.floor(64 / land.length) + 1,
      victoryThreshold: land.length === 3 ? 24 : 30,
      rulesOptions: { departureProtocol: 'play-on-v1' },
      moveHistory: [{ ...createTestMove(3), type }],
    });
    let cell = 0;
    for (const seat of state.players) {
      seat.ringsInHand = 0;
      seat.eliminatedRings = tied && seat.playerNumber === 1 ? 2 : 1;
      seat.territorySpaces = land[seat.playerNumber - 1];
      for (let i = 0; i < seat.territorySpaces; i++, cell++) {
        addCollapsedSpace(state.board, pos(cell % 8, Math.floor(cell / 8)), seat.playerNumber);
      }
    }

    const reason = tied ? 'ring_elimination' : 'territory_control';
    expect(evaluateVictory(state)).toMatchObject({ isGameOver: true, winner: 1, reason });
    return describeGameResult({
      result: {
        winner: 1,
        reason,
        finalScore: {
          territorySpaces: Object.fromEntries(land.map((n, i) => [i + 1, n])),
          ringsEliminated: Object.fromEntries(
            state.players.map((p) => [p.playerNumber, p.eliminatedRings])
          ),
          ringsRemaining: {},
        },
      },
      gameState: state,
      players: state.players,
      you: 1,
    });
  }

  it.each<[number[], 'resign' | 'timeout']>([
    [[12, 9, 15], 'resign'],
    [[12, 9, 12, 7], 'timeout'],
  ])('credits the eligible territory leader with scores %j after %s', (land, type) => {
    expect(finish(land, type)).toEqual({
      title: 'You won',
      reason: 'Nobody could play on. You claimed 12 spaces, the most among players who stayed.',
      decidedBy: 'territory',
    });
  });

  it('uses saved places when the history is missing', () => {
    const state = createTestGameState({ numPlayers: 3, territoryVictoryMinimum: 22 });
    const text = describeGameResult({
      result: {
        winner: 2,
        reason: 'territory_control',
        finalScore: {
          territorySpaces: { 1: 16, 2: 13, 3: 11 },
          ringsEliminated: {},
          ringsRemaining: {},
        },
        finalRanking: { ranks: { 1: 3, 2: 1, 3: 2 }, left: [1] },
      },
      gameState: state,
      players: state.players,
    });
    expect(text.decidedBy).toBe('territory');
    expect(text.reason).toContain('13 spaces, the most among players who stayed');
  });

  it('still counts a departed seat against a direct territory win', () => {
    expect(finish([22, 9, 14], 'timeout').reason).toMatch(/Nobody could play on/);
    expect(finish([24, 9, 14], 'timeout').reason).toMatch(/more than everyone else together/);
  });

  it('only moves to the next tiebreak when the eligible leaders are level', () => {
    expect(finish([12, 12, 15], 'resign', true)).toMatchObject({
      reason: expect.stringMatching(/tied among players who stayed/),
      decidedBy: null,
    });
  });
});
