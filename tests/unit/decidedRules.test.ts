/**
 * The three rules decided on 29 December 2026: the land target alone (RR-CANON-R064),
 * claims with one player's stacks (R147) and a round without a real move (R174).
 * Each is an option of a game, and no new game has them yet.
 */
import { hashGameState } from '../../src/shared/engine';
import { evaluateVictory } from '../../src/shared/engine/aggregates/VictoryAggregate';
import { canProcessTerritoryRegion as canProcessInAggregate } from '../../src/shared/engine/aggregates/TerritoryAggregate';
import { claimLimits } from '../../src/shared/engine/claimLimits';
import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { ZodSerializedGameStateSchema } from '../../src/shared/engine/contracts/validators';
import { computeTerritoryVictoryMinimum } from '../../src/shared/engine/core';
import { finalRanking } from '../../src/shared/engine/finalRanking';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { evaluateLpsVictory, createLpsTrackingState } from '../../src/shared/engine/lpsTracking';
import {
  hasRealMoveAvailable,
  quietTurnsVictory,
  withQuietTurns,
} from '../../src/shared/engine/quietTurns';
import { applyRecordedDeparture } from '../../src/shared/engine/recordedDeparture';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { canProcessTerritoryRegion } from '../../src/shared/engine/territoryProcessing';
import {
  BOARD_CONFIGS,
  type BoardType,
  type GameState,
  type Move,
  type Player,
  type RulesOptions,
} from '../../src/shared/types/game';

const POINTS: RulesOptions = { scoring: 'multiplier', pointsTarget: 1000 };
const DECIDED: RulesOptions = {
  ...POINTS,
  landTarget: 'alone',
  claimStacks: 'one-player',
  quietRound: 'ends-game',
};
const BOARDS = Object.keys(BOARD_CONFIGS) as BoardType[];
const PLAYERS = [2, 3, 4];

function start(count: number, rulesOptions: RulesOptions = {}, board: BoardType = 'square8') {
  const players = Array.from(
    { length: count },
    (_, i) => ({ id: `p${i + 1}`, username: `P${i + 1}`, playerNumber: i + 1 }) as Player
  );
  const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
  const state = createInitialGameState('g', board, players, time, false, 1, rulesOptions);
  return { ...state, gameStatus: 'active' as const };
}

/** A square of the 8x8 board, "a1" at x 0 and y 0. */
const cell = (at: string) => ({ x: at.charCodeAt(0) - 97, y: Number(at[1]) - 1 });
const key = (at: string) => `${cell(at).x},${cell(at).y}`;

/** Rings from the top down. */
function putStack(state: GameState, at: string, rings: number[]) {
  const other = rings.findIndex((ring) => ring !== rings[0]);
  state.board.stacks.set(key(at), {
    position: cell(at),
    rings,
    stackHeight: rings.length,
    capHeight: other < 0 ? rings.length : other,
    controllingPlayer: rings[0],
  });
}

function putMarker(state: GameState, at: string, player: number) {
  state.board.markers.set(key(at), { player, position: cell(at), type: 'regular' });
}

/** Everything is somebody's land, in turn, except the open squares. */
function closeAllBut(state: GameState, open: string[]) {
  let i = 0;
  for (let x = 0; x < 8; x++)
    for (let y = 0; y < 8; y++) {
      if (open.some((at) => key(at) === `${x},${y}`)) continue;
      state.board.collapsedSpaces.set(`${x},${y}`, 1 + (i++ % state.players.length));
    }
}

const NO_CHOICE: Partial<Record<string, Move['type']>> = {
  ring_placement: 'no_placement_action',
  movement: 'no_movement_action',
  line_processing: 'no_line_action',
  territory_processing: 'no_territory_action',
};

/** One whole turn. `wanted` picks among the legal moves; otherwise the first one is played. */
function takeTurn(state: GameState, wanted: (move: Move, state: GameState) => boolean) {
  const player = state.currentPlayer;
  const played: string[] = [];
  let result;
  do {
    const moves = getValidMoves(state);
    const choice = moves.find((m) => wanted(m, state)) ?? moves[0];
    const move = {
      ...(choice ?? { type: NO_CHOICE[state.currentPhase], player, to: { x: 0, y: 0 } }),
      moveNumber: state.moveHistory.length + 1,
      timestamp: new Date(0),
    } as Move;
    result = processTurn(state, move);
    state = { ...result.nextState, moveHistory: [...state.moveHistory, move] };
    played.push(move.type);
  } while (
    state.gameStatus === 'active' &&
    !(state.currentPhase === 'ring_placement' && moveEnded(played))
  );
  return { state, played, victory: result.victoryResult };
}
const moveEnded = (played: string[]) => played.length > 1;

/** Places one ring and moves it onto a marker. */
const loseOneRing = (move: Move, state: GameState) =>
  move.type === 'place_ring'
    ? (move.placementCount ?? 1) === 1 && !state.board.stacks.has(`${move.to.x},${move.to.y}`)
    : move.type === 'move_stack' && state.board.markers.has(`${move.to.x},${move.to.y}`);

const inHand = (state: GameState, hand: number[]) => ({
  ...state,
  players: state.players.map((p, i) => ({ ...p, ringsInHand: hand[i] })),
});

describe('without the options', () => {
  it('no new game has one of the three rules', () => {
    for (const board of BOARDS)
      for (const players of PLAYERS)
        for (const choice of [{}, { classic: true }, { claim: 'last-stack' as const }]) {
          const rules = rulesForNewGame(board, players, choice);
          expect(rules.landTarget ?? rules.claimStacks ?? rules.quietRound).toBeUndefined();
        }
  });

  it('nothing is counted and nothing is added to a saved game or its hash', () => {
    const { state } = takeTurn(start(3, POINTS), () => true);
    expect(state.quietTurns).toBeUndefined();
    expect(JSON.stringify(serializeGameState(state))).not.toContain('quiet');
    expect(hashGameState(state)).not.toContain('quiet');
  });
});

describe('RR-CANON-R064, the land target alone', () => {
  it.each([
    ['square8', [33, 26, 22]],
    ['hex8', [31, 25, 21]],
    ['square19', [181, 145, 121]],
    ['hexagonal', [235, 188, 157]],
  ] as const)('%s needs %j spaces', (board, needed) => {
    const { totalSpaces } = BOARD_CONFIGS[board];
    PLAYERS.forEach((players, i) => {
      expect(computeTerritoryVictoryMinimum(totalSpaces, players, DECIDED)).toBe(needed[i]);
      expect(start(players, DECIDED, board).territoryVictoryMinimum).toBe(needed[i]);
      expect(start(players, {}, board).territoryVictoryMinimum).toBe(
        Math.floor(totalSpaces / players) + 1
      );
    });
  });

  /** Player 1 owns `own` spaces and the others own all the rest. */
  function shared(players: number, own: number, rules: RulesOptions) {
    const state = start(players, rules);
    for (let i = 0; i < 64; i++)
      state.board.collapsedSpaces.set(
        `${i % 8},${Math.floor(i / 8)}`,
        i < own ? 1 : 2 + (i % (players - 1))
      );
    state.board.collapsedSpaces.delete('7,7');
    state.board.stacks.set('7,7', {
      position: { x: 7, y: 7 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });
    return state;
  }

  it.each([
    [2, 33],
    [3, 26],
    [4, 22],
  ])('with %i players %i spaces win and one less does not', (players, needed) => {
    // With three, the two others keep 18 and 19 of the 37 other spaces, below the target.
    const state = shared(players, needed, DECIDED);
    expect(evaluateVictory(state)).toMatchObject({ winner: 1, reason: 'territory_control' });
    expect(evaluateVictory(shared(players, needed - 1, DECIDED)).isGameOver).toBe(false);
    // Before, more than all opponents together was needed as well.
    expect(evaluateVictory(shared(players, needed, POINTS)).isGameOver).toBe(players === 2);
  });

  it('counts for a saved state without its own minimum', () => {
    const { territoryVictoryMinimum: _none, ...state } = shared(3, 26, DECIDED);
    expect(evaluateVictory(state).winner).toBe(1);
  });
});

describe('RR-CANON-R147, stacks of at most one player in a claim', () => {
  /** a1 to b2 is closed off by markers of player 1, who also has two stacks outside. */
  function corner(players: number, inside: number[], rules: RulesOptions): GameState {
    const state = start(players, rules);
    for (const at of ['c1', 'c2', 'a3', 'b3']) putMarker(state, at, 1);
    putStack(state, 'f1', [1]);
    // Player 2 is buried here too, for the payment in a recovery.
    putStack(state, 'h1', [1, 2]);
    for (let p = 2; p <= players; p++) putStack(state, `${'defgh'[p]}8`, [p]);
    inside.forEach((p, i) => putStack(state, ['a1', 'b2'][i], [p]));
    return { ...state, currentPhase: 'territory_processing' };
  }
  const claims = (state: GameState) =>
    getValidMoves(state).filter((m) => m.type === 'choose_territory_option').length;

  it.each([
    [3, [], 1, 1],
    [3, [1], 1, 1],
    [3, [2], 1, 1],
    [3, [2, 2], 1, 1],
    [3, [1, 2], 1, 0],
    [3, [2, 3], 1, 0],
    [4, [], 1, 1],
    [4, [4], 1, 1],
    [4, [1, 4], 1, 0],
    [4, [2, 3], 1, 0],
    // Two players: a region with stacks of both was never open to a claim.
    [2, [], 1, 1],
    [2, [1], 1, 1],
    [2, [2], 1, 1],
    [2, [1, 2], 0, 0],
  ])('%i players, stacks of %j inside: %i claim before, %i now', (players, inside, old, now) => {
    expect(claims(corner(players, inside, POINTS))).toBe(old);
    expect(claims(corner(players, inside, { ...POINTS, claimStacks: 'one-player' }))).toBe(now);
  });

  it('ignores markers and buried rings', () => {
    const state = corner(3, [], DECIDED);
    putStack(state, 'a1', [2, 3, 1]);
    putMarker(state, 'b1', 3);
    expect(claims(state)).toBe(1);
  });

  it('also limits the claim of a recovery', () => {
    for (const [inside, allowed] of [
      [[3], true],
      [[1, 3], false],
    ] as const) {
      const state = corner(3, [...inside], DECIDED);
      const region = {
        spaces: ['a1', 'a2', 'b1', 'b2'].map(cell),
        controllingPlayer: 2,
        isDisconnected: true,
      };
      const recovery = { player: 2, eliminationContext: 'recovery' as const };
      for (const check of [canProcessTerritoryRegion, canProcessInAggregate]) {
        expect(check(state.board, region, { ...recovery, ...claimLimits(state) })).toBe(allowed);
        expect(check(state.board, region, recovery)).toBe(true);
      }
    }
  });
});

describe('RR-CANON-R174, a round without a real move', () => {
  const HANDS = [2, 3, 5, 5];

  /** Only a1 and b1 are open, and b1 has a marker: a ring can only be placed and lost. */
  function onlyRingsToLose(players: number, rules: RulesOptions = DECIDED, open = ['a1', 'b1']) {
    const state = inHand(start(players, rules), HANDS);
    closeAllBut(state, open);
    putMarker(state, 'b1', 1);
    return state;
  }

  it.each(PLAYERS)('ends a game of %i when nobody had another move', (players) => {
    let state: GameState = onlyRingsToLose(players);
    expect(hasRealMoveAvailable(state, 1)).toBe(false);
    for (let p = 1; p < players; p++) {
      const turn = takeTurn(state, loseOneRing);
      state = turn.state;
      expect(turn.played).toContain('move_stack');
      expect(state).toMatchObject({ gameStatus: 'active', currentPlayer: p + 1 });
      expect(state.quietTurns).toEqual({ idle: Array.from({ length: p }, (_, i) => i + 1) });
    }
    const { state: end, victory } = takeTurn(state, loseOneRing);
    // Players 1 and 2 have the most land. Player 2 has more rings, only with those in hand.
    expect(end).toMatchObject({ gameStatus: 'completed', winner: 2, currentPhase: 'game_over' });
    expect(end.players.map((p) => p.eliminatedRings)).toEqual(Array(players).fill(1));
    expect(victory).toMatchObject({ isGameOver: true, winner: 2, reason: 'ring_elimination' });
    expect(finalRanking(end, 2)?.ranks).toMatchObject({ 2: 1, 1: 2 });
    // Hosts that look at the finished position again reach the same result.
    expect(evaluateVictory(end)).toMatchObject({
      winner: 2,
      handCountsAsEliminated: true,
      quietRound: true,
    });
  });

  it('goes on without the option', () => {
    let state: GameState = onlyRingsToLose(3, POINTS);
    for (let turn = 0; turn < 4; turn++) state = takeTurn(state, loseOneRing).state;
    expect(state.gameStatus).toBe('active');
  });

  it.each(PLAYERS)('does not end a game of %i when each had another move', (players) => {
    let state: GameState = onlyRingsToLose(players, DECIDED, ['a1', 'b1', 'c1', 'd1']);
    for (let turn = 0; turn < 2 * players; turn++) {
      expect(hasRealMoveAvailable(state, state.currentPlayer)).toBe(true);
      const next = takeTurn(state, loseOneRing);
      expect(next.state.players[state.currentPlayer - 1].eliminatedRings).toBeGreaterThan(
        state.players[state.currentPlayer - 1].eliminatedRings
      );
      state = next.state;
      expect(state).toMatchObject({ gameStatus: 'active', quietTurns: { idle: [] } });
      expect(state.quietTurns?.solo).toBeUndefined();
    }
  });

  it('starts again after a forced elimination', () => {
    // Player 2 must keep a stack, so its only one cannot pay for a claim.
    const rules: RulesOptions = { ...DECIDED, territoryClaim: 'keep-a-stack' };
    let state: GameState = inHand(onlyRingsToLose(2, rules), [4, 0]);
    state.board.collapsedSpaces.delete(key('h8'));
    putStack(state, 'h8', [2, 2]);
    state = takeTurn(state, loseOneRing).state;
    expect(state.quietTurns).toEqual({ idle: [1] });
    const forced = takeTurn(state, () => true);
    expect(forced.played).toContain('forced_elimination');
    expect(forced.state.gameStatus).toBe('active');
    expect(forced.state.quietTurns).toEqual({ idle: [] });
    // Without rings player 2 is out of the rotation, so player 1 alone makes the round.
    expect(takeTurn(forced.state, loseOneRing).state).toMatchObject({ gameStatus: 'completed' });
  });

  it('points come first', () => {
    const state: GameState = onlyRingsToLose(2, { ...DECIDED, pointsTarget: 1 });
    state.board.collapsedSpaces.delete(key('h8'));
    putStack(state, 'h8', [2]);
    const quiet = { ...state, currentPlayer: 2, quietTurns: { idle: [1] } };
    // One ring lost and one stack left is one point.
    expect(takeTurn(quiet, loseOneRing).victory).toMatchObject({ winner: 2 });
    expect(takeTurn(quiet, loseOneRing).state.quietTurns).toEqual({ idle: [] });
  });

  describe('what a turn counts as', () => {
    const next = (state: GameState): GameState => ({
      ...state,
      currentPlayer: 2,
      currentPhase: 'ring_placement',
    });
    const after = (
      turn: 'real' | 'lost' | 'declined' | 'recovery' | undefined,
      type: Move['type']
    ) =>
      withQuietTurns(
        { ...start(3, DECIDED), quietTurns: { idle: [3], ...(turn && { turn }) } },
        { type, player: 1, to: { x: 0, y: 0 } } as Move,
        next(start(3, DECIDED))
      ).quietTurns;
    const real = { idle: [], solo: { player: 1, turns: 1 } };
    const idle = { idle: [3, 1] };

    it.each([
      ['a jump', undefined, 'overtaking_capture', real],
      ['a move', undefined, 'move_stack', real],
      ['a turn without an action', undefined, 'no_territory_action', idle],
      ['a blocked player who claims', undefined, 'choose_territory_option', real],
      ['a blocked player who completes a line', undefined, 'process_line', idle],
      ['a recovery', undefined, 'recovery_slide', idle],
      ['a recovery that claims', 'recovery', 'choose_territory_option', idle],
      ['a lost single ring', 'lost', 'no_territory_action', idle],
      ['a lost single ring that completes a line', 'lost', 'process_line', real],
      ['a lost single ring that claims', 'declined', 'choose_territory_option', real],
      ['a lost single ring with another move', 'declined', 'no_territory_action', { idle: [] }],
      ['a forced elimination', undefined, 'forced_elimination', { idle: [] }],
    ] as const)('%s', (_name, turn, type, expected) => {
      expect(after(turn, type)).toEqual(expected);
    });

    it.each([
      ['two rings', [1, 1], 1],
      ['a ring on a stack', [1, 2], 1],
    ])('%s that land on a marker are a real move', (_name, rings) => {
      const state = start(3, DECIDED);
      putStack(state, 'a1', rings);
      putMarker(state, 'c1', 2);
      const placed = { ...state, quietTurns: { idle: [], turn: 'real' as const } };
      const move = { type: 'move_stack', player: 1, from: cell('a1'), to: cell('c1') } as Move;
      expect(withQuietTurns(placed, move, next(state)).quietTurns).toEqual(real);
    });

    it('a stack of one ring that was not placed this turn is a real move, also onto a marker', () => {
      const state = start(3, DECIDED);
      putStack(state, 'a1', [1]);
      putMarker(state, 'b1', 2);
      const move = { type: 'move_stack', player: 1, from: cell('a1'), to: cell('b1') } as Move;
      expect(withQuietTurns(state, move, next(state)).quietTurns).toEqual(real);
    });
  });

  describe('last player standing', () => {
    /** Player 1 has the only stack. The others are buried in it and can do nothing. */
    function alone(players: number) {
      const state = inHand(start(players, DECIDED), [0, 0, 0, 0]);
      putStack(state, 'a1', [1, 1, 2, 3, 4].slice(0, players + 1));
      return state;
    }
    const toward = (squares: string[]) => (move: Move) =>
      move.type === 'move_stack' && squares.some((at) => key(at) === `${move.to.x},${move.to.y}`);

    it.each(PLAYERS)('takes three real moves in a row in a game of %i', (players) => {
      let state: GameState = alone(players);
      const turns = players * 3;
      const route = toward(['a6', 'g6', 'b1']);
      for (let turn = 1; turn < turns; turn++) {
        state = takeTurn(state, route).state;
        expect(state.gameStatus).toBe('active');
      }
      expect(state.quietTurns?.solo).toEqual({ player: 1, turns: 3 });
      const { state: end, victory } = takeTurn(state, route);
      expect(end).toMatchObject({ gameStatus: 'completed', winner: 1 });
      expect(victory?.reason).toBe('last_player_standing');
      expect(victory?.gameEndExplanation?.outcomeType).toBe('last_player_standing');
    });

    it('needs a real move still to be possible', () => {
      const state = { ...alone(3), quietTurns: { idle: [2, 3], solo: { player: 1, turns: 3 } } };
      expect(quietTurnsVictory(state)?.winner).toBe(1);
      expect(quietTurnsVictory({ ...state, currentPlayer: 2 })).toBeUndefined();
      expect(
        quietTurnsVictory({ ...state, quietTurns: { idle: [2, 3], solo: { player: 1, turns: 2 } } })
      ).toBeUndefined();
      closeAllBut(state, ['a1']);
      state.territoryVictoryMinimum = 64;
      expect(quietTurnsVictory(state)).toBeUndefined();
    });

    it('is no longer decided by the moves that were available', () => {
      const state = alone(3);
      const lps = {
        ...createLpsTrackingState(),
        consecutiveExclusiveRounds: 3,
        consecutiveExclusivePlayer: 1,
      };
      const options = { lps, hasAnyRealAction: (p: number) => p === 1, hasMaterial: () => true };
      expect(evaluateLpsVictory({ ...options, gameState: state }).isVictory).toBe(false);
      expect(
        evaluateLpsVictory({ ...options, gameState: { ...state, rulesOptions: POINTS } }).isVictory
      ).toBe(true);
    });
  });

  it('counts afresh when a player leaves or sides are swapped', () => {
    const rules: RulesOptions = { ...DECIDED, departureProtocol: 'play-on-v1' };
    const state = {
      ...onlyRingsToLose(3, rules),
      quietTurns: { idle: [2, 3], solo: { player: 3, turns: 2 } },
    };
    const leave = { type: 'resign', player: 1, moveNumber: 1, timestamp: new Date(0) } as Move;
    expect(applyRecordedDeparture(state, leave).quietTurns).toEqual({ idle: [] });
    const swap = { type: 'swap_sides', player: 2 } as Move;
    expect(withQuietTurns(state, swap, state).quietTurns).toEqual({ idle: [] });
  });
});

describe('the options are kept with a game', () => {
  it('in a saved state, with its count', () => {
    const quietTurns = {
      turn: 'real' as const,
      idle: [2],
      solo: { player: 3, turns: 2 },
    };
    const state = { ...start(3, DECIDED), quietTurns };
    const wire = JSON.parse(JSON.stringify(serializeGameState(state)));
    expect(ZodSerializedGameStateSchema.parse(wire)).toMatchObject({
      quietTurns,
      rulesOptions: DECIDED,
    });
    const back = deserializeGameState(wire);
    expect(back.quietTurns).toEqual(quietTurns);
    expect(hashGameState(back)).toBe(hashGameState(state));
    expect(hashGameState({ ...state, quietTurns: { idle: [2] } })).not.toBe(hashGameState(state));
  });

  it('but not together with explicit-v2, which counts turns in another way', () => {
    const wire = JSON.parse(JSON.stringify(serializeGameState(start(3, DECIDED))));
    wire.rulesOptions.turnProtocol = 'explicit-v2';
    expect(ZodSerializedGameStateSchema.safeParse(wire).success).toBe(false);
  });

  it('in notation', () => {
    const { state } = takeTurn(start(3, DECIDED), () => true);
    const text = serializeGameNotation({
      boardType: 'square8',
      numPlayers: 3,
      moves: state.moveHistory,
      rulesOptions: DECIDED,
    });
    expect(text).toContain('[LandTarget "alone"]');
    expect(text).toContain('[ClaimStacks "one-player"]');
    expect(text).toContain('[QuietRound "ends-game"]');
    const { finalState } = replayGameNotation(text);
    expect(finalState.rulesOptions).toMatchObject(DECIDED);
    expect(finalState.quietTurns).toEqual(state.quietTurns);
  });
});
