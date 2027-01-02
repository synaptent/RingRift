/**
 * Rounds counted by the real moves players made, where placing one ring and losing it on a marker
 * is none (RR-CANON-R174). An option for each game. See docs/rules/STANDARD_RULES.md.
 */
import { fingerprintGameState } from '../../src/shared/engine/core';
import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { ZodSerializedGameStateSchema } from '../../src/shared/engine/contracts/validators';
import { finalRanking } from '../../src/shared/engine/finalRanking';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import {
  getValidMoves,
  processTurn,
  type ProcessTurnResult,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import { hasRealMove } from '../../src/shared/engine/realMoves';
import { hasTrialRules, rulesForNewGame } from '../../src/shared/engine/standardRules';
import { startsNextTurn } from '../../src/shared/engine/turnStartLps';
import type { GameState, Move, Player, RulesOptions } from '../../src/shared/types/game';

const PLAYED: RulesOptions = { scoring: 'multiplier', pointsTarget: 1000, realMoves: 'played' };
const key = (x: number, y: number) => `${x},${y}`;

interface Setup {
  /** Spaces that are not collapsed. Everything else belongs to the players in turn. */
  open?: [number, number][];
  markers?: [x: number, y: number, player: number][];
  stacks?: [x: number, y: number, ...rings: number[]][];
  hands: number[];
  rules?: RulesOptions;
  count?: GameState['realMoves'];
}

function position({ open, markers = [], stacks = [], hands, rules = PLAYED, count }: Setup) {
  const players = hands.map(
    (_, i) =>
      ({ id: `p${i + 1}`, username: `P${i + 1}`, type: 'human', playerNumber: i + 1 }) as Player
  );
  const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
  const state = createInitialGameState('g', 'square8', players, time, false, 1, rules);
  const free = open && new Set(open.map(([x, y]) => key(x, y)));
  let owner = 0;
  for (let n = 0; free && n < 64; n++) {
    const at = key(n % 8, Math.floor(n / 8));
    if (!free.has(at)) state.board.collapsedSpaces.set(at, (owner++ % hands.length) + 1);
  }
  for (const [x, y, player] of markers) {
    state.board.markers.set(key(x, y), { player, position: { x, y }, type: 'regular' });
  }
  for (const [x, y, ...rings] of stacks) {
    const other = rings.findIndex((ring) => ring !== rings[0]);
    state.board.stacks.set(key(x, y), {
      position: { x, y },
      rings,
      stackHeight: rings.length,
      capHeight: other < 0 ? rings.length : other,
      controllingPlayer: rings[0],
    });
  }
  return {
    ...state,
    gameStatus: 'active' as const,
    players: state.players.map((p, i) => ({ ...p, ringsInHand: hands[i] })),
    ...(count && { realMoves: count }),
  };
}

const NOTHING: Partial<Record<string, Move['type']>> = {
  line_processing: 'no_line_action',
  territory_processing: 'no_territory_action',
};

/** Plays one turn: at each step the first legal move that `wanted` names, or else the first one. */
function playTurn(state: GameState, ...wanted: string[]): ProcessTurnResult {
  const name = (m: Move) =>
    `${m.type} ${m.from ? key(m.from.x, m.from.y) : ''}>${m.to ? key(m.to.x, m.to.y) : ''} ${m.placementCount ?? ''}`.trim();
  for (;;) {
    const legal = getValidMoves(state);
    const nothing = NOTHING[state.currentPhase];
    if (!legal.length && nothing) {
      legal.push({ type: nothing, player: state.currentPlayer, to: { x: 0, y: 0 } } as Move);
    }
    const move = legal.find((m) => wanted.includes(name(m))) ?? legal[0];
    const full = { ...move, id: 'm', moveNumber: state.moveHistory.length + 1, thinkTime: 0 };
    const result = processTurn(state, { ...full, timestamp: new Date(0) });
    const over = result.nextState.gameStatus !== 'active' || startsNextTurn(result.nextState, move);
    state = result.nextState;
    if (state.moveHistory.length < full.moveNumber) {
      state = { ...state, moveHistory: [...state.moveHistory, full as Move] };
    }
    if (over) return { ...result, nextState: state };
  }
}

/** One open space beside a marker. A ring placed there can only be lost. */
const PIT = {
  open: [
    [0, 0],
    [1, 0],
  ] as [number, number][],
  markers: [[1, 0, 2]] as [number, number, number][],
};
const LOSE = ['place_ring >0,0 1', 'move_stack 0,0>1,0'];
/** This step names the space 0,0, which has no meaning. */
const PLACE_NOTHING = 'skip_placement >0,0';

describe('a turn', () => {
  it('is no real move when its only ring is placed on an empty space and lost on a marker', () => {
    const state = position({ ...PIT, hands: [3, 3] });
    expect(hasRealMove(state, 1)).toBe(false);
    const { nextState } = playTurn(state, ...LOSE);
    expect(nextState.gameStatus).toBe('active');
    expect(nextState.players[0].eliminatedRings).toBe(1);
    expect(nextState.realMoves).toEqual({ idle: [1], solo: 0, soloTurns: 0 });
  });

  it('starts the count again when a ring was lost although there was a real move', () => {
    const open: [number, number][] = [...PIT.open, [7, 7], [6, 7]];
    const state = position({ ...PIT, open, hands: [3, 3], count: count([2], 2, 1) });
    expect(hasRealMove(state, 1)).toBe(true);
    const { nextState } = playTurn(state, ...LOSE);
    expect(nextState.realMoves).toEqual(count([], 2, 1));
  });

  it('is a real move with two rings, also when one of them is lost', () => {
    const state = position({
      open: [
        [0, 0],
        [1, 0],
        [2, 0],
      ],
      markers: [
        [1, 0, 2],
        [2, 0, 2],
      ],
      hands: [3, 3],
      count: count([2], 2, 2),
    });
    expect(hasRealMove(state, 1)).toBe(true);
    const { nextState } = playTurn(state, 'place_ring >0,0 2', 'move_stack 0,0>2,0');
    expect(nextState.players[0].eliminatedRings).toBe(1);
    expect(nextState.realMoves).toEqual(count([], 1, 1));
    expect(
      playTurn(position({ ...PIT, hands: [1, 1] }), ...LOSE).nextState.realMoves?.idle
    ).toEqual([1]);
  });

  it('is a real move when the lost ring completes a line', () => {
    const state = position({
      open: [
        [0, 0],
        [1, 0],
        [2, 0],
        [3, 0],
        [0, 1],
      ],
      markers: [
        [1, 0, 1],
        [2, 0, 1],
        [3, 0, 1],
        [0, 1, 2],
      ],
      hands: [3, 3],
    });
    const { nextState } = playTurn(state, 'place_ring >0,0 1', 'move_stack 0,0>0,1');
    expect(nextState.players[0].eliminatedRings).toBe(1);
    expect(nextState.board.collapsedSpaces.get('0,0')).toBe(1);
    expect(nextState.realMoves).toEqual(count([], 1, 1));
  });

  it('starts the count again with a forced elimination, which is no real move', () => {
    const state = position({
      open: [[0, 0]],
      stacks: [[0, 0, 1, 1, 2]],
      hands: [0, 3],
      count: count([2], 1, 2),
    });
    const { nextState } = playTurn(state);
    expect(nextState.moveHistory.at(-1)?.type).toBe('forced_elimination');
    expect(nextState.realMoves).toEqual(count([], 0, 0));
  });
});

describe('a round without a real move', () => {
  it.each([2, 3, 4])('ends the game by territory with %i players', (seats) => {
    let state: GameState = position({ ...PIT, hands: Array(seats).fill(3) });
    // The last player owns the most, and has the last turn as well.
    for (const at of [...state.board.collapsedSpaces.keys()].slice(0, 2)) {
      state.board.collapsedSpaces.set(at, seats);
    }
    let result: ProcessTurnResult | undefined;
    for (let seat = 1; seat <= seats; seat++) {
      expect(state.gameStatus).toBe('active');
      expect(state.currentPlayer).toBe(seat);
      const [from, to] = seat % 2 ? [0, 1] : [1, 0];
      result = playTurn(state, `place_ring >${from},0 1`, `move_stack ${from},0>${to},0`);
      state = result.nextState;
    }
    expect(state).toMatchObject({
      gameStatus: 'completed',
      winner: seats,
      currentPhase: 'game_over',
    });
    expect(result?.victoryResult?.reason).toBe('territory_control');
    expect(result?.victoryResult?.gameEndExplanation?.outcomeType).toBe('structural_stalemate');
    expect(finalRanking(state, seats)?.ranks).toMatchObject({ [seats]: 1 });
  });

  it('counts rings in hand as eliminated in the tiebreak, with stacks still on the board', () => {
    const open: [number, number][] = [...PIT.open, [7, 7], [5, 7]];
    const state = position({
      ...PIT,
      open,
      stacks: [[7, 7, 2, 2]],
      hands: [2, 1],
      count: count([2]),
    });
    const { nextState, victoryResult } = playTurn(state, ...LOSE);
    // Level on territory. One ring out and one in hand against one in hand.
    expect(nextState.winner).toBe(1);
    expect(victoryResult?.reason).toBe('ring_elimination');
  });

  const LOSE_BACK = ['place_ring >1,0 1', 'move_stack 1,0>0,0'];
  /** Beside the pit a stack of two of `player`, the only one with a real move. Too few stacks to claim. */
  const withStackOf = (player: number): Setup => ({
    ...PIT,
    open: [...PIT.open, [7, 7], [6, 7], [5, 7]],
    markers: [...PIT.markers, [6, 7, player]],
    stacks: [[7, 7, player, player]],
    rules: { ...PLAYED, territoryClaim: 'keep-a-stack' },
    hands: [],
  });

  it('gives the other player a full turn after the last ring of the first one is lost', () => {
    let state: GameState = position({ ...PIT, hands: [1, 3] });
    state = playTurn(state, ...LOSE).nextState;
    expect(state).toMatchObject({ gameStatus: 'active', currentPlayer: 2 });
    expect(state.realMoves).toEqual(count([1]));
    const { nextState, victoryResult } = playTurn(state, ...LOSE_BACK);
    expect(nextState).toMatchObject({ gameStatus: 'completed', winner: 2 });
    expect(victoryResult?.gameEndExplanation?.outcomeType).toBe('structural_stalemate');
  });

  it('goes on when that turn has a real move', () => {
    let state: GameState = position({ ...withStackOf(2), hands: [1, 3] });
    state = playTurn(state, ...LOSE).nextState;
    expect(state).toMatchObject({ gameStatus: 'active', currentPlayer: 2 });
    state = playTurn(state, PLACE_NOTHING, 'move_stack 7,7>5,7').nextState;
    expect(state).toMatchObject({ gameStatus: 'active', currentPlayer: 2 });
    expect(state.realMoves).toEqual(count([], 2, 1));
  });

  it('gives the third player a full turn when the second drops out in the middle of it', () => {
    let state: GameState = position({ ...PIT, hands: [3, 1, 3] });
    state = playTurn(state, ...LOSE).nextState;
    state = playTurn(state, ...LOSE_BACK).nextState;
    // Two turns without a real move and two players still in, but one of these turns was the
    // turn of the player who is out.
    expect(state.players[1].ringsInHand).toBe(0);
    expect(state).toMatchObject({ gameStatus: 'active', currentPlayer: 3 });
    expect(state.realMoves).toEqual(count([1, 2]));
    const { nextState, victoryResult } = playTurn(state, ...LOSE);
    expect(nextState.gameStatus).toBe('completed');
    expect(victoryResult?.gameEndExplanation?.outcomeType).toBe('structural_stalemate');
  });

  it('starts again with a real move of the third player', () => {
    let state: GameState = position({ ...withStackOf(3), hands: [3, 1, 3] });
    state = playTurn(state, ...LOSE).nextState;
    state = playTurn(state, ...LOSE_BACK).nextState;
    state = playTurn(state, PLACE_NOTHING, 'move_stack 7,7>5,7').nextState;
    expect(state).toMatchObject({ gameStatus: 'active', currentPlayer: 1 });
    expect(state.realMoves).toEqual(count([], 3, 1));
    state = playTurn(state, ...LOSE).nextState;
    expect(state).toMatchObject({ gameStatus: 'active', currentPlayer: 3 });
    expect(state.realMoves).toEqual(count([1], 3, 1));
  });

  it('does not end a game without the option', () => {
    const { realMoves: _off, ...rules } = PLAYED;
    let state: GameState = position({ ...PIT, hands: [3, 3], rules });
    state = playTurn(state, ...LOSE).nextState;
    state = playTurn(state, 'place_ring >1,0 1', 'move_stack 1,0>0,0').nextState;
    expect(state.gameStatus).toBe('active');
    expect(state).not.toHaveProperty('realMoves');
  });
});

describe('the last player with real moves', () => {
  const stacks: Setup['stacks'] = [
    [0, 0, 1, 1],
    [7, 7, 2, 2],
  ];
  const lost = ['place_ring >4,4 1', 'move_stack 4,4>4,5'];
  const board: Setup = { stacks, markers: [[4, 5, 1]], hands: [3, 3] };

  it('wins after three rounds, although the other player had real moves', () => {
    const second: GameState = {
      ...position({ ...board, count: count([], 1, 2) }),
      currentPlayer: 2,
    };
    const early = playTurn(second, ...lost).nextState;
    expect(early).toMatchObject({ gameStatus: 'active', currentPlayer: 1 });
    expect(early.realMoves).toEqual(count([], 1, 2));

    const third: GameState = {
      ...position({ ...board, count: count([], 1, 3) }),
      currentPlayer: 2,
    };
    const result = playTurn(third, ...lost);
    expect(result.nextState).toMatchObject({ gameStatus: 'completed', winner: 1 });
    expect(result.victoryResult?.reason).toBe('last_player_standing');
  });

  it('is named as the reason, also when the third real move leaves no stack on the board', () => {
    const open: [number, number][] = [...PIT.open, [7, 7], [6, 7]];
    const state: GameState = {
      ...position({ ...PIT, open, stacks: [[0, 0, 2]], hands: [0, 1], count: count([1], 2, 2) }),
      currentPlayer: 2,
    };
    const { nextState, victoryResult } = playTurn(state, PLACE_NOTHING, 'move_stack 0,0>1,0');
    expect(nextState.board.stacks.size).toBe(0);
    expect(nextState).toMatchObject({ gameStatus: 'completed', winner: 2 });
    expect(victoryResult?.gameEndExplanation?.outcomeType).toBe('last_player_standing');
  });

  it('does not win when the other player makes a real move', () => {
    const state: GameState = {
      ...position({ ...board, count: count([], 1, 3) }),
      currentPlayer: 2,
    };
    const { nextState } = playTurn(state, 'skip_placement >', 'place_ring >4,4 2');
    expect(nextState.gameStatus).toBe('active');
    expect(nextState.realMoves).toEqual(count([], 2, 1));
  });
});

describe('the count', () => {
  it('starts again when somebody leaves', () => {
    const rules: RulesOptions = { ...PLAYED, departureProtocol: 'play-on-v1' };
    const state = position({ hands: [3, 3, 3], rules, count: count([], 2, 2) });
    const leave = { type: 'resign', player: 1, id: 'x', to: { x: 0, y: 0 }, moveNumber: 1 };
    const { nextState } = processTurn(state, {
      ...leave,
      timestamp: new Date(0),
      thinkTime: 0,
    } as Move);
    expect(nextState).toMatchObject({ gameStatus: 'active', currentPlayer: 2 });
    expect(nextState).not.toHaveProperty('realMoves');
  });

  it('is saved with the game and tells positions apart', () => {
    const state = position({ ...PIT, hands: [3, 3], count: { ...count([2], 1, 2), turn: 'lost' } });
    const saved = JSON.parse(JSON.stringify(serializeGameState(state)));
    expect(ZodSerializedGameStateSchema.safeParse(saved).success).toBe(true);
    expect(deserializeGameState(saved).realMoves).toEqual(state.realMoves);
    const other = { ...state, realMoves: count([2], 1, 1) };
    expect(fingerprintGameState(other)).not.toBe(fingerprintGameState(state));
  });
});

describe('a new game', () => {
  it('has the rule, except in the starter rules and sudden death for two', () => {
    expect(rulesForNewGame('hex8', 2).realMoves).toBe('played');
    expect(rulesForNewGame('square19', 2, { claim: 'last-stack' }).realMoves).toBe('played');
    expect(rulesForNewGame('hex8', 2, { claim: 'last-stack' }).realMoves).toBeUndefined();
    for (const players of [2, 3, 4]) {
      const usual = rulesForNewGame('hex8', players, { leaveRing: false });
      expect(usual.realMoves).toBe(players > 2 ? 'played' : undefined);
      const rules = rulesForNewGame('hex8', players, { leaveRing: false, realMoves: true });
      expect(rules).toEqual({ ...usual, realMoves: 'played' });
      expect(hasTrialRules('hex8', rules)).toBe(players === 2);
    }
    expect(rulesForNewGame('square8', 2, { classic: true, realMoves: true })).toEqual(
      rulesForNewGame('square8', 2, { classic: true })
    );
  });

  it('keeps it in its notation', () => {
    const rulesOptions = rulesForNewGame('square8', 2, { realMoves: true });
    const text = serializeGameNotation({
      boardType: 'square8',
      numPlayers: 2,
      moves: [],
      rulesOptions,
    });
    expect(text).toContain('[RealMoves "played"]');
    expect(replayGameNotation(text).finalState.rulesOptions).toEqual(rulesOptions);
    expect(() => replayGameNotation(text.replace('"played"', '"other"'))).toThrow(/RealMoves/);
  });
});

function count(idle: number[], solo = 0, soloTurns = 0) {
  return { idle, solo, soloTurns };
}
