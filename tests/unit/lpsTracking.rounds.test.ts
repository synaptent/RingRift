/**
 * When a game ends by last player standing (RR-CANON-R172).
 *
 * A player wins at the start of their turn after three full rounds in which only
 * they had a real action. The rounds may start at any seat, and nothing else ends
 * a game early: the only player left with rings still needs the three rounds.
 * `ai-service/tests/rules/test_last_player_standing_rounds.py` checks the Python
 * engine the same way.
 */
import { evaluateVictory } from '../../src/shared/engine/aggregates/VictoryAggregate';
import {
  createLpsTrackingState,
  evaluateLpsVictory,
  updateLpsTracking,
} from '../../src/shared/engine/lpsTracking';
import { processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { Move, MoveType } from '../../src/shared/types/game';
import {
  addCollapsedSpace,
  addStack,
  createTestGameState,
  createTestPlayer,
  pos,
} from '../utils/fixtures';

class Table {
  alive: Set<number>;
  real: Map<number, boolean>;
  lps = createLpsTrackingState();
  private players;

  constructor(numPlayers: number) {
    const seats = Array.from({ length: numPlayers }, (_, i) => i + 1);
    this.alive = new Set(seats);
    this.real = new Map(seats.map((p) => [p, true]));
    this.players = seats.map((p) => createTestPlayer(p));
  }

  /** Start `player`'s turn and return the winner, 0 while the game goes on. */
  startTurn(player: number, realAction?: boolean): number {
    if (realAction !== undefined) this.real.set(player, realAction);
    updateLpsTracking(this.lps, {
      currentPlayer: player,
      activePlayers: [...this.alive],
      hasRealAction: this.real.get(player) === true,
    });
    const result = evaluateLpsVictory({
      gameState: createTestGameState({
        players: this.players,
        currentPlayer: player,
        currentPhase: 'ring_placement',
      }),
      lps: this.lps,
      hasAnyRealAction: (pn) => this.real.get(pn) === true,
      hasMaterial: (pn) => this.alive.has(pn),
    });
    return result.isVictory ? (result.winner ?? 0) : 0;
  }
}

interface Turn {
  player: number;
  acted: boolean;
  remaining: number[];
}

/** RR-CANON-R172 read literally, for `player` about to start a turn. */
function winsByTheRule(turns: Turn[], player: number, numPlayers: number): boolean {
  const everyone = Array.from({ length: numPlayers }, (_, i) => i + 1);
  for (let start = 0; start < turns.length; start++) {
    let rounds = 0;
    let owed = start > 0 ? turns[start - 1].remaining : everyone;
    let actors = new Set<number>();
    for (let i = start; i < turns.length; i++) {
      const turn = turns[i];
      if (turn.acted) actors.add(turn.player);
      owed = owed.filter((p) => p !== turn.player && turn.remaining.includes(p));
      if (owed.length > 0) continue;
      if (actors.size !== 1 || !actors.has(player)) break;
      rounds += 1;
      actors = new Set();
      owed = turn.remaining;
      if (rounds >= 3 && turns.slice(i + 1).every((t) => t.player !== player)) return true;
    }
  }
  return false;
}

/** Small seeded generator (mulberry32), so failures repeat. */
function seeded(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('last player standing rounds (RR-CANON-R172)', () => {
  it('lets the first blocked opponent turn open the rounds', () => {
    const table = new Table(2);
    for (let round = 0; round < 3; round++) {
      expect(table.startTurn(2, false)).toBe(0);
      expect(table.startTurn(1, true)).toBe(0);
    }
    expect(table.startTurn(2, false)).toBe(0);
    expect(table.startTurn(1, true)).toBe(1);
  });

  it.each([1, 2])('lets player %i open the three rounds with their own turn', (survivor) => {
    const table = new Table(2);
    table.startTurn(2, true);
    if (survivor === 2) table.startTurn(1, true);
    for (let round = 0; round < 3; round++) {
      expect(table.startTurn(survivor, true)).toBe(0);
      expect(table.startTurn(3 - survivor, false)).toBe(0);
    }
    expect(table.startTurn(survivor, true)).toBe(survivor);
  });

  it('keeps completed rounds when the seat that opened them drops out', () => {
    const table = new Table(3);
    table.startTurn(1, true);
    table.startTurn(2, false);
    for (const player of [3, 1, 2, 3, 1, 2, 3, 1, 2]) {
      expect(table.startTurn(player, player === 2)).toBe(0);
    }
    expect(table.startTurn(3, true)).toBe(0);
    table.alive.delete(3);
    expect(table.startTurn(1, false)).toBe(0);
    expect(table.startTurn(2, true)).toBe(2);
  });

  it.each([2, 3, 4])('ends random %i-player games when the rule says', (numPlayers) => {
    const random = seeded(numPlayers);
    const wins = new Array<number>(numPlayers + 1).fill(0);
    for (let game = 0; game < 1000; game++) {
      const table = new Table(numPlayers);
      const keeper = 1 + Math.floor(random() * numPlayers); // rarely runs out of real actions
      const turns: Turn[] = [];
      let player = 0;
      let winner = 0;
      for (let i = 0; i < 12 * numPlayers && winner === 0; i++) {
        do player = (player % numPlayers) + 1;
        while (!table.alive.has(player));
        const acted = table.real.get(player) === true;
        const others = [...table.alive].some((p) => p !== player && table.real.get(p));
        const due = acted && !others && winsByTheRule(turns, player, numPlayers);
        winner = table.startTurn(player);
        expect(winner).toBe(due ? player : 0);

        const rest = [...table.alive].filter((p) => p !== player);
        if (rest.length > 0 && random() < 0.05) {
          table.alive.delete(rest[Math.floor(random() * rest.length)]);
        }
        for (const p of table.alive) {
          const [lose, regain] = p === keeper ? [0.02, 0.6] : [0.35, 0.06];
          table.real.set(p, table.real.get(p) ? random() >= lose : random() < regain);
        }
        turns.push({ player, acted, remaining: [...table.alive] });
      }
      wins[winner] += 1;
    }
    // The games must reach both outcomes, and every seat must win some.
    expect(Math.min(...wins)).toBeGreaterThan(10);
  });

  it('does not end the game at once for the last player with rings', () => {
    const players = [
      createTestPlayer(1, { ringsInHand: 5 }),
      createTestPlayer(2, { ringsInHand: 0 }),
    ];
    const state = createTestGameState({ players });
    addStack(state.board, pos(2, 2), 1, 1);
    expect(evaluateVictory(state).isGameOver).toBe(false);
    // The optional recording rules keep their own ending.
    const explicit = { ...state, rulesOptions: { turnProtocol: 'explicit-v2' as const } };
    expect(evaluateVictory(explicit)).toMatchObject({
      winner: 1,
      reason: 'last_player_standing',
    });
  });

  it('makes a blocked last player with rings pay every turn until the game ends (R100)', () => {
    let state = createTestGameState({
      players: [30, 32].map((territorySpaces, i) =>
        createTestPlayer(i + 1, { ringsInHand: 0, eliminatedRings: 0, territorySpaces })
      ),
      currentPlayer: 1,
      currentPhase: 'ring_placement',
      territoryVictoryThreshold: 33,
    });
    // Player 1's two stacks fill the only spaces that are not collapsed.
    for (let x = 0; x < 8; x++) {
      for (let y = 0; y < 8; y++) {
        if (y > 0 || x > 1) addCollapsedSpace(state.board, pos(x, y), y < 4 ? 1 : 2);
      }
    }
    addStack(state.board, pos(0, 0), 1, 2);
    addStack(state.board, pos(1, 0), 1, 1);
    const turn: MoveType[] = [
      'no_placement_action',
      'no_movement_action',
      'no_line_action',
      'forced_elimination',
    ];
    // The shorter stack goes first: the taller one cannot move to the space this frees.
    for (const target of [pos(1, 0), pos(0, 0)]) {
      for (const type of turn) {
        expect(state).toMatchObject({ gameStatus: 'active', currentPlayer: 1 });
        const move: Move = {
          id: 'm' + state.moveHistory.length,
          type,
          player: 1,
          to: target,
          timestamp: new Date(0),
          thinkTime: 0,
          moveNumber: state.moveHistory.length + 1,
        };
        const next = processTurn(state, move, { skipSingleTerritoryAutoProcess: true }).nextState;
        state = { ...next, moveHistory: [...state.moveHistory, move] };
      }
    }
    // The tie-break then goes by territory (R173).
    expect(state).toMatchObject({ gameStatus: 'completed', winner: 2 });
  });
});
