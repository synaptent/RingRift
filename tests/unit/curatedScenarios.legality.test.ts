/**
 * Curated learning scenarios must make their advertised lesson playable.
 *
 * Each scenario below promises a specific action (a chain capture of a given
 * length, a line one marker short, a one-move elimination win, ...). These
 * tests load the curated bundle that the sandbox actually serves
 * (src/client/public/scenarios/curated.json), deserialize the start position
 * exactly as the sandbox does, and use the shared engine to prove the promised
 * action is legal from that position.
 */
import curatedBundle from '../../src/client/public/scenarios/curated.json';
import type {
  CuratedScenarioBundle,
  LoadableScenario,
} from '../../src/client/sandbox/scenarioTypes';
import {
  deserializeGameState,
  type SerializedGameState,
} from '../../src/shared/engine/contracts/serialization';
import { findAllLines } from '../../src/shared/engine/lineDetection';
import {
  getValidMoves,
  processTurn,
  toVictoryState,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import { scenarioPositionError } from '../../src/client/sandbox/scenarioValidation';
import { evaluateVictory } from '../../src/shared/engine/aggregates/VictoryAggregate';
import { computeRingEliminationVictoryThreshold } from '../../src/shared/engine/core';
import { BOARD_CONFIGS } from '../../src/shared/types/game';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import type { GameState, Move, Position } from '../../src/shared/types/game';

const scenarios = (curatedBundle as unknown as CuratedScenarioBundle)
  .scenarios as LoadableScenario[];

function getScenario(id: string): LoadableScenario {
  const scenario = scenarios.find((s) => s.id === id);
  if (!scenario) throw new Error(`curated scenario ${id} not found`);
  return scenario;
}

function startState(id: string): GameState {
  return deserializeGameState(getScenario(id).state as unknown as SerializedGameState);
}

const key = (p: Position | undefined): string => (p ? `${p.x},${p.y}` : '-');

const CAPTURE_TYPES = new Set<Move['type']>(['overtaking_capture', 'continue_capture_segment']);

/** Phases where the host must submit an explicit "nothing to do" move. */
const BOOKKEEPING_MOVE_BY_PHASE: Partial<Record<GameState['currentPhase'], Move['type']>> = {
  capture: 'skip_capture',
  line_processing: 'no_line_action',
  territory_processing: 'no_territory_action',
};

/** Legal moves, plus the bookkeeping move a host would submit when there are none. */
function movesFor(state: GameState): Move[] {
  const moves = getValidMoves(state);
  if (moves.length > 0) return moves;
  const bookkeeping = BOOKKEEPING_MOVE_BY_PHASE[state.currentPhase];
  if (!bookkeeping) return [];
  return [
    {
      id: `test-${bookkeeping}`,
      type: bookkeeping,
      player: state.currentPlayer,
      to: { x: 0, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: state.moveHistory.length + 1,
    } as Move,
  ];
}

interface Step {
  state: GameState;
  winner: number | undefined;
  gameOver: boolean;
}

function apply(state: GameState, move: Move): Step {
  const result = processTurn(state, move);
  let next = result.nextState;
  // Hosts append the move to history; later phases (e.g. capture) read it.
  if (next.moveHistory.length === state.moveHistory.length) {
    next = { ...next, moveHistory: [...state.moveHistory, move] };
  }
  const gameOver = Boolean(result.victoryResult?.isGameOver) || next.gameStatus !== 'active';
  return { state: next, winner: result.victoryResult?.winner ?? next.winner, gameOver };
}

interface TurnLeaf {
  moves: Move[];
  end: Step;
}

/**
 * Enumerate every complete line of play for the player to move, until the
 * turn passes or the game ends. Depth- and size-bounded so a broken position
 * cannot hang the suite.
 */
function enumerateTurn(start: GameState, maxDepth = 10, maxLeaves = 5000): TurnLeaf[] {
  const player = start.currentPlayer;
  const leaves: TurnLeaf[] = [];
  const walk = (state: GameState, path: Move[]): void => {
    if (leaves.length >= maxLeaves || path.length >= maxDepth) return;
    for (const move of movesFor(state)) {
      const step = apply(state, move);
      const nextPath = [...path, move];
      if (step.gameOver || step.state.currentPlayer !== player) {
        leaves.push({ moves: nextPath, end: step });
      } else {
        walk(step.state, nextPath);
      }
    }
  };
  walk(start, []);
  return leaves;
}

/** Longest run of capture segments in one turn that starts by capturing from `fromKey`. */
function longestChainFrom(start: GameState, fromKey: string): number {
  let best = 0;
  for (const leaf of enumerateTurn(start)) {
    const first = leaf.moves[0];
    if (first.type !== 'overtaking_capture' || key(first.from) !== fromKey) continue;
    let run = 0;
    for (const move of leaf.moves) {
      if (!CAPTURE_TYPES.has(move.type)) break;
      run += 1;
    }
    best = Math.max(best, run);
  }
  return best;
}

function expectChainLesson(id: string, fromKey: string, minSegments: number): void {
  const start = startState(id);
  const opening = getValidMoves(start).filter(
    (m) => m.type === 'overtaking_capture' && key(m.from) === fromKey
  );
  expect(opening.length).toBeGreaterThan(0);

  // After at least one opening capture the engine must offer a continuation.
  const continues = opening.some((m) => {
    const after = apply(start, m).state;
    return (
      after.currentPhase === 'chain_capture' &&
      getValidMoves(after).some((c) => c.type === 'continue_capture_segment')
    );
  });
  expect(continues).toBe(true);

  expect(longestChainFrom(start, fromKey)).toBeGreaterThanOrEqual(minSegments);
}

function playerLines(state: GameState, player: number) {
  return findAllLines(state.board, state.players.length).filter((l) => l.player === player);
}

describe('curated scenarios: empty boards', () => {
  const empty = scenarios.filter(({ state }) => {
    const { board, players, turnNumber } = state as unknown as SerializedGameState;
    const used = Object.keys(board.stacks).length + Object.keys(board.markers).length;
    return used === 0 && turnNumber === 1 && players.every((p) => p.eliminatedRings === 0);
  });

  it('exist for both small boards with two players', () => {
    expect(empty.map(({ id }) => id)).toEqual(
      expect.arrayContaining(['learning.empty.square8', 'learning.empty.hexagonal'])
    );
  });

  it.each(empty.map(({ id }) => id))('%s starts like any new game', (id) => {
    const start = startState(id);
    const seats = start.players.length;
    const rules = rulesForNewGame(start.boardType, seats);
    const fresh = createInitialGameState(
      id,
      start.boardType,
      start.players,
      start.timeControl,
      false,
      undefined,
      rules
    );
    expect(start.rulesOptions).toEqual(rules);
    expect(start.players.map((p) => p.ringsInHand)).toEqual(
      Array(seats).fill(rules.ringsPerPlayer)
    );
    expect(start.victoryThreshold).toBe(fresh.victoryThreshold);
    expect(start.territoryVictoryThreshold).toBe(fresh.territoryVictoryThreshold);
  });
});

describe('curated scenarios: advertised actions are legal', () => {
  it('Chain Capture Tutorial: the C7 ring has a two-segment chain capture', () => {
    expectChainLesson('learning.chain.capture', '2,1', 2);
  });

  it('Extended Chain Capture: the B7 ring has a three-segment chain capture', () => {
    expectChainLesson('quickstart.chain_extended', '1,1', 3);
  });

  it('Line Completion Tutorial: one marker short, and one move completes the line', () => {
    const id = 'learning.line.almost';
    const start = startState(id);
    const player = start.currentPlayer;
    const territoryBefore = start.board.collapsedSpaces.size;

    // Not already a scoring line.
    expect(playerLines(start, player)).toHaveLength(0);

    // Some single legal move forms a line (it is then processed this turn).
    const completes = getValidMoves(start).some((m) => {
      const after = apply(start, m).state;
      return (
        after.currentPhase === 'line_processing' &&
        getValidMoves(after).some(
          (d) => d.type === 'process_line' || d.type === 'choose_line_option'
        )
      );
    });
    expect(completes).toBe(true);

    // And the turn can finish with that line collapsed into the player's Territory.
    const collapsedLine = enumerateTurn(start).some((leaf) => {
      const end = leaf.end.state;
      const gained = end.board.collapsedSpaces.size - territoryBefore;
      return (
        leaf.moves.length > 0 &&
        leaf.moves[0].type === 'move_stack' &&
        leaf.moves.some((m) => m.type === 'process_line' || m.type === 'choose_line_option') &&
        gained >= 4
      );
    });
    expect(collapsedLine).toBe(true);
  });

  it('Ring Elimination Victory Imminent: one move wins by ring elimination', () => {
    const id = 'quickstart.victory_imminent_elimination';
    const start = startState(id);
    const player = start.currentPlayer;
    const me = start.players.find((p) => p.playerNumber === player);

    expect(start.gameStatus).toBe('active');
    // Genuinely one elimination away.
    expect(me?.eliminatedRings).toBe(start.victoryThreshold - 1);
    // The player has real moves (not only a forced-elimination prompt).
    const realMoves = getValidMoves(start).filter(
      (m) => m.type === 'move_stack' || m.type === 'overtaking_capture'
    );
    expect(realMoves.length).toBeGreaterThan(0);

    // A turn whose only real action is a single stack move ends the game in this player's favour.
    const wins = enumerateTurn(start).filter(
      (leaf) => leaf.end.gameOver && leaf.end.winner === player
    );
    const oneActionWin = wins.some(
      (leaf) =>
        leaf.moves[0].type === 'move_stack' &&
        leaf.moves.slice(1).every((m) => !CAPTURE_TYPES.has(m.type))
    );
    expect(oneActionWin).toBe(true);
  });

  const withSuggestedMove = scenarios.filter((s) => s.suggestedMove);

  it.each(withSuggestedMove.map((s) => [s.id, s] as const))(
    '%s: suggestedMove is legal from the start position',
    (_id, scenario) => {
      const start = deserializeGameState(scenario.state as unknown as SerializedGameState);
      const suggested = scenario.suggestedMove as Move;
      const match = getValidMoves(start).some(
        (m) =>
          m.type === suggested.type &&
          key(m.from) === key(suggested.from) &&
          key(m.to) === key(suggested.to) &&
          key(m.captureTarget) === key(suggested.captureTarget)
      );
      expect(match).toBe(true);
    }
  );

  it('Territory Disconnection: the sealed-off A8 ring can be claimed this turn', () => {
    const start = startState('learning.territory.disconnect');
    const claims = enumerateTurn(start).filter(
      (leaf) => leaf.end.state.board.collapsedSpaces.get('0,0') === 1
    );
    expect(claims.length).toBeGreaterThan(0);
    for (const { end } of claims) {
      // The ring inside is credited to Player 1, plus the whole cap they pay with.
      expect(end.state.players[0].eliminatedRings).toBeGreaterThanOrEqual(2);
    }
  });

  it('Territory Mini-Regions: claiming D5 takes the four side-on markers and leaves the corners', () => {
    const start = startState('teaching.mini_region.step_1');
    const claim = enumerateTurn(start).find((leaf) => {
      const collapsed = leaf.end.state.board.collapsedSpaces;
      return ['3,3', '2,3', '4,3', '3,2', '3,4'].every((k) => collapsed.get(k) === 1);
    });
    expect(claim).toBeDefined();
    const { collapsedSpaces, markers } = claim!.end.state.board;
    expect(collapsedSpaces.size).toBe(5);
    for (const corner of ['2,2', '2,4', '4,2', '4,4']) {
      expect(markers.get(corner)?.player).toBe(1);
    }
  });

  it('Territories Forming: placing on C8 and moving away lets Player 1 claim the corner', () => {
    const start = startState('quickstart.territories_forming');
    const placeC8 = getValidMoves(start).find(
      (m) => m.type === 'place_ring' && key(m.to) === '2,0' && (m.placementCount ?? 1) === 1
    );
    expect(placeC8).toBeDefined();
    const claims = enumerateTurn(apply(start, placeC8!).state).some((leaf) =>
      ['0,0', '1,0', '0,1', '1,1'].every((k) => leaf.end.state.board.collapsedSpaces.get(k) === 1)
    );
    expect(claims).toBe(true);
  });

  it('Territory Victory Setup: claiming E4 makes 36 spaces and wins', () => {
    const start = startState('learning.near_victory.territory');
    const wins = enumerateTurn(start).filter((leaf) => leaf.end.gameOver);
    expect(wins.length).toBeGreaterThan(0);
    for (const { end } of wins) {
      expect(end.winner).toBe(1);
      const owned = [...end.state.board.collapsedSpaces.values()].filter((p) => p === 1);
      expect(owned).toHaveLength(36);
      expect(toVictoryState(end.state).reason).toBe('territory_control');
    }
  });

  it('Multi-Phase Turn Demo: one capture leads through chain, line and territory', () => {
    const { suggestedMove } = getScenario('advanced.multi_phase_turn');
    const start = startState('advanced.multi_phase_turn');
    const full = enumerateTurn(start).find(({ moves, end }) => {
      const types = moves.map((m) => m.type);
      return (
        key(moves[0].from) === key(suggestedMove!.from) &&
        types[0] === 'overtaking_capture' &&
        types[1] === 'continue_capture_segment' &&
        types.some((t) => t === 'process_line' || t === 'choose_line_option') &&
        types.includes('choose_territory_option') &&
        ['0,0', '1,0', '2,0', '3,0'].every((k) => end.state.board.collapsedSpaces.get(k) === 1)
      );
    });
    expect(full).toBeDefined();
    // The jump over D4 is not optional.
    const afterFirst = apply(start, suggestedMove as Move).state;
    expect(afterFirst.currentPhase).toBe('chain_capture');
    expect(getValidMoves(afterFirst).every((m) => m.type === 'continue_capture_segment')).toBe(
      true
    );
  });

  it('Forced Elimination: Player 1 is stuck and chooses which cap to eliminate', () => {
    const start = startState('teaching.fe_loop.step_1');
    expect(evaluateVictory(start).isGameOver).toBe(false);
    // Nothing to do but record that no movement is possible.
    expect(getValidMoves(start).map((m) => m.type)).toEqual(['no_movement_action']);

    const eliminated = new Map<string, number>();
    for (const { moves, end } of enumerateTurn(start)) {
      const choice = moves.find((m) => m.type === 'forced_elimination');
      expect(choice).toBeDefined();
      eliminated.set(
        key(choice!.to),
        end.state.players[0].eliminatedRings - start.players[0].eliminatedRings
      );
      expect(end.gameOver).toBe(false);
      expect(end.state.currentPlayer).toBe(2);
    }
    // One whole cap: two rings from D5 or one from E4.
    expect(Object.fromEntries(eliminated)).toEqual({ '3,3': 2, '4,4': 1 });
  });

  it('Structural Stalemate: level on territory, Player 2 wins 19-17 with rings in hand', () => {
    const victory = toVictoryState(startState('teaching.structural_stalemate.step_1'));
    expect(victory.winner).toBe(2);
    expect(victory.gameEndExplanation).toMatchObject({
      outcomeType: 'structural_stalemate',
      tiebreakSteps: [{ kind: 'eliminated_rings', valuesByPlayer: { P1: 17, P2: 19 } }],
    });
  });

  it('Last Player Standing: only Player 1 can play, and nobody has won yet', () => {
    const start = startState('teaching.lps.step_1');
    expect(evaluateVictory(start).isGameOver).toBe(false);
    expect(getValidMoves(start).length).toBeGreaterThan(0);
    for (const player of start.players.slice(1)) {
      expect(player.ringsInHand).toBe(0);
      const stacks = [...start.board.stacks.values()];
      expect(stacks.some((s) => s.controllingPlayer === player.playerNumber)).toBe(false);
      // A buried ring keeps them in the game, so the three rounds have to be played.
      expect(stacks.some((s) => s.rings.includes(player.playerNumber))).toBe(true);
    }
  });

  it('Capture Fork Puzzle: D5 can jump B3, F7 or G2', () => {
    const targets = getValidMoves(startState('quickstart.puzzle_fork'))
      .filter((m) => m.type === 'overtaking_capture' && key(m.from) === '3,3')
      .map((m) => key(m.captureTarget));
    expect(new Set(targets)).toEqual(new Set(['1,5', '5,1', '6,6']));
  });
});

describe('curated scenarios: positions fit their board', () => {
  it.each(scenarios.map((s) => [s.id, s] as const))('%s', (_id, scenario) => {
    const { boardType, playerCount, state } = scenario;
    expect(scenarioPositionError(state, boardType, playerCount)).toBeUndefined();

    const { totalSpaces } = BOARD_CONFIGS[boardType];
    const ringsPerPlayer =
      state.rulesOptions?.ringsPerPlayer ?? BOARD_CONFIGS[boardType].ringsPerPlayer;
    expect(state.victoryThreshold).toBe(
      computeRingEliminationVictoryThreshold(ringsPerPlayer, playerCount)
    );
    expect(state.territoryVictoryThreshold).toBe(Math.floor(totalSpaces / 2) + 1);
    // Player summaries agree with the board.
    for (const player of state.players) {
      const owned = Object.values(state.board.collapsedSpaces).filter(
        (owner) => owner === player.playerNumber
      );
      expect(player.territorySpaces).toBe(owned.length);
      expect(player.eliminatedRings).toBe(state.board.eliminatedRings[player.playerNumber]);
    }
  });
});
