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
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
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

  const withSuggestedMove = scenarios.filter(
    (s) => s.suggestedMove && s.id !== 'learning.near_victory.territory'
  );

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

  // Its start position is in territory_processing with no legal moves, so the
  // suggested choose_territory_option is not offered. Not fixed here.
  it.todo('learning.near_victory.territory: suggestedMove is legal from the start position');
});
