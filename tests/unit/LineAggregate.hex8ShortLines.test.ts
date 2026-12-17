/**
 * hex8 3-4 player games use 3-long lines (RR-CANON-R120). LineAggregate used
 * the base hex8 length (4) for detection, so these lines were never offered in
 * TypeScript games while the Python engine processed them.
 */
import {
  findAllLines,
  enumerateProcessLineMoves,
} from '../../src/shared/engine/aggregates/LineAggregate';
import { createTestGameState, createTestBoard, addMarker } from '../utils/fixtures';

const THREE_IN_A_ROW = [
  { x: 0, y: 0, z: 0 },
  { x: 1, y: -1, z: 0 },
  { x: 2, y: -2, z: 0 },
];

function hex8StateWithShortLine(numPlayers: number) {
  const board = createTestBoard('hex8');
  board.markers.clear();
  board.stacks.clear();
  for (const p of THREE_IN_A_ROW) addMarker(board, p, 1);
  const state = createTestGameState({ boardType: 'hex8', board, numPlayers });
  state.board.formedLines = [];
  state.currentPhase = 'line_processing';
  state.currentPlayer = 1;
  return state;
}

describe('hex8 3-long lines', () => {
  it('detects a 3-long hex8 line', () => {
    const board = createTestBoard('hex8');
    board.markers.clear();
    board.stacks.clear();
    for (const p of THREE_IN_A_ROW) addMarker(board, p, 1);
    const lines = findAllLines(board);
    expect(lines).toHaveLength(1);
    expect(lines[0].length).toBe(3);
  });

  it.each([3, 4])('offers process_line for a 3-long line with %i players', (n) => {
    const moves = enumerateProcessLineMoves(hex8StateWithShortLine(n), 1, {
      detectionMode: 'detect_now',
    });
    expect(moves.map((m) => m.type)).toContain('process_line');
  });

  it('does not offer it with 2 players (lines are 4 long)', () => {
    const moves = enumerateProcessLineMoves(hex8StateWithShortLine(2), 1, {
      detectionMode: 'detect_now',
    });
    expect(moves).toEqual([]);
  });
});
