/**
 * RR-CANON-R112/R115: when a recovery slide completes two or more lines at
 * once, the player chooses which one to collapse. The Python engine reads the
 * same fixture in ai-service/tests/test_recovery_crossing_lines.py.
 */
import fixture from '../fixtures/recovery-line-choices.json';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../../src/shared/engine/serviceMove';
import { moveToMoveRecord } from '../../src/shared/types/gameRecord';
import { positionToString } from '../../src/shared/types/game';
import type { BoardType, GameState, Move, Position } from '../../src/shared/types/game';
import { addMarker, createTestBoard, createTestGameState } from '../utils/fixtures';

type Case = Pick<(typeof fixture.cases)[number], 'board' | 'from' | 'to' | 'stack' | 'lines'>;

const at = ([x, y, z]: number[]): Position => (z === undefined ? { x, y } : { x, y, z });
const keys = (cells: number[][]) => cells.map((c) => positionToString(at(c))).sort();
const played = (m: Move) => (m.collapsePositions ?? []).map(positionToString).sort();

function boardFor(c: Case): GameState {
  const board = createTestBoard(c.board as BoardType);
  const stack = at(c.stack);
  // Stored top first: player 1 has one buried ring under player 2.
  board.stacks.set(positionToString(stack), {
    position: stack,
    rings: [2, 1],
    stackHeight: 2,
    capHeight: 1,
    controllingPlayer: 2,
  });
  const markers = new Map(c.lines.flat().map((cell) => [String(cell), at(cell)]));
  markers.delete(String(c.to));
  for (const cell of [at(c.from), ...markers.values()]) addMarker(board, cell, 1);
  const player = (playerNumber: number) => ({
    id: `p${playerNumber}`,
    username: `P${playerNumber}`,
    type: 'human' as const,
    playerNumber,
    isReady: true,
    timeRemaining: 600,
    ringsInHand: playerNumber === 1 ? 0 : 5,
    eliminatedRings: 0,
    territorySpaces: 0,
  });
  return createTestGameState({
    boardType: c.board as BoardType,
    board,
    players: [player(1), player(2)],
    currentPhase: 'movement',
    currentPlayer: 1,
    gameStatus: 'active',
  });
}

const slides = (state: GameState, c: Case) =>
  getValidMoves(state).filter(
    (m) =>
      m.type === 'recovery_slide' &&
      m.from &&
      positionToString(m.from) === positionToString(at(c.from)) &&
      positionToString(m.to) === positionToString(at(c.to))
  );

const apply = (state: GameState, move: Move) =>
  processTurn(state, move, {
    skipAutoLineProcessing: true,
    skipSingleTerritoryAutoProcess: true,
  }).nextState;

describe('Recovery slide completing several lines', () => {
  it.each(fixture.cases)('offers every line of $name', (c) => {
    const moves = slides(boardFor(c), c);
    const label = (option: number | undefined, cells: string[]) => `${option}: ${cells.join(' ')}`;
    expect(moves.map((m) => label(m.recoveryOption, played(m))).sort()).toEqual(
      c.choices.map((choice) => label(choice.option, keys(choice.collapse))).sort()
    );
    // Hosts look a choice up by id, and match AI service moves by key.
    expect(new Set(moves.map((m) => m.id)).size).toBe(moves.length);
    expect(new Set(moves.map(moveMatchKey)).size).toBe(moves.length);
  });

  it.each(fixture.cases)('collapses only the chosen line of $name', (c) => {
    const state = boardFor(c);
    const markersAfterSlide = keys(c.lines.flat()).filter((k, i, all) => all.indexOf(k) === i);
    const moves = slides(state, c);
    expect(moves).toHaveLength(c.choices.length);
    for (const move of moves) {
      // Play the choice as it is recorded, not just as it was offered.
      const record = moveToMoveRecord(move);
      expect(record.collapsePositions).toEqual(move.collapsePositions);
      const after = apply(state, { ...move, ...record } as Move);
      const chosen = played(move);
      expect([...after.board.collapsedSpaces.keys()].sort()).toEqual(chosen);
      expect([...after.board.markers.keys()].sort()).toEqual(
        markersAfterSlide.filter((k) => !chosen.includes(k))
      );
      const paid = move.recoveryOption === 1;
      expect(after.totalRingsEliminated).toBe(paid ? 1 : 0);
      expect(after.board.stacks.get(positionToString(at(c.stack)))?.rings).toEqual(
        paid ? [2] : [2, 1]
      );
    }
  });

  it('refuses a choice that is not one of the completed lines', () => {
    const c = fixture.cases[0];
    const state = boardFor(c);
    const paid = slides(state, c).find((m) => m.recoveryOption === 1)!;
    const bent = [...c.lines[0].slice(0, 3), c.lines[1][0]].map(at);
    expect(() => apply(state, { ...paid, collapsePositions: bent })).toThrow(/do not name one/);
  });

  it('still replays older records that did not name the line', () => {
    // They collapsed the first completed line in direction order: here the row
    // of four, although the column is longer.
    const c = fixture.cases[0];
    const state = boardFor(c);
    const { collapsePositions: _unnamed, ...older } = slides(state, c).find(
      (m) => m.recoveryOption === 1
    )!;
    const after = apply(state, older as Move);
    expect([...after.board.collapsedSpaces.keys()].sort()).toEqual(keys(c.lines[0]));
    expect(after.totalRingsEliminated).toBe(1);
  });

  it('offers and accepts a free part only if it includes the marker that moved', () => {
    const c = { ...fixture.freePart, lines: [fixture.freePart.line] };
    const state = boardFor(c);
    const free = slides(state, c).filter((m) => m.recoveryOption === 2);
    expect(free.map(played)).toEqual([keys(c.offered)]);
    expect([...apply(state, free[0]).board.collapsedSpaces.keys()].sort()).toEqual(keys(c.offered));
    expect(() => apply(state, { ...free[0], collapsePositions: c.refused.map(at) })).toThrow(
      /must include the destination/
    );
  });
});
