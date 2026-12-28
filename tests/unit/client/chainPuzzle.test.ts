import type { Move } from '../../../src/shared/types/game';
import { compactChainBank } from '../../../src/shared/puzzles/compactChainBank';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  captures,
  matchesCapture,
  puzzleIndex,
  puzzleState,
  readPuzzleBank,
  playablePuzzle,
  sameCell,
  takeSegment,
  winningMove,
  type ChainPuzzle,
  type PuzzleBundleV1,
} from '../../../src/client/utils/chainPuzzle';
import { CanonicalReplayEngine } from '../../../src/shared/replay/CanonicalReplayEngine';
import { toPythonWireGameState } from '../../../src/server/services/pythonWire';
import { reverseStackOrder } from '../../../src/shared/engine/contracts/ringOrder';

const source = readFileSync(
  resolve(__dirname, '../../../src/shared/puzzles/hex8_2p_chain_capture.json'),
  'utf8'
);
type SourcePuzzle = Omit<ChainPuzzle, 'solution'> & {
  solution: Omit<ChainPuzzle['solution'], 'moves'> & { moves: Move[] };
};
const bank: { puzzles: SourcePuzzle[]; count: number } = JSON.parse(source);
const published = compactChainBank(source);
const browser: PuzzleBundleV1 = JSON.parse(published);

test('looks up a stable ID without treating an unknown or blank link as puzzle one', () => {
  const puzzles = readPuzzleBank(browser);
  expect(puzzleIndex(puzzles, null)).toBe(0);
  expect(puzzleIndex(puzzles, puzzles[2].id)).toBe(2);
  expect(puzzleIndex(puzzles, 'missing')).toBe(-1);
  expect(puzzleIndex(puzzles, '')).toBe(-1);
  expect(puzzleIndex([], null)).toBe(-1);
});

test('matches only the canonical opening choice, independent of move metadata', () => {
  const puzzle = browser.puzzles[0];
  const step = puzzle.solution.moves[0];
  const legal = captures(puzzleState(puzzle));
  const best = legal.find((move) => sameCell(move.to, step.to) && sameCell(move.from, step.from))!;
  const regenerated = { ...best, id: 'new', timestamp: new Date(0), moveNumber: 9 };
  expect(matchesCapture(regenerated, step)).toBe(true);
  expect(legal.filter((move) => matchesCapture(move, step))).toEqual([best]);
  expect(legal.length).toBeGreaterThan(1);
  expect(matchesCapture(best, { ...step, player: 99 })).toBe(false);
  expect(matchesCapture(best, { ...step, captureTarget: step.to })).toBe(false);
  expect(matchesCapture(best, { ...step, type: 'continue_capture_segment' })).toBe(false);
});

test('rejects incompatible banks and mismatched source metadata before publication', () => {
  for (const fields of [
    { schema_version: 2 },
    { theme: 'other' },
    { count: 0, puzzles: [] },
    { count: 1, puzzles: [{ id: '../bad' }] },
  ]) {
    expect(() => readPuzzleBank({ ...browser, ...fields })).toThrow();
  }
  const original = JSON.parse(source);
  for (const fields of [{ schema_version: 2 }, { player_to_move: 99 }, { board_type: 'square8' }]) {
    const puzzles = [{ ...original.puzzles[0], ...fields }];
    expect(() => compactChainBank(JSON.stringify({ ...original, puzzles, count: 1 }))).toThrow();
  }
});

test('Python wire conversion preserves mixed caps even when both ends match', () => {
  const state = puzzleState(bank.puzzles[0]);
  const first = Array.from(state.board.stacks.values())[0];
  first.rings = [1, 1, 2, 1];
  const wire = toPythonWireGameState(state) as { board: { stacks: Record<string, typeof first> } };
  expect(Object.values(wire.board.stacks)[0].rings).toEqual([1, 2, 1, 1]);
  expect(Object.values(reverseStackOrder(wire.board.stacks))[0].rings).toEqual([1, 1, 2, 1]);
  expect(first.rings).toEqual([1, 1, 2, 1]);
});

test('every published chain is legal through the final capture in the browser and strict replay', async () => {
  expect(bank.count).toBe(bank.puzzles.length);
  expect(new Set(bank.puzzles.map((p) => p.id)).size).toBe(bank.count);
  for (const puzzle of bank.puzzles) {
    let state = puzzleState(puzzle);
    for (const stack of state.board.stacks.values())
      expect(stack.rings[0]).toBe(stack.controllingPlayer);
    const replay = new CanonicalReplayEngine({
      gameId: puzzle.id,
      boardType: 'hex8',
      numPlayers: 2,
      initialState: state,
      strictReplay: true,
    });
    expect(puzzle.solution.moves.length).toBe(puzzle.solution.score);
    for (const move of puzzle.solution.moves) {
      const legal = captures(state).find(
        (m) =>
          sameCell(m.from, move.from) &&
          sameCell(m.to, move.to) &&
          sameCell(m.captureTarget, move.captureTarget)
      );
      if (!legal) throw Error(puzzle.id + ' missing capture ' + move.moveNumber);
      state = takeSegment(state, legal);
      const result = await replay.applyMove(move);
      if (!result.success) throw Error(puzzle.id + ' ' + result.error);
      expect(state.currentPhase).toBe(result.state.currentPhase);
    }
    expect(state.currentPhase).not.toBe('chain_capture');
  }
}, 30000);

test('hints lead to a complete solution', () => {
  const puzzle = bank.puzzles[0];
  let state = puzzleState(puzzle);
  for (let left = puzzle.solution.score; left > 0; left--) {
    const move = winningMove(state, left);
    expect(move).toBeDefined();
    state = takeSegment(state, move!);
  }
  expect(state.currentPhase).not.toBe('chain_capture');
});

test('the browser file omits private replay fields and preserves every starting board and solution', () => {
  expect(published.length).toBeLessThan(source.length / 10);
  expect(published).not.toMatch(/"(?:source|game_id|username|timestamp|createdAt|rngSeed)":/);
  expect(browser.puzzles.map((p) => p.id)).toEqual(bank.puzzles.map((p) => p.id));
  for (const [i, p] of browser.puzzles.entries()) {
    const raw = bank.puzzles[i];
    expect(p.state.moveHistory).toEqual([]);
    expect(p.state.board).toEqual(raw.state.board);
    expect(p.state.mustMoveFromStackKey ?? null).toEqual(raw.state.mustMoveFromStackKey ?? null);
    expect(p.solution.moves).toEqual(
      raw.solution.moves.map(({ type, player, from, to, captureTarget }) => ({
        type,
        player,
        from,
        to,
        captureTarget,
      }))
    );
    expect(puzzleState(p).players.map((s) => s.ringsInHand)).toEqual(
      puzzleState(raw).players.map((s) => s.ringsInHand)
    );
  }
});

test('every published target beats all other opening captures by the claimed margin', () => {
  function lengths(state: ReturnType<typeof puzzleState>): number[] {
    const moves = captures(state);
    return moves.map((m) => {
      const next = takeSegment(state, m);
      return next.currentPhase === 'chain_capture' ? 1 + Math.max(...lengths(next)) : 1;
    });
  }
  for (const puzzle of browser.puzzles) {
    const state = puzzleState(puzzle);
    const moves = captures(state);
    const scores = lengths(state);
    const [best, other = 0] = [...scores].sort((a, b) => b - a);
    expect([best, other, best - other]).toEqual([
      puzzle.solution.score,
      puzzle.solution.second_best_score,
      puzzle.solution.margin,
    ]);
    expect(best).toBeGreaterThan(other);
    const opening = moves[scores.indexOf(best)];
    expect(opening).toMatchObject(puzzle.solution.moves[0]);
    expect(winningMove(state, best)).toMatchObject(puzzle.solution.moves[0]);
  }
}, 30000);

test('every compact exercise opens after validating the board and the complete route', () => {
  for (const entry of readPuzzleBank(browser)) {
    const state = playablePuzzle(entry);
    expect(state?.currentPlayer).toBe(entry.state.currentPlayer);
    expect(state?.moveHistory).toEqual([]);
  }
});

test('rejects stale or ambiguous puzzle links and corrupt positions without changing the bank', () => {
  const entry = browser.puzzles[0];
  expect(() => readPuzzleBank({ ...browser, puzzles: [entry] })).toThrow();
  expect(() => readPuzzleBank({ ...browser, puzzles: [entry, entry], count: 2 })).toThrow();
  expect(() => readPuzzleBank({ ...browser, puzzles: [null], count: 1 })).toThrow();
  const copy = () => JSON.parse(JSON.stringify(entry)) as ChainPuzzle;
  const broken = copy();
  broken.solution.moves[0].to.z = 50;
  expect(playablePuzzle(broken)).toBeNull();
  const invalid = copy();
  invalid.state.board.size = 25;
  expect(playablePuzzle(invalid)).toBeNull();
  const wrong = copy();
  wrong.state.currentPlayer = 3;
  expect(playablePuzzle(wrong)).toBeNull();
  const corrupt = copy();
  corrupt.state.moveHistory = bank.puzzles[0].solution.moves;
  expect(playablePuzzle(corrupt)).toBeNull();
  const late = copy();
  late.state.turnNumber = 2;
  expect(playablePuzzle(late)).toBeNull();
  const partial = copy();
  partial.solution.moves.pop();
  partial.solution.score--;
  partial.solution.margin--;
  expect(playablePuzzle(partial)).toBeNull();
  const metadata = copy();
  metadata.solution.second_best_score++;
  expect(playablePuzzle(metadata)).toBeNull();
  expect(playablePuzzle(entry)).not.toBeNull();
});
