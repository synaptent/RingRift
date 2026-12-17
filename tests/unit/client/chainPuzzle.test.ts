import type { Move } from '../../../src/shared/types/game';
import { compactChainBank } from '../../../src/shared/puzzles/compactChainBank';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  captures,
  puzzleState,
  readPuzzleBank,
  playablePuzzle,
  sameCell,
  takeSegment,
  winningMove,
  type ChainPuzzle,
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
const browser: { puzzles: ChainPuzzle[] } = JSON.parse(published);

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
