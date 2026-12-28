import { act, renderHook } from '@testing-library/react';
import { useBoardPlayback } from '../../../src/client/hooks/useBoardPlayback';
import type { GameState, Move } from '../../../src/shared/types/game';
import { addMarker, addStack, createTestBoard, createTestGameState } from '../../utils/fixtures';

const from = { x: 0, y: 0 };
const alternative = { x: 3, y: 3 };
const to = { x: 3, y: 0 };
const place: Move = {
  id: 'place',
  moveNumber: 1,
  type: 'place_ring',
  player: 1,
  to: from,
  placementCount: 1,
  timestamp: new Date(0),
  thinkTime: 0,
};
const skip: Move = { ...place, type: 'skip_placement' };
const slide: Move = { ...place, id: 'slide', moveNumber: 2, type: 'move_stack', from, to };
const pass: Move = { ...place, id: 'pass', moveNumber: 3, type: 'no_line_action' };

function snapshot(history: Move[], height = 1) {
  const board = createTestBoard('square8');
  addStack(board, history.length < 2 ? from : to, 1, height);
  if (history[0]?.type === 'skip_placement') {
    addStack(board, history[1]?.from?.x === alternative.x ? from : alternative, 1);
  }
  return createTestGameState({
    board,
    currentPlayer: 1,
    currentPhase: 'movement',
    moveHistory: history,
  });
}

function startSlide(opening = place) {
  const view = renderHook(
    (state: GameState) => useBoardPlayback(state, { over: false, localSeats: [] }),
    { initialProps: snapshot([opening]) }
  );
  view.rerender(snapshot([opening, slide]));
  expect(view.result.current.animation?.from).toEqual(from);
  expect(view.result.current.playing).toBe(true);
  return view;
}

describe('replacing the move record during board playback', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('drops an abandoned slide when a correction uses another source for the same landing', () => {
    const { result, rerender } = startSlide(skip);
    const corrected = snapshot([skip, { ...slide, from: alternative }]);
    rerender(corrected);
    expect(result.current.playing).toBe(false);
    expect(result.current.animation).toBeUndefined();
    expect(result.current.shown).toBe(corrected);
  });

  it('does not let an unchanged trailing action hide a different earlier stack', () => {
    const { result, rerender } = startSlide();
    rerender(snapshot([place, slide, pass]));
    expect(result.current.playing).toBe(true);
    const corrected = snapshot([{ ...place, placementCount: 2 }, slide, pass], 2);
    rerender(corrected);
    expect(result.current.playing).toBe(false);
    expect(result.current.shown?.board.stacks.get('3,0')?.rings).toEqual([1, 1]);
  });

  it('drops the old animation even when the correction also adds another move', () => {
    const { result, rerender } = startSlide();
    const corrected = snapshot([{ ...place, placementCount: 2 }, slide, pass], 2);
    rerender(corrected);
    expect(result.current.shown).toBe(corrected);
    expect(result.current.animation).toBeUndefined();
  });

  it('settles a repaired stack and releases board waiters even with identical moves', async () => {
    const { result, rerender } = startSlide();
    const stale = result.current.onAnimationComplete;
    const shown = jest.fn();
    const caughtUp = result.current.whenShown(2).then(shown);
    const corrected = snapshot([place, slide], 2);
    rerender(corrected);
    expect(result.current.playing).toBe(false);
    expect(result.current.animation).toBeUndefined();
    await caughtUp;
    expect(shown).toHaveBeenCalledTimes(1);
    act(stale);
    expect(result.current.shown).toBe(corrected);
  });

  it.each(['marker', 'claim', 'elimination', 'points'])(
    'replaces the queued board when %s credit changes seats',
    (kind) => {
      const { result, rerender } = renderHook(
        (state: GameState) => useBoardPlayback(state, { over: false, localSeats: [] }),
        { initialProps: snapshot([place]) }
      );
      const update = (seat: number) => {
        const state = snapshot([place, slide]);
        if (kind === 'marker') addMarker(state.board, alternative, seat);
        if (kind === 'claim') state.board.collapsedSpaces.set('3,3', seat);
        if (kind === 'elimination') {
          state.totalRingsEliminated = 1;
          state.players[seat - 1].eliminatedRings = 1;
        }
        if (kind === 'points') {
          state.rulesOptions = { scoring: 'multiplier', pointsTarget: 36 };
          state.turnPoints = { points: seat === 1 ? [3, 0] : [0, 3], ringsAtTurnStart: 0 };
        }
        return state;
      };
      rerender(update(1));
      expect(result.current.playing).toBe(true);
      const fixed = update(2);
      rerender(fixed);
      expect(result.current.playing).toBe(false);
      expect(result.current.shown).toBe(fixed);
    }
  );

  it.each(['slide', 'rest'])('shows a corrected final board for one pause during %s', (stage) => {
    const { result, rerender } = renderHook(
      (state: GameState) =>
        useBoardPlayback(state, { over: state.gameStatus === 'completed', localSeats: [] }),
      { initialProps: snapshot([place]) }
    );
    const final = (height: number) => {
      const state = snapshot([place, slide], height);
      state.gameStatus = 'completed';
      return state;
    };
    rerender(final(1));
    expect(result.current.animation?.to).toEqual(to);
    const stale = result.current.onAnimationComplete;
    if (stage === 'rest') {
      act(stale);
      expect(result.current.ending).toBe(true);
      expect(result.current.animation?.settled).toBe(true);
      act(() => {
        jest.advanceTimersByTime(900);
      });
    }
    const fixed = final(2);
    rerender(fixed);
    expect(result.current.shown).toBe(fixed);
    expect(result.current.animation).toBeUndefined();
    act(stale);
    act(() => {
      jest.advanceTimersByTime(1200);
    });
    expect(result.current.ending).toBe(true);
    rerender(final(2));
    act(() => {
      jest.advanceTimersByTime(600);
    });
    expect(result.current.playing).toBe(false);
  });

  it('still plays the unrecorded move into a question after a queued placement', () => {
    const empty = snapshot([]);
    empty.board.stacks.clear();
    const { result, rerender } = renderHook(
      (state: GameState) => useBoardPlayback(state, { over: false, localSeats: [] }),
      { initialProps: empty }
    );
    rerender(snapshot([place]));
    expect(result.current.playing).toBe(true);
    const prompt = snapshot([place, slide]);
    prompt.currentPhase = 'line_processing';
    prompt.moveHistory = [place];
    addMarker(prompt.board, from, 1);
    rerender(prompt);
    act(() => {
      jest.advanceTimersByTime(330);
    });
    expect(result.current.animation).toMatchObject({ from, to });
  });

  it('keeps the animation on an equivalent network refresh and settles on the newest state', () => {
    const { result, rerender } = startSlide();
    const refreshed = snapshot(
      [place, slide].map((move) => ({
        ...move,
        id: 'new-' + move.id,
        timestamp: new Date(123),
        thinkTime: 5,
        to: { ...move.to },
      }))
    );
    refreshed.players[0].timeRemaining = 45;
    refreshed.players[1].territorySpaces = 5;
    const oldStep = result.current.onAnimationComplete;
    rerender(refreshed);
    expect(result.current.onAnimationComplete).toBe(oldStep);
    expect(result.current.playing).toBe(true);
    act(() => {
      jest.advanceTimersByTime(5000);
    });
    expect(result.current.playing).toBe(false);
    expect(result.current.shown).toBe(refreshed);
  });
});
