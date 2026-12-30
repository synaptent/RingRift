/**
 * Unit tests for usePendingMovement (src/client/hooks/usePendingMovement.ts).
 *
 * The hook returns a ref. The parent stores `{ owner, placement, from, to, timestamp }` in it after
 * submitting a placement or skip. On every run of the hook's effect the pending
 * movement is dropped when stale, submitted when a matching `move_stack` /
 * `overtaking_capture` move is in `validMoves` during the `movement` phase, or
 * retried (counted) until `maxRetries` is used up.
 *
 * "A run" below means one execution of the effect, which happens on mount and
 * whenever one of its dependencies changes. The tests trigger runs by
 * re-rendering with a fresh `validMoves` array.
 */

import { renderHook } from '@testing-library/react';
import { usePendingMovement } from '../../src/client/hooks/usePendingMovement';
import type {
  UsePendingMovementDeps,
  UsePendingMovementOptions,
} from '../../src/client/hooks/usePendingMovement';
import type { Move, MoveType, Position } from '../../src/shared/types/game';

const NOW = 1_700_000_000_000;
const FROM: Position = { x: 2, y: 3 };
const TO: Position = { x: 4, y: 5 };

const STALE_WARNING = '[PendingMovement] Clearing stale pending movement after 10000ms timeout';
const owner = { boardType: 'square8' as const, gameId: 'first', playerNumber: 1, movementIndex: 6 };
const MAX_RETRIES_WARNING = '[PendingMovement] Max retries reached, clearing pending movement';

function makeMove(overrides: Partial<Move> & { type: MoveType }): Move {
  return {
    id: 'move-1',
    player: 1,
    to: TO,
    timestamp: new Date(NOW),
    thinkTime: 0,
    moveNumber: 7,
    ...overrides,
  };
}

const placement = makeMove({ type: 'place_ring', to: FROM, moveNumber: 6 });
const MATCHING_STACK_MOVE = makeMove({ type: 'move_stack', from: FROM, to: TO });
const UNRELATED_MOVE = makeMove({ id: 'move-other', type: 'move_stack', from: { x: 0, y: 0 } });

interface Props {
  deps: UsePendingMovementDeps;
  options: UsePendingMovementOptions | undefined;
}

function setup(
  initial: {
    currentPhase?: string | undefined;
    validMoves?: Move[] | null;
    options?: UsePendingMovementOptions;
  } = {}
) {
  const submitMove = jest.fn();
  const setSelected = jest.fn();
  const setValidTargets = jest.fn();
  let current: Props = {
    deps: {
      owner,
      lastMove: placement,
      currentPhase: 'currentPhase' in initial ? initial.currentPhase : 'movement',
      validMoves: 'validMoves' in initial ? (initial.validMoves ?? null) : [UNRELATED_MOVE],
      submitMove,
      setSelected,
      setValidTargets,
    },
    options: initial.options,
  };
  const hook = renderHook((props: Props) => usePendingMovement(props.deps, props.options), {
    initialProps: current,
  });
  const ref = hook.result.current;

  /** Re-render with some deps replaced. Arrays are always copied so identity changes. */
  const rerender = (
    depsChange: Partial<UsePendingMovementDeps> = {},
    options: UsePendingMovementOptions | undefined = current.options
  ) => {
    const next = { ...current.deps, ...depsChange };
    if (next.validMoves) {
      next.validMoves = [...next.validMoves];
    }
    current = { deps: next, options };
    hook.rerender(current);
  };

  /** Re-render with some deps/options replaced but the same validMoves array identity. */
  const rerenderSame = (
    depsChange: Partial<UsePendingMovementDeps> = {},
    options: UsePendingMovementOptions | undefined = current.options
  ) => {
    current = { deps: { ...current.deps, ...depsChange }, options };
    hook.rerender(current);
  };

  const setPending = (from: Position = FROM, to: Position = TO, timestamp: number = Date.now()) => {
    ref.current = { owner, placement, from, to, timestamp };
  };

  /** Runs that must leave the pending movement in place without any warning. */
  const expectSilentRuns = (count: number, warnSpy: jest.SpyInstance) => {
    for (let i = 0; i < count; i++) {
      rerender();
      expect(ref.current).not.toBeNull();
    }
    expect(warnSpy).not.toHaveBeenCalled();
    expect(submitMove).not.toHaveBeenCalled();
  };

  /** One more run that gives up: ref cleared, one warning, nothing submitted. */
  const expectGivesUpOnNextRun = (warnSpy: jest.SpyInstance) => {
    rerender();
    expect(ref.current).toBeNull();
    expect(warnSpy.mock.calls).toStrictEqual([[MAX_RETRIES_WARNING]]);
    expect(submitMove).not.toHaveBeenCalled();
  };

  return {
    ref,
    submitMove,
    setSelected,
    setValidTargets,
    rerender,
    rerenderSame,
    setPending,
    unmount: hook.unmount,
    expectSilentRuns,
    expectGivesUpOnNextRun,
  };
}

describe('usePendingMovement', () => {
  let warnSpy: jest.SpyInstance;

  beforeEach(() => {
    jest.useFakeTimers();
    jest.setSystemTime(new Date(NOW));
    warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  });

  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  describe('queued movement ownership', () => {
    it.each(['hex8', 'hexagonal'] as const)(
      'sends one queued hex landing with the original %s jump coordinates',
      (boardType) => {
        const h = setup({ currentPhase: 'ring_placement' });
        const hex = { ...owner, boardType };
        const from = { x: -1, y: 0, z: 1 };
        const to = { x: 2, y: 0, z: -2 };
        const placed = { ...placement, to: from };
        h.ref.current = { owner: hex, from, to, placement: placed, timestamp: NOW };
        const jump = makeMove({
          type: 'overtaking_capture',
          from: { x: -1, y: 0 },
          captureTarget: { x: 1, y: 0 },
          to: { x: 2, y: 0 },
        });
        h.rerender({
          owner: hex,
          currentPhase: 'movement',
          lastMove: placed,
          validMoves: [
            { ...jump, to: { ...to, z: 0 } },
            { ...jump, player: 2 },
          ],
        });
        expect(h.submitMove).not.toHaveBeenCalled();
        h.rerender({ validMoves: [jump] });
        h.rerender({ validMoves: [jump] });
        expect(h.submitMove).toHaveBeenCalledTimes(1);
        expect(h.submitMove).toHaveBeenCalledWith({
          type: jump.type,
          from: jump.from,
          to: jump.to,
          captureTarget: jump.captureTarget,
        });
        expect(h.ref.current).toBeNull();
      }
    );

    it.each([
      ['wrong cell', { ...placement, to: TO }],
      ['wrong player', { ...placement, player: 2 }],
      ['missing action', undefined],
      ['skipped instead', { ...placement, type: 'skip_placement' }],
    ] as const)('retires a mismatched placement before options arrive (%s)', (_, lastMove) => {
      const h = setup({ currentPhase: 'ring_placement' });
      h.setPending();
      h.rerender({ currentPhase: 'movement', lastMove, validMoves: null });
      expect(h.ref.current).toBeNull();
      h.rerender({ lastMove: placement, validMoves: [MATCHING_STACK_MOVE] });
      expect(h.submitMove).not.toHaveBeenCalled();
    });

    it('accepts an explicit one for a default count and a newly issued move id', () => {
      const h = setup({ currentPhase: 'ring_placement' });
      h.setPending();
      h.rerender({
        currentPhase: 'movement',
        lastMove: { ...placement, placementCount: 1, id: 'recorded' },
        validMoves: null,
      });
      h.rerender({ validMoves: [MATCHING_STACK_MOVE] });
      expect(h.submitMove).toHaveBeenCalledTimes(1);
    });

    it.each([
      ['room', { ...owner, gameId: 'second' }],
      ['player', { ...owner, playerNumber: 2 }],
      ['later turn', { ...owner, movementIndex: 12 }],
      ['lost control', null],
    ] as const)('discards a landing after a change of %s', (_, next) => {
      const h = setup({ currentPhase: 'ring_placement' });
      h.setPending();
      h.rerender({ currentPhase: 'movement', owner: next, validMoves: [MATCHING_STACK_MOVE] });
      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.ref.current).toBeNull();
      h.rerender({ owner });
      expect(h.submitMove).not.toHaveBeenCalled();
    });

    it('ignores an otherwise matching move for the wrong actor', () => {
      const h = setup();
      h.setPending();
      h.rerender({ validMoves: [{ ...MATCHING_STACK_MOVE, player: 2 }] });
      expect(h.submitMove).not.toHaveBeenCalled();
      h.rerender({ validMoves: [MATCHING_STACK_MOVE] });
      expect(h.submitMove).toHaveBeenCalledTimes(1);
    });
  });

  describe('nothing pending', () => {
    it.each([['movement'], ['ring_placement'], ['capture'], ['territory_processing'], [undefined]])(
      'does nothing in phase %s',
      (phase) => {
        const h = setup({ currentPhase: phase, validMoves: [MATCHING_STACK_MOVE] });

        h.rerender();
        h.rerender({ currentPhase: 'movement' });
        h.rerender({ currentPhase: phase });

        expect(h.ref.current).toBeNull();
        expect(h.submitMove).not.toHaveBeenCalled();
        expect(h.setSelected).not.toHaveBeenCalled();
        expect(h.setValidTargets).not.toHaveBeenCalled();
        expect(warnSpy).not.toHaveBeenCalled();
      }
    );
  });

  describe('submitting a matching move', () => {
    it('submits a matching move_stack once, clears the ref, selection and targets', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();

      h.rerender({ validMoves: [UNRELATED_MOVE, MATCHING_STACK_MOVE] });

      expect(h.submitMove.mock.calls).toStrictEqual([
        [
          {
            type: 'move_stack',
            from: { x: 2, y: 3 },
            to: { x: 4, y: 5 },
            captureTarget: undefined,
          },
        ],
      ]);
      expect(h.ref.current).toBeNull();
      expect(h.setSelected.mock.calls).toStrictEqual([[undefined]]);
      expect(h.setValidTargets.mock.calls).toStrictEqual([[[]]]);
      expect(warnSpy).not.toHaveBeenCalled();

      h.rerender();
      h.rerender({ validMoves: [MATCHING_STACK_MOVE] });

      expect(h.submitMove).toHaveBeenCalledTimes(1);
      expect(h.setSelected).toHaveBeenCalledTimes(1);
      expect(h.setValidTargets).toHaveBeenCalledTimes(1);
    });

    it('submits on the very first run in movement phase when the move is already present', () => {
      const h = setup({ validMoves: [MATCHING_STACK_MOVE] });
      h.setPending();

      h.rerender();

      expect(h.submitMove).toHaveBeenCalledTimes(1);
      expect(h.ref.current).toBeNull();
    });

    it('submits the first of two moves that match the same from and to', () => {
      const capture = makeMove({
        id: 'capture-1',
        type: 'overtaking_capture',
        from: FROM,
        to: TO,
        captureTarget: { x: 3, y: 4 },
      });
      const h = setup({ validMoves: [] });
      h.setPending();

      h.rerender({ validMoves: [capture, MATCHING_STACK_MOVE] });

      expect(h.submitMove.mock.calls).toStrictEqual([
        [
          {
            type: 'overtaking_capture',
            from: { x: 2, y: 3 },
            to: { x: 4, y: 5 },
            captureTarget: { x: 3, y: 4 },
          },
        ],
      ]);
    });

    it('submits an overtaking_capture with the server captureTarget', () => {
      const h = setup({ validMoves: [] });
      h.setPending();

      h.rerender({
        validMoves: [
          makeMove({
            type: 'overtaking_capture',
            from: FROM,
            to: TO,
            captureTarget: { x: 3, y: 4 },
          }),
        ],
      });

      expect(h.submitMove.mock.calls).toStrictEqual([
        [
          {
            type: 'overtaking_capture',
            from: { x: 2, y: 3 },
            to: { x: 4, y: 5 },
            captureTarget: { x: 3, y: 4 },
          },
        ],
      ]);
      expect(h.ref.current).toBeNull();
      expect(h.setSelected.mock.calls).toStrictEqual([[undefined]]);
      expect(h.setValidTargets.mock.calls).toStrictEqual([[[]]]);
    });

    it('copies a captureTarget at the origin (0,0)', () => {
      const h = setup({ validMoves: [] });
      h.setPending();

      h.rerender({
        validMoves: [
          makeMove({
            type: 'overtaking_capture',
            from: FROM,
            to: TO,
            captureTarget: { x: 0, y: 0 },
          }),
        ],
      });

      expect(h.submitMove.mock.calls[0]).toStrictEqual([
        {
          type: 'overtaking_capture',
          from: { x: 2, y: 3 },
          to: { x: 4, y: 5 },
          captureTarget: { x: 0, y: 0 },
        },
      ]);
    });

    it('submits an overtaking_capture without captureTarget with captureTarget undefined', () => {
      const h = setup({ validMoves: [] });
      h.setPending();

      h.rerender({
        validMoves: [makeMove({ type: 'overtaking_capture', from: FROM, to: TO })],
      });

      expect(h.submitMove.mock.calls).toStrictEqual([
        [
          {
            type: 'overtaking_capture',
            from: { x: 2, y: 3 },
            to: { x: 4, y: 5 },
            captureTarget: undefined,
          },
        ],
      ]);
    });

    it('copies captureTarget from a move_stack that carries one', () => {
      const h = setup({ validMoves: [] });
      h.setPending();

      h.rerender({
        validMoves: [
          makeMove({ type: 'move_stack', from: FROM, to: TO, captureTarget: { x: 9, y: 8 } }),
        ],
      });

      expect(h.submitMove.mock.calls[0]).toStrictEqual([
        {
          type: 'move_stack',
          from: { x: 2, y: 3 },
          to: { x: 4, y: 5 },
          captureTarget: { x: 9, y: 8 },
        },
      ]);
    });

    it('treats a missing z as 0 when comparing positions', () => {
      const h = setup({ validMoves: [] });
      h.setPending({ x: 1, y: 1 }, { x: 2, y: 2 });

      h.rerender({
        validMoves: [
          makeMove({
            type: 'move_stack',
            from: { x: 1, y: 1, z: 0 },
            to: { x: 2, y: 2, z: 0 },
          }),
        ],
      });

      expect(h.submitMove.mock.calls).toStrictEqual([
        [
          {
            type: 'move_stack',
            from: { x: 1, y: 1, z: 0 },
            to: { x: 2, y: 2, z: 0 },
            captureTarget: undefined,
          },
        ],
      ]);
    });

    it('does not match positions whose z differs from a missing z', () => {
      const h = setup({ validMoves: [] });
      h.setPending({ x: 1, y: 1 }, { x: 2, y: 2 });

      h.rerender({
        validMoves: [
          makeMove({
            type: 'move_stack',
            from: { x: 1, y: 1, z: 1 },
            to: { x: 2, y: 2 },
          }),
        ],
      });

      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.ref.current).not.toBeNull();
    });
  });

  describe('not submitting', () => {
    it.each([
      ['ring_placement'],
      ['capture'],
      ['chain_capture'],
      ['territory_processing'],
      [undefined],
    ])('keeps the pending movement untouched in phase %s even with a matching move', (phase) => {
      const h = setup({ currentPhase: phase, validMoves: [MATCHING_STACK_MOVE] });
      h.setPending();

      h.rerender();
      h.rerender();

      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.setSelected).not.toHaveBeenCalled();
      expect(h.setValidTargets).not.toHaveBeenCalled();
      expect(h.ref.current).toStrictEqual({ owner, placement, from: FROM, to: TO, timestamp: NOW });
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it('keeps the pending movement when validMoves is null in movement phase', () => {
      const h = setup({ validMoves: null });
      h.setPending();

      h.rerender();
      h.rerender({ currentPhase: 'movement' });

      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.ref.current).toStrictEqual({ owner, placement, from: FROM, to: TO, timestamp: NOW });
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it.each([['place_ring'], ['skip_placement'], ['continue_capture_segment']] as [MoveType][])(
      'ignores a %s move whose from and to match',
      (type) => {
        const h = setup({ validMoves: [makeMove({ type, from: FROM, to: TO })] });
        h.setPending();

        h.rerender();

        expect(h.submitMove).not.toHaveBeenCalled();
        expect(h.ref.current).toStrictEqual({
          owner,
          placement,
          from: FROM,
          to: TO,
          timestamp: NOW,
        });
      }
    );

    it('ignores a move whose from matches but to does not', () => {
      const h = setup({
        validMoves: [makeMove({ type: 'move_stack', from: FROM, to: { x: 4, y: 6 } })],
      });
      h.setPending();

      h.rerender();

      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.ref.current).not.toBeNull();
    });

    it('ignores a move whose to matches but from does not', () => {
      const h = setup({
        validMoves: [makeMove({ type: 'move_stack', from: { x: 3, y: 3 }, to: TO })],
      });
      h.setPending();

      h.rerender();

      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.ref.current).not.toBeNull();
    });

    it('ignores a move with no from', () => {
      const h = setup({
        validMoves: [makeMove({ type: 'move_stack', from: undefined, to: TO })],
      });
      h.setPending();

      h.rerender();

      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.ref.current).not.toBeNull();
    });

    it('ignores a move with no to', () => {
      // Move.to is required by the type; the cast exercises the `m.to &&` guard
      // (usePendingMovement.ts:131) that would otherwise pass undefined to positionsEqual.
      const toless = { ...MATCHING_STACK_MOVE, to: undefined } as unknown as Move;
      const h = setup({ validMoves: [toless] });
      h.setPending();

      h.rerender();

      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.ref.current).not.toBeNull();
    });
  });

  describe('stale pending movement', () => {
    it('keeps a pending movement whose age equals the stale timeout', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      jest.setSystemTime(new Date(NOW + 10000));

      h.rerender();

      expect(h.ref.current).toStrictEqual({ owner, placement, from: FROM, to: TO, timestamp: NOW });
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it('submits a pending movement whose age equals the stale timeout when a move matches', () => {
      const h = setup({ validMoves: [] });
      h.setPending();
      jest.setSystemTime(new Date(NOW + 10000));

      h.rerender({ validMoves: [MATCHING_STACK_MOVE] });

      expect(h.submitMove).toHaveBeenCalledTimes(1);
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it('drops a pending movement one millisecond older than the stale timeout with one warning', () => {
      const h = setup({ validMoves: [] });
      h.setPending();
      jest.setSystemTime(new Date(NOW + 10001));

      h.rerender({ validMoves: [MATCHING_STACK_MOVE] });

      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([[STALE_WARNING]]);
      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.setSelected).not.toHaveBeenCalled();
      expect(h.setValidTargets).not.toHaveBeenCalled();

      h.rerender();
      expect(warnSpy).toHaveBeenCalledTimes(1);
    });

    it('drops a stale pending movement in a non-movement phase too', () => {
      const h = setup({ currentPhase: 'ring_placement', validMoves: [MATCHING_STACK_MOVE] });
      h.setPending();
      jest.setSystemTime(new Date(NOW + 10001));

      h.rerender();

      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([[STALE_WARNING]]);
    });

    it('uses a custom staleTimeout in the check and in the warning', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { staleTimeout: 500 } });
      h.setPending();

      jest.setSystemTime(new Date(NOW + 500));
      h.rerender();
      expect(h.ref.current).not.toBeNull();
      expect(warnSpy).not.toHaveBeenCalled();

      jest.setSystemTime(new Date(NOW + 501));
      h.rerender();
      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([
        ['[PendingMovement] Clearing stale pending movement after 500ms timeout'],
      ]);
    });

    it('starts a fresh retry budget after a stale drop', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(3, warnSpy);

      jest.setSystemTime(new Date(NOW + 10001));
      h.rerender();
      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([[STALE_WARNING]]);
      warnSpy.mockClear();

      h.setPending();
      h.expectSilentRuns(5, warnSpy);
      h.expectGivesUpOnNextRun(warnSpy);
    });
  });

  describe('retries', () => {
    it('retries silently for five runs then gives up on the sixth with the default maxRetries', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();

      h.expectSilentRuns(5, warnSpy);
      h.expectGivesUpOnNextRun(warnSpy);

      expect(h.setSelected).not.toHaveBeenCalled();
      expect(h.setValidTargets).not.toHaveBeenCalled();

      h.rerender();
      expect(warnSpy).toHaveBeenCalledTimes(1);
    });

    it('retries silently for two runs then gives up on the third with maxRetries 2', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { maxRetries: 2 } });
      h.setPending();

      h.expectSilentRuns(2, warnSpy);
      h.expectGivesUpOnNextRun(warnSpy);
    });

    it('gives up on the first run with maxRetries 0', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { maxRetries: 0 } });
      h.setPending();

      h.expectGivesUpOnNextRun(warnSpy);
    });

    it('schedules no timer for a retry and leaves the pending movement in place until the next run', () => {
      // NOTE(owner): usePendingMovement.ts:151 says a retry is scheduled "after a brief
      // delay", but the code only increments a counter (line 152) and the file creates no
      // timer. A retry happens only when a dependency of the effect (lines 160-168) changes.
      // Because the stale check (lines 95-105) is inside the same effect, a pending movement
      // with no further run is not dropped either: below it is still set after 60 s.
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.rerender();

      expect(jest.getTimerCount()).toBe(0);

      jest.advanceTimersByTime(60000);

      expect(h.ref.current).toStrictEqual({ owner, placement, from: FROM, to: TO, timestamp: NOW });
      expect(warnSpy).not.toHaveBeenCalled();
      expect(h.submitMove).not.toHaveBeenCalled();

      h.rerender();

      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([[STALE_WARNING]]);
    });

    it('does not clear the selection or targets when retries run out', () => {
      // NOTE(owner): the give-up branch (usePendingMovement.ts:154-159) clears only the ref;
      // it does not call setSelected or setValidTargets. Whether that is intended is cause
      // not established.
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { maxRetries: 1 } });
      h.setPending();

      h.rerender();
      h.rerender();

      expect(h.ref.current).toBeNull();
      expect(h.setSelected).not.toHaveBeenCalled();
      expect(h.setValidTargets).not.toHaveBeenCalled();
    });

    it('submits a matching move that arrives on the last allowed retry', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(4, warnSpy);

      h.rerender({ validMoves: [MATCHING_STACK_MOVE] });

      expect(h.submitMove).toHaveBeenCalledTimes(1);
      expect(h.ref.current).toBeNull();
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it('submits a matching move that arrives after the retry count has reached the limit', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(5, warnSpy);

      h.rerender({ validMoves: [MATCHING_STACK_MOVE] });

      expect(h.submitMove).toHaveBeenCalledTimes(1);
      expect(h.ref.current).toBeNull();
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it('starts a fresh retry budget for the next pending movement after a submit', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(3, warnSpy);
      h.rerender({ validMoves: [MATCHING_STACK_MOVE] });
      expect(h.submitMove).toHaveBeenCalledTimes(1);
      h.submitMove.mockClear();

      h.setPending();
      h.rerender({ validMoves: [UNRELATED_MOVE] });
      h.expectSilentRuns(4, warnSpy);
      h.expectGivesUpOnNextRun(warnSpy);
    });

    it('starts a fresh retry budget for the next pending movement after giving up', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(5, warnSpy);
      h.expectGivesUpOnNextRun(warnSpy);
      warnSpy.mockClear();

      h.setPending();
      h.expectSilentRuns(5, warnSpy);
      h.expectGivesUpOnNextRun(warnSpy);
    });

    it('starts a fresh retry budget after leaving the movement phase', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(3, warnSpy);

      h.rerender({ currentPhase: 'ring_placement' });
      expect(h.ref.current).not.toBeNull();

      // Returning to movement is itself run number one of the new budget.
      h.rerender({ currentPhase: 'movement' });
      expect(h.ref.current).not.toBeNull();
      h.expectSilentRuns(4, warnSpy);
      h.expectGivesUpOnNextRun(warnSpy);
    });

    it('starts a fresh retry budget after the pending movement was removed by the parent', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(3, warnSpy);

      h.ref.current = null;
      h.rerender();

      h.setPending();
      h.expectSilentRuns(5, warnSpy);
      h.expectGivesUpOnNextRun(warnSpy);
    });

    it('keeps the retry count across a run where validMoves is null', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(3, warnSpy);

      h.rerender({ validMoves: null });
      expect(h.ref.current).not.toBeNull();

      // Three attempts were used before the null run, so two remain.
      h.rerender({ validMoves: [UNRELATED_MOVE] });
      h.rerender();
      expect(h.ref.current).not.toBeNull();
      h.expectGivesUpOnNextRun(warnSpy);
    });
  });

  describe('option changes', () => {
    it('applies a lowered maxRetries on the next run and counts the option change as a run', () => {
      // The effect depends on maxRetries (usePendingMovement.ts:167), so changing it runs
      // the effect once: that run uses one retry of the new budget.
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { maxRetries: 5 } });
      h.setPending();
      h.rerender();

      h.rerenderSame({}, { maxRetries: 2 });
      expect(h.ref.current).not.toBeNull();
      expect(warnSpy).not.toHaveBeenCalled();

      h.rerender();
      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([[MAX_RETRIES_WARNING]]);
    });

    it('applies a raised maxRetries on the next run', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { maxRetries: 1 } });
      h.setPending();
      h.rerender();

      h.rerenderSame({}, { maxRetries: 4 });
      h.rerender();
      h.rerender();
      expect(h.ref.current).not.toBeNull();
      expect(warnSpy).not.toHaveBeenCalled();

      h.rerender();
      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([[MAX_RETRIES_WARNING]]);
    });

    it('drops a pending movement on the run caused by a lowered staleTimeout', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { staleTimeout: 10000 } });
      h.setPending();
      jest.setSystemTime(new Date(NOW + 5000));
      h.rerender();
      expect(h.ref.current).not.toBeNull();

      h.rerenderSame({}, { staleTimeout: 4000 });

      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([
        ['[PendingMovement] Clearing stale pending movement after 4000ms timeout'],
      ]);
    });

    it('keeps a pending movement after a raised staleTimeout', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { staleTimeout: 1000 } });
      h.setPending();
      jest.setSystemTime(new Date(NOW + 1000));
      h.rerender();
      expect(h.ref.current).not.toBeNull();

      jest.setSystemTime(new Date(NOW + 2000));
      h.rerenderSame({}, { staleTimeout: 5000 });

      expect(h.ref.current).not.toBeNull();
      expect(warnSpy).not.toHaveBeenCalled();
    });
  });

  describe('effect dependencies', () => {
    it('submits when only the phase changes to movement and validMoves keeps the same array', () => {
      const h = setup({ currentPhase: 'ring_placement', validMoves: [MATCHING_STACK_MOVE] });
      h.setPending();
      h.rerender();
      expect(h.submitMove).not.toHaveBeenCalled();

      h.rerenderSame({ currentPhase: 'movement' });

      expect(h.submitMove).toHaveBeenCalledTimes(1);
      expect(h.ref.current).toBeNull();
    });

    it.each([['submitMove'], ['setSelected'], ['setValidTargets']] as [
      'submitMove' | 'setSelected' | 'setValidTargets',
    ][])('runs the effect again, using a retry, when %s changes identity', (name) => {
      const h = setup({ validMoves: [UNRELATED_MOVE], options: { maxRetries: 1 } });
      h.setPending();
      h.rerender();
      expect(h.ref.current).not.toBeNull();

      h.rerenderSame({ [name]: jest.fn() });

      expect(h.ref.current).toBeNull();
      expect(warnSpy.mock.calls).toStrictEqual([[MAX_RETRIES_WARNING]]);
    });

    it('calls the setters and submitMove of the render that ran the effect', () => {
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.rerender();
      const submitMove = jest.fn();
      const setSelected = jest.fn();
      const setValidTargets = jest.fn();

      h.rerender({ validMoves: [MATCHING_STACK_MOVE], submitMove, setSelected, setValidTargets });

      expect(submitMove).toHaveBeenCalledTimes(1);
      expect(setSelected).toHaveBeenCalledTimes(1);
      expect(setValidTargets).toHaveBeenCalledTimes(1);
      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.setSelected).not.toHaveBeenCalled();
      expect(h.setValidTargets).not.toHaveBeenCalled();
    });
  });

  describe('unmount', () => {
    it('fires nothing after unmounting with a retry in progress', () => {
      // The effect (usePendingMovement.ts:90-159) returns no cleanup function (its only
      // returns are the bare `return;` at lines 103, 116 and 121) and the file creates no
      // timer, so nothing is scheduled that could fire after unmount.
      const h = setup({ validMoves: [UNRELATED_MOVE] });
      h.setPending();
      h.expectSilentRuns(2, warnSpy);

      h.unmount();
      jest.advanceTimersByTime(60000);

      expect(jest.getTimerCount()).toBe(0);
      expect(h.submitMove).not.toHaveBeenCalled();
      expect(h.setSelected).not.toHaveBeenCalled();
      expect(h.setValidTargets).not.toHaveBeenCalled();
      expect(warnSpy).not.toHaveBeenCalled();
      expect(h.ref.current).toStrictEqual({ owner, placement, from: FROM, to: TO, timestamp: NOW });
    });
  });
});
