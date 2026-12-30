import { act, cleanup, renderHook } from '@testing-library/react';
import defaultExport, { useAutoAdvancePhases } from '../../src/client/hooks/useAutoAdvancePhases';
import type { PartialMove } from '../../src/client/hooks/useGameActions';
import type { GamePhase, GameState, GameStatus, Move, MoveType } from '../../src/shared/types/game';

type Props = {
  gameState: GameState | null;
  validMoves: Move[] | null;
  isMyTurn: boolean;
  blocked?: boolean;
  submitMove: jest.Mock<void, [PartialMove]>;
};

function makeMove(type: MoveType, extra: Partial<Move> = {}): Move {
  return {
    id: 'move-1',
    type,
    player: 1,
    to: { x: 2, y: 3 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
    ...extra,
  };
}

// Use only the state fields that identify the owner and the pending phase.
function makeState(
  currentPhase: GamePhase,
  historyLength: number,
  gameStatus: GameStatus = 'active'
): GameState {
  const fields: Pick<
    GameState,
    'id' | 'currentPlayer' | 'currentPhase' | 'gameStatus' | 'moveHistory'
  > = {
    id: 'game-a',
    currentPlayer: 1,
    currentPhase,
    gameStatus,
    moveHistory: Array.from({ length: historyLength }, () => makeMove('place_ring')),
  };
  return fields as GameState;
}

const NO_ACTION_CASES: [MoveType, GamePhase][] = [
  ['no_placement_action', 'ring_placement'],
  ['no_movement_action', 'movement'],
  ['no_line_action', 'line_processing'],
  ['no_territory_action', 'territory_processing'],
  ['skip_capture', 'capture'],
  ['skip_recovery', 'movement'],
];

const phases: GamePhase[] = [
  'ring_placement',
  'movement',
  'capture',
  'chain_capture',
  'line_processing',
  'territory_processing',
  'forced_elimination',
  'game_over',
];

function setup(overrides: Partial<Props> = {}) {
  const submitMove = jest.fn<void, [PartialMove]>();
  const initialProps: Props = {
    gameState: makeState('movement', 4),
    validMoves: [makeMove('no_movement_action')],
    isMyTurn: true,
    submitMove,
    ...overrides,
  };
  const hook = renderHook(
    (props: Props) =>
      useAutoAdvancePhases(
        props.gameState,
        props.validMoves,
        props.isMyTurn,
        props.submitMove,
        props.blocked
      ),
    { initialProps }
  );
  return { submitMove: initialProps.submitMove, initialProps, ...hook };
}

describe('useAutoAdvancePhases', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    const leakedTimers = jest.getTimerCount();
    jest.useRealTimers();
    cleanup();
    expect(leakedTimers).toBe(0);
  });

  it.each(NO_ACTION_CASES)(
    'retries %s only on request and ignores late refusals',
    (type, phase) => {
      const send = jest.fn<void, [PartialMove, ((reason: 'failed' | 'superseded') => void)?]>();
      const state = makeState(phase, 3);
      const options = [makeMove(type)];
      const { result, rerender } = renderHook(
        (blocked: boolean) => useAutoAdvancePhases(state, options, true, send, blocked),
        { initialProps: false }
      );
      act(() => {
        jest.advanceTimersByTime(150);
      });
      const refuse = send.mock.calls[0][1];
      expect(refuse).toEqual(expect.any(Function));
      act(() => refuse?.('failed'));
      const retry = result.current;
      expect(retry).toEqual(expect.any(Function));
      rerender(true);
      expect(result.current).toBeNull();
      rerender(false);
      act(() => {
        jest.advanceTimersByTime(500);
      });
      expect(send).toHaveBeenCalledTimes(1);
      act(() => {
        result.current?.();
        result.current?.();
      });
      expect(send).toHaveBeenCalledTimes(2);
      expect(send.mock.calls[1][0]).toEqual(send.mock.calls[0][0]);
      act(() => refuse?.('failed'));
      expect(result.current).toBeNull();
      act(() => retry?.());
      expect(send).toHaveBeenCalledTimes(2);
    }
  );

  describe('submitting the single no-action move', () => {
    it.each(NO_ACTION_CASES)(
      'submits %s once in %s, exactly 150 ms after render',
      (type, phase) => {
        const { submitMove } = setup({
          gameState: makeState(phase, 4),
          validMoves: [makeMove(type)],
        });

        jest.advanceTimersByTime(149);
        expect(submitMove.mock.calls).toStrictEqual([]);

        jest.advanceTimersByTime(1);
        expect(submitMove.mock.calls).toStrictEqual([
          [{ type, player: 1, to: { x: 2, y: 3 }, from: undefined }, expect.any(Function)],
        ]);
      }
    );

    it('passes on only type, player, to and from, not other fields of the move', () => {
      const { submitMove } = setup({
        gameState: { ...makeState('capture', 4), currentPlayer: 2 },
        validMoves: [
          makeMove('skip_capture', {
            player: 2,
            to: { x: 5, y: 6 },
            from: { x: 1, y: 1 },
            captureTarget: { x: 9, y: 9 },
            placementCount: 3,
            id: 'move-77',
            timestamp: new Date(123456),
          }),
        ],
      });

      jest.advanceTimersByTime(150);

      expect(submitMove.mock.calls).toStrictEqual([
        [
          { type: 'skip_capture', player: 2, to: { x: 5, y: 6 }, from: { x: 1, y: 1 } },
          expect.any(Function),
        ],
      ]);
    });

    it('submits a from key whose value is undefined when the move has no from', () => {
      const { submitMove } = setup({
        gameState: makeState('line_processing', 4),
        validMoves: [makeMove('no_line_action')],
      });

      jest.advanceTimersByTime(150);

      const submitted = submitMove.mock.calls[0][0];
      expect('from' in submitted).toBe(true);
      expect(submitted.from).toBeUndefined();
    });

    it('is exported both as a named and as the default export', () => {
      expect(defaultExport).toBe(useAutoAdvancePhases);
    });
  });

  describe('when nothing is submitted', () => {
    it('submits nothing when gameState is null', () => {
      const { submitMove } = setup({ gameState: null });

      jest.advanceTimersByTime(1000);

      expect(submitMove.mock.calls).toStrictEqual([]);
    });

    it.each(['waiting', 'paused', 'finished', 'abandoned', 'completed'] as const)(
      'submits nothing when the game status is %s',
      (status) => {
        const { submitMove } = setup({ gameState: makeState('movement', 4, status) });

        jest.advanceTimersByTime(1000);

        expect(submitMove.mock.calls).toStrictEqual([]);
      }
    );

    it('submits nothing when it is not my turn', () => {
      const { submitMove } = setup({ isMyTurn: false });

      jest.advanceTimersByTime(1000);

      expect(submitMove.mock.calls).toStrictEqual([]);
    });

    it('submits nothing when validMoves is null', () => {
      const { submitMove } = setup({ validMoves: null });

      jest.advanceTimersByTime(1000);

      expect(submitMove.mock.calls).toStrictEqual([]);
    });

    it('submits nothing when validMoves is empty', () => {
      const { submitMove } = setup({ validMoves: [] });

      jest.advanceTimersByTime(1000);

      expect(submitMove.mock.calls).toStrictEqual([]);
    });

    it('submits nothing when there are two valid moves, even if both are no-action moves', () => {
      const { submitMove } = setup({
        validMoves: [makeMove('no_movement_action'), makeMove('skip_recovery')],
      });

      jest.advanceTimersByTime(1000);

      expect(submitMove.mock.calls).toStrictEqual([]);
    });

    it.each(['place_ring', 'move_stack'] as const)(
      'never infers a forced %s from an isolated offer without a board or source',
      (type) => {
        const { submitMove } = setup({
          gameState: makeState(type === 'place_ring' ? 'ring_placement' : 'movement', 4),
          validMoves: [makeMove(type)],
        });

        jest.advanceTimersByTime(1000);

        expect(submitMove.mock.calls).toStrictEqual([]);
      }
    );
  });

  it('cancels a timer during a prompt without replaying a submitted pass', () => {
    const { rerender, initialProps, submitMove } = setup();
    jest.advanceTimersByTime(100);
    rerender({ ...initialProps, blocked: true });
    jest.advanceTimersByTime(500);
    expect(submitMove).not.toHaveBeenCalled();
    rerender(initialProps);
    jest.advanceTimersByTime(149);
    expect(submitMove).not.toHaveBeenCalled();
    jest.advanceTimersByTime(1);
    expect(submitMove).toHaveBeenCalledTimes(1);
    rerender({ ...initialProps, blocked: true });
    rerender(initialProps);
    jest.advanceTimersByTime(500);
    expect(submitMove).toHaveBeenCalledTimes(1);
  });

  describe('stale phases', () => {
    const mismatches = NO_ACTION_CASES.flatMap(([type, expected]) =>
      phases.filter((phase) => phase !== expected).map((phase) => ({ type, phase }))
    );

    it.each(mismatches)('does not schedule $type during $phase', ({ type, phase }) => {
      const { submitMove } = setup({
        gameState: makeState(phase, 4),
        validMoves: [makeMove(type)],
      });
      const timers = jest.getTimerCount();
      jest.advanceTimersByTime(1000);
      expect(submitMove).not.toHaveBeenCalled();
      expect(timers).toBe(0);
    });

    it('cancels a pending pass and waits for the new phase’s move', () => {
      const { rerender, submitMove, initialProps } = setup();
      jest.advanceTimersByTime(100);
      const capture = { ...initialProps, gameState: makeState('capture', 4) };
      rerender(capture);
      jest.advanceTimersByTime(1000);
      expect(submitMove).not.toHaveBeenCalled();

      rerender({ ...capture, validMoves: [makeMove('skip_capture')] });
      jest.advanceTimersByTime(149);
      expect(submitMove).not.toHaveBeenCalled();
      jest.advanceTimersByTime(1);
      expect(submitMove.mock.calls).toStrictEqual([
        [
          { type: 'skip_capture', player: 1, to: { x: 2, y: 3 }, from: undefined },
          expect.any(Function),
        ],
      ]);
    });

    it('starts the delay when the phase catches up to the move list', () => {
      const { rerender, submitMove, initialProps } = setup({ gameState: makeState('capture', 4) });
      jest.advanceTimersByTime(1000);
      expect(submitMove).not.toHaveBeenCalled();

      rerender({ ...initialProps, gameState: makeState('movement', 4) });
      jest.advanceTimersByTime(149);
      expect(submitMove).not.toHaveBeenCalled();
      jest.advanceTimersByTime(1);
      expect(submitMove).toHaveBeenCalledTimes(1);
    });

    it('keeps duplicate protection across a stale phase but resets it on disconnect', () => {
      const { rerender, submitMove, initialProps } = setup();
      jest.advanceTimersByTime(150);
      expect(submitMove).toHaveBeenCalledTimes(1);

      rerender({ ...initialProps, gameState: makeState('capture', 4) });
      jest.advanceTimersByTime(1000);
      rerender(initialProps);
      jest.advanceTimersByTime(150);
      expect(submitMove).toHaveBeenCalledTimes(1);

      rerender({ ...initialProps, validMoves: null });
      rerender(initialProps);
      jest.advanceTimersByTime(150);
      expect(submitMove).toHaveBeenCalledTimes(2);
    });
  });

  describe('automatic move ownership', () => {
    it.each([
      ['game-b', 1],
      ['game-a', 2],
    ] as const)(
      'submits once for a new owner %s player %i at the same phase and history length',
      (id, currentPlayer) => {
        const { rerender, initialProps, submitMove } = setup();
        jest.advanceTimersByTime(150);
        const props = {
          ...initialProps,
          gameState: { ...makeState('movement', 4), id, currentPlayer },
          validMoves: [makeMove('no_movement_action', { player: currentPlayer })],
        };
        rerender(props);
        jest.advanceTimersByTime(149);
        expect(submitMove).toHaveBeenCalledTimes(1);
        jest.advanceTimersByTime(1);
        rerender({
          ...props,
          gameState: { ...props.gameState },
          validMoves: [{ ...props.validMoves[0], id: 'refresh' }],
        });
        jest.advanceTimersByTime(150);
        expect(submitMove).toHaveBeenCalledTimes(2);
        expect(submitMove).toHaveBeenLastCalledWith(
          expect.objectContaining({ player: currentPlayer }),
          expect.any(Function)
        );
      }
    );

    it('ignores a forced move for another actor until the correct one arrives', () => {
      const { rerender, initialProps, submitMove } = setup({
        validMoves: [makeMove('no_movement_action', { player: 2 })],
      });
      jest.advanceTimersByTime(150);
      expect(submitMove).not.toHaveBeenCalled();
      rerender({ ...initialProps, validMoves: [makeMove('no_movement_action')] });
      jest.advanceTimersByTime(150);
      expect(submitMove).toHaveBeenCalledTimes(1);
      expect(submitMove).toHaveBeenCalledWith(
        expect.objectContaining({ player: 1 }),
        expect.any(Function)
      );
    });
  });

  describe('double submission', () => {
    const submittedOnce = [
      [
        { type: 'no_movement_action', player: 1, to: { x: 2, y: 3 }, from: undefined },
        expect.any(Function),
      ],
    ];

    it('does not submit again for a new gameState object with the same phase, history length and move type', () => {
      const { submitMove, rerender, initialProps } = setup();
      jest.advanceTimersByTime(150);

      rerender({
        ...initialProps,
        gameState: makeState('movement', 4),
        validMoves: [makeMove('no_movement_action')],
      });
      jest.advanceTimersByTime(150);

      expect(submitMove.mock.calls).toStrictEqual(submittedOnce);
    });

    it('submits again when the phase changes', () => {
      const { submitMove, rerender, initialProps } = setup();
      jest.advanceTimersByTime(150);

      rerender({
        ...initialProps,
        gameState: makeState('capture', 4),
        validMoves: [makeMove('skip_capture')],
      });
      jest.advanceTimersByTime(150);

      expect(submitMove.mock.calls).toStrictEqual([
        submittedOnce[0],
        [
          { type: 'skip_capture', player: 1, to: { x: 2, y: 3 }, from: undefined },
          expect.any(Function),
        ],
      ]);
    });

    it('submits again when the move history grows', () => {
      const { submitMove, rerender, initialProps } = setup();
      jest.advanceTimersByTime(150);

      rerender({ ...initialProps, gameState: makeState('movement', 5) });
      jest.advanceTimersByTime(150);

      expect(submitMove.mock.calls).toStrictEqual([submittedOnce[0], submittedOnce[0]]);
    });

    it('submits again when the move type changes', () => {
      const { submitMove, rerender, initialProps } = setup();
      jest.advanceTimersByTime(150);

      rerender({ ...initialProps, validMoves: [makeMove('skip_recovery')] });
      jest.advanceTimersByTime(150);

      expect(submitMove.mock.calls).toStrictEqual([
        submittedOnce[0],
        [
          { type: 'skip_recovery', player: 1, to: { x: 2, y: 3 }, from: undefined },
          expect.any(Function),
        ],
      ]);
    });
  });

  describe('guards that clear the remembered key', () => {
    const guardedRenders: [string, Partial<Props>][] = [
      ['gameState is null', { gameState: null }],
      ['the game is paused', { gameState: makeState('movement', 4, 'paused') }],
      ['it is not my turn', { isMyTurn: false }],
      ['validMoves is null', { validMoves: null }],
      [
        'validMoves has two moves',
        { validMoves: [makeMove('no_movement_action'), makeMove('skip_recovery')] },
      ],
      ['the movement offer has no source', { validMoves: [makeMove('move_stack')] }],
    ];

    // These guards reset the submitted key so reconnecting can retry the position.
    it.each(guardedRenders)(
      'submits the same position a second time after a render where %s',
      (_name, guarded) => {
        const { submitMove, rerender, initialProps } = setup();
        jest.advanceTimersByTime(150);
        expect(submitMove.mock.calls).toHaveLength(1);

        rerender({ ...initialProps, ...guarded });
        jest.advanceTimersByTime(150);
        expect(submitMove.mock.calls).toHaveLength(1);

        rerender(initialProps);
        jest.advanceTimersByTime(150);

        const move = { type: 'no_movement_action', player: 1, to: { x: 2, y: 3 }, from: undefined };
        expect(submitMove.mock.calls).toStrictEqual([
          [move, expect.any(Function)],
          [move, expect.any(Function)],
        ]);
      }
    );
  });

  describe('re-rendering before the timer fires', () => {
    it('restarts the 150 ms wait from the last change and submits once', () => {
      const { submitMove, rerender, initialProps } = setup();
      jest.advanceTimersByTime(100);

      rerender({ ...initialProps, validMoves: [makeMove('no_movement_action')] });
      jest.advanceTimersByTime(149);
      expect(submitMove.mock.calls).toStrictEqual([]);

      jest.advanceTimersByTime(1);
      expect(submitMove.mock.calls).toHaveLength(1);
    });

    it('submits the latest move through the latest submitMove', () => {
      const first = jest.fn<void, [PartialMove]>();
      const second = jest.fn<void, [PartialMove]>();
      const { rerender, initialProps } = setup({ submitMove: first });
      jest.advanceTimersByTime(100);

      rerender({
        ...initialProps,
        gameState: { ...makeState('movement', 4), currentPlayer: 2 },
        validMoves: [makeMove('skip_recovery', { player: 2, to: { x: 7, y: 8 } })],
        submitMove: second,
      });
      jest.advanceTimersByTime(150);

      expect(first.mock.calls).toStrictEqual([]);
      expect(second.mock.calls).toStrictEqual([
        [
          { type: 'skip_recovery', player: 2, to: { x: 7, y: 8 }, from: undefined },
          expect.any(Function),
        ],
      ]);
    });

    // NOTE(owner): src/client/hooks/useAutoAdvancePhases.ts:102 lists submitMove as an effect
    // dependency, so a submitMove with a new identity on every render restarts the timer on
    // every render (shown below). Caller: BackendGameHost.tsx:882 passes the submitMove
    // destructured at BackendGameHost.tsx:153 from useGameActions(). That one is memoised:
    // useGameActions.ts:165 defines it with useCallback and the dependency list at line 183,
    // [contextSubmitMove, gameId, gameState, user]; contextSubmitMove is memoised too, on
    // [gameId, gameState] (GameContext.tsx:576-601). So, by those two dependency lists, its
    // identity changes when contextSubmitMove, gameId, gameState (as useGameActions reads it) or user changes;
    // nothing else was read about when it changes. Whether
    // BackendGameHost's gameState (from useGameState) is the same object as the context's
    // gameState, and so whether a re-render every 100 ms can occur there, is not established.
    it('submits nothing while a submitMove with a new identity arrives on every render, 100 ms apart', () => {
      const calls: PartialMove[] = [];
      const state = makeState('movement', 4);
      const moves = [makeMove('no_movement_action')];
      const { rerender, unmount } = renderHook(() =>
        useAutoAdvancePhases(state, moves, true, (move) => {
          calls.push(move);
        })
      );

      for (let i = 0; i < 5; i += 1) {
        jest.advanceTimersByTime(100);
        rerender();
      }
      expect(calls).toStrictEqual([]);

      jest.advanceTimersByTime(150);
      expect(calls).toStrictEqual([
        { type: 'no_movement_action', player: 1, to: { x: 2, y: 3 }, from: undefined },
      ]);
      unmount();
    });
  });

  describe('unmount and failure of submitMove', () => {
    it('submits nothing and leaves no timer when unmounted before 150 ms', () => {
      const { submitMove, unmount } = setup();
      jest.advanceTimersByTime(100);

      unmount();
      expect(jest.getTimerCount()).toBe(0);
      jest.advanceTimersByTime(1000);

      expect(submitMove.mock.calls).toStrictEqual([]);
    });

    // NOTE(owner): src/client/hooks/useAutoAdvancePhases.ts:87 stores the key before
    // submitMove is called at line 98. Verified here: when submitMove throws, the error leaves
    // the timer callback, and a later render of the same position does not retry. The hook has
    // no try/catch.
    it('does not retry the same position after submitMove throws', () => {
      const submitMove = jest.fn<void, [PartialMove]>(() => {
        throw new Error('boom');
      });
      const { rerender, initialProps } = setup({ submitMove });

      expect(() => jest.advanceTimersByTime(150)).toThrow('boom');
      expect(submitMove).toHaveBeenCalledTimes(1);

      rerender({ ...initialProps, gameState: makeState('movement', 4) });
      jest.advanceTimersByTime(1000);

      expect(submitMove).toHaveBeenCalledTimes(1);
    });
  });
});
