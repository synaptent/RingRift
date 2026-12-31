import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import { LastStackDialog } from '../../../src/client/components/LastStackDialog';
import { describeClaimCost, getTurnGuide } from '../../../src/client/components/game/turnGuide';
import {
  useBoardDialogs,
  useLastStackWarning,
} from '../../../src/client/hooks/useLastStackWarning';
import { usePressGuard } from '../../../src/client/hooks/useRematchPress';
import { claimCostsLastStack, moveCostsLastStack } from '../../../src/client/utils/lastStack';
import type { GameState, Move, PlayerChoice, Position } from '../../../src/shared/types/game';
import {
  addMarker,
  addStack,
  createTestBoard,
  createTestGameState,
  createTestPlayer,
  pos,
} from '../../utils/fixtures';

/** Rings are listed from the top of the stack down. */
function game(
  stacks: Array<[Position, number[]]>,
  markers: Array<[Position, number]> = [],
  me: Parameters<typeof createTestPlayer>[1] = {}
): GameState {
  const board = createTestBoard('square8');
  for (const [at, rings] of stacks) {
    addStack(board, at, rings[0], rings.length);
    const stack = board.stacks.get(`${at.x},${at.y}`);
    const cap = rings.findIndex((ring) => ring !== rings[0]);
    if (stack) Object.assign(stack, { rings, capHeight: cap < 0 ? rings.length : cap });
  }
  markers.forEach(([at, player]) => addMarker(board, at, player));
  return createTestGameState({
    board,
    players: [createTestPlayer(1, me), createTestPlayer(2)],
    currentPlayer: 1,
    currentPhase: 'movement',
    gameStatus: 'active',
    victoryThreshold: 18,
    territoryVictoryThreshold: 33,
  });
}

const from = pos(0, 0);
const onMarker = pos(2, 0);
const onEmpty = pos(0, 2);
const marker: [Position, number] = [onMarker, 2];

describe('moveCostsLastStack', () => {
  it.each([
    ['a lone ring', [[from, [1]]], { by: 'marker', buried: false }],
    [
      'the only ring on top of another colour, with one more underneath',
      [[from, [1, 2, 1]]],
      { by: 'marker', buried: true },
    ],
    ['a stack that keeps a ring on top', [[from, [1, 1]]], null],
    [
      'a lone ring while another stack stays',
      [
        [from, [1]],
        [pos(5, 5), [1]],
      ],
      null,
    ],
    [
      'a lone ring while the player is buried elsewhere',
      [
        [from, [1]],
        [pos(5, 5), [2, 1]],
      ],
      { by: 'marker', buried: true },
    ],
  ] as Array<[string, Array<[Position, number[]]>, unknown]>)(
    'landing on a marker with %s',
    (_, stacks, loss) => {
      const state = game(stacks, [marker]);
      expect(moveCostsLastStack(state, from, pos(2, 0))).toEqual(loss);
      expect(moveCostsLastStack(state, from, onEmpty)).toBeNull();
      // Only asked, never played.
      expect(state.board.stacks.has('0,0')).toBe(true);
      expect(state.board.markers.size).toBe(1);
    }
  );

  it('says nothing about a move that wins the game', () => {
    const state = game([[from, [1]]], [marker], { eliminatedRings: 17 });
    expect(moveCostsLastStack(state, from, onMarker)).toBeNull();
  });

  it('counts the rings that are about to be placed', () => {
    const state = game([], [marker]);
    expect(moveCostsLastStack(state, from, onMarker, 1)).toEqual({ by: 'marker', buried: false });
    expect(moveCostsLastStack(state, from, onMarker, 2)).toBeNull();
    // A ring placed on another colour's stack holds it only until that ring goes.
    const onTop = game([[from, [2]]], [[pos(3, 0), 2]]);
    expect(moveCostsLastStack(onTop, from, pos(3, 0), 1)).toEqual({ by: 'marker', buried: false });
  });

  it('plays out a jump, including the stack it can hand back', () => {
    const landing: [Position, number] = [pos(3, 0), 2];
    const jump = game(
      [
        [from, [1]],
        [pos(1, 0), [2]],
      ],
      [landing]
    );
    expect(moveCostsLastStack(jump, from, landing[0])).toEqual({ by: 'marker', buried: false });
    const freed = game(
      [
        [from, [1]],
        [pos(1, 0), [2, 1]],
      ],
      [landing]
    );
    expect(moveCostsLastStack(freed, from, landing[0])).toBeNull();
  });

  describe('a line', () => {
    const three = [1, 2, 3].map((y): [Position, number] => [pos(0, y), 1]);

    it('of the exact length is paid with the last ring', () => {
      expect(moveCostsLastStack(game([[from, [1]]], three), from, onMarker)).toEqual({
        by: 'line',
        buried: false,
      });
      expect(moveCostsLastStack(game([[from, [1, 2, 1]]], three), from, pos(4, 0))).toEqual({
        by: 'line',
        buried: true,
      });
    });

    it('can be taken short for free when it is longer', () => {
      const four = [...three, [pos(0, 4), 1] as [Position, number]];
      expect(moveCostsLastStack(game([[from, [1]]], four), from, onMarker)).toBeNull();
    });

    it('is no cost to a stack with more rings on top', () => {
      expect(moveCostsLastStack(game([[from, [1, 1]]], three), from, onMarker)).toBeNull();
    });

    it('waits while there is still a stack to jump', () => {
      const state = game(
        [
          [from, [1]],
          [pos(3, 0), [2]],
        ],
        three
      );
      expect(moveCostsLastStack(state, from, onMarker)).toBeNull();
    });
  });
});

describe('claimCostsLastStack', () => {
  const area = [pos(0, 0), pos(1, 0), pos(0, 1)];
  const outside: [Position, number[]] = [pos(5, 5), [1, 1, 2]];

  it('is true when one stack outside is all that can pay', () => {
    expect(claimCostsLastStack(game([outside]), area)).toBe(true);
    // Stacks inside the area go with it.
    expect(claimCostsLastStack(game([outside, [pos(1, 0), [1]]]), area)).toBe(true);
    expect(claimCostsLastStack(game([outside, [pos(6, 2), [1]]]), area)).toBe(false);
  });

  it('is false when the claim wins the game', () => {
    expect(claimCostsLastStack(game([outside], [], { eliminatedRings: 16 }), area)).toBe(false);
    const half = Array.from({ length: 40 }, (_, i) => pos(i % 8, Math.floor(i / 8)));
    expect(claimCostsLastStack(game([outside]), half)).toBe(false);
  });

  it('is named in the guide for all of the areas or some of them', () => {
    const holding = [pos(5, 5), pos(5, 6)];
    const state = game([outside, [pos(0, 0), [1]]]);
    expect(describeClaimCost(state, [area])).toBe('all');
    expect(describeClaimCost(state, [area, [pos(7, 0)]])).toBe('some');
    expect(describeClaimCost(state, [[pos(7, 0)]])).toBeNull();
    expect(describeClaimCost(state, [holding])).toBe('all');
    expect(describeClaimCost(state, [])).toBeNull();

    const text = (lastStackClaims: 'all' | 'some' | null) =>
      getTurnGuide({
        phase: 'territory_processing',
        actor: { name: 'You', kind: 'you' },
        choice: { type: 'region_order', options: [] } as unknown as PlayerChoice,
        canPlace: false,
        canMoveNow: false,
        mustSlide: false,
        lastStackClaims,
      }).text;
    expect(text('all')).toMatch(/Careful: paying takes your last stack\.$/);
    expect(text('some')).toMatch(/Careful: some of these areas cost you your last stack\.$/);
    expect(text(null)).not.toContain('Careful');
  });

  it('names a buried ring as the price after a marker slide', () => {
    const text = (claimAfterSlide: boolean) =>
      getTurnGuide({
        phase: 'territory_processing',
        actor: { name: 'You', kind: 'you' },
        choice: { type: 'region_order', options: [] } as unknown as PlayerChoice,
        canPlace: false,
        canMoveNow: false,
        mustSlide: false,
        claimAfterSlide,
      }).text;
    expect(text(true)).toContain('one of your rings inside a stack outside it');
    expect(text(true)).not.toContain('on top of');
    expect(text(false)).toContain('on top of one stack outside it');
  });
});

describe('useLastStackWarning', () => {
  function setup(changes: Partial<Parameters<typeof useLastStackWarning>[0]> = {}) {
    const play = jest.fn();
    const initialProps = {
      state: game([[from, [1]]], [marker]),
      canAct: true,
      pendingChoice: null,
      from,
      landings: [onMarker, onEmpty],
      validMoves: [] as Move[],
      play,
      ...changes,
    } as Parameters<typeof useLastStackWarning>[0];
    return { play, initialProps, ...renderHook(useLastStackWarning, { initialProps }) };
  }

  it('holds the move back until it is confirmed', () => {
    const { play, result } = setup();
    act(() => result.current.press(onMarker));
    expect(play).not.toHaveBeenCalled();
    expect(result.current.loss).toEqual({ by: 'marker', buried: false });
    // The board stays put while the question is open.
    act(() => result.current.press(onEmpty));
    expect(play).not.toHaveBeenCalled();

    act(() => result.current.confirm());
    expect(play.mock.calls).toEqual([[onMarker]]);
    expect(result.current.loss).toBeNull();
    act(() => result.current.confirm());
    expect(play).toHaveBeenCalledTimes(1);
  });

  it('goes back to the board without a move', () => {
    const { play, result } = setup();
    act(() => result.current.press(onMarker));
    act(() => result.current.cancel());
    expect(result.current.loss).toBeNull();
    act(() => result.current.press(onEmpty));
    expect(play.mock.calls).toEqual([[onEmpty]]);
  });

  it('asks only when there is something else to do', () => {
    const only = { landings: [onMarker] };
    const forced = setup(only);
    act(() => forced.result.current.press(onMarker));
    expect(forced.play).toHaveBeenCalledWith(onMarker);

    for (const other of [
      { validMoves: [{ type: 'place_ring' }] as Move[] },
      { validMoves: [{ type: 'skip_capture' }] as Move[] },
      { canChangeRings: true },
    ]) {
      const { play, result } = setup({ ...only, ...other });
      act(() => result.current.press(onMarker));
      expect(play).not.toHaveBeenCalled();
      expect(result.current.loss).not.toBeNull();
    }
  });

  it.each([
    ['someone else is to act', { canAct: false }],
    ['nothing is picked', { from: undefined }],
    ['another decision is open', { pendingChoice: { type: 'ring_elimination' } as PlayerChoice }],
    ['the space is not a landing', { landings: [onEmpty] }],
  ])('passes the press on when %s', (_, changes) => {
    const { play, result } = setup(changes);
    act(() => result.current.press(onMarker));
    expect(play).toHaveBeenCalledWith(onMarker);
  });

  it('drops the question once the position moves on', () => {
    const { play, result, rerender, initialProps } = setup();
    act(() => result.current.press(onMarker));
    const late = result.current.confirm;
    // A refresh of the same position keeps it.
    rerender({ ...initialProps, state: { ...(initialProps.state as GameState) } });
    expect(result.current.loss).not.toBeNull();
    rerender({
      ...initialProps,
      state: { ...(initialProps.state as GameState), moveHistory: [{} as Move] },
    });
    expect(result.current.loss).toBeNull();
    act(() => result.current.confirm());
    expect(play).not.toHaveBeenCalled();
    act(late);
    expect(play).not.toHaveBeenCalled();
  });

  it.each([
    ['control is lost', { canAct: false }],
    ['the landing is withdrawn', { landings: [onEmpty] }],
    ['the selection clears', { from: undefined }],
    [
      'a capture prompt takes over',
      { pendingChoice: { type: 'capture_direction', id: 'new' } as PlayerChoice },
    ],
  ] as const)('never restores consent after %s', (_, changed) => {
    const { play, result, rerender, initialProps } = setup();
    act(() => result.current.press(onMarker));
    expect(result.current.loss).not.toBeNull();
    rerender({ ...initialProps, ...changed });
    expect(result.current.loss).toBeNull();
    rerender(initialProps);
    expect(result.current.loss).toBeNull();
    act(result.current.confirm);
    expect(play).not.toHaveBeenCalled();
  });

  it('cannot confirm or cancel another question with a retired callback', () => {
    const { play, result } = setup();
    act(() => result.current.press(onMarker));
    const old = result.current;
    act(old.cancel);
    act(() => result.current.press(onMarker));
    act(old.confirm);
    act(old.cancel);
    expect(play).not.toHaveBeenCalled();
    expect(result.current.loss).not.toBeNull();
    act(result.current.confirm);
    expect(play.mock.calls).toEqual([[onMarker]]);
  });

  it('submits once through the refreshed handler when two confirms race', () => {
    const { play, result, rerender, initialProps } = setup();
    act(() => result.current.press(onMarker));
    const confirm = result.current.confirm;
    const refreshed = jest.fn();
    rerender({ ...initialProps, landings: [{ ...onMarker }, onEmpty], play: refreshed });
    expect(result.current.loss).not.toBeNull();
    act(() => {
      confirm();
      result.current.confirm();
    });
    expect(play).not.toHaveBeenCalled();
    expect(refreshed.mock.calls).toEqual([[onMarker]]);
  });

  it('rejects a pending confirm after unmount', () => {
    const { play, result, unmount } = setup();
    act(() => result.current.press(onMarker));
    const confirm = result.current.confirm;
    unmount();
    act(confirm);
    expect(play).not.toHaveBeenCalled();
  });
});

describe('LastStackDialog', () => {
  const state = game([[from, [1]]], [marker]);
  const show = (props: Partial<Parameters<typeof LastStackDialog>[0]> = {}) => {
    const calls = { onCancel: jest.fn(), onConfirm: jest.fn() };
    render(
      <LastStackDialog state={state} loss={{ by: 'marker', buried: true }} {...calls} {...props} />
    );
    return calls;
  };

  it('explains the danger and leaves the safe way out in reach', () => {
    const { onCancel, onConfirm } = show();
    expect(screen.getByRole('alertdialog')).toHaveAccessibleName('This costs you your last stack');
    expect(screen.getByText(/any walled-off area can be claimed/)).toBeInTheDocument();
    expect(screen.queryByText(/no rings left/)).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Choose another move' })).toHaveFocus();
    fireEvent.click(screen.getByRole('button', { name: 'Choose another move' }));
    expect(onCancel).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Move anyway' }));
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it.each(['Choose another move', 'Move anyway'])(
    'requires a fresh key press to select %s after opening the warning from the board',
    (choice) => {
      show();
      const button = screen.getByRole('button', { name: choice });
      button.focus();

      for (const key of ['Enter', ' ']) {
        expect(fireEvent.keyDown(button, { key, repeat: true })).toBe(false);
        expect(fireEvent.keyDown(button, { key })).toBe(true);
      }
    }
  );

  it('claims no more than is true', () => {
    show({
      loss: { by: 'line', buried: false },
      state: game([[from, [1]]], [], { ringsInHand: 0 }),
    });
    expect(screen.getByText(/This makes a line/)).toBeInTheDocument();
    expect(screen.queryByText(/any walled-off area/)).not.toBeInTheDocument();
    expect(screen.getByText('You have no rings left to place a new stack.')).toBeInTheDocument();
  });

  it('stays away without a loss', () => {
    show({ loss: null });
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
  });
});

describe('two taps across a last-stack warning', () => {
  function table() {
    const play = jest.fn();
    const state = game([[from, [1]]], [marker]);
    function Turn() {
      const tablePress = usePressGuard();
      const warning = useBoardDialogs(tablePress, {
        state,
        canAct: true,
        pendingChoice: null,
        from,
        landings: [onMarker, onEmpty],
        validMoves: [],
        play,
      });
      return (
        <>
          <main {...warning.tableGuard}>
            <button onClick={() => warning.press(onMarker)}>Marker</button>
            <button onClick={() => warning.press(onEmpty)}>Empty</button>
          </main>
          <LastStackDialog {...warning.lastStack} />
        </>
      );
    }
    render(<Turn />);
    tap(screen.getByText('Marker'), 1000);
    return play;
  }

  function tap(target: Element, time: number, x = 325) {
    for (const type of ['pointerdown', 'click']) {
      const event = new MouseEvent(type, { bubbles: true, detail: 1, clientX: x, clientY: 206 });
      Object.defineProperty(event, 'timeStamp', { value: time });
      fireEvent(target, event);
    }
  }

  it('requires a separate choice when Move anyway opens under a landing', () => {
    const play = table();
    const confirm = screen.getByText('Move anyway');
    tap(confirm, 1076);
    expect(play).not.toHaveBeenCalled();
    expect(screen.getByText('Choose another move')).toHaveFocus();
    tap(confirm, 1400);
    expect(play.mock.calls).toEqual([[onMarker]]);
  });

  it.each(['Choose another move', 'backdrop', 'Move anyway'])(
    'does not play the newly exposed square after %s',
    (choice) => {
      const play = table();
      const button =
        choice === 'backdrop' ? screen.getByTestId('last-stack-overlay') : screen.getByText(choice);
      tap(button, 1060, 200);
      expect(screen.queryByRole('alertdialog')).toBeNull();
      tap(screen.getByText('Empty'), 1130, 200);
      const moves = choice === 'Move anyway' ? [[onMarker]] : [];
      expect(play.mock.calls).toEqual(moves);
      tap(screen.getByText('Empty'), 1170, 125);
      expect(play.mock.calls).toEqual([...moves, [onEmpty]]);
    }
  );

  it('keeps the question open if the repeated landing hits the backdrop', () => {
    const play = table();
    const backdrop = screen.getByTestId('last-stack-overlay');
    tap(backdrop, 1076);
    expect(screen.getByRole('alertdialog')).toBeInTheDocument();
    tap(backdrop, 1400);
    expect(screen.queryByRole('alertdialog')).toBeNull();
    expect(play).not.toHaveBeenCalled();
  });

  it('allows immediate keyboard confirmation', () => {
    const play = table();
    fireEvent.click(screen.getByText('Move anyway'));
    expect(play.mock.calls).toEqual([[onMarker]]);
  });
});
