import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardView, type BoardViewProps } from '../../../src/client/components/BoardView';
import type { BoardState, BoardType, Position, RingStack } from '../../../src/shared/types/game';
import { positionToString } from '../../../src/shared/types/game';

const at = (x: number, y: number, z?: number): Position =>
  z === undefined ? { x, y } : { x, y, z };

function boardWith(stacks: Array<[Position, number[]]>, type: BoardType = 'square8'): BoardState {
  return {
    stacks: new Map(
      stacks.map(([position, rings]): [string, RingStack] => [
        positionToString(position),
        {
          position,
          rings,
          stackHeight: rings.length,
          capHeight: rings.findIndex((r) => r !== rings[0]) + 1 || rings.length,
          controllingPlayer: rings[0],
        },
      ])
    ),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: type === 'square8' ? 8 : 5,
    type,
  };
}

const MINE = at(3, 3);
const MINE_TOO = at(0, 0);
const THEIRS = at(5, 5);
const LANDING = at(3, 6);

const space = (p: Position) =>
  document.querySelector<HTMLElement>(
    `[data-x="${p.x}"][data-y="${p.y}"]${p.z === undefined ? '' : `[data-z="${p.z}"]`}`
  )!;

/** jsdom has no PointerEvent and no layout, so say what lies under the pointer. */
function pointer(type: string, target: EventTarget, x: number, init: Record<string, unknown> = {}) {
  const event = new MouseEvent(type, { bubbles: true, cancelable: true, button: 0, clientX: x });
  Object.assign(event, { pointerId: 1, isPrimary: true, pointerType: 'mouse', ...init });
  act(() => {
    target.dispatchEvent(event);
  });
}
let under: Element | null = null;
function drag(from: Position, to: Position | null, init: Record<string, unknown> = {}) {
  pointer('pointerdown', space(from), 0, init);
  pointer('pointermove', window, 40, init);
  under = to && space(to);
  pointer('pointerup', window, 80, init);
}

const presses: Position[] = [];
const onMiss = jest.fn();

/** A host that picks a stack when it is pressed, as the game pages do. */
function Host({
  picked,
  landings = [LANDING],
  allowed = true,
  ...rest
}: Partial<BoardViewProps> & { picked?: Position; landings?: Position[]; allowed?: boolean }) {
  const [selected, select] = React.useState<Position | undefined>(picked);
  const board =
    rest.board ??
    boardWith([
      [MINE, [1, 1]],
      [MINE_TOO, [1]],
      [THEIRS, [2]],
    ]);
  const targets = selected ? landings : [];
  return (
    <BoardView
      boardType={board.type}
      board={board}
      selectedPosition={selected}
      validTargets={targets}
      onCellClick={(p) => {
        presses.push(p);
        if (!selected && board.stacks.has(positionToString(p))) select(p);
      }}
      onClearSelection={() => select(undefined)}
      stackDrag={allowed ? { player: 1, targets, onMiss } : undefined}
      {...rest}
    />
  );
}

describe('BoardView: dragging a stack', () => {
  // A slow render between pointerup and its click must not age the gesture.
  const releasedAt = 1_000;
  const holdReleaseClock = () => jest.spyOn(Date, 'now').mockReturnValue(releasedAt);

  afterEach(() => {
    jest.restoreAllMocks();
  });

  beforeEach(() => {
    presses.length = 0;
    onMiss.mockClear();
    under = null;
    document.elementFromPoint = () => under;
  });

  it('picks the stack up and lands it where it is let go', () => {
    render(<Host />);
    drag(MINE, LANDING);
    expect(presses).toEqual([MINE, LANDING]);
    expect(onMiss).not.toHaveBeenCalled();
  });

  it('uses the new landing targets when pickup and release arrive together', () => {
    render(<Host />);
    pointer('pointerdown', space(MINE), 0);
    act(() => {
      pointer('pointermove', window, 40);
      under = space(LANDING);
      pointer('pointerup', window, 80);
    });
    expect(presses).toEqual([MINE, LANDING]);
    expect(onMiss).not.toHaveBeenCalled();
  });

  it('does not press a picked stack again, which could place a ring', () => {
    render(<Host picked={MINE} />);
    drag(MINE, LANDING);
    expect(presses).toEqual([LANDING]);
  });

  it('changes to the dragged stack when another one was picked', () => {
    render(<Host picked={MINE_TOO} />);
    drag(MINE, LANDING);
    expect(presses).toEqual([MINE, LANDING]);
  });

  it('explains a miss instead of pressing a space the stack cannot reach', () => {
    render(<Host />);
    drag(MINE, at(7, 7));
    expect(presses).toEqual([MINE]);
    expect(onMiss).toHaveBeenCalledWith(at(7, 7));
  });

  it('puts the stack back when it is let go on its own space or off the board', () => {
    holdReleaseClock();
    render(<Host picked={MINE} />);
    drag(MINE, MINE);
    fireEvent.click(space(MINE));
    drag(MINE, null);
    expect(presses).toEqual([]);
    expect(onMiss).not.toHaveBeenCalled();
    expect(screen.queryByTestId('dragged-stack')).toBeNull();
  });

  it.each<[BoardType, Position]>([
    ['square8', MINE],
    ['hex8', at(1, 1, -2)],
  ])('does not count a returned stack as a second placement click on %s', (type, from) => {
    const clock = holdReleaseClock();
    const place = jest.fn();
    render(<Host board={boardWith([[from, [1]]], type)} onCellDoubleClick={place} />);
    fireEvent.click(space(from), { detail: 1 });

    // The second press moved the stack out and back. The browser can still
    // send a separate dblclick after the release click on the same button.
    drag(from, from);
    fireEvent.click(space(from), { detail: 2 });
    fireEvent.doubleClick(space(from), { detail: 2 });
    expect(presses).toEqual([from]);
    expect(place).not.toHaveBeenCalled();

    clock.mockReturnValue(releasedAt + 60);
    fireEvent.doubleClick(space(from), { detail: 2 });
    expect(place).toHaveBeenCalledWith(from);
  });

  it('accepts a deliberate double click after a fresh press', () => {
    holdReleaseClock();
    const place = jest.fn();
    render(<Host picked={MINE} onCellDoubleClick={place} />);
    drag(MINE, MINE);
    for (const detail of [1, 2]) {
      pointer('pointerdown', space(MINE), 0);
      pointer('pointerup', space(MINE), 0);
      fireEvent.click(space(MINE), { detail });
    }
    fireEvent.doubleClick(space(MINE), { detail: 2 });
    expect(presses).toEqual([MINE, MINE]);
    expect(place).toHaveBeenCalledTimes(1);
    expect(place).toHaveBeenCalledWith(MINE);
  });

  it('does not drop a carried stack when returning from a hidden tab', () => {
    holdReleaseClock();
    const finger = { pointerType: 'touch' };
    render(<Host picked={MINE} />);
    pointer('pointerdown', space(MINE), 0, finger);
    pointer('pointermove', window, 40, finger);
    expect(screen.getByTestId('dragged-stack')).toBeVisible();

    const hidden = jest.spyOn(document, 'hidden', 'get').mockReturnValue(true);
    fireEvent(document, new Event('visibilitychange'));
    hidden.mockRestore();
    fireEvent(document, new Event('visibilitychange'));
    under = space(LANDING);
    pointer('pointerup', space(MINE), 80, finger);
    fireEvent.click(space(MINE), { detail: 1 });
    expect(presses).toEqual([]);
    expect(onMiss).not.toHaveBeenCalled();

    drag(MINE, LANDING, finger);
    expect(presses).toEqual([LANDING]);
  });

  it.each(['before pickup', 'while dragging'])('cancels on window blur %s', (when) => {
    holdReleaseClock();
    render(<Host picked={MINE} />);
    pointer('pointerdown', space(MINE), 0);
    if (when === 'while dragging') pointer('pointermove', window, 40);
    fireEvent.blur(window);
    expect(screen.queryByTestId('dragged-stack')).toBeNull();

    fireEvent.focus(window);
    pointer('pointermove', window, 70);
    under = space(LANDING);
    pointer('pointerup', window, 80);
    fireEvent.click(space(MINE));
    expect(presses).toEqual([]);
    expect(onMiss).not.toHaveBeenCalled();

    drag(MINE, LANDING);
    expect(presses).toEqual([LANDING]);
  });

  it.each(['before pickup', 'while dragging'])(
    'cancels a touch drag on a second finger %s',
    (when) => {
      holdReleaseClock();
      const finger = { pointerType: 'touch', pointerId: 4 };
      const other = { pointerType: 'touch', pointerId: 5, isPrimary: false };
      render(<Host picked={MINE} />);
      pointer('pointerdown', space(MINE), 0, finger);
      if (when === 'while dragging') pointer('pointermove', window, 40, finger);
      pointer('pointerdown', space(THEIRS), 80, other);
      pointer('pointerup', space(THEIRS), 80, other);
      pointer('pointermove', window, 70, finger);
      under = space(LANDING);
      pointer('pointerup', space(MINE), 80, finger);
      fireEvent.click(space(MINE));
      expect(presses).toEqual([]);
      expect(onMiss).not.toHaveBeenCalled();

      drag(MINE, LANDING, { pointerType: 'touch', pointerId: 6 });
      expect(presses).toEqual([LANDING]);
    }
  );
  it('allows a new click after the 60 ms release guard expires', () => {
    const clock = holdReleaseClock();
    render(<Host picked={MINE} />);
    drag(MINE, MINE);
    clock.mockReturnValue(releasedAt + 59);
    fireEvent.click(space(MINE));
    expect(presses).toEqual([]);
    clock.mockReturnValue(releasedAt + 60);
    fireEvent.click(space(MINE));
    expect(presses).toEqual([MINE]);
  });

  it('leaves the other player’s stacks alone', () => {
    render(<Host />);
    drag(THEIRS, LANDING);
    expect(presses).toEqual([]);
  });

  it('does nothing while a press on a stack means something else', () => {
    render(<Host allowed={false} />);
    drag(MINE, LANDING);
    expect(presses).toEqual([]);
  });

  it('retires a press before the first movement if control is lost and restored', () => {
    const { rerender } = render(<Host />);
    pointer('pointerdown', space(MINE), 0);
    rerender(<Host allowed={false} />);
    rerender(<Host />);
    pointer('pointermove', window, 40);
    under = space(LANDING);
    pointer('pointerup', window, 80);
    expect(presses).toEqual([]);
    expect(onMiss).not.toHaveBeenCalled();

    drag(MINE, LANDING);
    expect(presses).toEqual([MINE, LANDING]);
  });

  it('puts down the carried stack immediately when the player loses control', () => {
    const { rerender } = render(<Host picked={MINE} />);
    pointer('pointerdown', space(MINE), 0);
    pointer('pointermove', window, 40);
    expect(screen.getByTestId('dragged-stack')).toBeInTheDocument();
    rerender(<Host picked={MINE} allowed={false} />);
    expect(screen.queryByTestId('dragged-stack')).toBeNull();
  });

  it.each([
    ['reconnect', <Host picked={MINE} allowed={false} />],
    [
      'a different player',
      <Host picked={MINE} stackDrag={{ player: 2, targets: [LANDING], onMiss }} />,
    ],
  ] as const)('does not complete an old landing across %s', (_, interruption) => {
    const { rerender } = render(<Host picked={MINE} />);
    pointer('pointerdown', space(MINE), 0);
    pointer('pointermove', window, 40);
    rerender(interruption);
    rerender(<Host picked={MINE} />);
    under = space(LANDING);
    pointer('pointerup', window, 80);
    expect(presses).toEqual([]);
    expect(onMiss).not.toHaveBeenCalled();
    drag(MINE, LANDING);
    expect(presses).toEqual([LANDING]);
  });

  it('does not treat the release click of a cancelled drag as a ring placement', () => {
    holdReleaseClock();
    render(<Host picked={MINE} />);
    pointer('pointerdown', space(MINE), 0);
    pointer('pointermove', window, 40);
    fireEvent.keyDown(window, { key: 'Escape' });
    under = space(MINE);
    pointer('pointerup', window, 0);
    fireEvent.click(space(MINE));
    expect(presses).toEqual([]);
  });

  it.each(['mouse', 'touch', 'pen'])(
    'accepts a new %s press on an empty landing immediately after a cancelled drag',
    (pointerType) => {
      const clock = holdReleaseClock();
      const first = { pointerType, pointerId: 4 };
      render(<Host picked={MINE} />);
      pointer('pointerdown', space(MINE), 0, first);
      pointer('pointermove', window, 40, first);
      fireEvent.keyDown(window, { key: 'Escape' });
      pointer('pointerup', space(MINE), 0, first);
      fireEvent.click(space(MINE));
      expect(presses).toEqual([]);

      // Touch identifiers can change between taps. A mouse reuses its ID.
      const next = { pointerType, pointerId: pointerType === 'touch' ? 5 : 4 };
      clock.mockReturnValue(releasedAt + 12);
      pointer('pointerdown', space(LANDING), 80, next);
      clock.mockReturnValue(releasedAt + 48);
      pointer('pointerup', space(LANDING), 80, next);
      fireEvent.click(space(LANDING), { detail: 1 });
      expect(presses).toEqual([LANDING]);
    }
  );

  it('picks a different stack immediately after dropping the first back on its space', () => {
    holdReleaseClock();
    render(<Host picked={MINE} />);
    drag(MINE, MINE);
    pointer('pointerdown', space(MINE_TOO), 0);
    pointer('pointerup', space(MINE_TOO), 0);
    fireEvent.click(space(MINE_TOO), { detail: 1 });
    expect(presses).toEqual([MINE_TOO]);
  });

  it('does not mistake another finger for a fresh primary press', () => {
    holdReleaseClock();
    render(<Host picked={MINE} />);
    drag(MINE, MINE);
    pointer('pointerdown', space(LANDING), 80, { isPrimary: false, pointerId: 2 });
    fireEvent.click(space(MINE));
    expect(presses).toEqual([]);
  });

  it('blocks the release click of each of two quick drags', () => {
    holdReleaseClock();
    render(<Host picked={MINE} />);
    drag(MINE, MINE);
    fireEvent.click(space(MINE));
    drag(MINE, LANDING);
    fireEvent.click(space(LANDING));
    expect(presses).toEqual([LANDING]);
  });

  it('allows a new press on an empty cell after a missed pointer release', () => {
    render(<Host picked={MINE} />);
    pointer('pointerdown', space(MINE), 0);
    pointer('pointermove', window, 40);
    fireEvent.keyDown(window, { key: 'Escape' });
    pointer('pointerdown', space(LANDING), 80);
    pointer('pointerup', window, 80);
    fireEvent.click(space(LANDING));
    expect(presses).toEqual([LANDING]);
  });

  it('blocks the native touch click if control is lost before release', () => {
    holdReleaseClock();
    const touch = { pointerType: 'touch' };
    const { rerender } = render(<Host picked={MINE} />);
    pointer('pointerdown', space(MINE), 0, touch);
    rerender(<Host allowed={false} />);
    rerender(<Host picked={MINE} />);
    pointer('pointerup', window, 0, touch);
    fireEvent.click(space(MINE));
    expect(presses).toEqual([]);
  });

  it('uses new landing targets when the same player remains in control', () => {
    const { rerender } = render(<Host picked={MINE} landings={[]} />);
    pointer('pointerdown', space(MINE), 0);
    pointer('pointermove', window, 40);
    rerender(<Host picked={MINE} />);
    under = space(LANDING);
    pointer('pointerup', window, 80);
    expect(presses).toEqual([LANDING]);
    expect(onMiss).not.toHaveBeenCalled();
  });

  it('still treats a press with a small wobble as a press', () => {
    render(<Host />);
    pointer('pointerdown', space(MINE), 0);
    pointer('pointermove', window, 3);
    pointer('pointerup', window, 3);
    fireEvent.click(space(MINE));
    expect(presses).toEqual([MINE]);
  });

  it('shows the carried stack, and drops it on Escape or when the page scrolls', () => {
    render(<Host picked={MINE} />);
    for (const cancel of [
      () => fireEvent.keyDown(window, { key: 'Escape' }),
      () => pointer('pointercancel', window, 40),
    ]) {
      pointer('pointerdown', space(MINE), 0);
      pointer('pointermove', window, 40);
      expect(screen.getByTestId('dragged-stack')).toBeInTheDocument();
      cancel();
      expect(screen.queryByTestId('dragged-stack')).toBeNull();
      under = space(LANDING);
      pointer('pointerup', window, 80);
    }
    expect(presses).toEqual([]);
  });

  it('lets a finger scroll the page unless it starts on the picked stack', () => {
    const touch = { pointerType: 'touch' };
    render(<Host picked={MINE_TOO} />);
    drag(MINE, LANDING, touch);
    expect(presses).toEqual([]);
    expect(space(MINE_TOO).style.touchAction).toBe('none');
    expect(space(MINE).style.touchAction).toBe('');
    drag(MINE_TOO, LANDING, touch);
    expect(presses).toEqual([LANDING]);
  });

  it('works on a hex board', () => {
    const from = at(1, 1, -2);
    const to = at(2, -1, -1);
    render(<Host board={boardWith([[from, [1]]], 'hex8')} landings={[to]} />);
    drag(from, to);
    expect(presses).toEqual([from, to]);
  });
});

describe('BoardView: landing spaces', () => {
  it.each<[string, BoardState, Position, Position]>([
    ['square', boardWith([[MINE, [1]]]), MINE, LANDING],
    ['hex', boardWith([[at(0, 0, 0), [1]]], 'hex8'), at(0, 0, 0), at(2, -1, -1)],
  ])('fills the landing spaces of the picked stack on a %s board', (_, board, from, to) => {
    render(<Host board={board} picked={from} landings={[to]} />);
    expect(space(to)).toHaveClass('landing-space');
    expect(document.querySelectorAll('.landing-space')).toHaveLength(1);
  });

  it('does not call the places for a new ring landing spaces', () => {
    render(<Host picked={MINE} landings={[]} validTargets={[at(7, 7)]} />);
    expect(space(at(7, 7))).toHaveClass('valid-move-cell');
    expect(document.querySelectorAll('.landing-space')).toHaveLength(0);
  });
});
