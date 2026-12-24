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
    render(<Host picked={MINE} />);
    drag(MINE, MINE);
    fireEvent.click(space(MINE));
    drag(MINE, null);
    expect(presses).toEqual([]);
    expect(onMiss).not.toHaveBeenCalled();
    expect(screen.queryByTestId('dragged-stack')).toBeNull();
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
