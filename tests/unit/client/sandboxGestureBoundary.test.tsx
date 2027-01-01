import { act, fireEvent, render, screen } from '@testing-library/react';
import { toBoardViewModel } from '../../../src/client/adapters/gameViewModels';
import type { MoveAnimationData } from '../../../src/client/components/BoardView';
import { SandboxBoardSection } from '../../../src/client/components/sandbox/SandboxBoardSection';
import { addMarker, addStack, createTestBoard } from '../../utils/fixtures';

describe.each(['square8', 'hex8'] as const)('%s gestures across sandbox changes', (shape) => {
  const from = shape === 'square8' ? { x: 1, y: 1 } : { x: -1, y: 0, z: 1 };
  const to = shape === 'square8' ? { x: 3, y: 1 } : { x: 1, y: 0, z: -1 };

  function table() {
    const click = jest.fn();
    const confirm = jest.fn();
    const menu = jest.fn();
    const miss = jest.fn();
    const done = jest.fn();
    const slide = { id: 'same-path', type: 'move' as const, from, to, playerNumber: 1 };
    const original = {};
    function panel(
      session: object,
      mode: 'live' | 'history' | 'replay' = 'live',
      arriving?: MoveAnimationData,
      player = 1
    ) {
      // Undo can replace the engine without changing the game ID, seat or stack.
      const board = createTestBoard(shape);
      if (arriving?.asMarker) addMarker(board, to, arriving.playerNumber);
      else addStack(board, arriving ? to : from, arriving?.playerNumber ?? 1);
      return (
        <SandboxBoardSection
          liveSession={session}
          boardState={board}
          boardViewModel={toBoardViewModel(board)}
          selectedPosition={arriving ? undefined : from}
          validTargets={[to]}
          stackDrag={{ player, targets: [to], onMiss: miss }}
          isInReplayMode={mode !== 'live'}
          isViewingHistory={mode === 'history'}
          pendingAnimation={arriving ?? null}
          replayAnimation={arriving ?? null}
          chainCapturePath={undefined}
          shakingCellKey={null}
          overlays={{
            showMovementGrid: false,
            showLineOverlays: false,
            showTerritoryOverlays: false,
          }}
          onCellClick={click}
          onCellDoubleClick={confirm}
          onCellContextMenu={menu}
          onAnimationComplete={done}
          onReplayAnimationComplete={done}
          onShowBoardControls={jest.fn()}
        />
      );
    }
    const { container, rerender } = render(panel(original));
    function space(p: typeof from) {
      const button = container.querySelector<HTMLButtonElement>(
        `button[data-x="${p.x}"][data-y="${p.y}"]`
      );
      if (!button) throw new Error('Missing test cell');
      return button;
    }
    const down = () => fireEvent.touchStart(space(from), { touches: [{ identifier: 1 }] });
    const up = () => fireEvent.touchEnd(space(from));
    const pointer = (type: string, clientX: number, cell = space(from)) => {
      const event = new MouseEvent(type, { bubbles: true, button: 0, clientX });
      Object.assign(event, { pointerId: 1, isPrimary: true, pointerType: 'mouse' });
      fireEvent(cell, event);
    };
    const show = (session: object, mode?: 'history' | 'replay', player = 1) =>
      rerender(panel(session, mode, undefined, player));
    const animate = (session: object, replay: boolean, changes: Partial<MoveAnimationData>) =>
      rerender(panel(session, replay ? 'replay' : 'live', { ...slide, ...changes }));
    return { animate, done, click, confirm, menu, miss, original, down, up, pointer, show, space };
  }

  const hitTest = document.elementFromPoint;
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    document.elementFromPoint = hitTest;
    jest.useRealTimers();
  });

  it.each(['live', 'replacement', 'replay', 'after history', 'other player', 'marker'] as const)(
    'limits immediate arrival of a matching drop to its original game (%s)',
    (change) => {
      const { click, original, space, pointer, animate, done, show } = table();
      document.elementFromPoint = () => space(to);
      pointer('pointerdown', 0);
      pointer('pointermove', 50);
      pointer('pointerup', 80);
      expect(click).toHaveBeenCalledWith(to);
      if (change === 'after history') show(original, 'history');
      if (change === 'live') show(original);
      animate(change === 'replacement' ? {} : original, change === 'replay', {
        playerNumber: change === 'other player' ? 2 : 1,
        asMarker: change === 'marker',
      });
      expect(!!screen.queryByTestId('moving-stack')).toBe(change !== 'live');
      expect(done).toHaveBeenCalledTimes(change === 'live' ? 1 : 0);
      act(() => {
        jest.advanceTimersByTime(1200);
      });
      expect(done).toHaveBeenCalledTimes(1);
      expect(screen.queryByTestId('moving-stack')).toBeNull();
      if (change !== 'marker') expect(screen.queryByTestId('last-move-trace')).not.toBeNull();
    }
  );

  it('retires an unfinished hold when a new game replaces the live one', () => {
    const { down, up, show, menu } = table();
    const next = {};
    down();
    show(next);
    act(() => {
      jest.advanceTimersByTime(600);
    });
    up();
    expect(menu).not.toHaveBeenCalled();

    down();
    show(next);
    act(() => {
      jest.advanceTimersByTime(600);
    });
    up();
    expect(menu).toHaveBeenCalledWith(from);
  });

  it('ignores the native menu left by a touch on the previous game', () => {
    const { down, show, up, menu, space } = table();
    down();
    show({});
    const event = new MouseEvent('contextmenu', { bubbles: true, cancelable: true });
    Object.defineProperty(event, 'pointerType', { value: 'touch' });
    fireEvent(space(from), event);
    up();
    expect(menu).not.toHaveBeenCalled();
    fireEvent.contextMenu(space(from), { button: 2 });
    expect(menu).toHaveBeenCalledTimes(1);
  });

  it('never joins the last tap in one game to the first in another', () => {
    const { down, up, show, confirm } = table();
    down();
    up();
    show({});
    down();
    up();
    expect(confirm).not.toHaveBeenCalled();
    down();
    up();
    expect(confirm).toHaveBeenCalledTimes(1);
  });

  it.each(['replacement', 'history', 'replay', 'turn change'] as const)(
    'ignores a press on an empty cell across %s',
    (change) => {
      const { click, confirm, original, show, space, pointer } = table();
      if (change === 'history' || change === 'replay') show(original, change);
      const button = space(to);
      const press = (type: string) => pointer(type, 0, button);
      press('pointerdown');
      show(change === 'replacement' ? {} : original, undefined, change === 'turn change' ? 2 : 1);
      expect(space(to)).toBe(button);
      press('pointerup');
      fireEvent.click(button, { detail: 1 });
      expect(click).not.toHaveBeenCalled();
      act(() => {
        jest.advanceTimersByTime(300);
      });
      fireEvent.click(button, { detail: 2 });
      fireEvent.doubleClick(button, { detail: 2 });
      expect(click).not.toHaveBeenCalled();
      expect(confirm).not.toHaveBeenCalled();

      press('pointerdown');
      press('pointerup');
      fireEvent.click(button, { detail: 1 });
      expect(click).toHaveBeenCalledTimes(1);
      expect(click).toHaveBeenCalledWith(to);
    }
  );

  it.each(['replacement', 'history', 'replay'] as const)(
    'does not carry a drag through %s',
    (change) => {
      const { click, miss, original, show, space, pointer } = table();
      document.elementFromPoint = () => space(to);
      pointer('pointerdown', 0);
      pointer('pointermove', 50);
      expect(screen.queryByTestId('dragged-stack')).not.toBeNull();
      const next = change === 'replacement' ? {} : original;
      if (change !== 'replacement') show(original, change);
      show(next);
      pointer('pointerup', 80);
      fireEvent.click(space(from), { detail: 1 });
      expect(click).not.toHaveBeenCalled();
      expect(miss).not.toHaveBeenCalled();

      pointer('pointerdown', 0);
      pointer('pointermove', 50);
      show(next);
      pointer('pointerup', 80);
      expect(click).toHaveBeenCalledTimes(1);
      expect(click).toHaveBeenCalledWith(to);
    }
  );
});
