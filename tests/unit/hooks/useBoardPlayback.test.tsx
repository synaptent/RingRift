/** The board catches up with the game in its own time, and never holds the game up. */
import { act, fireEvent, renderHook } from '@testing-library/react';
import {
  useBoardPlayback,
  withShownTotals,
  type UseBoardPlaybackOptions,
} from '../../../src/client/hooks/useBoardPlayback';
import { positionToString, type GameState, type Move } from '../../../src/shared/types/game';
import { createTestBoard, createTestGameState, createTestPlayer } from '../../utils/fixtures';

const stack = (x: number, y: number, rings: number[]) => ({
  position: { x, y },
  rings,
  stackHeight: rings.length,
  capHeight: rings.length,
  controllingPlayer: rings[0],
});
const slide = { type: 'move_stack', player: 1, from: { x: 0, y: 0 }, to: { x: 3, y: 0 } } as Move;
const claim = { type: 'choose_territory_option', player: 1, to: { x: 5, y: 5 } } as Move;

const state = (
  moves: Move[],
  stacks: ReturnType<typeof stack>[],
  collapsed: string[] = [],
  out = 0,
  gameStatus: GameState['gameStatus'] = 'active'
): GameState => {
  const board = createTestBoard('square8');
  for (const s of stacks) board.stacks.set(positionToString(s.position), s);
  for (const key of collapsed) board.collapsedSpaces.set(key, 1);
  return createTestGameState({
    id: 'game',
    board,
    gameStatus,
    currentPhase: 'movement',
    currentPlayer: 2,
    moveHistory: moves,
    players: [
      createTestPlayer(1, { eliminatedRings: out, territorySpaces: collapsed.length }),
      createTestPlayer(2, { type: 'ai' }),
    ],
  });
};

const start = state([], [stack(0, 0, [1, 1]), stack(5, 5, [2])]);
const slid = state([slide], [stack(3, 0, [1, 1]), stack(5, 5, [2])]);
const claimed = state([slide, claim], [stack(3, 0, [1, 1])], ['5,5', '5,6'], 1);
const won = { ...claimed, gameStatus: 'completed' as const };

type Props = { game: GameState | null } & Partial<UseBoardPlaybackOptions>;
const play = (initial: Props) =>
  renderHook(
    ({ game, ...options }: Props) =>
      useBoardPlayback(game, { over: false, localSeats: [1], ...options }),
    { initialProps: initial }
  );
const board = document.createElement('div');

describe('useBoardPlayback', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    board.setAttribute('data-testid', 'board-view');
    document.body.append(board);
  });
  afterEach(() => {
    board.remove();
    jest.useRealTimers();
    localStorage.clear();
  });
  /** In small steps, because each part starts once the one before it has rendered. */
  const wait = async (ms: number) => {
    for (let t = 0; t < ms; t += 50) await act(() => jest.advanceTimersByTimeAsync(50));
  };

  it('keeps showing what came before until the stack has arrived', async () => {
    const { result, rerender } = play({ game: start });
    expect(result.current).toMatchObject({ playing: false, shown: start });
    rerender({ game: slid });
    expect(result.current.playing).toBe(true);
    expect(result.current.shown?.board.stacks.has('3,0')).toBe(false);
    expect(result.current.animation).toMatchObject({ from: { x: 0, y: 0 }, rings: [1, 1] });
    await wait(2000);
    expect(result.current).toMatchObject({ playing: false, shown: slid });
    // The trace of the move stays, with nothing left to move.
    expect(result.current.animation).toMatchObject({ settled: true, to: { x: 3, y: 0 } });
  });

  it('shows the position, the claim, then the rings leaving, and counts them last', async () => {
    const { result, rerender } = play({ game: slid });
    rerender({ game: claimed });
    const seen: string[] = [];
    while (result.current.playing) {
      const { shown, claim: area, leaving } = result.current;
      const [player] = shown?.players ?? [];
      seen.push(
        `${area ? 'claim' : leaving ? 'leave' : 'pause'} ${player.territorySpaces}/${player.eliminatedRings}`
      );
      await act(async () => {
        jest.advanceTimersToNextTimer();
      });
    }
    expect(seen).toEqual(['pause 0/0', 'claim 0/0', 'leave 2/0', 'pause 2/1']);
    expect(result.current.shown).toBe(claimed);
  });

  it('finishes at once when the board is pressed', () => {
    const { result, rerender } = play({ game: start });
    rerender({ game: slid });
    fireEvent.pointerDown(document.body);
    expect(result.current.playing).toBe(true);
    fireEvent.pointerDown(board);
    expect(result.current).toMatchObject({ playing: false, shown: slid });
  });

  it('plays the end at half speed, holds the final position, then lets the result show', async () => {
    const { result, rerender } = play({ game: slid });
    rerender({ game: won, over: true });
    expect(result.current.ending).toBe(true);
    while (!result.current.claim) {
      await act(async () => {
        jest.advanceTimersToNextTimer();
      });
    }
    expect(result.current.claim.cellMs).toBe(320);
    while (result.current.shown !== won) {
      await act(async () => {
        jest.advanceTimersToNextTimer();
      });
    }
    await wait(1700);
    expect(result.current.ending).toBe(true);
    await wait(1500);
    expect(result.current.ending).toBe(false);
  });

  it.each(['first result', 'winning animation', 'final pause'])(
    'lets the corrected position be seen after a replaced move during the %s',
    async (stage) => {
      const { result, rerender } = play({ game: slid });
      if (stage !== 'first result') rerender({ game: won, over: true });
      if (stage === 'final pause') {
        fireEvent.pointerDown(board);
        fireEvent.click(board);
        expect(result.current.shown).toBe(won);
      }
      const amended = { ...slide, from: { x: 3, y: 3 } };
      const corrected = state([amended, claim], [stack(3, 0, [1])], ['5,5'], 2, 'completed');
      rerender({ game: corrected, over: true });
      expect(result.current).toMatchObject({ ending: true, shown: corrected });
      expect(result.current.animation).toBeUndefined();
      expect(result.current.claim).toBeUndefined();
      await wait(1700);
      expect(result.current.ending).toBe(true);
      await wait(100);
      expect(result.current.ending).toBe(false);
    }
  );

  it('allows a full press to skip the corrected ending without replaying an acknowledged result', () => {
    const { result, rerender } = play({ game: slid });
    const corrected = state(
      [{ ...slide, to: { x: 0, y: 3 } }],
      [stack(0, 3, [1])],
      [],
      1,
      'completed'
    );
    rerender({ game: corrected, over: true });
    expect(result.current.ending).toBe(true);
    fireEvent.pointerDown(board);
    fireEvent.click(board);
    expect(result.current.ending).toBe(false);
    rerender({ game: won, over: true });
    expect(result.current).toMatchObject({ ending: false, shown: won });
  });

  it('requires a fresh press when the ending changes while the pointer is down', () => {
    const { result, rerender } = play({ game: slid });
    rerender({ game: won, over: true });
    fireEvent.pointerDown(board);
    const corrected = state(
      [{ ...slide, to: { x: 0, y: 3 } }],
      [stack(0, 3, [1])],
      [],
      1,
      'completed'
    );
    rerender({ game: corrected, over: true });
    fireEvent.click(board);
    expect(result.current.ending).toBe(true);
    fireEvent.pointerDown(board);
    rerender({ game: { ...corrected }, over: true });
    fireEvent.click(board);
    expect(result.current.ending).toBe(false);
  });

  it('skips the end with a full press, not with the release of an earlier one', () => {
    const { result, rerender } = play({ game: slid });
    rerender({ game: won, over: true });
    fireEvent.click(board);
    fireEvent.keyUp(board, { key: 'Enter' });
    fireEvent.keyDown(board, { key: 'Shift' });
    fireEvent.keyUp(board, { key: 'Shift' });
    expect(result.current.shown).not.toBe(won);
    fireEvent.keyDown(board, { key: 'Enter' });
    fireEvent.keyUp(board, { key: 'Enter' });
    expect(result.current).toMatchObject({ ending: true, shown: won });
    fireEvent.pointerDown(board);
    fireEvent.click(board);
    expect(result.current.ending).toBe(false);
  });

  describe('a press on something next to the board at the end', () => {
    const page = document.createElement('div');
    beforeEach(() => {
      page.innerHTML = `
        <button><svg></svg></button>
        <label><input type="checkbox" /><span>Save finished games</span></label>
        <a href="#rules">Rules</a>
        <details><summary>More</summary></details>
        <input type="text" />
        <p>Some text</p>`;
      document.body.append(page);
    });
    afterEach(() => page.remove());
    const atTheEnd = () => {
      const { result, rerender } = play({ game: slid });
      rerender({ game: won, over: true });
      return result;
    };
    const press = (selector: string, key?: string) => {
      const target = page.querySelector(selector);
      if (!target) throw new Error('Missing control ' + selector);
      if (key === undefined) {
        fireEvent.pointerDown(target);
        fireEvent.click(target);
      } else {
        fireEvent.keyDown(target, { key });
        fireEvent.keyUp(target, { key });
      }
    };

    it.each([
      'button',
      'svg',
      'input[type="checkbox"]',
      'span',
      'a',
      'summary',
      'input[type="text"]',
    ])('does not skip ahead with a click on %s', (selector) => {
      const result = atTheEnd();
      press(selector);
      expect(result.current.shown).not.toBe(won);
    });

    it.each([
      ['button', 'Enter'],
      ['button', ' '],
      ['input[type="checkbox"]', ' '],
      ['a', 'Enter'],
      ['summary', ' '],
      ['input[type="text"]', 'g'],
    ])('does not skip ahead when %s is worked with the key "%s"', (selector, key) => {
      const result = atTheEnd();
      press(selector, key);
      expect(result.current.shown).not.toBe(won);
    });

    it.each([
      ['p', undefined],
      ['p', 'Enter'],
      ['button', 'Escape'],
      ['input[type="checkbox"]', 'ArrowRight'],
    ])('skips ahead with a press on %s (key %s)', (selector, key) => {
      const result = atTheEnd();
      press(selector, key);
      expect(result.current.shown).toBe(won);
    });

    it('skips ahead with a press on a space, which is a button too', () => {
      const space = document.createElement('button');
      board.append(space);
      const result = atTheEnd();
      fireEvent.pointerDown(space);
      fireEvent.click(space);
      expect(result.current.shown).toBe(won);
      space.remove();
    });
  });

  it('tells a waiting computer when its move has been shown, or when nobody will show it', async () => {
    const { result, rerender, unmount } = play({ game: start });
    const done = jest.fn();
    void result.current.whenShown(1).then(done);
    rerender({ game: slid });
    await wait(300);
    expect(done).not.toHaveBeenCalled();
    await wait(1500);
    expect(done).toHaveBeenCalledTimes(1);
    void result.current.whenShown(2).then(done);
    unmount();
    await Promise.resolve();
    expect(done).toHaveBeenCalledTimes(2);
  });

  it('resolves pending whenShown waiters on undo, switching games, or clearing state', async () => {
    // Undo while move 2 is animating must release callers waiting for move 2.
    const { result, rerender } = play({ game: slid });
    rerender({ game: claimed });
    expect(result.current.playing).toBe(true);
    const onUndo = jest.fn();
    void result.current.whenShown(2).then(onUndo);
    await Promise.resolve();
    expect(onUndo).not.toHaveBeenCalled();

    rerender({ game: slid });
    await Promise.resolve();
    expect(result.current.playing).toBe(false);
    expect(onUndo).toHaveBeenCalledTimes(1);

    // Switching to another game with fewer moves must also release pending waiters.
    rerender({ game: claimed });
    expect(result.current.playing).toBe(true);
    const onNewGame = jest.fn();
    void result.current.whenShown(2).then(onNewGame);
    await Promise.resolve();
    expect(onNewGame).not.toHaveBeenCalled();

    rerender({ game: { ...start, id: 'other-game' } });
    await Promise.resolve();
    expect(result.current.playing).toBe(false);
    expect(onNewGame).toHaveBeenCalledTimes(1);

    // Clearing game state to null must release pending waiters too.
    rerender({ game: { ...slid, id: 'other-game' } });
    expect(result.current.playing).toBe(true);
    const onClear = jest.fn();
    void result.current.whenShown(1).then(onClear);
    rerender({ game: null });
    await Promise.resolve();
    expect(onClear).toHaveBeenCalledTimes(1);
  });

  it('drops everything for an undo, another game or a look back', () => {
    const { result, rerender } = play({ game: slid });
    rerender({ game: claimed });
    rerender({ game: slid });
    expect(result.current).toMatchObject({ playing: false, shown: slid });
    rerender({ game: claimed });
    const other = { ...start, id: 'other' };
    rerender({ game: other });
    expect(result.current).toMatchObject({ playing: false, shown: other });
    rerender({ game: { ...slid, id: 'other' } });
    rerender({ game: { ...slid, id: 'other' }, enabled: false });
    expect(result.current.playing).toBe(false);
  });

  it('gets to the position at once when a player has to answer a question about it', async () => {
    const { result, rerender } = play({ game: slid });
    rerender({ game: claimed, asked: true });
    expect(result.current).toMatchObject({ playing: false, shown: claimed });
    // The slide that led to the question is still seen, and nothing after it.
    const next = play({ game: start });
    next.rerender({ game: { ...claimed, moveHistory: [slide, claim] }, asked: true });
    expect(next.result.current.animation).toMatchObject({ to: { x: 3, y: 0 } });
    await wait(1200);
    expect(next.result.current.playing).toBe(false);
  });

  it('fits everything into the limit once a local player is on the clock', async () => {
    const mine = { ...claimed, currentPlayer: 1 };
    const { result, rerender } = play({ game: slid, turnLimitMs: 600 });
    rerender({ game: mine, turnLimitMs: 600 });
    expect(result.current.playing).toBe(true);
    // Room for the renders between the steps.
    await wait(850);
    expect(result.current).toMatchObject({ playing: false, shown: mine });
    // Somebody else's turn takes its time.
    const other = play({ game: slid, turnLimitMs: 600 });
    other.rerender({ game: claimed, turnLimitMs: 600 });
    await wait(850);
    expect(other.result.current.playing).toBe(true);
  });

  it.each(['touchstart', 'contextmenu', 'dblclick'] as const)(
    'keeps a skipping press from placing rings via %s until a new press',
    (gesture) => {
      const space = document.createElement('button');
      board.replaceChildren(space);
      const place = jest.fn();
      space.addEventListener(gesture, place);
      const { result, rerender } = play({ game: start });
      rerender({ game: slid });
      expect(result.current.playing).toBe(true);
      fireEvent.pointerDown(space);
      expect(result.current.playing).toBe(false);
      // The stack and its legal placement target arrive after the press began.
      space.className = 'valid-move-cell';
      const finish = () => {
        if (gesture === 'touchstart') fireEvent.touchStart(space);
        if (gesture === 'contextmenu') fireEvent.contextMenu(space);
        if (gesture === 'dblclick') {
          fireEvent.click(space, { detail: 2 });
          fireEvent.doubleClick(space, { detail: 2 });
        }
      };
      finish();
      expect(place).not.toHaveBeenCalled();
      fireEvent.pointerDown(space);
      finish();
      expect(place).toHaveBeenCalledTimes(1);
      board.replaceChildren();
    }
  );

  it.each([
    ['a repeat on a paying stack', true, 'ring_elimination', 21, 2, false],
    ['a fresh press on that stack', true, 'ring_elimination', 310, 0, true],
    ['a different paying stack', true, 'ring_elimination', 21, 30, true],
    ['a repeat on an optional area', true, 'territory_region_order', 20, 0, false],
    ['a fresh press on that area', true, 'territory_region_order', 310, 0, true],
    ['a different area', true, 'territory_region_order', 20, 30, true],
    ['a repeat on a jump landing', true, 'capture_direction', 29, 2, false],
    ['a fresh press on that landing', true, 'capture_direction', 310, 0, true],
    ['a different landing', true, 'capture_direction', 29, 30, true],
    ['a hosted jump', false, 'capture_direction', 29, 2, true],
    ['an ordinary tap', true, null, 21, 0, true],
    ['a hosted game', false, 'ring_elimination', 21, 0, true],
  ] as const)('distinguishes %s after a skip', (_, practice, choice, gap, offset, accepts) => {
    const space = document.createElement('button');
    const art = document.createElement('span');
    space.append(art);
    board.replaceChildren(space);
    const choose = jest.fn();
    space.addEventListener('click', choose);
    const { result, rerender } = play({ game: start, practice });
    rerender({ game: slid, practice });
    const press = (type: string, time: number, dx = 0) => {
      const event = new MouseEvent(type, {
        bubbles: true,
        cancelable: true,
        detail: 1,
        clientX: 40 + dx,
        clientY: 70,
      });
      fireEvent(art, Object.defineProperty(event, 'timeStamp', { value: time }));
    };
    press('pointerdown', 10);
    expect(result.current.playing).toBe(false);
    if (choice) space.dataset.boardChoice = choice;
    press('click', 50);
    expect(choose).not.toHaveBeenCalled();
    press('pointerdown', 50 + gap, offset);
    // A slow release should not convert a repeated touch into a choice.
    press('click', 500, offset);
    expect(choose).toHaveBeenCalledTimes(accepts ? 1 : 0);
    fireEvent.keyDown(art, { key: 'Enter' });
    fireEvent.click(art, { detail: 0 });
    expect(choose).toHaveBeenCalledTimes(accepts ? 2 : 1);
    board.replaceChildren();
  });

  it('allows a fresh keyboard press after skipping with a context menu', () => {
    const space = document.createElement('button');
    space.className = 'valid-move-cell';
    board.replaceChildren(space);
    const place = jest.fn();
    space.addEventListener('click', place);
    const { rerender } = play({ game: start });
    rerender({ game: slid });
    fireEvent.pointerDown(space, { button: 2 });
    fireEvent.contextMenu(space);
    fireEvent.keyDown(space, { key: 'Enter' });
    fireEvent.click(space);
    expect(place).toHaveBeenCalledTimes(1);
    board.replaceChildren();
  });

  it('keeps a skip from placing a ring when the player hides move marks', () => {
    const space = document.createElement('button');
    space.className = 'board-space';
    const art = document.createElement('span');
    space.append(art);
    board.replaceChildren(space);
    const place = jest.fn();
    space.addEventListener('click', place);
    const { result, rerender } = play({ game: start });
    rerender({ game: slid });
    fireEvent.pointerDown(art);
    fireEvent.click(art);
    expect(result.current.playing).toBe(false);
    expect(place).not.toHaveBeenCalled();
    fireEvent.pointerDown(art);
    fireEvent.click(art);
    expect(place).toHaveBeenCalledTimes(1);
    board.replaceChildren();
  });

  it('requires a fresh press to pick up a stack for dragging after a skip', () => {
    const space = document.createElement('button');
    board.replaceChildren(space);
    const drag = jest.fn();
    space.addEventListener('pointerdown', drag);
    const { result, rerender } = play({ game: start });
    rerender({ game: slid });
    fireEvent.pointerDown(space);
    expect(result.current.playing).toBe(false);
    expect(drag).not.toHaveBeenCalled();
    fireEvent.pointerDown(space);
    expect(drag).toHaveBeenCalledTimes(1);
    board.replaceChildren();
  });

  it('never plays a move with the press that skipped', () => {
    const target = document.createElement('button');
    target.className = 'valid-move-cell';
    const plain = document.createElement('button');
    plain.dataset.stackPickup = 'true';
    board.append(target, plain);
    const pressed = jest.fn();
    for (const space of [target, plain]) space.addEventListener('click', () => pressed(space));
    const { result, rerender } = play({ game: start });
    rerender({ game: slid });
    fireEvent.pointerDown(target);
    fireEvent.click(target);
    expect(result.current.playing).toBe(false);
    expect(pressed).not.toHaveBeenCalled();
    fireEvent.pointerDown(target);
    fireEvent.click(target);
    expect(pressed).toHaveBeenCalledTimes(1);
    // Picking up a stack with that press is fine.
    rerender({ game: claimed });
    fireEvent.pointerDown(plain);
    fireEvent.click(plain);
    expect(pressed).toHaveBeenLastCalledWith(plain);
    rerender({ game: start });
    rerender({ game: slid });
    expect(fireEvent.keyDown(target, { key: 'Enter' })).toBe(false);
    expect(result.current.playing).toBe(false);
    board.replaceChildren();
  });

  it('shows the real position when the page is hidden or comes back', () => {
    const hide = (hidden: boolean) => {
      jest.spyOn(document, 'hidden', 'get').mockReturnValue(hidden);
      fireEvent(document, new Event('visibilitychange'));
    };
    try {
      const { result, rerender } = play({ game: start });
      rerender({ game: slid });
      hide(true);
      expect(result.current).toMatchObject({ playing: false, shown: slid });
      rerender({ game: claimed });
      expect(result.current.playing).toBe(false);
      hide(false);
      expect(result.current).toMatchObject({ playing: false, shown: claimed });
    } finally {
      jest.restoreAllMocks();
    }
  });

  it('does not play what happened while the connection was lost', () => {
    const { result, rerender } = play({ game: start });
    rerender({ game: start, connected: false });
    rerender({ game: start, connected: true });
    rerender({ game: slid, connected: true });
    expect(result.current).toMatchObject({ playing: false, shown: slid });
    rerender({ game: claimed, connected: true });
    expect(result.current.playing).toBe(true);
    rerender({ game: claimed, connected: false });
    expect(result.current).toMatchObject({ playing: false, shown: claimed });
  });

  it('keeps the normal speed when the game ended without a move', () => {
    const { result, rerender } = play({ game: slid });
    rerender({ game: won, over: true, endedByMove: false });
    expect(result.current.ending).toBe(true);
    act(() => jest.advanceTimersByTime(600));
    expect(result.current.claim?.cellMs).toBe(160);
  });

  it('puts the shown totals in the players’ panels', () => {
    const player = { playerNumber: 1, territorySpaces: 2, ringStats: { eliminated: 1, inHand: 5 } };
    const viewModel = { players: [player] } as unknown as Parameters<typeof withShownTotals>[0];
    expect(withShownTotals(viewModel, slid).players[0]).toMatchObject({
      territorySpaces: 0,
      ringStats: { eliminated: 0, inHand: 5 },
    });
  });
});
