/** The board catches up with the game in its own time, and never holds the game up. */
import { act, fireEvent, renderHook } from '@testing-library/react';
import { useBoardPlayback, withShownTotals } from '../../../src/client/hooks/useBoardPlayback';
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

const play = (initial: { game: GameState; over?: boolean; enabled?: boolean }) =>
  renderHook(
    ({ game, over = false, enabled = true }: typeof initial) =>
      useBoardPlayback(game, { over, enabled, localSeats: [1] }),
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

  it('puts the shown totals in the players’ panels', () => {
    const player = { playerNumber: 1, territorySpaces: 2, ringStats: { eliminated: 1, inHand: 5 } };
    const viewModel = { players: [player] } as unknown as Parameters<typeof withShownTotals>[0];
    expect(withShownTotals(viewModel, slid).players[0]).toMatchObject({
      territorySpaces: 0,
      ringStats: { eliminated: 0, inHand: 5 },
    });
  });
});
