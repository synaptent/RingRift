import { expect, test, type Page } from '@playwright/test';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { addMarker, addStack, createTestGameState } from '../utils/fixtures';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.describe.configure({ retries: 0 });
test.use({ hasTouch: true, viewport: { width: 375, height: 667 } });

async function openPosition(page: Page, state: ReturnType<typeof createTestGameState>) {
  const saved = {
    id: 'guided-position',
    name: 'Practice a scoring move',
    createdAt: new Date().toISOString(),
    description: 'Play a move to score points.',
    boardType: state.boardType,
    playerCount: 2,
    source: 'custom',
    category: 'movement',
    tags: [],
    state: serializeGameState(state),
  };
  const preset = state.boardType === 'hex8' ? 'learn-basics-hex8' : 'learn-basics';
  await goToSandbox(page, `/sandbox?preset=${preset}`);
  await page.evaluate(
    ([key, value]) => localStorage.setItem(key, value),
    [CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify([saved])]
  );
  await openGameTools(page);
  await page.getByRole('button', { name: 'Load a position' }).tap();
  await page.getByRole('button', { name: /My Scenarios/ }).tap();
}

async function rotateFromHint(page: Page, areaOffer = false) {
  const board = page.getByTestId('board-view');
  const guide = page.getByTestId('turn-guide');
  const help = page.getByTestId('turn-guide-help');
  const scrollToHelp = () =>
    help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));

  // The stacks stay pinned beside the hint. Tapping Close should bring
  // back what to do with them, including the choice to leave the area.
  await page.setViewportSize({ width: 568, height: 320 });
  await scrollToHelp();
  await help.tap();
  const close = page.getByRole('dialog').getByRole('button', { name: 'Close' });
  await close.tap();
  await expect(close).toBeHidden();
  await expect(guide.getByRole('heading')).toBeInViewport({ ratio: 1 });
  if (areaOffer) {
    await expect(guide.getByRole('button', { name: 'Leave it for now' })).toBeInViewport({
      ratio: 1,
    });
  }
  await expect(board).toBeInViewport({ ratio: 1 });

  await page.setViewportSize({ width: 667, height: 375 });
  await scrollToHelp();
  await expect(board).toBeInViewport({ ratio: 1 });
  const width = await board.evaluate((el) => el.getBoundingClientRect().width);
  await page.setViewportSize({ width: 375, height: 667 });
  // Wait for the new width before checking visibility, while nothing has tapped the board.
  await expect
    .poll(() => board.evaluate((el) => el.getBoundingClientRect().width))
    .toBeGreaterThan(width);
  await expect(board).toBeInViewport({ ratio: 1 });
}

for (const [boardType, goal] of [
  ['square8', 'line'],
  ['hex8', 'line'],
  ['square8', 'territory'],
  ['hex8', 'territory'],
] as const) {
  test(`${boardType}: turning upright and closing ${goal} help bring marked choices back into view`, async ({
    page,
  }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const square = boardType === 'square8';
    const point = (x: number, y: number) => (square ? { x, y } : { x, y, z: -x - y });
    const state = createTestGameState({
      boardType,
      currentPhase: 'movement',
      currentPlayer: 1,
      rulesOptions: rulesForNewGame(boardType, 2),
      turnPoints: { points: [0, 0], ringsAtTurnStart: 0 },
      totalRingsInPlay: 48,
    });
    // Moving leaves the marker that completes a line or seals a corner.
    const line = goal === 'line';
    if (line) await page.setViewportSize({ width: 320, height: 480 });
    const lineStart = square ? point(4, 1) : point(1, -1);
    const cornerStart = square ? point(6, 0) : point(4, -3);
    const from = line ? lineStart : cornerStart;
    const to = point(from.x, from.y + 2);
    if (line) {
      for (let i = 1; i <= 3; i++) addMarker(state.board, point(from.x - i, from.y), 1);
    } else if (square) {
      addMarker(state.board, point(7, 1), 1);
    } else {
      addMarker(state.board, point(3, -4), 1);
      addMarker(state.board, point(3, -3), 1);
    }
    addStack(state.board, from, 1, 2);
    addStack(state.board, square ? point(3, 7) : point(-2, 4), 1, 3);
    addStack(state.board, square ? point(0, 0) : point(-3, 0), 2, 2);
    state.players[0].ringsInHand = 19;
    state.players[1].ringsInHand = 22;

    await openPosition(page, state);
    await page.getByRole('button', { name: 'Load', exact: true }).tap();
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    const cell = ({ x, y }: { x: number; y: number }) =>
      board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    await expect(cell(from)).toHaveAccessibleName(/Stack height 2/);
    await cell(from).tap();
    await expect(cell(to)).toHaveClass(/valid-move-cell/);
    await cell(to).tap();
    const choices = board.getByRole('button', {
      name: line ? /Remove 1 ring from this stack/ : /Territory region option/,
    });
    await expect(choices).toHaveCount(line ? 2 : 1);

    if (line) {
      // Inspect before rotating or tapping a stack can scroll the prompt into view.
      const heading = page
        .getByTestId('turn-guide')
        .getByRole('heading', { name: 'Pay for your line' });
      await expect(heading).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 0.99 });
    }

    await rotateFromHint(page, !line);
    await expect(choices).toHaveCount(line ? 2 : 1);
    const help = page.getByTestId('turn-guide-help');
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(board).not.toBeInViewport({ ratio: 1 });
    await help.tap();
    const close = page.getByRole('dialog').getByRole('button', { name: 'Close' });
    await close.tap();
    await expect(close).toBeHidden();
    // Inspect the board before a locator tap can scroll it into view.
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(choices).toHaveCount(line ? 2 : 1);
    if (!line) {
      await choices.tap();
      await expect(
        board.getByRole('button', { name: /Remove 2 rings from this stack/ })
      ).toBeVisible();
      await expect(
        board.getByRole('button', { name: /Remove 3 rings from this stack/ })
      ).toBeVisible();
      await rotateFromHint(page);
    }
  });
}

async function computerWins(page: Page) {
  // The marker landing from multiplierScoring.test.ts, with the computer to move.
  // Supply the move, not the score or result: the sandbox must finish the turn.
  const state = createTestGameState({
    currentPhase: 'movement',
    currentPlayer: 2,
    rulesOptions: rulesForNewGame('square8', 2),
    turnPoints: { points: [32, 47], ringsAtTurnStart: 0 },
    totalRingsInPlay: 48,
  });
  const from = { x: 0, y: 0 };
  const to = { x: 0, y: 3 };
  addStack(state.board, from, 2, 3);
  addStack(state.board, { x: 7, y: 7 }, 2);
  addStack(state.board, { x: 4, y: 7 }, 1, 2);
  addMarker(state.board, to, 2);
  state.players[0].ringsInHand = 22;
  state.players[1].ringsInHand = 20;
  await openPosition(page, state);
  await page.route('**/sandbox/ai/move', (route) =>
    route.fulfill({ json: { move: { type: 'move_stack', player: 2, from, to } } })
  );
  const [request] = await Promise.all([
    page.waitForRequest('**/sandbox/ai/move'),
    page.getByRole('button', { name: 'Load', exact: true }).tap(),
  ]);
  expect(request.postDataJSON().state).toMatchObject({
    currentPlayer: 2,
    turnPoints: { points: [32, 47] },
  });
}

// Play again appears over the board on a sideways phone, and over the guide on an upright one.
// The skipping tap replaces the guide text it lands on, but not a board cell.
for (const [place, width, height] of [
  ['board', 667, 375],
  ['guide text', 375, 667],
] as const) {
  test(`tapping through the last move on the ${place} does not start another game`, async ({
    page,
  }) => {
    await computerWins(page);
    await page.setViewportSize({ width, height });
    const result = page.getByTestId('victory-modal');
    const again = result.getByRole('button', { name: 'Play again' });
    const text = page.getByText('The result follows.');
    const words = place === 'guide text' ? await text.boundingBox() : null;
    await expect(again).toBeInViewport({ ratio: 1 });
    const box = await again.boundingBox();
    if (!box) throw new Error('Play again has no place on the screen');
    const top = Math.max(box.y, words?.y ?? 0);
    const bottom = Math.min(box.y + box.height, words ? words.y + words.height : Infinity);
    expect(bottom - top).toBeGreaterThan(4);
    const spot = { x: box.x + box.width / 2, y: (top + bottom) / 2 };

    // The same ending again, this time with a finger on the spot where the button appears.
    // Only taps that follow each other within 300 ms count as one, so a slow run tries again.
    let pause = Infinity;
    for (let round = 0; round < 4 && pause >= 300; round++) {
      await computerWins(page);
      await page.setViewportSize({ width, height });
      await page.evaluate(() => {
        const taps: number[] = [];
        Object.assign(window, { taps });
        document.addEventListener('pointerdown', (event) => taps.push(event.timeStamp), true);
      });
      await expect(async () => {
        await page.touchscreen.tap(spot.x, spot.y);
        await expect(result).toBeVisible({ timeout: 100 });
      }).toPass({ intervals: [0] });
      await page.touchscreen.tap(spot.x, spot.y);
      pause = await page.evaluate(() => {
        const [before, last] = (window as unknown as { taps: number[] }).taps.slice(-2);
        return last - before;
      });
    }
    expect(pause).toBeLessThan(300);
    await page.waitForTimeout(400);
    await expect(result.getByRole('heading', { name: 'You lost' })).toBeVisible();
    await again.tap();
    await expect(result).toBeHidden();
  });
}

test('a guest can see how the computer passed 48 points and start over', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await computerWins(page);
  const result = page.getByTestId('victory-modal');
  const explanation =
    'The computer scored 49 points. The first to 48 wins. Winning turn: 1 ring out × 2 stacks = 2 points.';
  await expect(result.getByRole('heading', { name: 'You lost' })).toBeVisible();
  await expect(result.getByText(explanation)).toBeInViewport({ ratio: 1 });
  await info.attach('points-loss-phone', {
    body: await page.screenshot({ animations: 'disabled' }),
    contentType: 'image/png',
  });
  // Opening the tools leaves Look back behind the dialog. At larger text sizes
  // its playback buttons used to widen the entire page, hiding the territory score.
  const scores = result.getByRole('table', { name: 'Final scores' });
  await expect(scores).toBeVisible();
  for (const [height, size] of [
    [430, 150],
    [480, 200],
  ] as const) {
    await page.setViewportSize({ width: 320, height });
    await page.evaluate((zoom) => {
      document.documentElement.style.fontSize = zoom + '%';
    }, size);
    await expect
      .poll(() =>
        scores.evaluate((table) => {
          const panel = table.parentElement;
          if (!panel) return null;
          return [
            document.documentElement.scrollWidth - document.documentElement.clientWidth,
            panel.scrollWidth - panel.clientWidth,
          ];
        })
      )
      .toEqual([0, 0]);
  }
  // The fixed actions used to cover even the first sentence. Check the end
  // of the score before tapping or scrolling the explanation into view.
  const expectScore = async () => {
    await expect(result.getByRole('button', { name: 'Play again' })).toBeInViewport({ ratio: 1 });
    await expect
      .poll(() =>
        result.getByText(explanation).evaluate((text) => {
          const node = text.firstChild;
          if (!(node instanceof Text)) return false;
          const range = document.createRange();
          range.setStart(node, 0);
          range.setEnd(node, 'The computer scored 49 points.'.length);
          const lines = Array.from(range.getClientRects());
          return (
            lines.length > 0 &&
            lines.every((rect) =>
              text.contains(
                document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2)
              )
            )
          );
        })
      )
      .toBe(true);
  };
  await expectScore();
  // Check before a tap scrolls either half of the dialog into view.
  await page.setViewportSize({ width: 640, height: 320 });
  await expectScore();
  await expect(result.getByRole('button', { name: 'Review game' })).toBeInViewport({ ratio: 1 });
  // At standard text size the replay board and the whole last step fit together.
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '100%';
  });
  await page.setViewportSize({ width: 568, height: 320 });
  await result.getByRole('button', { name: 'Review game' }).tap();
  const review = page.getByRole('dialog', { name: 'Game review', exact: true });
  const forward = review.getByRole('button', { name: 'Step forward', exact: true });
  // The landing, no line and no territory are separate recorded actions.
  for (let i = 0; i < 3; i++) await forward.tap();
  const step = review.getByTestId('review-step');
  await expect(step).toContainText(explanation);
  await expect(step).toBeInViewport({ ratio: 1 });
  await expect(review.getByTestId('board-view')).toBeInViewport({ ratio: 1 });
  // At double text the board still fits. The explanation needs a scroll.
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });
  await review.getByRole('button', { name: 'Jump to start' }).tap();
  for (let i = 0; i < 3; i++) await forward.tap();
  await expect(review.getByTestId('board-view')).toBeInViewport({ ratio: 1 });
  await expect(step).toBeInViewport();
  await expect(step).toContainText(explanation);

  // With large text, tapping Play can require scrolling the whole board away.
  await page.setViewportSize({ width: 320, height: 480 });
  await review.getByRole('button', { name: 'Jump to start' }).tap();
  await expect(step).toContainText('before the first move');
  // A second tap at the same spot should still pause after Play reveals the board.
  await review.getByRole('button', { name: '0.5x', exact: true }).tap();
  const play = review.getByRole('button', { name: 'Play', exact: true });
  const center = await play.evaluate((button) => {
    button.scrollIntoView({ block: 'center', behavior: 'instant' });
    const { x, y, width, height } = button.getBoundingClientRect();
    return { x: x + width / 2, y: y + height / 2 };
  });
  await page.touchscreen.tap(center.x, center.y);
  await expect(review.getByRole('button', { name: 'Pause', exact: true })).toBeVisible();
  await page.touchscreen.tap(center.x, center.y);
  await expect(play).toBeVisible();
  await expect(step).toContainText('before the first move');
  await review.getByRole('button', { name: '5x', exact: true }).tap();
  await review.getByRole('button', { name: 'Play', exact: true }).tap();
  await expect(step).toContainText(explanation);
  await expect(review.getByTestId('board-view')).toBeInViewport({ ratio: 1 });
  await review.getByRole('button', { name: 'Back to result' }).tap();
  await page.setViewportSize({ width: 320, height: 480 });
  await result.getByRole('button', { name: 'See the board' }).tap();
  const guide = page.getByTestId('turn-guide');
  await expect(guide).toContainText(explanation);

  // With the toolbar scrolled away, even the longer scoring explanation
  // should leave both choices beside the board at double text size.
  const finalBoard = page.getByTestId('board-view');
  const again = guide.getByRole('button', { name: 'Play again' });
  for (const height of [320, 300]) {
    await page.setViewportSize({ width: 568, height });
    await finalBoard.evaluate((el) => {
      window.scrollTo({ top: 0, behavior: 'instant' });
      window.scrollBy({ top: Math.floor(el.getBoundingClientRect().top), behavior: 'instant' });
    });
    await expect(finalBoard).toBeInViewport({ ratio: 1 });
    await expect(guide.getByRole('heading')).toBeInViewport({ ratio: 1 });
    await expect(guide.getByText(explanation)).toBeInViewport({ ratio: 1 });
    await expect(guide.getByRole('button', { name: 'See the result' })).toBeInViewport({
      ratio: 1,
    });
    await expect(again).toBeInViewport({ ratio: 1 });
  }
  await page.setViewportSize({ width: 320, height: 480 });
  await again.tap();
  await expect(guide).toContainText('Your turn: place a ring');
  await expect(guide).not.toContainText('Winning turn');
  await expect(page.getByTestId('player-panel-2')).toContainText('0 of 48');
  expect(errors).toEqual([]);
});

for (const boardType of ['square8', 'hex8'] as const) {
  test(`${boardType}: the last gain leaves the placement choice clear after a jump`, async ({
    page,
  }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const state = createTestGameState({
      boardType,
      currentPlayer: 1,
      currentPhase: 'movement',
      rulesOptions: rulesForNewGame(boardType, 2),
      turnPoints: { points: [0, 0], ringsAtTurnStart: 0 },
      totalRingsInPlay: 48,
    });
    const point = (x: number, y: number) =>
      boardType === 'square8' ? { x: x + 3, y: y + 3 } : { x, y, z: -x - y };
    const start = point(0, -3);
    const marker = point(0, 0);
    const from = point(-2, 0);
    addStack(state.board, start, 1, 2);
    addMarker(state.board, marker, 1);
    addStack(state.board, from, 2, 1);
    state.players[0].ringsInHand = 22;
    state.players[1].ringsInHand = 23;
    await openPosition(page, state);
    // Landing on our marker earns a point. The reply takes our only stack,
    // so we can now choose between placing and sliding the marker we left.
    await page.route('**/sandbox/ai/move', (route) => {
      const phase = route.request().postDataJSON().state.currentPhase;
      const move =
        phase === 'ring_placement'
          ? { type: 'skip_placement', player: 2, to: from }
          : { type: 'overtaking_capture', player: 2, from, captureTarget: marker, to: point(1, 0) };
      return route.fulfill({ json: { move } });
    });
    await page.getByRole('button', { name: 'Load', exact: true }).tap();
    const board = page.getByTestId('board-view');
    const cell = ({ x, y }: { x: number; y: number }) =>
      board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    // The old game stays playable while the opponent is checked. A tap there
    // would go to that game and cancel the load.
    await expect(cell(start)).toHaveAccessibleName(/Stack height 2, cap 2, player 1/);
    await cell(start).tap();
    await expect(cell(marker)).toHaveClass(/valid-move-cell/);
    await cell(marker).tap();
    const guide = page.getByTestId('turn-guide');
    await guide.getByRole('button', { name: "Don't jump" }).tap();
    const skip = guide.getByRole('button', { name: 'Skip placing', exact: true });
    await expect(skip).toBeVisible();
    await page.setViewportSize({ width: 320, height: 480 });
    await page.evaluate(() => document.fonts.ready.then(() => undefined));
    for (const size of ['100%', '200%']) {
      await page.evaluate((value) => {
        document.documentElement.style.fontSize = value;
      }, size);
      await expect(guide.getByText('+1 pt', { exact: true })).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(skip).toBeInViewport({ ratio: 1 });
      const heading = await guide.getByRole('heading').boundingBox();
      const button = await skip.boundingBox();
      if (!heading || !button) throw new Error('Missing placement instruction or skip button');
      expect(heading.y + heading.height).toBeLessThanOrEqual(button.y);
    }
    await skip.tap();
    await expect(guide.getByRole('heading')).toHaveText(/slide a marker/);
  });
}
