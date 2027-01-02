import { test, expect, type Page } from '@playwright/test';
import {
  goToSandbox,
  openGameTools,
  assertNoErrors,
  startAgainstLevel2,
  startSharedDeviceGame,
} from './helpers/test-utils';

/**
 * E2E Test Suite: Sandbox Touch-First Flows (Mobile)
 * ============================================================================
 *
 * Exercises the /sandbox local sandbox host using tap-first interactions:
 * - Starts from the sandbox setup view.
 * - Launches a local sandbox game (fallback when backend /games creation fails).
 * - Uses tap-only interactions to:
 *   - Place a ring during ring_placement.
 *   - Complete a simple movement/capture step by tapping a highlighted target.
 *
 * The test is intended to run under a mobile Playwright project, e.g.:
 *   npm run test:e2e -- --project="Mobile Chrome" sandbox.touch.e2e.spec.ts
 */

test.describe('Sandbox touch-first flows (mobile)', () => {
  test.setTimeout(120_000);

  test('keeps Start in reach when phone setup has layout containment', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 568 });
    await goToSandbox(page);
    // Older browsers apply layout containment to inline-size query containers.
    await page.addStyleTag({ content: 'fieldset [class~="@container"] { contain: layout; }' });
    const start = page.getByRole('button', { name: 'Start game', exact: true });
    await expect(start).toBeInViewport({ ratio: 1 });
    await page.evaluate(() => window.scrollTo({ top: 200, behavior: 'instant' }));
    await expect(start).toBeInViewport({ ratio: 1 });
  });

  test('keeps the start button and game summary readable at double text size', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 568 });
    await goToSandbox(page);
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const start = page.getByRole('button', { name: 'Start game', exact: true });
    const summary = page.getByText(/^Small square, .*level /);
    await start.scrollIntoViewIfNeeded();
    await start.evaluate((button) =>
      button.scrollIntoView({ block: 'center', behavior: 'instant' })
    );
    await expect(start).toBeInViewport({ ratio: 1 });
    await expect(summary).toBeInViewport({ ratio: 1 });
    expect(await summary.evaluate((text) => text.scrollWidth <= text.clientWidth)).toBe(true);
  });

  test('tap to place and move in a local game', async ({ page }) => {
    // Navigate to sandbox pre-game setup (unauthenticated guest).
    await goToSandbox(page);

    // Launch Game: for unauthenticated runs this typically fails backend
    // /games creation and falls back to local ClientSandboxEngine on /sandbox.
    await startSharedDeviceGame(page);

    // We expect to remain on /sandbox with a local board; tolerate environments
    // where routing may briefly change but ensure the sandbox layout is present.
    await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('turn-guide')).toBeVisible({ timeout: 10_000 });

    // Tap a central cell to attempt a placement (ring_placement phase).
    const boardView = page.getByTestId('board-view');
    const sourceCell = boardView.locator('button[data-x="3"][data-y="3"]');
    await sourceCell.click();
    await expect(sourceCell).toHaveAttribute('aria-pressed', 'true');

    // After placement, valid movement targets should be highlighted on the board.
    const validTargetSelector = '[data-testid="board-view"] .valid-move-cell';
    await page.waitForSelector(validTargetSelector, {
      state: 'visible',
      timeout: 25_000,
    });

    // Tap one highlighted target to complete a simple move or capture segment.
    const targetCell = page.locator(validTargetSelector).first();
    await targetCell.click();

    // There should be no visible error banners after the interaction.
    await assertNoErrors(page);

    // Verify that at least one stack is on the board, and that the space it left now
    // holds a marker: a ring was placed and a follow-up move completed.
    await expect(
      boardView.getByRole('button', { name: /Stack height [1-9][0-9]*, cap [1-9]/ }).first()
    ).toBeVisible({ timeout: 15_000 });
    await expect(sourceCell).toHaveAccessibleName(/marker/i);

    // The page should now tell the other player what to do.
    await expect(page.getByTestId('turn-guide')).toContainText('Player 2');
  });

  test('both players can read the complete score with enlarged text', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 568 });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });

    for (const seat of [1, 2]) {
      const panel = page.getByTestId(`player-panel-${seat}`);
      await expect(panel).toContainText('Territory');
      // Check the card itself. A total can cross its edge and still be on screen.
      await expect.poll(() => panel.evaluate((el) => el.scrollWidth - el.clientWidth)).toBe(0);
    }
  });
});

test.describe('First turn on a landscape phone', () => {
  test.use({ hasTouch: true, viewport: { width: 568, height: 320 } });

  test('can read and decline the last-stack warning after rotating the phone', async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 667 });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) =>
      board.locator(`button[data-x="${x}"][data-y="${y}"]`).first();
    // Player one leaves a marker. Landing on it would remove player two's only ring on the board.
    const marker = cell(3, 3);
    await marker.tap();
    await expect(cell(4, 3)).toHaveClass(/valid-move-cell/);
    await cell(4, 3).tap();
    await expect(page.getByTestId('turn-guide')).toContainText('Player 2');
    await expect(cell(0, 0)).toHaveClass(/valid-move-cell/);
    await cell(0, 0).tap();
    await expect(cell(0, 0)).toHaveAttribute('aria-pressed', 'true');
    await expect(marker).toHaveClass(/valid-move-cell/);
    await marker.tap();
    const warning = page.getByRole('alertdialog', { name: 'This costs you your last stack' });
    const safe = warning.getByRole('button', { name: 'Choose another move' });
    const commit = warning.getByRole('button', { name: 'Move anyway' });
    await expect(safe).toBeFocused();
    await page.setViewportSize({ width: 568, height: 320 });
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    await expect(warning).toBeInViewport({ ratio: 1 });
    await expect(safe).toBeInViewport({ ratio: 1 });
    await expect(commit).toBeInViewport({ ratio: 1 });
    await page.keyboard.press('Shift+Tab');
    await page.keyboard.press('End');
    const reason = warning.getByRole('region');
    await expect(reason).toBeFocused();
    await expect(reason.getByText('You would have no rings on the board.')).toBeInViewport({
      ratio: 1,
    });
    await safe.tap();
    await expect(warning).toHaveCount(0);
    await expect(marker).toHaveClass(/valid-move-cell/);
  });

  test('Chart keeps the first ring choices and clock in view after Undo', async ({ page }) => {
    await page.addInitScript(() => localStorage.setItem('ringrift:look', 'chart'));
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await expect(page.locator('html')).toHaveAttribute('data-look', 'chart');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });

    const board = page.getByTestId('board-view');
    await board.locator('button[data-x="3"][data-y="3"]').tap();
    const counts = page.getByRole('group', { name: 'Rings to place' });
    // A locator tap on the count would scroll the active clock off the screen.
    await expect(counts).toBeInViewport({ ratio: 1 });
    const two = counts.getByRole('button', { name: '2', exact: true });
    await two.tap();
    await expect(two).toHaveAttribute('aria-pressed', 'true');
    await board.locator('.valid-move-cell').first().tap();
    await expect(page.getByTestId('turn-guide')).toContainText('Player 2');
    await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });

    await page.getByRole('button', { name: 'Undo', exact: true }).tap();
    await expect(two).toHaveAttribute('aria-pressed', 'true');
    await expect(counts).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
  });

  test('shows both ways to start the next turn before anyone scrolls', async ({ page }) => {
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    await cell(3, 3).tap();
    await cell(4, 3).tap();
    await expect(cell(0, 1)).toHaveClass(/valid-move-cell/);
    // Leave the first stack in play. Its owner can now move it without adding a ring.
    await cell(0, 1).tap();
    await cell(1, 1).tap();
    await expect(heading).toContainText('place a ring or move a stack');
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
  });

  test('a scrolled phone shows the next player without moving the board', async ({ page }) => {
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    await board.locator('button[data-x="3"][data-y="3"]').tap();
    const landing = board.locator('.valid-move-cell').first();
    await expect(landing).toBeVisible();

    // Scroll down to read the rest of the instructions. The board stays playable.
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    await heading.evaluate((el) => {
      window.scrollTo({
        top: Math.ceil(window.scrollY + el.getBoundingClientRect().bottom) + 16,
        behavior: 'instant',
      });
    });
    await expect(heading).not.toBeInViewport();
    await expect(board).toBeInViewport({ ratio: 1 });
    const start = await board.boundingBox();
    await landing.tap();
    await expect(heading).toContainText('Player 2');
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
    expect(await board.boundingBox()).toEqual(start);

    // Placing the next ring removes the recap below the guide.
    const next = board.locator('button[data-x="6"][data-y="6"]');
    await expect(next).toHaveClass(/valid-move-cell/);
    await next.tap();
    await expect(next).toHaveAttribute('aria-pressed', 'true');
    expect(await board.boundingBox()).toEqual(start);
  });

  test('shows the next turn when the computer passes up a jump', async ({ page }) => {
    const board = page.getByTestId('board-view');
    const guide = page.getByTestId('turn-guide').getByRole('heading');
    const from = { x: 5, y: 4 };
    const to = { x: 5, y: 0 };
    let pinned: Awaited<ReturnType<typeof board.boundingBox>> = null;
    // Leave a jump over d8, then decline it. There is no final animation.
    await page.route('**/sandbox/ai/move', async (route) => {
      const phase = route.request().postDataJSON().state.currentPhase;
      if (phase === 'capture') {
        // Read further down the side while the computer is thinking.
        await guide.evaluate((el) =>
          window.scrollBy({
            top: Math.ceil(el.getBoundingClientRect().bottom) + 16,
            behavior: 'instant',
          })
        );
        await expect(guide).not.toBeInViewport();
        await expect(board).toBeInViewport({ ratio: 1 });
        pinned = await board.boundingBox();
        return route.fulfill({ json: { move: { type: 'skip_capture', player: 2, to } } });
      }
      const move =
        phase === 'ring_placement'
          ? { type: 'place_ring', player: 2, to: from, placementCount: 1 }
          : { type: 'move_stack', player: 2, from, to };
      return route.fulfill({ json: { move } });
    });
    await startAgainstLevel2(page, 'square8');
    await expect(guide).toContainText('Your turn: place a ring');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    await board.locator('button[data-x="3"][data-y="4"]').tap();
    const landing = board.locator('button[data-x="3"][data-y="0"]');
    await expect(landing).toHaveClass(/valid-move-cell/);
    await landing.tap();
    await expect(guide).toContainText('Your turn:');
    expect(pinned).not.toBeNull();
    await expect(guide).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    expect(await board.boundingBox()).toEqual(pinned);
  });

  test('keeps territory choices and the next turn in view after reading Help', async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 667 });
    await goToSandbox(page);
    await page.getByText('Small hex', { exact: true }).first().tap();
    await page.getByRole('checkbox', { name: 'Use a clock' }).check();
    await startSharedDeviceGame(page);
    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    const guide = page.getByTestId('turn-guide');
    const heading = guide.getByRole('heading');
    const move = async (x: number, y: number, toX: number, toY: number) => {
      await expect(cell(x, y)).toHaveClass(/valid-move-cell/);
      await cell(x, y).tap();
      await expect(cell(toX, toY)).toHaveClass(/valid-move-cell/);
      await cell(toX, toY).tap();
    };
    // Seal the corner at a5. Player 1 can pay from three different stacks.
    await move(1, -4, 2, -4);
    await move(0, 3, 1, 3);
    await move(-1, -3, -2, -2);
    await move(1, 2, 2, 2);
    await guide.getByRole('button', { name: "Don't jump" }).tap();
    await move(0, -3, 0, -2);
    await expect(heading).toHaveText('You can claim an area');
    const help = guide.getByTestId('turn-guide-help');
    const close = page.getByRole('dialog').getByRole('button', { name: 'Close', exact: true });
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await help.tap();
    await expect(close).toBeVisible();
    // The browser can keep focus on the opener after a tap.
    await help.focus();
    await expect(board).not.toBeInViewport({ ratio: 1 });
    await page.keyboard.press('Escape');
    await expect(board).toBeFocused();
    await expect(board).toBeInViewport({ ratio: 1 });
    await page.setViewportSize({ width: 667, height: 375 });
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    await cell(0, -4).tap();
    await expect(heading).toHaveText('Pay for your territory');
    await page.setViewportSize({ width: 375, height: 667 });
    await readTurnHelp(page);
    await cell(0, -2).tap();
    await expect(heading).toContainText('Player 2:');
    await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });

    // Reading the calculation on the new turn can leave the next clock
    // above the screen when the board pins itself alongside the guide.
    await readTurnHelp(page);
    await page.setViewportSize({ width: 667, height: 375 });
    await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
  });

  test('closing help after rotation restores partially hidden landings', async ({ page }) => {
    await goToSandbox(page, '/sandbox?preset=hex8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    await board.locator('button[data-x="0"][data-y="0"]').tap();
    const landing = board.locator('button[data-x="0"][data-y="-1"]');
    await expect(landing).toHaveClass(/valid-move-cell/);
    const help = page.getByTestId('turn-guide-help');
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(board).toBeInViewport({ ratio: 1 });
    await help.tap();
    const close = page.getByRole('dialog').getByRole('button', { name: 'Close' });
    await expect(close).toBeVisible();
    await page.setViewportSize({ width: 320, height: 568 });
    // Keep the lower part of the board visible as the columns stack.
    await board.evaluate((el) => {
      const { top, height } = el.getBoundingClientRect();
      window.scrollBy({ top: top + height / 2, behavior: 'instant' });
    });
    await expect(board).toBeInViewport();
    await expect(board).not.toBeInViewport({ ratio: 1 });
    await close.tap();
    await expect(close).toBeHidden();
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(landing).toHaveClass(/valid-move-cell/);
  });

  test('closing help after rotation brings the local board back into view', async ({ page }) => {
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    const help = page.getByTestId('turn-guide-help');
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(board).toBeInViewport({ ratio: 1 });
    await help.tap();
    const close = page.getByRole('dialog').getByRole('button', { name: 'Close' });
    await expect(close).toBeVisible();
    await page.setViewportSize({ width: 320, height: 568 });
    // Reproduce a browser keeping the help button in place as the columns stack.
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(board).not.toBeInViewport();
    await close.tap();
    await expect(close).toBeHidden();
    // Check before touching the board. A locator tap could scroll it back for us.
    await expect(board).toBeInViewport({ ratio: 1 });
    const cell = board.locator('button[data-x="3"][data-y="3"]');
    await cell.tap();
    await expect(cell).toHaveAttribute('aria-pressed', 'true');
  });

  async function escapeHelpUpright(page: Page) {
    const board = page.getByTestId('board-view');
    const guide = page.getByTestId('turn-guide');
    const help = guide.getByTestId('turn-guide-help');
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(board).toBeInViewport({ ratio: 1 });
    await help.tap();
    const close = page.getByRole('dialog').getByRole('button', { name: 'Close', exact: true });
    await expect(close).toBeVisible();
    await page.setViewportSize({ width: 320, height: 568 });
    // Simulate a browser keeping focus on the tapped button as the guide moves down.
    await help.focus();
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(board).not.toBeInViewport();
    await page.keyboard.press('Escape');
    await expect(close).toBeHidden();
    await expect(board).toBeInViewport({ ratio: 1 });
  }

  async function readTurnHelp(page: Page) {
    const help = page.getByTestId('turn-guide-help');
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await help.tap();
    const close = page.getByRole('dialog').getByRole('button', { name: 'Close', exact: true });
    await close.tap();
    await expect(close).toBeHidden();
    // Check before another tap can scroll the missing choice into view.
    await expect(page.getByTestId('board-view')).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('turn-guide').getByRole('heading')).toBeInViewport({ ratio: 1 });
  }

  // Turning the phone can bring the instruction back two frames later.
  // Let that finish first, a scripted scroll does not count as the reader's.
  async function afterTurning(page: Page) {
    await page.evaluate(async () => {
      for (let i = 0; i < 4; i++) await new Promise(requestAnimationFrame);
    });
  }

  // Reading the explanation beside the pinned board can leave all the
  // marked landings above the viewport when the board moves above the guide.
  async function readHintAndRotate(page: Page, player: 1 | 2) {
    const board = page.getByTestId('board-view');
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    await afterTurning(page);
    await page.getByTestId('turn-guide-help').evaluate((el) => {
      el.scrollIntoView({ block: 'center', behavior: 'instant' });
    });
    await expect(heading).not.toBeInViewport();
    await expect(board).toBeInViewport({ ratio: 1 });
    const sideways = await board.evaluate((el) => el.getBoundingClientRect().width);
    await page.setViewportSize({ width: 375, height: 667 });
    // A still-pinned landscape board can briefly look like a pass.
    await expect
      .poll(() => board.evaluate((el) => el.getBoundingClientRect().width))
      .toBeGreaterThan(sideways);
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId(`player-clock-${player}`)).toBeInViewport({ ratio: 1 });
  }

  for (const [preset, first, landing, second, approach] of [
    ['sq8-2h', [4, 3], [4, 0], [2, 3], [2, 0]],
    ['hex8-2h', [0, -2], [0, 0], [-2, 2], [-2, 0]],
  ] as const) {
    const startWithLargeText = async (page: Page) => {
      await goToSandbox(page, `/sandbox?preset=${preset}`);
      await page.evaluate(() => {
        document.documentElement.style.fontSize = '200%';
      });
      return page.getByTestId('board-view');
    };

    test(`${preset} keeps the timeline clear of the live board in landscape`, async ({ page }) => {
      await page.setViewportSize({ width: 667, height: 375 });
      await page.emulateMedia({ reducedMotion: 'reduce' });
      await page.addInitScript(() => localStorage.setItem('ringrift:look', 'tabletop'));
      await goToSandbox(page, `/sandbox?preset=${preset}`);
      const board = page.getByTestId('board-view');
      const cell = ([x, y]: readonly [number, number]) =>
        board.locator(`button[data-x="${x}"][data-y="${y}"]`).first();
      await cell(first).tap();
      await expect(cell(landing)).toHaveClass(/valid-move-cell/);
      await cell(landing).tap();
      const heading = page.getByTestId('turn-guide').getByRole('heading');
      await expect(heading).toContainText('Player 2');
      await expect(cell(second)).toHaveClass(/valid-move-cell/);

      await openGameTools(page);
      const step = page
        .getByTestId('sandbox-advanced-sidebar-panels')
        .getByRole('button', { name: 'Step back', exact: true });
      await expect(step).toBeEnabled();
      await step.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      // Tap where Step back is drawn. A locator tap can scroll away from an obstruction.
      const box = await step.boundingBox();
      if (!box) throw new Error('Step back is missing');
      await page.touchscreen.tap(box.x + box.width / 2, box.y + box.height / 2);
      await expect(heading).toHaveText('Looking back');
    });

    test(`${preset} shows all three ring counts before a tap in Lattice`, async ({ page }) => {
      await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
      const board = await startWithLargeText(page);
      await expect(page.locator('html')).toHaveAttribute('data-look', 'lattice');
      await board.locator('button[data-x="0"][data-y="0"]').tap();
      const counts = page.getByRole('group', { name: 'Rings to place' });
      // A locator tap can scroll a partially hidden count into view.
      await expect(counts).toBeInViewport({ ratio: 1 });
      const three = counts.getByRole('button', { name: '3', exact: true });
      await three.tap();
      await expect(three).toHaveAttribute('aria-pressed', 'true');
      await expect(counts).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
      await board.locator('.valid-move-cell').first().tap();
      await expect(board.getByRole('button', { name: /Stack height 3, cap 3/ })).toBeVisible();
    });

    test(`${preset} can choose three rings with the landscape browser bar showing`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: 568, height: 280 });
      await page.addInitScript(() => localStorage.setItem('ringrift:look', 'tabletop'));
      const board = await startWithLargeText(page);
      await board.locator('button[data-x="0"][data-y="0"]').tap();
      const counts = page.getByRole('group', { name: 'Rings to place' });
      const three = counts.getByRole('button', { name: '3', exact: true });
      await expect(counts).toBeInViewport({ ratio: 1 });
      await expect(three).toBeInViewport({ ratio: 1 });
      const before = await board.boundingBox();
      await three.tap();
      await expect(three).toHaveAttribute('aria-pressed', 'true');
      await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 1 });
      expect(await board.boundingBox()).toEqual(before);
      await board.locator('.valid-move-cell').first().tap();
      await expect(board.getByRole('button', { name: /Stack height 3, cap 3/ })).toBeVisible();
    });

    test(`${preset} restores the first instruction and ring choices after closing help`, async ({
      page,
    }) => {
      const board = await startWithLargeText(page);
      await readTurnHelp(page);
      await board.locator(`button[data-x="${first[0]}"][data-y="${first[1]}"]`).tap();
      const counts = page.getByRole('group', { name: 'Rings to place' });
      const two = counts.getByRole('button', { name: '2', exact: true });
      await two.tap();
      await readTurnHelp(page);
      await expect(counts).toBeInViewport({ ratio: 1 });
      await expect(two).toHaveAttribute('aria-pressed', 'true');
    });

    test(`${preset} brings back the clock and the three-ring move after turning sideways in Help`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: 320, height: 568 });
      const board = await startWithLargeText(page);
      await board.locator('button[data-x="0"][data-y="0"]').tap();
      const guide = page.getByTestId('turn-guide');
      const three = guide.getByRole('button', { name: '3', exact: true });
      await three.tap();
      await guide.getByTestId('turn-guide-help').tap();
      const close = page.getByRole('dialog').getByRole('button', { name: 'Close', exact: true });
      await expect(close).toBeVisible();
      await page.setViewportSize({ width: 568, height: 320 });
      // Keep the selected count visible while the heading goes above the screen.
      await three.evaluate((el) => el.scrollIntoView({ block: 'start', behavior: 'instant' }));
      await close.tap();
      await expect(close).toBeHidden();
      await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
      await expect(guide.getByRole('heading')).toBeInViewport({ ratio: 1 });
      await expect(three).toHaveAttribute('aria-pressed', 'true');
      await expect(three).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 1 });
      await board.locator('.valid-move-cell').first().tap();
      await expect(board.getByRole('button', { name: /Stack height 3, cap 3/ })).toBeVisible();
    });

    test(`${preset} returns to the first placement on Escape with no stack selected`, async ({
      page,
    }) => {
      const board = await startWithLargeText(page);
      await escapeHelpUpright(page);
      await expect(board).toBeFocused();
      const start = board.locator('button[data-x="0"][data-y="0"]');
      await expect(start).toBeInViewport({ ratio: 1 });
      await start.tap();
      await expect(start).toHaveAttribute('aria-pressed', 'true');
    });

    test(`${preset} returns to the selected stack on Escape after turning upright in Help`, async ({
      page,
    }) => {
      const board = await startWithLargeText(page);
      const cell = board.locator('button[data-x="0"][data-y="0"]');
      await cell.tap();
      const guide = page.getByTestId('turn-guide');
      const three = guide.getByRole('button', { name: '3', exact: true });
      await three.tap();
      await escapeHelpUpright(page);
      await expect(cell).toBeFocused();
      await expect(three).toHaveAttribute('aria-pressed', 'true');
      await board.locator('.valid-move-cell').first().tap();
      await expect(board.getByRole('button', { name: /Stack height 3, cap 3/ })).toBeVisible();
    });

    test(`${preset} returns to a missed landing on Escape without rotating the phone`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: 320, height: 568 });
      const board = await startWithLargeText(page);
      const stack = board.locator('button[data-x="0"][data-y="0"]');
      await stack.tap();
      const guide = page.getByTestId('turn-guide');
      const three = guide.getByRole('button', { name: '3', exact: true });
      await three.tap();
      await board.locator('button[data-x="1"][data-y="0"]').tap();
      await expect(guide.getByTestId('invalid-move-reason')).toContainText('Too close');
      const help = guide.getByTestId('turn-guide-help');
      await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await help.tap();
      const close = page.getByRole('dialog').getByRole('button', { name: 'Close', exact: true });
      await expect(close).toBeVisible();
      await help.focus();
      await expect(board).not.toBeInViewport();
      await page.keyboard.press('Escape');
      await expect(close).toBeHidden();
      await expect(stack).toBeFocused();
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(three).toHaveAttribute('aria-pressed', 'true');
      await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
      const landing = board.locator('button[data-x="3"][data-y="0"]');
      await landing.tap();
      await expect(landing).toHaveAccessibleName(/Stack height 3, cap 3/);
    });

    test(`${preset} restores the landing cells after reading help upright`, async ({ page }) => {
      await page.setViewportSize({ width: 320, height: 568 });
      const board = await startWithLargeText(page);
      await board.locator(`button[data-x="${first[0]}"][data-y="${first[1]}"]`).tap();
      const counts = page.getByRole('group', { name: 'Rings to place' });
      const three = counts.getByRole('button', { name: '3', exact: true });
      await three.tap();
      await readTurnHelp(page);
      await expect(counts).toBeInViewport({ ratio: 1 });
      await expect(three).toHaveAttribute('aria-pressed', 'true');
      await board.locator('.valid-move-cell').first().tap();
      await expect(board.getByRole('button', { name: /Stack height 3, cap 3/ })).toBeVisible();
    });

    const offerJump = async (page: Page) => {
      await page.emulateMedia({ reducedMotion: 'reduce' });
      const board = await startWithLargeText(page);
      const guide = page.getByTestId('turn-guide');
      const cell = ([x, y]: readonly [number, number]) =>
        board.locator(`button[data-x="${x}"][data-y="${y}"]`).first();
      await cell(first).tap();
      await expect(cell(landing)).toHaveClass(/valid-move-cell/);
      await cell(landing).tap();
      await expect(guide.getByRole('heading')).toContainText('Player 2');
      await expect(cell(second)).toHaveClass(/valid-move-cell/);
      await cell(second).tap();
      await expect(cell(second)).toHaveAttribute('aria-pressed', 'true');
      await expect(cell(approach)).toHaveClass(/valid-move-cell/);
      const before = await board.boundingBox();
      await cell(approach).tap();
      return { board, guide, before };
    };

    test(`${preset} shows the board when tapping Play in Look back on a phone`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: 320, height: 568 });
      const { board, guide } = await offerJump(page);
      await expect(guide.getByRole('heading')).toHaveText('You can jump a stack');
      await openGameTools(page);
      const tools = page.getByTestId('sandbox-advanced-sidebar-panels');
      const play = tools.getByRole('button', { name: 'Play', exact: true });
      const pause = tools.getByRole('button', { name: 'Pause', exact: true });
      await play.scrollIntoViewIfNeeded();
      await expect(board).not.toBeInViewport();
      await play.tap();
      await expect(guide.getByRole('heading')).toHaveText('Looking back');
      await expect(board).toBeInViewport({ ratio: 1 });

      const nearby = page.getByRole('button', { name: 'Pause history' });
      await expect(nearby).toBeInViewport({ ratio: 1 });
      await nearby.tap();
      await expect(play).toBeVisible();
      await page.getByRole('button', { name: 'Play history' }).tap();
      await expect(pause).toBeVisible();
      await expect(board).toBeInViewport({ ratio: 1 });

      // Reading the timeline or continuing with the keyboard keeps the controls in view.
      await pause.evaluate((el) => el.scrollIntoView({ block: 'start', behavior: 'instant' }));
      await pause.tap();
      await expect(play).toBeVisible();
      await expect(guide.getByRole('heading')).toHaveText('Looking back');
      await play.press('Enter');
      await expect(pause).toBeFocused();
      await expect(pause).toBeInViewport();
      await pause.press('Enter');
      await play.tap();
      await expect(board).toBeInViewport({ ratio: 1 });
    });

    for (const [width, height] of [
      [480, 320],
      [568, 280],
    ]) {
      test(`${preset} can decline the first jump without scrolling at ${width} by ${height}`, async ({
        page,
      }) => {
        await page.setViewportSize({ width, height });
        await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
        const { board, guide, before } = await offerJump(page);
        const decline = guide.getByRole('button', { name: "Don't jump" });
        const target = board.getByRole('button', { name: /Capture landing/ }).first();
        await expect(guide.getByRole('heading')).toHaveText('You can jump a stack');
        await expect(decline).toBeInViewport({ ratio: 1 });
        await expect(target).toBeInViewport({ ratio: 1 });
        await expect(board).toBeInViewport({ ratio: 1 });
        await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
        expect(await board.boundingBox()).toEqual(before);
        await decline.tap();
        await expect(guide.getByRole('heading')).toContainText('Player 1');
        expect(await board.boundingBox()).toEqual(before);
      });
    }

    test(`${preset} offers both ways to finish a jump decision on a short phone`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: 320, height: 480 });
      await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
      const { board, guide, before } = await offerJump(page);

      // Neither way to finish should require scrolling past the other.
      await expect(guide.getByRole('heading')).toHaveText('You can jump a stack');
      const decline = guide.getByRole('button', { name: "Don't jump" });
      await expect(decline).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
      const target = board.getByRole('button', { name: /Capture landing/ }).first();
      await expect(target).toBeInViewport({ ratio: 1 });
      expect(await board.boundingBox()).toEqual(before);
      await target.tap();
      await expect(decline).toHaveCount(0);

      // The jump took Player 1's only stack. The next turn must fit
      // without sliding a different cell under a second tap.
      const title = guide.getByRole('heading');
      await expect(title).toHaveText('Player 1: place a ring');
      await expect(title).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
      expect(await board.boundingBox()).toEqual(before);
    });

    test(`${preset} fits both ways to begin a turn after declining a jump on a short phone`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: 320, height: 480 });
      await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
      const { board, guide, before } = await offerJump(page);
      const decline = guide.getByRole('button', { name: "Don't jump" });
      await expect(decline).toBeInViewport({ ratio: 1 });
      await decline.tap();

      // Player 1 still has a stack, so the longer heading has to fit.
      const title = guide.getByRole('heading');
      await expect(title).toHaveText('Player 1: place a ring or move a stack');
      await expect(title).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
      expect(await board.boundingBox()).toEqual(before);
    });

    test(`${preset} returns to both jump options on Escape after rotating in Help`, async ({
      page,
    }) => {
      const { board, guide } = await offerJump(page);
      const decline = guide.getByRole('button', { name: "Don't jump" });
      await expect(decline).toBeVisible();
      await escapeHelpUpright(page);
      await expect(board).toBeFocused();
      await expect(decline).toBeInViewport({ ratio: 1 });
      const target = board.getByRole('button', { name: /Capture landing/ }).first();
      await expect(target).toBeInViewport({ ratio: 1 });
      await target.tap();
      await expect(guide.getByRole('heading')).toContainText('Player 1');
    });

    test(`${preset} brings both jump choices back after closing help`, async ({ page }) => {
      await page.setViewportSize({ width: 320, height: 480 });
      const { board, guide } = await offerJump(page);
      const decline = guide.getByRole('button', { name: "Don't jump" });
      await expect(decline).toBeVisible();
      await readTurnHelp(page);
      await expect(decline).toBeInViewport({ ratio: 1 });

      await page.setViewportSize({ width: 667, height: 375 });
      await readTurnHelp(page);
      await expect(decline).toBeInViewport({ ratio: 1 });
      await expect(board.getByRole('button', { name: /Capture landing/ }).first()).toBeInViewport({
        ratio: 1,
      });
    });

    test(`${preset} shows the choice to decline a jump beside the pinned board`, async ({
      page,
    }) => {
      const { board, guide } = await offerJump(page);

      // Check before tapping. A locator tap can scroll an offscreen choice into view.
      const decline = guide.getByRole('button', { name: "Don't jump" });
      await expect(guide.getByRole('heading')).toHaveText('You can jump a stack');
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(decline).toBeInViewport({ ratio: 1 });
      await readHintAndRotate(page, 2);
      await expect(decline).toBeInViewport({ ratio: 1 });
      await page.setViewportSize({ width: 568, height: 320 });
      await decline.tap();
      await expect(guide.getByRole('heading')).toContainText('Player 1');

      // In portrait, Undo puts the jump back below the board. Its label
      // must fit before a tap or a scroll moves the choice into view.
      await page.getByRole('button', { name: 'Undo', exact: true }).tap();
      await expect(decline).toBeVisible();
      await page.setViewportSize({ width: 320, height: 568 });
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
      await expect(decline).toBeInViewport({ ratio: 1 });
    });
  }

  test('keeps the next jump instruction beside the board after reading further down', async ({
    page,
  }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    const guide = page.getByTestId('turn-guide');
    const heading = guide.getByRole('heading');
    const decline = guide.getByRole('button', { name: "Don't jump" });
    const move = async (x: number, from: number, to: number) => {
      await expect(cell(x, from)).toHaveClass(/valid-move-cell/);
      await cell(x, from).tap();
      await expect(cell(x, to)).toHaveClass(/valid-move-cell/);
      await cell(x, to).tap();
    };

    // Player 2 can jump from a8 over c8, then must jump over f8.
    await move(2, 3, 0);
    await move(7, 6, 7);
    await move(5, 3, 0);
    await decline.tap();
    await move(0, 3, 0);
    await expect(heading).toHaveText('You can jump a stack');
    const help = page.getByTestId('turn-guide-help');
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(heading).not.toBeInViewport();
    await expect(board).toBeInViewport({ ratio: 1 });
    const start = await board.boundingBox();
    await cell(3, 0).tap();
    await expect(heading).toHaveText('Keep jumping');
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
    await expect(decline).toHaveCount(0);
    expect(await board.boundingBox()).toEqual(start);
    await readHintAndRotate(page, 2);
    await expect(decline).toHaveCount(0);
    await expect(cell(6, 0)).toHaveAccessibleName(/capture landing/i);
    await readTurnHelp(page);
    await expect(heading).toHaveText('Keep jumping');
    await expect(decline).toHaveCount(0);
    await expect(cell(6, 0)).toBeInViewport({ ratio: 1 });

    // Undo is at the very top. On a short phone the clock and the
    // compulsory instruction must fit below the board without a scroll.
    await page.setViewportSize({ width: 320, height: 480 });
    await cell(6, 0).tap();
    await expect(heading).toContainText('Player 1');
    await page.getByRole('button', { name: 'Undo', exact: true }).tap();
    await expect(heading).toHaveText('Keep jumping');
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(decline).toHaveCount(0);
  });

  test('keeps the board after reading the computer reply and choosing two rings', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 480 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const from = { x: 7, y: 6 };
    const to = { x: 7, y: 7 };
    await page.route('**/sandbox/ai/move', (route) => {
      const move =
        route.request().postDataJSON().state.currentPhase === 'ring_placement'
          ? { type: 'place_ring', player: 2, to: from, placementCount: 1 }
          : { type: 'move_stack', player: 2, from, to };
      return route.fulfill({ json: { move } });
    });
    await startAgainstLevel2(page, 'square8');
    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    await expect(heading).toContainText('Your turn: place');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    await cell(3, 4).tap();
    await cell(3, 2).tap();
    await expect(cell(7, 7)).toHaveAccessibleName(/stack height 1, cap 1, player 2/i);
    await expect(heading).toContainText('Your turn: place');

    // Check both choices before any tap or rotation can scroll them into view.
    await expect(heading).toContainText('place a ring or move a stack');
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
    await page.setViewportSize({ width: 568, height: 320 });

    const readAndRotate = async () => {
      await afterTurning(page);
      await page.getByTestId('turn-guide-help').evaluate((el) => {
        el.scrollIntoView({ block: 'nearest', behavior: 'instant' });
      });
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(heading).not.toBeInViewport();
      await page.setViewportSize({ width: 320, height: 568 });
      // Check before tapping. Locator taps scroll the board back into view.
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(heading).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    };
    await readAndRotate();
    await cell(1, 4).tap();
    const two = page
      .getByRole('group', { name: 'Rings to place' })
      .getByRole('button', { name: '2' });
    await two.tap();
    await expect(two).toHaveAttribute('aria-pressed', 'true');
    await page.setViewportSize({ width: 568, height: 320 });
    await readAndRotate();
    await expect(two).toBeInViewport({ ratio: 1 });
    await expect(two).toHaveAttribute('aria-pressed', 'true');
    await expect(cell(1, 2)).toHaveClass(/valid-move-cell/);
  });

  test('keeps the landing in view when turning upright after reading the hint', async ({
    page,
  }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    const stack = cell(3, 2);
    const instruction = page.getByTestId('turn-guide').getByRole('heading');
    await cell(3, 4).tap();
    await expect(stack).toHaveClass(/valid-move-cell/);
    await stack.tap();
    await expect(instruction).toContainText('Player 2: place a ring');
    await stack.tap();
    await expect(instruction).toHaveText('Press it again to add a ring');
    await stack.tap();
    await expect(instruction).toHaveText('Player 2: move 2 or more spaces');

    // Read the hint beside the pinned board without opening the lesson.
    await page.getByTestId('turn-guide-help').evaluate((el) => {
      el.scrollIntoView({ block: 'nearest', behavior: 'instant' });
    });
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(instruction).not.toBeInViewport({ ratio: 1 });
    await page.setViewportSize({ width: 320, height: 568 });
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(instruction).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
    await expect(cell(5, 2)).toHaveClass(/valid-move-cell/);
    await cell(5, 2).tap();
    await expect(cell(5, 2)).toHaveAccessibleName(/Stack height 2, cap 1, player 2/i);

    // Player 1 can skip placement for recovery, but has no stack to move.
    await expect(instruction).toHaveText('Player 1: place a ring');
    await cell(5, 2).tap();
    await expect(instruction).toHaveText('Press it again to add a ring');
    await cell(5, 2).tap();
    await expect(instruction).toHaveText('Player 1: move 3 or more spaces');
  });

  for (const [preset, n] of [
    ['sq8-2h', 3],
    ['hex8-2h', 0],
  ] as const) {
    test(`${preset} can skip placing to slide a marker after losing the only stack`, async ({
      page,
    }) => {
      await page.emulateMedia({ reducedMotion: 'reduce' });
      await goToSandbox(page, '/sandbox?preset=' + preset);
      const board = page.getByTestId('board-view');
      const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
      const heading = page.getByTestId('turn-guide').getByRole('heading');
      const marker = cell(n, n + 1);
      const stack = cell(n, n - 1);
      await marker.tap();
      await stack.tap();
      await expect(heading).toContainText('Player 2: place a ring');
      await stack.tap();
      await stack.tap();
      await cell(n + 2, n - 1).tap();

      // The human still has rings in hand and can place or skip into recovery.
      await expect(heading).toHaveText('Player 1: place a ring');
      const skip = page.getByRole('button', { name: 'Skip placing', exact: true });
      await expect(skip).toBeInViewport({ ratio: 1 });
      await page.setViewportSize({ width: 320, height: 480 });
      await page.evaluate(() => {
        document.documentElement.style.fontSize = '200%';
      });
      // Check before tapping. A locator tap can scroll a hidden option into view.
      await expect(skip).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 1 });
      const before = await board.boundingBox();
      await skip.tap();
      await expect(heading).toHaveText('Player 1: slide a marker');
      const decline = page.getByRole('button', { name: "Don't slide", exact: true });
      await expect(decline).toBeInViewport({ ratio: 1 });
      expect(await board.boundingBox()).toEqual(before);
      await marker.tap();
      await expect(decline).toBeInViewport({ ratio: 1 });
      await expect(cell(n, n)).toHaveClass(/valid-move-cell/);

      // Reading the hint beside the board must not strand a picked marker.
      await page.setViewportSize({ width: 568, height: 320 });
      await readHintAndRotate(page, 1);
      await expect(decline).toBeInViewport({ ratio: 1 });
      await expect(cell(n, n)).toBeInViewport({ ratio: 1 });
      await cell(n, n).tap();
      await expect(heading).toContainText('Player 2:');
    });
  }

  test('shows how to take a stack without moving it under the next tap', async ({ page }) => {
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    await board.locator('button[data-x="3"][data-y="3"]').tap();
    const stack = board.locator('button[data-x="4"][data-y="3"]');
    await expect(stack).toHaveClass(/valid-move-cell/);
    await stack.tap();
    await expect(stack).toHaveAccessibleName(/Stack height 1, cap 1, player 1/i);
    await expect(stack).toHaveClass(/valid-move-cell/);

    // Player 2 has scrolled down to read the help beside the pinned board.
    const help = page.getByTestId('turn-guide-help');
    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    await expect(heading).not.toBeInViewport();
    await expect(board).toBeInViewport({ ratio: 1 });
    const start = await stack.boundingBox();
    await stack.tap();
    await expect(heading).toHaveText('Press it again to add a ring');
    await expect(heading).toBeInViewport({ ratio: 1 });
    expect(await stack.boundingBox()).toEqual(start);

    await help.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(heading).not.toBeInViewport();
    await stack.tap();
    await expect(stack).toHaveAccessibleName(/Stack height 2, cap 1, player 2/i);
    await expect(heading).toHaveText('Player 2: move 2 or more spaces');
    await expect(heading).toBeInViewport({ ratio: 1 });
    expect(await stack.boundingBox()).toEqual(start);
  });

  test('choose two rings and move without scrolling the board', async ({ page }) => {
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    const board = page.getByTestId('board-view');
    await expect(board).toBeInViewport({ ratio: 1 });
    const start = await board.boundingBox();

    const source = board.locator('button[data-x="3"][data-y="3"]');
    await source.tap();
    // Check before tapping a count. Playwright scrolls its tap target into view.
    const counts = page.getByRole('group', { name: 'Rings to place' });
    await expect(counts).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('turn-guide').getByRole('heading')).toBeInViewport({ ratio: 1 });
    const two = counts.getByRole('button', { name: '2', exact: true });
    await two.tap();
    await expect(two).toHaveAttribute('aria-pressed', 'true');
    expect(await board.boundingBox()).toEqual(start);

    await board.locator('.valid-move-cell').first().tap();
    await expect(source).toHaveAccessibleName(/marker/i);
    await expect(board.getByRole('button', { name: /Stack height 2, cap 2/ })).toBeVisible();
  });
});

test.describe('Keeping the opening cell under a finger', () => {
  test.use({ hasTouch: true });

  test('a finger just beside a ring count still chooses it, unless the page moved', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 375, height: 667 });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.getByTestId('board-view').locator('button[data-x="4"][data-y="3"]').tap();
    const two = page.locator('[data-ring-count="2"]');
    const three = page.locator('[data-ring-count="3"]');
    await expect(three).toBeVisible();
    // Safari can report the text under the finger, then click the button beside it.
    const miss = (count: number, shift: number) =>
      page.evaluate(
        ([count, shift]) => {
          const button = document.querySelector<HTMLElement>(`[data-ring-count="${count}"]`)!;
          const text = document.querySelector('[data-testid="turn-guide"] h2')!;
          const { left, top } = button.getBoundingClientRect();
          const touch = new Touch({
            identifier: 1,
            target: text,
            clientX: left + 10,
            clientY: top - 6,
          });
          const at = { bubbles: true, cancelable: true };
          text.dispatchEvent(new PointerEvent('pointerdown', { ...at, pointerType: 'touch' }));
          text.dispatchEvent(
            new TouchEvent('touchstart', { ...at, touches: [touch], changedTouches: [touch] })
          );
          text.dispatchEvent(new TouchEvent('touchend', at));
          window.scrollBy({ top: shift, behavior: 'instant' });
          button.dispatchEvent(new MouseEvent('click', { ...at, detail: 1 }));
        },
        [count, shift] as const
      );
    await miss(2, 0);
    await expect(two).toHaveAttribute('aria-pressed', 'true');
    await miss(3, 40);
    await expect(two).toHaveAttribute('aria-pressed', 'true');
  });

  test('keeps the board in sight when clearing a stack pick on a short phone', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    const board = page.getByTestId('board-view');
    const stack = board.locator('button[data-x="3"][data-y="2"]');
    const guide = page.getByTestId('turn-guide');
    const title = guide.getByRole('heading');
    await board.locator('button[data-x="3"][data-y="4"]').tap();
    await expect(stack).toHaveClass(/valid-move-cell/);
    await stack.tap();
    await expect(title).toContainText('Player 2: place a ring');
    const start = await stack.boundingBox();
    await stack.tap();
    await expect(title).toHaveText('Press it again to add a ring');
    expect(await stack.boundingBox()).toEqual(start);

    // With room to spare, keep the full instruction above the hint and Clear below it.
    const clear = guide.getByRole('button', { name: 'Clear selection' });
    const hint = guide.getByRole('status').locator('p').first();
    const size = (el: Element) => parseFloat(getComputedStyle(el).fontSize);
    expect(await title.evaluate(size)).toBeGreaterThan(await clear.evaluate(size));
    const bottom = await hint.evaluate((el) => el.getBoundingClientRect().bottom);
    expect(await clear.evaluate((el) => el.getBoundingClientRect().top)).toBeGreaterThanOrEqual(
      bottom
    );

    // Rotating the phone must leave a way to cancel before another tap adds a ring.
    await page.setViewportSize({ width: 568, height: 320 });
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    await expect(clear).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(title).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });

    await page.setViewportSize({ width: 320, height: 480 });
    await expect(clear).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });

    // Even on a shorter portrait screen we can scroll Clear into view
    // without losing any of the board or pressing the stack again.
    for (const viewport of [
      { width: 320, height: 480 },
      { width: 355, height: 431 },
      { width: 360, height: 455 },
      { width: 375, height: 430 },
      { width: 401, height: 455 },
      { width: 417, height: 462 },
    ]) {
      await page.setViewportSize(viewport);
      await board.evaluate(async (el) => {
        // Measure the wrapped heading after the resized board has settled.
        await new Promise<void>((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
        );
        window.scrollBy({ top: Math.floor(el.getBoundingClientRect().top), behavior: 'instant' });
      });
      await expect(clear).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(title).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId('player-clock-2')).toBeInViewport({ ratio: 1 });
    }
    await clear.tap();
    await expect(clear).toHaveCount(0);
    await expect(title).toHaveText('Player 2: place a ring');
    await expect(stack).toHaveAccessibleName(/Stack height 1, cap 1, player 1/i);
    await expect(board).toBeInViewport({ ratio: 1 });
  });

  test('the next player sees the count before tapping and after Undo on a short phone', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 480 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    await page.evaluate(async () => {
      document.documentElement.style.fontSize = '200%';
      await document.fonts.ready;
    });
    await cell(3, 3).tap();
    await expect(cell(3, 0)).toHaveClass(/valid-move-cell/);
    await cell(3, 0).tap();
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    await expect(heading).toContainText('Player 2: place a ring');
    await expect(cell(4, 3)).toHaveClass(/valid-move-cell/);
    const before = await board.boundingBox();
    await cell(4, 3).tap();

    const counts = page.getByRole('group', { name: 'Rings to place' });
    const expectChoice = async () => {
      // A tap on the count would scroll a clipped choice into view.
      await expect(counts).toBeInViewport({ ratio: 1 });
      await expect(heading).toBeInViewport({ ratio: 1 });
      await expect(page.locator('[data-turn-clock]')).toBeInViewport({ ratio: 1 });
      expect(await board.boundingBox()).toEqual(before);
    };
    await expectChoice();
    await counts.getByRole('button', { name: '2', exact: true }).tap();
    await expect(heading).toHaveAccessibleName('Player 2: move 2 or more spaces');
    await expectChoice();
    await board.locator('button.valid-move-cell').last().tap();
    await expect(heading).toContainText('Player 1');
    await page.getByRole('button', { name: 'Undo', exact: true }).tap();
    await expect(heading).toHaveAccessibleName('Player 2: move 2 or more spaces');
    await expectChoice();
  });

  test('shows both opening instructions without scrolling at double text size', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 480 });
    await goToSandbox(page, '/sandbox?preset=learn-basics');
    const board = page.getByTestId('board-view');
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    await expect(heading).toContainText('Your turn: place a ring');
    await expect(page.locator('[data-local-game] .game-table')).toHaveCSS('row-gap', '10px');
    await expect(page.locator('[data-local-game] [data-turn-clock]')).toHaveCSS(
      'line-height',
      '20px'
    );
    await page.evaluate(async () => {
      document.documentElement.style.fontSize = '200%';
      await document.fonts.ready;
    });
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
    const start = await board.boundingBox();
    await board.locator('button[data-x="4"][data-y="0"]').tap();
    await expect(heading).toContainText('Now move');
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    await expect(page.getByRole('button', { name: 'Undo', exact: true })).toBeInViewport({
      ratio: 1,
    });
    expect(await board.boundingBox()).toEqual(start);
  });

  test('can undo immediately after saving and scrolling back with More open', async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 667 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await goToSandbox(page, '/sandbox?preset=learn-basics');
    const button = (name: string) => page.getByRole('button', { name, exact: true });
    const guide = page.getByTestId('turn-guide');
    await expect(guide).toContainText('Your turn: place a ring');
    await page.getByTestId('board-view').locator('button[data-x="4"][data-y="3"]').tap();
    await expect(guide).toContainText('Now move');

    await openGameTools(page);
    await button('Save this position').tap();
    const name = 'A position I want to play again';
    await page.getByPlaceholder('My saved game').fill(name);
    await button('Save').tap();
    const confirmation = page.getByText(`Saved state: ${name}`, { exact: true });
    await expect(confirmation).toBeVisible();
    // A phone's keyboard closes now, which resizes the window and scrolls the page.
    await page.setViewportSize({ width: 375, height: 380 });
    await page.evaluate(() => window.scrollBy({ top: -60, behavior: 'instant' }));
    await page.setViewportSize({ width: 375, height: 667 });
    await page.waitForTimeout(300);
    await expect(confirmation).toBeVisible();
    await page.mouse.wheel(0, -2000);
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBe(0);
    await expect(confirmation).toHaveCount(0);
    await expect(page.getByTestId('sandbox-advanced-sidebar-panels')).toHaveAttribute('open', '');

    // Locator.tap would wait for a covering notification to expire.
    const undo = button('Undo');
    await expect(undo).toBeInViewport({ ratio: 1 });
    const { x, y } = await undo.evaluate((element) => {
      const rect = element.getBoundingClientRect();
      return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
    });
    await page.touchscreen.tap(x, y);
    await expect(guide).toContainText('Your turn: place a ring');
  });

  test('keeps a restored opening in view when Reset wraps the board title', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 480 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
    await goToSandbox(page, '/sandbox?preset=learn-basics');
    const button = (name: string) => page.getByRole('button', { name, exact: true });
    await openGameTools(page);
    await button('Save this position').click();
    await page.getByPlaceholder('My saved game').fill('First choice');
    await button('Save').click();
    const confirmation = page.getByText('Saved state: First choice', { exact: true });
    await expect(confirmation).toBeVisible();
    await openGameTools(page);
    await button('Load a position').click();
    await page.getByRole('button', { name: /My Scenarios/ }).click();
    await button('Load').click();
    await expect(button('Reset')).toBeVisible();
    // Waiting for the old notification to time out would mask a blocked Undo tap.
    expect(await confirmation.count()).toBe(0);

    await page.evaluate(async () => {
      document.documentElement.style.fontSize = '200%';
      await document.fonts.ready;
    });
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    const board = page.getByTestId('board-view');
    await expect(heading).toContainText('Your turn: place a ring');
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    const start = await board.boundingBox();
    await board.locator('button[data-x="4"][data-y="3"]').tap();
    await expect(heading).toContainText('Now move');
    await expect(heading).toBeInViewport({ ratio: 1 });
    expect(await board.boundingBox()).toEqual(start);

    // A third toolbar row can hide the clock and the entire instruction.
    // Include both sizes of the phone's toolbar labels.
    for (const [width, height] of [
      [360, 520],
      [412, 610],
    ] as const) {
      await page.setViewportSize({ width, height });
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
      await expect(heading).toBeInViewport({ ratio: 1 });
    }
    await button('Undo').tap();
    await expect(heading).toContainText('Your turn: place a ring');
    await expect(heading).toBeInViewport({ ratio: 1 });

    await page.setViewportSize({ width: 568, height: 320 });
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(heading).toBeInViewport({ ratio: 1 });
    await expect(button('Reset')).toBeInViewport({ ratio: 1 });
    await expect(page.getByRole('button', { name: 'Show board controls' })).toBeInViewport({
      ratio: 1,
    });

    // When the Theme label appears, Help used to wrap below Reset,
    // hiding two board rows. Check the landing view and Undo without scrolling.
    await page.setViewportSize({ width: 667, height: 375 });
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(button('Show board controls')).toBeInViewport({ ratio: 1 });
    const landscape = await board.boundingBox();
    await board.locator('button[data-x="4"][data-y="3"]').tap();
    await expect(heading).toContainText('Now move');
    expect(await board.boundingBox()).toEqual(landscape);
    await button('Undo').tap();
    await expect(heading).toContainText('Your turn: place a ring');
    expect(await board.boundingBox()).toEqual(landscape);
  });

  test('declining a jump leaves both ways to start the next turn in view', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 480 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(async () => {
      document.documentElement.style.fontSize = '200%';
      await document.fonts.ready;
    });
    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    const guide = page.getByTestId('turn-guide');
    const title = guide.getByRole('heading');
    const start = await board.boundingBox();
    await cell(4, 3).tap();
    await expect(title).toHaveText('Player 1: move 1 or more spaces');
    await expect(title).toBeInViewport({ ratio: 1 });
    expect(await board.boundingBox()).toEqual(start);
    await expect(cell(4, 0)).toHaveClass(/valid-move-cell/);
    await cell(4, 0).tap();
    await expect(title).toContainText('Player 2: place a ring');
    await cell(2, 3).tap();
    await expect(cell(2, 3)).toHaveAttribute('aria-pressed', 'true');
    await expect(title).toHaveText('Player 2: move 1 or more spaces');
    await expect(title).toBeInViewport({ ratio: 1 });
    await expect(cell(2, 0)).toHaveClass(/valid-move-cell/);
    await cell(2, 0).tap();
    const decline = guide.getByRole('button', { name: "Don't jump" });
    await expect(title).toHaveText('You can jump a stack');
    // Scroll just enough to read the choice while keeping the board visible.
    await decline.evaluate((el) => {
      window.scrollBy({
        top: el.getBoundingClientRect().bottom - innerHeight + 4,
        behavior: 'instant',
      });
    });
    await expect(board).toBeInViewport({ ratio: 1 });
    await expect(decline).toBeInViewport({ ratio: 1 });
    await decline.tap();
    await expect(title).toHaveText('Player 1: place a ring or move a stack');
    await expect(title).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-clock-1')).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
  });

  for (const [preset, coordinate] of [
    ['sq8-2h', 3],
    ['hex8-2h', 0],
  ] as const) {
    test(`${preset} chooses three rings after rotation with large text`, async ({ page }) => {
      await page.setViewportSize({ width: 320, height: 568 });
      await goToSandbox(page, '/sandbox?preset=' + preset);
      const board = page.getByTestId('board-view');
      await expect(board).toBeVisible();
      await page.evaluate(() => {
        document.documentElement.style.fontSize = '200%';
      });
      // Check before tapping. A locator tap would scroll a hidden cell into view.
      for (const size of [
        { width: 320, height: 568 },
        { width: 667, height: 375 },
        { width: 568, height: 320 },
      ]) {
        await page.setViewportSize(size);
        await expect(board).toBeInViewport({ ratio: 1 });
        await expect(page.getByTestId('turn-guide').getByRole('heading')).toBeInViewport({
          ratio: 1,
        });
      }

      const cell = board.locator(`button[data-x="${coordinate}"][data-y="${coordinate}"]`);
      await expect(cell).toBeVisible();
      await cell.tap();
      await expect(cell).toHaveAttribute('aria-pressed', 'true');
      await expect(board.locator('.valid-move-cell').first()).toBeVisible();

      // Check before tapping. A tap would scroll the count into view and move the board.
      const counts = page.getByRole('group', { name: 'Rings to place' });
      await expect(counts).toBeInViewport({ ratio: 1 });
      const three = counts.getByRole('button', { name: '3', exact: true });
      await three.tap();
      await expect(three).toHaveAttribute('aria-pressed', 'true');
      await board.locator('.valid-move-cell').first().tap();
      await expect(board.getByRole('button', { name: /Stack height 3, cap 3/ })).toBeVisible();
    });

    test(`${preset} on a short landscape screen takes the tap at the original point`, async ({
      page,
      browserName,
      isMobile,
    }) => {
      // Chromium can also model a toolbar returning without resizing the
      // physical display. All browsers get the same 344px of space at tap time.
      const width = 844;
      const height = 344;
      const bar = 46;
      const session = browserName === 'chromium' ? await page.context().newCDPSession(page) : null;
      const controls = 'Emulation.setSmallViewportHeightDifferenceOverride';
      await page.setViewportSize({ width, height: session && isMobile ? height + bar : height });
      await goToSandbox(page, '/sandbox?preset=' + preset);
      const cell = page
        .getByTestId('board-view')
        .locator(`button[data-x="${coordinate}"][data-y="${coordinate + 2}"]`);
      await expect(cell).toBeVisible();
      await page.evaluate(() => document.fonts.ready.then(() => undefined));
      await session?.send(controls, { difference: bar });
      const point = await cell.evaluate((element) => {
        const rect = element.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
      });
      await session?.send(controls, { difference: 0 });
      if (session && isMobile) await page.setViewportSize({ width, height });
      await expect(cell).toBeInViewport({ ratio: 1 });
      await page.touchscreen.tap(point.x, point.y);
      await expect(cell).toHaveAttribute('aria-pressed', 'true');
    });

    test(`${preset} shows the whole ring choice with large text after Undo`, async ({ page }) => {
      await page.setViewportSize({ width: 320, height: 480 });
      await goToSandbox(page, '/sandbox?preset=' + preset);
      const board = page.getByTestId('board-view');
      await expect(board).toBeVisible();
      await page.evaluate(() => {
        document.documentElement.style.fontSize = '200%';
      });
      const source = board.locator(`button[data-x="${coordinate}"][data-y="${coordinate}"]`);
      await source.tap();
      const counts = page.getByRole('group', { name: 'Rings to place' });
      const two = counts.getByRole('button', { name: '2', exact: true });
      // Reveal the whole choice without scrolling any landing off the top.
      // A locator tap would silently bring a missing destination back.
      await counts.evaluate((el) => {
        const below = el.getBoundingClientRect().bottom - window.innerHeight;
        if (below > 0) window.scrollBy({ top: Math.ceil(below), behavior: 'instant' });
      });
      await expect(counts).toBeInViewport({ ratio: 1 });
      await expect(board).toBeInViewport({ ratio: 1 });
      await two.tap();
      await expect(two).toHaveAttribute('aria-pressed', 'true');
      await expect(board).toBeInViewport({ ratio: 1 });
      await board.locator('.valid-move-cell').first().tap();
      await expect(source).toHaveAccessibleName(/marker/i);
      await page.getByRole('button', { name: 'Undo', exact: true }).tap();

      // Read the instruction from the top, before a tap can scroll the choices into view.
      const heading = page.getByTestId('turn-guide').getByRole('heading');
      await expect(heading).toHaveAccessibleName('Player 1: move 2 or more spaces');
      // Rounding a half-pixel position up can clip the top of the heading.
      await heading.evaluate((el) => {
        window.scrollTo({
          top: Math.floor(window.scrollY + el.getBoundingClientRect().top),
          behavior: 'instant',
        });
      });
      await expect(heading).toBeInViewport({ ratio: 1 });
      await expect(counts).toBeInViewport({ ratio: 1 });
      await expect(two).toHaveAttribute('aria-pressed', 'true');
      await expect(source).toHaveAttribute('aria-pressed', 'true');
    });

    for (const [width, height, taller] of [
      [375, 680, 700],
      [844, 500, 528],
    ] as const) {
      test(`${preset} at ${width}px keeps its target when the browser bar changes`, async ({
        page,
      }) => {
        await page.setViewportSize({ width, height });
        await goToSandbox(page, '/sandbox?preset=' + preset);
        const cell = page
          .getByTestId('board-view')
          .locator(`button[data-x="${coordinate}"][data-y="${coordinate}"]`);
        await expect(cell).toBeVisible();
        await page.evaluate(() => document.fonts.ready.then(() => undefined));
        const point = await cell.evaluate((element) => {
          const rect = element.getBoundingClientRect();
          return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
        });

        const underFinger = () =>
          cell.evaluate((element, { x, y }) => {
            const rect = element.getBoundingClientRect();
            return (
              rect.top >= 0 &&
              rect.left >= 0 &&
              rect.bottom <= innerHeight &&
              rect.right <= innerWidth &&
              element.contains(document.elementFromPoint(x, y))
            );
          }, point);
        await expect.poll(underFinger).toBe(true);

        // A locator tap would follow a moving target. Use the original screen point.
        await page.setViewportSize({ width, height: taller });
        await page.touchscreen.tap(point.x, point.y);
        await expect(cell).toHaveAttribute('aria-pressed', 'true');
        await page.setViewportSize({ width, height });
        await expect.poll(underFinger).toBe(true);
      });
    }
  }
});

test('keeps the waiting seat readable at double text size', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 });
  await goToSandbox(page, '/sandbox?preset=sq8-2h');
  const opponent = page.getByTestId('player-panel-2');
  const name = opponent.getByText('Player 2', { exact: true });
  await expect(name).toBeVisible();
  await page.evaluate(async () => {
    document.documentElement.style.fontSize = '200%';
    await document.fonts.ready;
  });
  await expect(opponent.getByRole('timer')).toBeVisible();
  // An ellipsis hides the seat number even when the full name is still in the DOM.
  await expect.poll(() => name.evaluate((el) => el.scrollWidth - el.clientWidth)).toBe(0);
});
