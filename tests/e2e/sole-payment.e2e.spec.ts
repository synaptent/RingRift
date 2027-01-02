import { expect, test, type Page } from '@playwright/test';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { addMarker, addStack, createTestGameState } from '../utils/fixtures';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.describe.configure({ retries: 0 });

async function loadPosition(page: Page, state: ReturnType<typeof createTestGameState>) {
  const saved = {
    id: 'line-choice',
    name: 'Five in a row',
    createdAt: new Date().toISOString(),
    description: 'Take a line or pay for it.',
    boardType: state.boardType,
    playerCount: 2,
    source: 'custom',
    category: 'custom',
    tags: [],
    keepSeats: true,
    state: serializeGameState(state),
  };
  const preset = state.boardType === 'hex8' ? 'hex8-2h' : 'sq8-2h';
  await goToSandbox(page, '/sandbox?preset=' + preset);
  await page.evaluate(
    ([key, value]) => localStorage.setItem(key, value),
    [CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify([saved])]
  );
  await openGameTools(page);
  await page.getByRole('button', { name: 'Load a position' }).click();
  await page.getByRole('button', { name: /My Scenarios/ }).click();
  await page.getByRole('button', { name: 'Load', exact: true }).click();
}

for (const [name, height] of [
  ['Take c7–f7 for free', 2],
  ['Take b7–f7 for a ring', 1],
] as const) {
  test(`returns to the board after a saved line choice: ${name}`, async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const state = createTestGameState({ currentPlayer: 1, currentPhase: 'line_processing' });
    for (let x = 1; x <= 5; x++) addMarker(state.board, { x, y: 1 }, 1);
    addStack(state.board, { x: 5, y: 3 }, 1, 2);
    addStack(state.board, { x: 0, y: 0 }, 2, 2);
    for (const player of state.players) player.ringsInHand -= 2;
    await loadPosition(page, state);
    await page.setViewportSize({ width: 320, height: 480 });
    await page.addStyleTag({ content: 'html { font-size: 200% !important }' });

    const board = page.getByTestId('board-view');
    const guide = page.getByTestId('turn-guide');
    const choice = guide.getByRole('button', { name });
    // The board can still be shrinking to the phone's width. Scroll again once it has settled.
    await expect(async () => {
      await choice.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await expect(board).not.toBeInViewport({ timeout: 250 });
    }).toPass();
    await choice.click();
    await expect(guide.getByRole('heading')).toContainText('Player 2: place a ring');
    await expect(board.locator('button[data-x="5"][data-y="3"]')).toHaveAccessibleName(
      new RegExp(`Stack height ${height}, cap ${height}, player 1`)
    );
    await expect(board).toBeInViewport({ ratio: 0.99 });
  });
}

test('a saved line debt takes one ring, not the entire cap', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const state = createTestGameState({
    currentPhase: 'line_processing',
    currentPlayer: 1,
    pendingLineRewardElimination: true,
  });
  addStack(state.board, { x: 5, y: 4 }, 1, 2);
  state.players[0].ringsInHand -= 2;
  await loadPosition(page, state);
  const payer = page.getByTestId('board-view').locator('[data-x="5"][data-y="4"]');
  await expect(payer).toHaveAttribute('aria-label', /Stack height 1, cap 1, player 1/);
  const log = page.getByTestId('move-history');
  await expect(log.getByRole('listitem').filter({ hasText: /Remove 1 ring/ })).toHaveCount(1);
  await info.attach('line-payment', { body: await log.screenshot(), contentType: 'image/png' });
  expect(errors).toEqual([]);
});

async function loadFiveMarkers(page: Page, stacks: 1 | 2 = 2, crossing = false) {
  const state = createTestGameState({ currentPlayer: 1, currentPhase: 'movement' });
  for (const x of [1, 2, 3, 4]) addMarker(state.board, { x, y: 1 }, 1);
  if (crossing) {
    for (const y of [0, 2, 3, 4]) addMarker(state.board, { x: 5, y }, 1);
  }
  addStack(state.board, { x: 5, y: 1 }, 1, 2);
  if (stacks === 2) addStack(state.board, { x: 7, y: 0 }, 1, 3);
  addStack(state.board, { x: 0, y: 0 }, 2, 2);
  state.players[0].ringsInHand -= stacks === 2 ? 5 : 2;
  state.players[1].ringsInHand -= 2;
  await loadPosition(page, state);
}

async function playFiveMarkerLine(page: Page, crossing = false) {
  const board = page.getByTestId('board-view');
  const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
  await expect(cell(5, 1)).toHaveAccessibleName(/Stack height 2/);
  // At large text the load message covers this stack and takes the click.
  // It stays for as long as the pointer rests on it.
  await page.mouse.move(1, page.viewportSize()!.height - 1);
  await expect(page.getByText('Loaded scenario: Five in a row')).toHaveCount(0);
  await cell(5, 1).click();
  const landing = cell(crossing ? 7 : 5, 3);
  await expect(landing).toHaveClass(/valid-move-cell/);
  await landing.click();
  if (crossing) {
    const lines = page.getByRole('option', { name: /Line of 5/ });
    await expect(lines).toHaveCount(2);
    await lines.first().click();
  }
  const menu = page.getByRole('group', { name: 'Ways to take this line' });
  const buttons = menu.getByRole('button');
  await expect(buttons).toHaveCount(3);
  return { board, cell, landing, menu, buttons };
}

test('a load announcement leaves the first stack available at double text size', async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await loadFiveMarkers(page);
  await page.setViewportSize({ width: 320, height: 480 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  const notice = page.getByRole('status').filter({ hasText: 'Loaded scenario: Five in a row' });
  await expect(notice).toBeAttached();
  const board = page.getByTestId('board-view');
  const stack = board.locator('button[data-x="5"][data-y="1"]');
  await expect(stack).toHaveAccessibleName(/Stack height 2/);
  await board.evaluate((el) => el.scrollIntoView({ block: 'start', behavior: 'instant' }));
  // A locator click would wait out the confirmation and miss the blocked tap.
  const { x, y } = await stack.evaluate((el) => {
    const rect = el.getBoundingClientRect();
    return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
  });
  await page.mouse.click(x, y);
  await expect(board.locator('button[data-x="5"][data-y="3"]')).toHaveClass(/valid-move-cell/);
  await expect(page.getByText('Scenario: Five in a row', { exact: true })).toBeVisible();
});

test('choosing a line brings the board back for automatic payment and a free choice after Undo', async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await loadFiveMarkers(page, 1);
  await page.setViewportSize({ width: 320, height: 480 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  const choose = async (name: string) => {
    const { board, landing, menu } = await playFiveMarkerLine(page);
    const choice = menu.getByRole('button', { name });
    await choice.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(board).not.toBeInViewport();
    await choice.click();
    // Inspect the landing before another board or toolbar click can scroll.
    await expect(board).toBeInViewport({ ratio: 0.99 });
    return { landing, menu };
  };
  const paid = await choose('Take all 5 spaces for a ring');
  await expect(paid.landing).toHaveAccessibleName(/Stack height 1, cap 1, player 1/);
  await page.getByRole('button', { name: 'Undo', exact: true }).click();
  const free = await choose('Take 4 spaces for free (c7–f7)');
  await expect(free.menu).toHaveCount(0);
  await expect(free.landing).toHaveAccessibleName(/Stack height 2, cap 2, player 1/);
});

async function openLandscapeMenu(page: Page, crossing = false) {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
  await loadFiveMarkers(page, 2, crossing);
  await page.setViewportSize({ width: 667, height: 375 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const { board, menu, buttons } = await playFiveMarkerLine(page, crossing);
  await menu.evaluate((el) => el.scrollIntoView({ block: 'start', behavior: 'instant' }));
  await expect(buttons.first()).toBeInViewport();
  return { board, menu, buttons };
}

async function rotateToPortrait(page: Page) {
  await page.setViewportSize({ width: 320, height: 480 });
  await page.evaluate(async () => {
    for (let i = 0; i < 4; i++) {
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    }
  });
}

async function rotateWithTallMenu(page: Page) {
  const { menu } = await openLandscapeMenu(page);
  // Keep the menu taller than the screen through the rotation frames,
  // as when the labels have yet to wrap to the new column width.
  await menu.evaluate((el) => {
    el.style.minHeight = 'calc(100vh + 44px)';
  });
  await rotateToPortrait(page);
  return menu;
}

test('the line choices fit after a late resize in portrait', async ({ page }) => {
  const menu = await rotateWithTallMenu(page);
  await menu.evaluate((el) => el.style.removeProperty('min-height'));
  await expect(menu).toBeInViewport({ ratio: 1 });
});

test('the line choices fit when the browser scrolls along with a late label', async ({ page }) => {
  const { menu } = await openLandscapeMenu(page);
  // The landing can still scroll to the board. Wait until the menu keeps its place.
  await expect(async () => {
    const top = await menu.evaluate(async (el) => {
      el.scrollIntoView({ block: 'start', behavior: 'instant' });
      for (let i = 0; i < 2; i++) {
        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      }
      return el.getBoundingClientRect().top;
    });
    expect(Math.abs(top)).toBeLessThanOrEqual(1);
  }).toPass();
  // Changing min-height turns scroll anchoring off. Tall rows leave it on, as
  // labels do when they wrap: the browser then holds a label inside the menu.
  await menu.evaluate((el) => {
    el.style.gridAutoRows = 'calc((100vh + 12px) / 3)';
  });
  await rotateToPortrait(page);
  await menu.evaluate((el) => el.style.removeProperty('grid-auto-rows'));
  await expect(menu).toBeInViewport({ ratio: 1 });
});

for (const shift of [0, 32]) {
  test(`scroll anchoring leaves the offer displaced by ${shift}px before it fits`, async ({
    page,
  }) => {
    const menu = await rotateWithTallMenu(page);
    const movement = await menu.evaluate((el, delta) => {
      // Anchoring can compensate for the board resize while a heading still wraps.
      const top = el.getBoundingClientRect().top;
      const y = window.scrollY;
      document.body.style.paddingTop = `${80 + delta}px`;
      window.scrollTo({ top: y + 80, behavior: 'instant' });
      el.style.removeProperty('min-height');
      return el.getBoundingClientRect().top - top;
    }, shift);
    expect(Math.abs(movement - shift)).toBeLessThanOrEqual(1);
    await expect(menu).toBeInViewport({ ratio: 1 });
  });
}

test('a late resize leaves the reader where they scrolled after rotation', async ({ page }) => {
  const menu = await rotateWithTallMenu(page);
  const top = () => menu.evaluate((el) => el.getBoundingClientRect().top);
  const before = await top();
  await page.mouse.move(160, 240);
  await page.mouse.wheel(0, 80);
  await expect.poll(top).toBeCloseTo(before - 80, 0);
  const movement = await menu.evaluate(async (el) => {
    // The browser may scroll along to hold a label still as its row shrinks.
    // Only the guide's own scrolling counts here.
    document.documentElement.style.overflowAnchor = 'none';
    const y = window.scrollY;
    el.style.removeProperty('min-height');
    // Let the resize observer run before checking for an unwanted scroll.
    for (let i = 0; i < 2; i++) {
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    }
    return window.scrollY - y;
  });
  expect(movement).toBe(0);
});

for (const frames of [0, 1, 2]) {
  test(`the guide yields to a reader who scrolls ${frames} frames after rotation`, async ({
    page,
  }) => {
    const { menu } = await openLandscapeMenu(page);
    await menu.evaluate((el, wait) => {
      // Count only the guide's own scrolling, not layout shifts.
      document.documentElement.style.overflowAnchor = 'none';
      const layout = window.matchMedia('(orientation: portrait)');
      const nextFrame = () =>
        new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      layout.addEventListener('change', async () => {
        for (let i = 0; i < wait; i++) await nextFrame();
        // A wheel sent from the test would arrive some frames too late.
        el.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: 80 }));
        window.scrollBy({ top: 80, behavior: 'instant' });
        const y = window.scrollY;
        for (let i = 0; i < 6; i++) await nextFrame();
        document.body.dataset.moved = String(window.scrollY - y);
      });
    }, frames);
    await page.setViewportSize({ width: 320, height: 480 });
    await expect(page.locator('body')).toHaveAttribute('data-moved', '0');
  });
}

test('turning upright keeps the offer that appeared after choosing between lines', async ({
  page,
}) => {
  const { menu, buttons } = await openLandscapeMenu(page, true);
  // The board can push the price off screen. On a taller phone all three
  // choices can fit before the heading above them has finished wrapping.
  for (const [wide, high, width, height] of [
    [896, 550, 320, 480],
    [900, 600, 360, 520],
  ] as const) {
    await page.setViewportSize({ width: wide, height: high });
    const price = buttons.first();
    await price.evaluate((el) => el.scrollIntoView({ block: 'end', behavior: 'instant' }));
    await expect(price).toBeInViewport();
    await page.setViewportSize({ width, height });
    await expect(menu).toBeInViewport({ ratio: 1 });
  }
});

test('turning upright recovers an offer pushed below the screen by the board', async ({ page }) => {
  const { menu } = await openLandscapeMenu(page);
  await page.addStyleTag({
    content: `@media (orientation: portrait) {
      html { overflow-anchor: none }
      .game-table-board { min-height: 130vh }
    }`,
  });
  await page.setViewportSize({ width: 320, height: 480 });
  await expect(menu).toBeInViewport({ ratio: 1 });
});

test('turning upright recovers the offer when two visibility changes arrive together', async ({
  page,
}) => {
  // A busy browser can report that the offer left and came back in one call.
  await page.addInitScript(() => {
    const Native = window.IntersectionObserver;
    window.IntersectionObserver = class extends Native {
      constructor(callback: IntersectionObserverCallback, options?: IntersectionObserverInit) {
        super((entries, observer) => {
          const older = entries.map(({ target, isIntersecting }) => ({
            target,
            isIntersecting: !isIntersecting,
          }));
          callback([...(older as IntersectionObserverEntry[]), ...entries], observer);
        }, options);
      }
    };
  });
  const { menu } = await openLandscapeMenu(page);
  // Tall enough to push the offer off the screen wherever the page was scrolled.
  await page.addStyleTag({
    content: `@media (orientation: portrait) {
      html { overflow-anchor: none }
      .game-table-board { min-height: 200vh }
    }`,
  });
  await page.setViewportSize({ width: 320, height: 480 });
  await expect(menu).toBeInViewport({ ratio: 1 });
});

test('turning upright keeps the whole-line price and both free choices in view', async ({
  page,
}) => {
  const { board, menu, buttons } = await openLandscapeMenu(page);
  await page.setViewportSize({ width: 320, height: 480 });
  // Check all three before clicking. A locator click can scroll a hidden price into view.
  // Scrolling rounds to device pixels, even with fractional line heights.
  await expect
    .poll(() =>
      menu.evaluate((el) => {
        const { left, top, right, bottom } = el.getBoundingClientRect();
        return Math.max(-left, -top, right - window.innerWidth, bottom - window.innerHeight);
      })
    )
    .toBeLessThanOrEqual(1);
  await expect(buttons.first()).toHaveAccessibleName('Take all 5 spaces for a ring');
  await expect(buttons.nth(1)).toHaveAccessibleName('Take 4 spaces for free (b7–e7)');
  await expect(buttons.last()).toHaveAccessibleName('Take 4 spaces for free (c7–f7)');
  await buttons.first().click();
  await expect(board.getByRole('button', { name: /Remove 1 ring from this stack/ })).toHaveCount(2);
});

test('a phone shows the long line question without hiding the markers', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
  await loadFiveMarkers(page);
  await page.setViewportSize({ width: 320, height: 480 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const board = page.getByTestId('board-view');
  const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
  await expect(cell(5, 1)).toHaveAccessibleName(/Stack height 2/);
  await cell(5, 1).click();
  await expect(cell(5, 3)).toHaveClass(/valid-move-cell/);
  await cell(5, 3).click();
  const guide = page.getByTestId('turn-guide');
  const menu = page.getByRole('group', { name: 'Ways to take this line' });
  await expect(menu.getByRole('button')).toHaveCount(3);
  await expect(guide.getByRole('heading')).toBeInViewport({ ratio: 1 });
  await expect(guide.getByRole('heading')).toHaveText('Take all or part?');
  await expect(board).toBeInViewport({ ratio: 0.99 });
  await expect(cell(3, 1)).toHaveAccessibleName(/Show line choices/);
  await cell(3, 1).click();
  await expect(menu).toBeFocused();
  await expect(menu).toBeInViewport({ ratio: 0.99 });
});

test('a shared marker reveals both free ranges together at double text size', async ({ page }) => {
  await loadFiveMarkers(page);
  await page.setViewportSize({ width: 320, height: 568 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  await page.evaluate(() => document.fonts.ready.then(() => undefined));

  const { cell, menu, buttons } = await playFiveMarkerLine(page);
  await expect(cell(3, 1)).toHaveAttribute('data-decision-highlight', /.+/);
  await cell(3, 1).press('Enter');
  await expect(menu).toBeFocused();
  await expect(buttons.last()).toBeInViewport({ ratio: 1 });
  await expect(buttons.first()).toBeInViewport({ ratio: 1 });
});

test.describe('Leaving a corner unclaimed on a phone', () => {
  test.use({ hasTouch: true, viewport: { width: 320, height: 480 } });
  for (const boardType of ['square8', 'hex8'] as const) {
    test(
      boardType + ' returns to the next player without spending their first ring',
      async ({ page }) => {
        await page.emulateMedia({ reducedMotion: 'reduce' });
        const square = boardType === 'square8';
        const point = (x: number, y: number) => (square ? { x, y } : { x, y, z: -x - y });
        // Moving leaves the marker that seals the corner.
        const from = square ? point(6, 0) : point(4, -3);
        const state = createTestGameState({
          boardType,
          currentPlayer: 1,
          currentPhase: 'movement',
          rulesOptions: rulesForNewGame(boardType, 2),
          turnPoints: { points: [0, 0], ringsAtTurnStart: 0 },
          totalRingsInPlay: 48,
        });
        for (const pos of square ? [point(7, 1)] : [point(3, -4), point(3, -3)])
          addMarker(state.board, pos, 1);
        addStack(state.board, from, 1, 2);
        addStack(state.board, square ? point(3, 7) : point(-2, 4), 1, 3);
        addStack(state.board, square ? point(0, 0) : point(-3, 0), 2, 2);
        state.players[0].ringsInHand = 19;
        state.players[1].ringsInHand = 22;
        await loadPosition(page, state);
        await page.evaluate(() => {
          document.documentElement.style.fontSize = '200%';
        });
        const board = page.getByTestId('board-view');
        const cell = (x: number, y: number) =>
          board.locator(`button[data-x="${x}"][data-y="${y}"]`);
        await cell(from.x, from.y).tap();
        const landing = cell(from.x, from.y + 2);
        await expect(landing).toHaveClass(/valid-move-cell/);
        await landing.tap();
        const guide = page.getByTestId('turn-guide');
        const leave = guide.getByRole('button', { name: 'Leave it for now' });
        await expect(leave).toBeVisible();
        await expect(page.getByText('Loaded scenario: Five in a row')).toHaveCount(0);
        // Both answers must be visible before a tap can scroll either into view.
        await expect(guide.getByRole('heading')).toBeInViewport({ ratio: 1 });
        await expect(leave).toBeInViewport({ ratio: 1 });
        await expect(board).toBeInViewport({ ratio: 1 });

        // Align Leave with a high empty cell so the entire board scrolls out
        // of sight even with the shorter gap between the board and button.
        const target = square ? cell(3, 1) : cell(-3, 2);
        const { x, y } = await target.evaluate((el) => {
          const rect = el.getBoundingClientRect();
          const board = el.closest('[role="grid"]') as HTMLElement;
          return {
            x: rect.left + rect.width / 2,
            y: rect.top + rect.height / 2 - board.getBoundingClientRect().top,
          };
        });
        await leave.evaluate(
          (el, top) =>
            window.scrollBy({
              top: el.getBoundingClientRect().top + el.getBoundingClientRect().height / 2 - top,
              behavior: 'instant',
            }),
          y
        );
        await expect(board).not.toBeInViewport();
        await expect(leave).toBeInViewport({ ratio: 1 });
        // The guard ignores a repeat within 300 ms. Taking the first tap can last
        // longer on a busy machine, so let the page see both taps at the same time.
        await page.evaluate(() => {
          const now = performance.now();
          Object.defineProperty(window.Event.prototype, 'timeStamp', {
            configurable: true,
            get: () => now,
          });
        });
        await page.touchscreen.tap(x, y);
        await page.touchscreen.tap(x, y);
        await expect(guide.getByRole('heading')).toContainText('Player 2: place a ring');
        await expect(board).toBeInViewport({ ratio: 1 });
        await expect(target).toHaveAccessibleName(/Empty cell/);
        // Half a second later the same spot counts as a new tap.
        await page.evaluate(() => {
          const later = new Event('').timeStamp + 500;
          Object.defineProperty(window.Event.prototype, 'timeStamp', {
            configurable: true,
            get: () => later,
          });
        });
        await target.tap();
        await expect(target).toHaveAccessibleName(/Stack height 1, cap 1, player 2/);
      }
    );
  }
});
