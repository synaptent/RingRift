import { test, expect, type Page } from '@playwright/test';
import { goToSandbox } from './helpers/test-utils';

const board = (page: Page) => page.getByTestId('board-view');
const cell = (page: Page, x: number, y: number) =>
  board(page).locator(`button[data-x="${x}"][data-y="${y}"]`);
const resume = (page: Page) => page.getByRole('button', { name: 'Continue the game' });

/** The setup page offers nothing at first, so look at what the browser keeps. */
async function expectNoOffer(page: Page) {
  await expect(page.getByRole('heading', { name: 'Start a game' })).toBeVisible();
  expect(await page.evaluate(() => localStorage.getItem('ringrift:unfinished-game'))).toBeNull();
  await expect(resume(page)).toHaveCount(0);
}

/** What a player sees of the position, without the time. */
const position = (page: Page) =>
  board(page)
    .locator('button[data-x]')
    .evaluateAll((cells) => cells.map((e) => e.getAttribute('aria-label')));

type Cell = [x: number, y: number];

for (const [preset, first, landing, second] of [
  ['sq8-2h', [4, 3], [4, 0], [2, 3]],
  ['hex8-2h', [0, -2], [0, 0], [-2, 2]],
] satisfies [string, Cell, Cell, Cell][]) {
  test(`${preset} goes on after a reload in the middle of a turn`, async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await goToSandbox(page, `/sandbox?preset=${preset}`);
    const heading = page.getByTestId('turn-guide').getByRole('heading');
    await cell(page, ...first).click();
    await expect(heading).toContainText('move');
    await cell(page, ...landing).click();
    await expect(heading).toContainText('Player 2');
    await expect(cell(page, ...second)).toHaveClass(/valid-move-cell/);
    await cell(page, ...second).click();
    await expect(heading).toContainText('Player 2: move');
    const before = await position(page);
    expect(before).toContainEqual(expect.stringContaining('Stack height 1, cap 1, player 2'));
    const clock = page.getByTestId('player-clock-1');
    const time = await clock.textContent();

    await page.reload();
    await expect(page.getByRole('heading', { name: 'Your game is still here' })).toBeVisible();
    await resume(page).click();
    await expect(heading).toContainText('Player 2: move');
    expect(await position(page)).toEqual(before);
    await expect(clock).toHaveText(time!);

    // Undo goes back past the reload, to the empty board.
    const undo = page.getByRole('button', { name: 'Undo', exact: true });
    // Quick repeated taps are guarded, keys are not.
    await undo.press('Enter');
    await expect(heading).toContainText('Player 2: place');
    await undo.press('Enter');
    await expect(heading).toContainText('Player 1: move');
    await undo.press('Enter');
    await expect(heading).toContainText('Player 1: place');
    await expect(board(page).locator('[data-piece="stack"]')).toHaveCount(0);
    expect(errors).toEqual([]);
  });
}

test('the guided game goes on against the same opponent and is saved at its end', async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  const start = new Date('2027-01-02T12:00:00Z');
  await page.clock.install({ time: start });
  await goToSandbox(page, '/sandbox?preset=learn-basics');
  const guide = page.getByTestId('turn-guide');
  await cell(page, 4, 3).click();
  await expect(guide).toContainText('Now move');
  await page.clock.runFor(1000);
  await page.reload();
  await expect(page.getByText('against Best of two. The clock waits')).toBeVisible();

  // An hour away costs no time.
  await page.clock.fastForward('01:00:00');
  await resume(page).click();
  await expect(guide).toContainText('Now move');
  await expect(page.getByText('Best of two').first()).toBeVisible();
  await page.clock.fastForward('16:00');
  const result = page.getByTestId('victory-modal');
  await expect(result).toContainText('You ran out of time.');
  await expect(page.getByText('Game saved on this device')).toBeAttached();

  // A finished game is not offered again.
  await page.reload();
  await expectNoOffer(page);
});

test('a game left through the setup page can go on, and a new game replaces it', async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await goToSandbox(page, '/sandbox?preset=sq8-2h');
  await cell(page, 4, 3).click();
  await page.getByRole('button', { name: 'Change setup' }).first().click();
  await expect(resume(page)).toBeVisible();

  await page.getByRole('button', { name: 'Start the guided game' }).click();
  await expect(page.getByTestId('turn-guide')).toContainText('Your turn: place a ring');
  await cell(page, 0, 0).click();
  await expect(page.getByTestId('turn-guide')).toContainText('Now move');
  await page.reload();
  await expect(page.getByText('against Best of two')).toBeVisible();
});

test('a reload during the computer’s turn lets it play on', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await goToSandbox(page, '/sandbox?preset=learn-basics');
  const guide = page.getByTestId('turn-guide');
  await cell(page, 4, 3).click();
  await expect(guide).toContainText('Now move');
  // No pause here: the page goes away before the delayed write.
  await cell(page, 4, 0).click();
  await page.reload();
  await resume(page).click();
  // The computer picks its move at random and may jump the only stack.
  await expect(guide).toContainText('Your turn: place a ring', { timeout: 20_000 });
  await expect(guide).toContainText(/Computer placed \d/);
});

test('a reload while a line waits for its payment goes back one step, not a turn', async ({
  page,
}) => {
  await page.setViewportSize({ width: 375, height: 667 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.clock.install();
  await goToSandbox(page, '/sandbox?preset=sq8-2h');
  const heading = page.getByTestId('turn-guide').getByRole('heading');
  const skip = page.getByRole('button', { name: "Don't jump" });
  const place = async (player: number, x: number, y: number) => {
    await expect(heading).toContainText(`Player ${player}: place`);
    await expect(cell(page, x, y)).toHaveClass(/valid-move-cell/);
    await cell(page, x, y).press('Enter');
    await expect(heading).toContainText(`Player ${player}: move`);
  };
  const land = async (x: number, y: number) => {
    await expect(cell(page, x, y)).toHaveClass(/valid-move-cell/);
    await cell(page, x, y).press('Enter');
    await expect(heading).toHaveText(/jump a stack|: place|Pay for your line/);
    if (await skip.isVisible()) await skip.press('Enter');
  };
  for (const x of [1, 2, 3]) {
    await place(1, x, 4);
    await land(x, 5);
    await place(2, x, 1);
    await land(x, 0);
  }
  // With the page's clock standing still, the next step is not written before the question.
  await expect(heading).toContainText('Player 1: place');
  await page.clock.pauseAt((await page.evaluate(() => Date.now())) + 1000);
  await place(1, 4, 4);
  const before = await position(page);
  await cell(page, 4, 5).press('Enter');
  await page.clock.resume();
  await expect(heading).toHaveText('Pay for your line');
  await page.clock.fastForward(9000);
  const clock = page.getByTestId('player-clock-1');
  const leaving = await clock.innerText();
  await page.getByRole('link', { name: 'RingRift home' }).click();
  const nav = page.getByRole('navigation', { name: 'Main' });
  await nav.getByRole('button', { name: 'Open menu' }).click();
  await nav.getByRole('link', { name: 'Learn', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'How to play' })).toBeVisible();
  await nav.getByRole('button', { name: 'Open menu' }).click();
  await nav.getByRole('link', { name: 'Play', exact: true }).click();
  await expect(heading).toHaveText('Pay for your line');
  // Stop the clock so an older save cannot pass by counting down to the right time.
  await page.clock.pauseAt((await page.evaluate(() => Date.now())) + 9000);
  const time = await clock.innerText();
  expect(time).not.toBe(leaving);

  await page.goto('/sandbox');
  // Opening the page can need a timer. The setup page costs the player no time.
  await expect(async () => {
    await page.clock.runFor(500);
    await expect(resume(page)).toBeVisible({ timeout: 500 });
  }).toPass();
  await resume(page).click();
  await expect(heading).toContainText('Player 1: move');
  expect(await position(page)).toEqual(before);
  await expect(clock).toHaveText(time);
});

test('warns on a phone while the browser cannot save, until it can again', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 667 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.addInitScript(() => {
    const setItem = Storage.prototype.setItem;
    Storage.prototype.setItem = function (key, value) {
      if (key === 'ringrift:unfinished-game' && !('canSave' in window)) {
        throw new DOMException('full', 'QuotaExceededError');
      }
      setItem.call(this, key, value);
    };
  });
  await goToSandbox(page, '/sandbox?preset=sq8-2h');
  const warning = page.getByText('Keep this tab open. Your progress couldn’t be saved.');
  await cell(page, 4, 3).click();
  await expect(warning).toBeInViewport({ ratio: 1 });
  await cell(page, 4, 0).click();
  await expect(cell(page, 2, 3)).toHaveClass(/valid-move-cell/);
  await expect(warning).toBeVisible();

  await page.evaluate(() => Object.assign(window, { canSave: true }));
  await cell(page, 2, 3).click();
  await expect(warning).toHaveCount(0);
  await page.goto('/sandbox');
  await resume(page).click();
  await expect(page.getByTestId('turn-guide')).toContainText('Player 2: move');
});

test.describe('With the same browser open twice', () => {
  const rings = (page: Page) => board(page).locator('[data-piece="stack"]');

  /** One game in two tabs. The second has gone on with it by a whole turn. */
  async function twoTabs(idle: Page) {
    await idle.emulateMedia({ reducedMotion: 'reduce' });
    await goToSandbox(idle, '/sandbox?preset=sq8-2h');
    await cell(idle, 4, 3).click();
    await cell(idle, 4, 0).click();
    await expect(cell(idle, 2, 3)).toHaveClass(/valid-move-cell/);
    const active = await idle.context().newPage();
    await active.emulateMedia({ reducedMotion: 'reduce' });
    await expect(async () => {
      await active.goto('/sandbox');
      await expect(resume(active)).toBeVisible({ timeout: 1000 });
    }).toPass();
    await resume(active).click();
    await cell(active, 2, 3).click();
    await cell(active, 2, 0).click();
    await active.getByRole('button', { name: "Don't jump" }).click();
    await expect(active.getByTestId('turn-guide')).toContainText('Player 1');
    await expect(rings(active)).toHaveCount(2);
    return active;
  }

  test('closing an idle tab keeps the newer moves of the other', async ({ page: idle }) => {
    const active = await twoTabs(idle);
    await active.goto('about:blank');
    await idle.goto('about:blank');
    await active.goto('/sandbox');
    await resume(active).click();
    await expect(rings(active)).toHaveCount(2);
  });

  test('closing an idle tab keeps a newer game', async ({ page: idle }) => {
    const active = await twoTabs(idle);
    await active.getByRole('button', { name: 'Change setup' }).first().click();
    await active.getByRole('button', { name: 'Start the guided game' }).click();
    await cell(active, 0, 0).click();
    await expect(active.getByTestId('turn-guide')).toContainText('Now move');
    await active.goto('about:blank');
    await idle.goto('about:blank');
    await active.goto('/sandbox');
    await expect(active.getByText('against Best of two')).toBeVisible();
  });

  test('closing an idle tab does not bring back a finished game', async ({ page: idle }) => {
    const active = await twoTabs(idle);
    // A faked clock would run out in both tabs, so leave the active one two seconds.
    await active.goto('/');
    await active.evaluate(() => {
      const key = 'ringrift:unfinished-game';
      const kept = JSON.parse(localStorage.getItem(key) ?? '');
      kept.game.clock.times = { 1: 2000, 2: 2000 };
      localStorage.setItem(key, JSON.stringify(kept));
    });
    await active.goto('/sandbox');
    await resume(active).click();
    await expect(active.getByTestId('victory-modal')).toBeVisible();
    await expect(active.getByText('Game saved on this device')).toBeAttached();
    await active.goto('about:blank');
    await idle.goto('about:blank');
    await active.goto('/sandbox');
    await expectNoOffer(active);
  });
});
