import { test, expect, type Page } from '@playwright/test';
import { goToSandbox } from './helpers/test-utils';

const board = (page: Page) => page.getByTestId('board-view');
const cell = (page: Page, x: number, y: number) =>
  board(page).locator(`button[data-x="${x}"][data-y="${y}"]`);
const resume = (page: Page) => page.getByRole('button', { name: 'Continue the game' });

/** What a player sees of the position, without the time. */
const position = (page: Page) =>
  board(page)
    .locator('button[data-x]')
    .evaluateAll((cells) => cells.map((e) => e.getAttribute('aria-label')?.replace(/\..*/s, '')));

for (const [preset, first, landing, second] of [
  ['sq8-2h', [4, 3], [4, 0], [2, 3]],
  ['hex8-2h', [0, -2], [0, 0], [-2, 2]],
] as const) {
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
  await expect(page.getByRole('heading', { name: 'Start a game' })).toBeVisible();
  await expect(resume(page)).toHaveCount(0);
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
  await expect(guide).toContainText('Your turn: place a ring or move a stack', { timeout: 20_000 });
  await expect(cell(page, 4, 0).locator('[data-piece="stack"]')).toHaveCount(1);
  await expect(board(page).locator('[data-piece="stack"]')).toHaveCount(2);
});
