import { test, expect } from '@playwright/test';

test.describe.configure({ retries: 0 });
test.use({ serviceWorkers: 'block', viewport: { width: 375, height: 812 } });
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      'ringrift_onboarding',
      JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
    )
  );
});

for (const width of [375, 1280]) {
  test(`solve a direct puzzle link on the board at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 812 });
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto('/puzzles/hex8_2p_9aad35fe-868_56');
    const board = page.getByTestId('board-view');
    const path = page.getByTestId('chain-capture-path');
    const feedback = page.locator('section [role=status]').first();
    await page.getByRole('button', { name: 'Show solution' }).click();
    await expect(path.locator('line')).toHaveCount(3);
    await testInfo.attach(`solution-${width}`, {
      body: await board.screenshot({ animations: 'disabled' }),
      contentType: 'image/png',
    });
    await page.getByRole('button', { name: 'Restart', exact: true }).click();
    await expect(path).toHaveCount(0);
    for (const label of ['h4', 'h9', 'c4', 'f7']) {
      await board.locator('button[aria-label^="Cell ' + label + '."]').first().click();
      if (label === 'h9') await expect(feedback).toContainText('Correct first jump');
    }
    await expect(feedback).toContainText('Solved!');
    await page.getByRole('button', { name: 'Next puzzle' }).click();
    const next = page.getByRole('heading', { name: /Chain capture, puzzle 2 of 60/i });
    await expect(next).toBeVisible();
    expect(errors).toEqual([]);
  });
}

test('clear, ask for help and finish a chain using an accessible coordinate at a time', async ({
  page,
}) => {
  await page.goto('/puzzles');
  const board = page.getByTestId('board-view');
  const button = (name: string | RegExp) =>
    page.getByRole('button', { name, exact: typeof name === 'string' });
  const cell = (label: string) =>
    board.locator('button[aria-label^="Cell ' + label + '."]').first();
  const feedback = page.locator('section [role=status]').first();
  await expect(cell('h4')).toBeVisible();
  await cell('h4').click();
  await expect(feedback).toContainText('Selected h4');
  await page.keyboard.press('Escape');
  await expect(feedback).toContainText('Choose your stack');
  await expect(board.locator('button[aria-label*="valid move" i]')).toHaveCount(0);
  await board.press('?');
  await expect(page.getByRole('dialog', { name: 'Chain captures' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await button('Hint').press('Enter');
  await expect(feedback).toContainText('h4 to h9');
  await button('Restart').press('Enter');
  await expect(feedback).toContainText('Choose your stack');
  await page.getByText('Play by coordinate', { exact: true }).press('Enter');
  await button('Choose stack h4').press('Enter');
  await expect(page.getByText('Land from h4', { exact: true })).toBeFocused();
  for (const [from, to] of [
    ['h4', 'h9'],
    ['h9', 'c4'],
    ['c4', 'f7'],
  ]) {
    const choice = button(new RegExp('Land on ' + to + ','));
    await expect(choice).toBeVisible();
    await choice.press('Enter');
    if (to !== 'f7') {
      await expect(page.getByText('Land from ' + to, { exact: true })).toBeFocused();
      await cell(to).press('Escape');
      await expect(feedback).toContainText('Continue the chain from ' + to);
      await expect(button('Change stack')).toHaveCount(0);
    }
    await expect(page.getByText('Land from ' + from, { exact: true })).toHaveCount(0);
  }
  await expect(feedback).toContainText('Solved!');
  await expect(button('Next puzzle')).toBeFocused();
  await board.press('Escape');
  await expect(feedback).toContainText('Solved!');
  await button('Next puzzle').focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: /Chain capture, puzzle 2 of 60/i })).toBeFocused();
  await expect(feedback).toContainText('Choose your stack');
  await expect(page.getByText('0 of 3 captured')).toBeVisible();
  await page.goBack();
  await expect(page.getByRole('heading', { name: /Chain capture, puzzle 1 of 60/i })).toBeFocused();
});

test('unknown links, a broken download and an invalid puzzle have distinct recovery options', async ({
  page,
}) => {
  const alert = page.getByRole('alert');
  await page.goto('/puzzles?id=unknown');
  await expect(alert).toContainText('link does not match');
  await page.getByRole('button', { name: 'Open first puzzle' }).click();
  await expect(page.getByTestId('board-view')).toBeVisible();
  // StrictMode can start and abort a request before the page mounts.
  // Keep the service unavailable until the player sees the failure.
  let unavailable = true;
  await page.route('**/puzzles/hex8_2p_chain_capture.json', async (route) => {
    if (unavailable) return route.fulfill({ status: 503 });
    const response = await route.fetch();
    const json = await response.json();
    json.puzzles[0].solution.moves[0].player = 99;
    await route.fulfill({ response, json });
  });
  await page.goto('/puzzles');
  await expect(alert).toContainText('Could not load');
  unavailable = false;
  await page.getByRole('button', { name: 'Retry' }).click();
  await expect(alert).toContainText('invalid position or solution');
  await page.getByRole('button', { name: 'Next puzzle' }).click();
  await expect(page.getByTestId('board-view')).toBeVisible();
  await expect(page.getByText(/Puzzle 2 of 60/).first()).toBeVisible();
});
