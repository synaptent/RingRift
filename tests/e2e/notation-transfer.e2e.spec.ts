import { expect, test } from '@playwright/test';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.describe.configure({ retries: 0 });

test('a guest can download, reopen, review and resume a game', async ({ page }, testInfo) => {
  const button = (name: string) => page.getByRole('button', { name, exact: true });
  await goToSandbox(page);
  await button('Import notation (.rgn)').click();
  await button('Load sample Hex8 game').click();
  await button('Review game').click();
  await button('Export notation').click();
  const notation = await page.getByLabel('Exported RingRift Game Notation').inputValue();
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    button('Download .rgn').click(),
  ]);
  expect(download.suggestedFilename()).toBe('ringrift-hex8.rgn');
  const file = testInfo.outputPath(download.suggestedFilename());
  await download.saveAs(file);

  // Start with an empty importer. A surviving preview must not stand in for the file.
  await page.reload();
  await page.getByText('You and a friend', { exact: true }).click();
  await button('Import notation (.rgn)').click();
  const input = page.getByLabel('RingRift Game Notation input');
  await expect(input).toHaveValue('');
  await page.getByLabel('Upload .rgn file').setInputFiles(file);
  await expect(input).toHaveValue(notation);
  await expect(page.getByTestId('notation-import-preview')).toContainText(
    'hex8 · 2 players · 9 moves · Still being played'
  );
  await button('Review game').click();
  await button('Step forward').click();
  await expect(page.getByTestId('review-step')).toContainText('placed a ring on e5');
  await button('Jump to end').click();
  await expect(page.getByRole('slider', { name: 'Move scrubber' })).toHaveValue('9');

  const board = page.getByTestId('board-view');
  const cell = (name: string) => board.locator(`button[aria-label^="Cell ${name}."]`);
  const checkOpening = async () => {
    await expect(cell('f5')).toHaveAttribute('aria-label', /Stack height 1, cap 1, player 1/);
    await expect(cell('c5')).toHaveAttribute('aria-label', /Stack height 1, cap 1, player 2/);
    await expect(cell('e5')).toHaveAttribute('aria-label', /Marker of player 1/);
    await expect(cell('d5')).toHaveAttribute('aria-label', /Marker of player 2/);
  };
  await checkOpening();
  await button('Back to import').click();
  await button('Load into Sandbox').click();
  await checkOpening();

  // Play the next placement and movement on the imported board as Player 1.
  await cell('e6').click();
  await expect(cell('e7')).toHaveAttribute('aria-label', /Valid move target/);
  await cell('e7').click();
  await expect(cell('e6')).toHaveAttribute('aria-label', /Marker of player 1/);
  await expect(cell('e7')).toHaveAttribute('aria-label', /Stack height 1, cap 1, player 1/);
});

test('only live play completes the empty steps of an imported turn', async ({ page }, testInfo) => {
  const button = (name: string) => page.getByRole('button', { name, exact: true });
  await goToSandbox(page);
  await page.getByText('You and a friend', { exact: true }).click();
  await button('Import notation (.rgn)').click();
  await page
    .getByLabel('RingRift Game Notation input')
    .fill('[Format "RGN/1"]\n[Board "hex8"]\n[Players "2"]\n\n1. P1:R e5\n2. P1:M e5-f5\n*');
  await button('Validate & Preview').click();
  await button('Review game').click();
  await button('Jump to end').click();
  await expect(page.getByRole('slider', { name: 'Move scrubber' })).toHaveValue('2');
  await button('Back to import').click();
  await button('Load into Sandbox').click();

  const board = page.getByTestId('board-view');
  await expect(board).toBeVisible();
  await openGameTools(page);
  const tools = page.getByTestId('sandbox-advanced-sidebar-panels');
  const scrubber = tools.getByLabel('Move scrubber');
  await expect(scrubber).toHaveValue('4');
  await expect(tools.getByTitle('Move 3: P1: No line action')).toBeVisible();
  await expect(tools.getByTitle('Move 4: P1: No territory action')).toBeVisible();
  await testInfo.attach('resumed-turn', {
    body: await tools.getByTestId('move-history').screenshot(),
    contentType: 'image/png',
  });

  // The next click belongs to Player 2, not to an empty phase of Player 1.
  const d5 = board.locator('button[aria-label^="Cell d5."]');
  await d5.click();
  await expect(d5).toHaveAttribute('aria-label', /Stack height 1, cap 1, player 2/);
  await expect(scrubber).toHaveValue('5');
  await button('Reset').click();
  await expect(scrubber).toHaveValue('4');
  await expect(d5).not.toHaveAttribute('aria-label', /Stack height/);
});

test('a declared draw is reviewable but cannot be resumed', async ({ page }) => {
  await goToSandbox(page);
  await page.getByRole('button', { name: 'Import notation (.rgn)' }).click();
  await page
    .getByLabel('RingRift Game Notation input')
    .fill('[Format "RGN/1"]\n[Board "hex8"]\n[Players "2"]\n\n1. P1:R e5 1/2-1/2');
  await page.getByRole('button', { name: 'Validate & Preview' }).click();
  await expect(page.getByTestId('notation-import-preview')).toContainText('Finished: a draw');
  await expect(page.getByRole('button', { name: 'Load into Sandbox' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Review game' }).click();
  await page.getByRole('button', { name: 'Jump to end' }).click();
  await expect(page.getByTestId('review-step')).toContainText('The file records a draw.');
  await expect(page.getByTestId('review-step')).toContainText('placed a ring on e5');
});
