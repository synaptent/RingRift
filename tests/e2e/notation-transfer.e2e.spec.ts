import { expect, test } from '@playwright/test';
import { goToSandbox } from './helpers/test-utils';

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
