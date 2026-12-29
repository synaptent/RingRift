import { expect, test } from '@playwright/test';
import { selfPlayFixture } from '../utils/selfPlayDetail';

test('a corrupt recording leaves setup intact, then a complete hex8 recording scrubs without AI turns', async ({
  page,
}) => {
  const { detail } = selfPlayFixture();
  const db = { name: 'fixture', path: 'fixture', gameCount: 1, createdAt: null };
  let damaged = true;
  const errors: string[] = [];
  const moves: string[] = [];
  page.on('pageerror', (err) => errors.push(err.message));
  await page.addInitScript(() => {
    localStorage.setItem(
      'ringrift_onboarding',
      JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
    );
    localStorage.setItem('ringrift_sandbox_mode', 'debug');
    localStorage.setItem('ringrift_sandbox_sidebar_show_advanced', 'true');
  });
  await page.route('**/sandbox/ai/move*', (route) => {
    moves.push(route.request().url());
    return route.abort();
  });
  await page.route('**/api/selfplay/**', (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith('/databases'))
      return route.fulfill({ json: { success: true, databases: [db] } });
    if (path.endsWith('/games')) return route.fulfill({ json: { success: true, games: [detail] } });
    if (path.endsWith('/games/' + detail.gameId)) {
      const game = structuredClone(detail);
      if (damaged) game.moves[3].player = 8;
      return route.fulfill({ json: { success: true, game } });
    }
    return route.abort();
  });
  await page.goto('/sandbox');
  await page.getByText('More options').click();
  await page.getByRole('button', { name: 'Browse Self-Play Games' }).click();
  const dialog = page.getByRole('dialog', { name: 'Self-Play Game Browser' });
  await dialog.getByRole('button', { name: 'Load', exact: true }).click();
  await expect(dialog.getByRole('alert')).toContainText(/conflicts with the position at action 4/);
  await expect(page.getByTestId('board-view')).toHaveCount(0);
  damaged = false;
  await dialog.getByRole('button', { name: 'Retry' }).click();
  await expect(dialog).toHaveCount(0);
  const slider = page.getByRole('slider', { name: 'Move scrubber' });
  await expect(slider).toHaveValue(String(detail.totalMoves));
  await page.getByRole('button', { name: 'Jump to start', exact: true }).click();
  await expect(slider).toHaveValue('0');
  await page.getByRole('button', { name: 'Step forward', exact: true }).click();
  await expect(slider).toHaveValue('1');
  await page.getByRole('button', { name: 'Jump to end', exact: true }).click();
  await expect(slider).toHaveValue(String(detail.totalMoves));
  expect(moves).toEqual([]);
  expect(errors).toEqual([]);
});
