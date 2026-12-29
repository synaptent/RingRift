import { expect, test } from '@playwright/test';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { addStack, createTestGameState } from '../utils/fixtures';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.describe.configure({ retries: 0 });

test('a single landing plays once and Undo gives it back to the guest', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const state = createTestGameState({ currentPhase: 'movement', currentPlayer: 1 });
  addStack(state.board, { x: 0, y: 0 }, 1);
  state.players[0].ringsInHand--;
  for (const key of ['0,1', '1,1', '2,0']) state.board.collapsedSpaces.set(key, 2);
  state.players[1].territorySpaces = 3;
  const saved = {
    id: 'one-landing',
    name: 'One landing',
    createdAt: new Date().toISOString(),
    description: 'Only the neighbouring square is open.',
    boardType: state.boardType,
    playerCount: 2,
    source: 'custom',
    category: 'movement',
    tags: [],
    keepSeats: true,
    state: serializeGameState(state),
  };
  await goToSandbox(page, '/sandbox?preset=sq8-2h');
  await page.evaluate(
    ([key, value]) => localStorage.setItem(key, value),
    [CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify([saved])]
  );
  await openGameTools(page);
  await page.getByRole('button', { name: 'Load a position' }).click();
  await page.getByRole('button', { name: /My Scenarios/ }).click();
  await page.getByRole('button', { name: 'Load', exact: true }).click();
  const board = page.getByTestId('board-view');
  const cell = (x: number) => board.locator(`[data-x="${x}"][data-y="0"]`);
  const ring = /Stack height 1, cap 1, player 1/;
  await expect(cell(1)).toHaveAttribute('aria-label', ring);
  const log = page.getByTestId('move-history');
  await expect(log.getByTitle('Move 3: P1: No territory action')).toBeVisible();
  await info.attach('automatic-turn', { body: await log.screenshot(), contentType: 'image/png' });
  await page.getByRole('button', { name: 'Undo', exact: true }).click();
  await expect(cell(0)).toHaveAttribute('aria-label', ring);
  await info.attach('after-undo', { body: await board.screenshot(), contentType: 'image/png' });
  await cell(0).click();
  await expect(cell(1)).toHaveAttribute('aria-label', /Valid move target/);
  await cell(1).click();
  await expect(cell(1)).toHaveAttribute('aria-label', ring);
  await expect(log.getByTitle('Move 3: P1: No territory action')).toBeVisible();
  expect(errors).toEqual([]);
});
