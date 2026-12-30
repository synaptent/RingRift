import { expect, test, type Page } from '@playwright/test';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { addStack, createTestGameState } from '../utils/fixtures';
import { setUpSoleJump } from '../helpers/soleJump';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.describe.configure({ retries: 0 });

async function loadPosition(page: Page, state: ReturnType<typeof createTestGameState>) {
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
}

test('the only legal movement starts a jump without a press', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const state = createTestGameState({ currentPlayer: 1 });
  setUpSoleJump(state);
  await loadPosition(page, state);
  const log = page.getByTestId('move-history');
  const landing = page.getByTestId('board-view').locator('[data-x="2"][data-y="0"]');
  await expect(landing).toHaveAttribute('aria-label', /Stack height 3, cap 2, player 1/);
  await expect(log.getByRole('listitem').filter({ hasText: '×' })).toHaveCount(1);
  await info.attach('first-jump', { body: await log.screenshot(), contentType: 'image/png' });
  expect(errors).toEqual([]);
});

test('the only jump is logged and Undo leaves it for the guest', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const state = createTestGameState({ currentPhase: 'chain_capture', currentPlayer: 1 });
  state.chainCapturePosition = { x: 5, y: 0 };
  addStack(state.board, state.chainCapturePosition, 1, 2);
  addStack(state.board, { x: 6, y: 0 }, 2);
  state.players[0].ringsInHand -= 2;
  state.players[1].ringsInHand--;
  await loadPosition(page, state);
  const log = page.getByTestId('move-history');
  const jump = log.getByRole('listitem').filter({ hasText: '×' });
  await expect(jump).toHaveCount(1);
  const automatic = await jump.innerText();
  await info.attach('forced-jump', { body: await log.screenshot(), contentType: 'image/png' });
  await page.getByRole('button', { name: 'Undo', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Why is this forced?' })).toBeVisible();
  const landing = page.getByTestId('board-view').locator('[data-x="7"][data-y="0"]');
  await expect(landing).toHaveAttribute('aria-label', /Capture landing, valid move target/);
  await landing.click();
  await expect(jump).toHaveCount(1);
  expect(await jump.innerText()).toBe(automatic);
  expect(errors).toEqual([]);
});

test('a single landing plays once and Undo gives it back to the guest', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const state = createTestGameState({ currentPhase: 'movement', currentPlayer: 1 });
  addStack(state.board, { x: 0, y: 0 }, 1);
  state.players[0].ringsInHand--;
  for (const key of ['0,1', '1,1', '2,0']) state.board.collapsedSpaces.set(key, 2);
  state.players[1].territorySpaces = 3;
  await loadPosition(page, state);
  const board = page.getByTestId('board-view');
  const cell = (x: number) => board.locator(`[data-x="${x}"][data-y="0"]`);
  const ring = /Stack height 1, cap 1, player 1/;
  const log = page.getByTestId('move-history');
  const expectDecision = async () => {
    await expect(cell(1)).toHaveAttribute('aria-label', ring);
    await expect(log.getByRole('listitem')).toHaveCount(2);
    await expect(log.getByTitle('Move 2: P1: No line action')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Leave it for now' })).toBeVisible();
  };
  await expectDecision();
  await info.attach('automatic-turn', { body: await log.screenshot(), contentType: 'image/png' });
  await page.getByRole('button', { name: 'Undo', exact: true }).click();
  await expect(cell(0)).toHaveAttribute('aria-label', ring);
  await info.attach('after-undo', { body: await board.screenshot(), contentType: 'image/png' });
  await cell(0).click();
  await expect(cell(1)).toHaveAttribute('aria-label', /Valid move target/);
  await cell(1).click();
  await expectDecision();
  await page.getByRole('button', { name: 'Leave it for now' }).click();
  await expect(log.getByTitle('Move 3: P1: Skip Territory')).toBeVisible();
  expect(errors).toEqual([]);
});
