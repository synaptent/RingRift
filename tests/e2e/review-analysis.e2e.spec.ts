import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../../src/shared/engine/serviceMove';
import { goToSandbox } from './helpers/test-utils';

test.describe.configure({ retries: 0 });

// Same natural Hex8 win as the notation round-trip suite, not a declared result.
async function recording() {
  // The human sandbox schedules browser timers when a seat runs out of rings.
  // Load it from the same Vite server as the app, inside Chromium.
  const modulePath = '/sandbox/ClientSandboxEngine.ts';
  const { ClientSandboxEngine }: typeof import('../../src/client/sandbox/ClientSandboxEngine') =
    await import(modulePath);
  const game = new ClientSandboxEngine({
    config: { boardType: 'hex8', numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: {
      requestChoice: async (choice) => ({
        choiceId: choice.id,
        playerNumber: choice.playerNumber,
        choiceType: choice.type,
        selectedOption: choice.options[0],
      }) as never,
    },
  });
  let seed = 110;
  for (let i = 0; i < 512; i++) {
    const state = game.getGameState();
    if (state.gameStatus !== 'active') break;
    const legal = game.getValidMoves(state.currentPlayer);
    const recovery = legal.filter((m) => m.type === 'recovery_slide');
    const pool = recovery.length ? recovery : legal;
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    await game.applyCanonicalMove(pool[seed % pool.length]);
  }
  const { moveHistory, gameStatus, winner } = game.getGameState();
  return { moveHistory, gameStatus, winner };
}

for (const width of [375, 1280]) {
  test(`offline review request and reply at ${width}px`, async ({ page }, testInfo) => {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.setViewportSize({ width, height: 812 });
    await goToSandbox(page);
    const final = await page.evaluate(recording);
    expect(final.gameStatus).toBe('completed');
    expect(final.winner).toBeDefined();
    const file = serializeGameNotation({
      boardType: 'hex8',
      numPlayers: 2,
      moves: final.moveHistory,
      playerNames: { 1: 'Private Alice', 2: 'Private Bob' },
      gameStatus: final.gameStatus,
      ...(final.winner !== undefined && { winner: final.winner }),
    });
    const { moves, states, finalState } = replayGameNotation(file);
    const button = (name: string) => page.getByRole('button', { name, exact: true });
    await button('Import notation (.rgn)').click();
    await page.getByLabel('RingRift Game Notation input').fill(file);
    await button('Validate & Preview').click();
    await button('Review game').click();
    await page.getByText('Import analysis', { exact: true }).click();
    await page.context().setOffline(true);
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      button('Download analysis request').click(),
    ]);
    expect(download.suggestedFilename()).toBe('ringrift-hex8-review-request.json');
    const text = await readFile(await download.path(), 'utf8');
    expect(text).not.toMatch(/Private|timestamp|thinkTime|moveNumber/);
    const request = JSON.parse(text);
    expect(request).toMatchObject({ board: 'hex8', rules: 'classic-2p-no-swap' });
    expect(request.moves).toHaveLength(moves.length);
    expect(request.moves.map(moveMatchKey)).toEqual(moves.map(moveMatchKey));

    // Controlled response only: no checkpoint access or model claims in browser CI.
    const preferred = getValidMoves(states[0]).find(
      (m) => m.type === 'place_ring' && moveMatchKey(m) !== moveMatchKey(moves[0])
    );
    const reply = {
      ...request,
      values: [[0.5, -0.5], ...moves.slice(1).map(() => [0, 0]),
        finalState.winner === 1 ? [1, -1] : [-1, 1]],
      drops: [{ step: 1, player: 1, drop: 0.5, preferred }],
    };
    const input = page.getByLabel('Analysis file');
    await button('Jump to end').click();
    await input.setInputFiles({
      name: 'reply.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(reply)),
    });
    const chart = page.getByRole('img', { name: 'Player 1 value over time' });
    await expect(chart).toBeVisible();
    await expect(page.getByRole('img', { name: 'Player 2 value over time' })).toBeVisible();
    const drop = page.getByRole('button', { name: /Step 1.*Preferred:/ });
    await drop.click();
    await expect(page.getByRole('slider', { name: 'Move scrubber' })).toHaveValue('0');
    await expect(page.getByTestId('review-step')).toContainText('before the first move');
    await expect(page.getByText('Player 1: 0.50', { exact: true })).toBeVisible();
    const panel = page.locator('details').filter({ has: chart });
    await panel.evaluate((el) => el.scrollIntoView({ block: 'end' }));
    const dialog = page.getByRole('dialog', { name: 'Game review', exact: true });
    expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
    await expect(chart).toBeInViewport({ ratio: 1 });
    await testInfo.attach(`analysis-${width}`, {
      body: await panel.screenshot(),
      contentType: 'image/png',
    });
    await input.setInputFiles({
      name: 'request.json', mimeType: 'application/json', buffer: Buffer.from(text),
    });
    await expect(page.getByText(/Cannot read this analysis/)).toBeVisible();
    await expect(chart).toHaveCount(0);
    await button('Step forward').click();
    await expect(page.getByRole('slider', { name: 'Move scrubber' })).toHaveValue('1');
    expect(errors).toEqual([]);
  });
}
