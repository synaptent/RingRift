/**
 * E2E Test Utilities
 * ============================================================================
 *
 * Reusable helper functions for Playwright E2E tests.
 * These helpers abstract common operations like authentication, game creation,
 * and board interactions to make tests more readable and maintainable.
 */

import { Page, expect } from '@playwright/test';
import { HomePage, GamePage } from '../pages';

// ============================================================================
// Types
// ============================================================================

export interface TestUser {
  username: string;
  email: string;
  password: string;
}

export interface CreateGameOptions {
  boardType?: 'square8' | 'square19' | 'hexagonal';
  vsAI?: boolean;
  maxPlayers?: number;
  isRated?: boolean;
}

// ============================================================================
// Utility Helpers
// ============================================================================

/**
 * Generates unique user credentials for test isolation.
 * Each test run creates distinct users to avoid conflicts between parallel runs.
 */
export function generateTestUser(): TestUser {
  const timestamp = Date.now();
  const random = Math.floor(Math.random() * 1_000_000);
  const slug = `${timestamp}-${random}`;
  return {
    email: `e2e+${slug}@example.com`,
    username: `e2e-user-${slug}`,
    password: 'E2E_test_password_123!',
  };
}

/**
 * Wait for network to be idle (no pending requests for a period).
 * Useful after navigation or form submissions.
 */
export async function waitForNetworkIdle(page: Page, timeout = 5000): Promise<void> {
  await page.waitForLoadState('networkidle', { timeout });
}

/**
 * Waits for the backend API (behind the Vite dev proxy) to be ready.
 *
 * In dev/E2E runs, Playwright starts tests as soon as the Vite client is
 * available at http://localhost:5173, but the Express API on port 3000 may
 * still be connecting to Postgres/Redis. During this window, calls like
 * `/api/auth/register` will fail with a Vite proxy 500/ECONNREFUSED, which
 * surfaces in the UI as a generic "Request failed with status code 500".
 *
 * To make auth flows robust, we explicitly poll the backend `/ready`
 * readiness endpoint until we get a successful JSON response, indicating
 * that the backend is accepting requests and its critical dependencies are
 * available. We call the backend directly on its port (3000 in dev) instead
 * of going through the Vite proxy so that this check reflects real API
 * readiness, not just the client dev server being up.
 */
export async function waitForApiReady(page: Page, timeoutMs = 30_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  let lastError: unknown;

  while (Date.now() < deadline) {
    try {
      const apiBaseUrl = process.env.E2E_API_BASE_URL || 'http://localhost:3000';
      const url = `${apiBaseUrl.replace(/\/$/, '')}/ready`;
      const response = await page.request.get(url);
      if (response.ok()) {
        return;
      }
    } catch (err) {
      lastError = err;
    }

    // Small backoff before retrying
    await page.waitForTimeout(500);
  }

  throw new Error(
    `Backend API did not become ready within ${timeoutMs}ms` +
      (lastError ? ` (last error: ${String(lastError)})` : '')
  );
}

// ============================================================================
// Authentication Helpers
// ============================================================================

/**
 * Registers a new user via the registration form.
 * Waits for successful redirect to home page after registration.
 */
export async function registerUser(
  page: Page,
  username: string,
  email: string,
  password: string
): Promise<void> {
  await waitForApiReady(page);
  await page.goto('/register');
  await expect(page.getByRole('heading', { name: /create an account/i })).toBeVisible();

  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Username').fill(username);
  await page.getByLabel('Password', { exact: true }).fill(password);
  await page.getByLabel('Confirm password').fill(password);

  await page.getByRole('button', { name: /create account/i }).click();

  // Wait for redirect to authenticated home page
  await page.waitForURL('**/', { timeout: 30_000 });
  await expect(page.getByRole('button', { name: /sign out/i })).toBeVisible({ timeout: 10_000 });
}

/**
 * Logs in an existing user via the login form.
 * Waits for successful redirect to home page after login.
 */
export async function loginUser(page: Page, email: string, password: string): Promise<void> {
  await waitForApiReady(page);
  await page.goto('/login');
  await expect(page.getByRole('heading', { name: 'Sign in', exact: true })).toBeVisible();

  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Password', { exact: true }).fill(password);

  await page.getByRole('button', { name: /sign in/i }).click();

  // Wait for redirect to home
  await page.waitForURL('**/', { timeout: 30_000 });
  await expect(page.getByRole('button', { name: /sign out/i })).toBeVisible({ timeout: 10_000 });
}

/**
 * Logs out the current user and waits for the public shell to replace the
 * authenticated navigation. The app intentionally keeps the current public
 * route instead of forcing a redirect to /login.
 */
export async function logout(page: Page): Promise<void> {
  const logoutButton = page.getByRole('button', { name: /sign out/i });
  await expect(logoutButton).toBeVisible({ timeout: 10_000 });
  await logoutButton.click();

  await expect(logoutButton).toBeHidden({ timeout: 10_000 });
  await expect(page.getByRole('link', { name: /sign in/i }).first()).toBeVisible({
    timeout: 10_000,
  });
}

/**
 * Registers a new user and ensures they're logged in.
 * Convenience function that combines generateTestUser and registerUser.
 * Returns the user credentials for reference.
 */
export async function registerAndLogin(page: Page): Promise<TestUser> {
  const user = generateTestUser();
  await registerUser(page, user.username, user.email, user.password);

  // After registration, ensure we are in the authenticated shell and that the
  // correct username is rendered in the nav. The username element may be
  // hidden on smaller viewports due to responsive classes (e.g. `hidden sm:flex`),
  // so we assert presence within the nav rather than strict visibility.
  const homePage = new HomePage(page);
  await homePage.assertAuthenticated();
  await homePage.assertUsernameDisplayed(user.username);

  return user;
}

// ============================================================================
// Game Connection Helpers
// ============================================================================

/**
 * Waits for WebSocket connection to be established.
 */
export async function waitForWebSocketConnection(page: Page, timeout = 15_000): Promise<void> {
  await new GamePage(page).assertConnected(timeout);
}

/**
 * Waits for the game to be fully ready and interactive.
 * This includes board rendering and connection establishment.
 */
export async function waitForGameReady(page: Page, timeout = 20_000): Promise<void> {
  const gamePage = new GamePage(page);
  await gamePage.waitForReady(timeout);
}

// ============================================================================
// Game Action Helpers
// ============================================================================

/**
 * Creates a new game from the lobby and navigates to it.
 * Returns the game ID extracted from the URL.
 */
export async function createGame(page: Page, options: CreateGameOptions = {}): Promise<string> {
  const { boardType = 'square8', vsAI = true, isRated } = options;

  // Navigate to lobby
  await page.getByRole('link', { name: 'Lobby', exact: true }).click();
  await page.waitForURL('**/lobby', { timeout: 15_000 });

  // Verify lobby page loaded
  await expect(page.getByRole('heading', { name: /Game Lobby/i })).toBeVisible({ timeout: 10_000 });

  // Open create game form
  await page.getByRole('button', { name: /\+ Create Game/i }).click();
  await expect(page.getByRole('heading', { name: /Create Backend Game/i })).toBeVisible({
    timeout: 5_000,
  });

  // Configure board type if not default
  if (boardType !== 'square8') {
    const boardSelect = page.locator('#create-boardType');
    await boardSelect.selectOption(boardType);
  }

  // Ordinary browser tests use the real service with a model-free level.
  // Missing-model and downgrade behaviour have separate consent tests.
  if (vsAI) await page.locator('#create-aiDifficulty').selectOption('2');

  const ratedCheckbox = page.getByRole('checkbox', { name: /Rated game/i });

  // When an explicit isRated flag is provided, honour it regardless of
  // vsAI so tests can drive both rated and unrated configurations.
  if (typeof isRated === 'boolean') {
    const currentlyChecked = await ratedCheckbox.isChecked();
    if (isRated && !currentlyChecked) {
      await ratedCheckbox.check();
    } else if (!isRated && currentlyChecked) {
      await ratedCheckbox.uncheck();
    }
  } else if (vsAI) {
    // For backend AI games without an explicit override, the server does not
    // allow rated games. The lobby defaults to "Rated game" checked, so when
    // vsAI=true we explicitly uncheck that box to create an unrated AI game.
    if (await ratedCheckbox.isChecked()) {
      await ratedCheckbox.uncheck();
    }
  }

  // Submit game creation with configured settings (human vs AI)
  await page.getByRole('button', { name: /^Create Game$/i }).click();

  // Wait for redirect to game page
  await page.waitForURL('**/game/**', { timeout: 30_000 });

  // Verify board is rendered. Allow extra time for backend game +
  // WebSocket/session initialisation in slower environments.
  await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });

  // Extract game ID from URL
  const url = page.url();
  const match = url.match(/\/game\/([a-zA-Z0-9-]+)/);
  if (!match) {
    throw new Error(`Could not extract game ID from URL: ${url}`);
  }

  return match[1];
}

/**
 * Creates a backend game from the lobby after registering a user.
 * This is a convenience function that combines registration and game creation.
 * Returns the game URL.
 */
export async function createBackendGameFromLobby(page: Page): Promise<string> {
  await registerAndLogin(page);
  await createGame(page);
  return page.url();
}

/**
 * Joins an existing game by ID.
 */
export async function joinGame(page: Page, gameId: string): Promise<void> {
  await page.goto(`/game/${gameId}`);
  await waitForGameReady(page);
}

/**
 * Makes a move by clicking source and destination cells.
 * Used in movement and capture phases.
 *
 * @param from - Source position in "x,y" format (e.g., "3,4")
 * @param to - Destination position in "x,y" format (e.g., "5,4")
 */
export async function makeMove(page: Page, from: string, to: string): Promise<void> {
  const boardView = page.getByTestId('board-view');

  // Parse positions
  const [fromX, fromY] = from.split(',').map(Number);
  const [toX, toY] = to.split(',').map(Number);

  const destCell = boardView.locator(`button[data-x="${toX}"][data-y="${toY}"]`);

  // The backend host auto-selects a forced movement source. Avoid toggling
  // that selection off when the requested destination is already canonical.
  if (await destCell.evaluate((cell) => cell.classList.contains('valid-move-cell'))) {
    await destCell.click();
    return;
  }

  const sourceCell = boardView.locator(`button[data-x="${fromX}"][data-y="${fromY}"]`);
  await sourceCell.click();
  await expect(destCell).toHaveClass(/valid-move-cell/, { timeout: 10_000 });
  await destCell.click();
}

/**
 * Places a piece at the specified position during ring placement phase.
 * Clicks on a valid placement target highlighted on the board.
 *
 * @param position - Position in "x,y" format (e.g., "0,3")
 */
export async function placePiece(page: Page, position: string): Promise<void> {
  const boardView = page.getByTestId('board-view');
  const [x, y] = position.split(',').map(Number);

  // Find and click the cell at the specified position
  const cell = boardView.locator(`button[data-x="${x}"][data-y="${y}"]`);
  await cell.click();
  await confirmRingPlacementIfPrompted(page);
}

/** Completes either dialog-based or inline click-to-accumulate ring placement. */
export async function confirmRingPlacementIfPrompted(page: Page): Promise<void> {
  const placementDialog = page.getByTestId('ring-placement-count-overlay');
  const placementPrompted = await placementDialog
    .waitFor({ state: 'visible', timeout: 1_000 })
    .then(() => true)
    .catch(() => false);
  if (placementPrompted) {
    await placementDialog.getByRole('button', { name: 'Place', exact: true }).click();
    await expect(placementDialog).toHaveCount(0);
  } else {
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
    await page.keyboard.press('Enter');
  }
}

/**
 * Clicks on a valid placement target (highlighted cell) during ring placement.
 * This is useful when you want to click any valid target without specifying position.
 */
export async function clickValidPlacementTarget(page: Page): Promise<void> {
  const validTargetSelector = '[data-testid="board-view"] .valid-move-cell';

  // Wait for valid targets to appear
  await page.waitForSelector(validTargetSelector, {
    state: 'visible',
    timeout: 25_000,
  });

  const targetCell = page.locator(validTargetSelector).first();
  await targetCell.click();
  await confirmRingPlacementIfPrompted(page);
}

// ============================================================================
// Board State Assertions
// ============================================================================

/**
 * Asserts the state of specific cells on the board.
 *
 * @param expectedCells - Map of position (e.g., "3,4") to expected state
 *                        States can be: "empty", "P1", "P2", etc.
 */
export async function assertBoardState(
  page: Page,
  expectedCells: Record<string, string>
): Promise<void> {
  const boardView = page.getByTestId('board-view');

  for (const [position, expectedState] of Object.entries(expectedCells)) {
    const [x, y] = position.split(',').map(Number);
    const cell = boardView.locator(`button[data-x="${x}"][data-y="${y}"]`);

    if (expectedState === 'empty') {
      // Check cell has no ring/stack indicators
      await expect(cell.locator('[data-player]')).toHaveCount(0);
    } else {
      // Check cell has expected player's piece
      const playerIndicator = cell.locator(`[data-player="${expectedState}"]`);
      await expect(playerIndicator).toBeVisible();
    }
  }
}

/**
 * Asserts which player's turn it is.
 *
 * @param playerNumber - Expected player number (1, 2, 3, or 4)
 */
export async function assertPlayerTurn(page: Page, playerNumber: number): Promise<void> {
  const turnIndicator = page.locator('text=/Turn/i');
  await expect(turnIndicator).toBeVisible();

  // Check for player number in the turn indicator or HUD
  const playerText = page.locator(`text=/P${playerNumber}/i`);
  await expect(playerText).toBeVisible({ timeout: 5_000 });
}

/**
 * Asserts the current game phase.
 *
 * @param phase - Expected phase name (e.g., "ring_placement", "movement", "capture")
 */
export async function assertGamePhase(page: Page, phase: string): Promise<void> {
  // The phase is displayed in the header or HUD
  const phaseText = page.locator(`text=/${phase}/i`);
  await expect(phaseText).toBeVisible({ timeout: 5_000 });
}

/**
 * Asserts that a move was logged in the game event log.
 *
 * @param movePattern - Regex pattern to match in the move log (e.g., /P1.*placed/)
 */
export async function assertMoveLogged(page: Page, movePattern: RegExp): Promise<void> {
  const gameLog = page.getByTestId('game-event-log');
  await gameLog.scrollIntoViewIfNeeded();
  await expect(gameLog).toBeVisible({ timeout: 15_000 });
  // Wait for "Recent moves" section to appear
  const recentMoves = gameLog.getByText('Recent moves', { exact: true });
  await recentMoves.evaluate((heading) => {
    const eventLog = heading.closest<HTMLElement>('[data-testid="game-event-log"]');
    if (eventLog) {
      const logRect = eventLog.getBoundingClientRect();
      const headingRect = heading.getBoundingClientRect();
      eventLog.scrollTop = Math.max(0, eventLog.scrollTop + headingRect.top - logRect.top - 12);
    }
  });
  await recentMoves.scrollIntoViewIfNeeded();
  await expect(recentMoves).toBeVisible({
    timeout: 15_000,
  });

  // Check only the Recent moves list, excluding the neighbouring system log.
  const moveEntry = recentMoves
    .locator('xpath=following-sibling::ul[1]')
    .locator('li')
    .filter({ hasText: movePattern });
  await expect(moveEntry).toBeVisible({ timeout: 10_000 });
}

/** Turns developer mode on before the page loads. Production builds hide its switch until then. */
export async function rememberDeveloperMode(page: Page): Promise<void> {
  await page.addInitScript(() => localStorage.setItem('ringrift_sandbox_mode', 'debug'));
}

/** Opens "More" beside a local game, where the log, the move list and the switches are. */
export async function openGameTools(page: Page): Promise<void> {
  const tools = page.getByTestId('sandbox-advanced-sidebar-panels');
  if (!(await tools.evaluate((element) => (element as HTMLDetailsElement).open))) {
    await tools.locator('summary').first().click();
  }
  await expect(tools).toHaveAttribute('open', '');
}

/**
 * Waits for the game log to show recent moves.
 */
export async function waitForMoveLog(page: Page, timeout = 15_000): Promise<void> {
  const gameLog = page.getByTestId('game-event-log');
  const recentMoves = gameLog.getByText('Recent moves', { exact: true });
  await gameLog.scrollIntoViewIfNeeded();
  await expect(gameLog).toBeVisible({ timeout });
  await recentMoves.evaluate((heading) => {
    const eventLog = heading.closest<HTMLElement>('[data-testid="game-event-log"]');
    if (eventLog) {
      const logRect = eventLog.getBoundingClientRect();
      const headingRect = heading.getBoundingClientRect();
      eventLog.scrollTop = Math.max(0, eventLog.scrollTop + headingRect.top - logRect.top - 12);
    }
  });
  await recentMoves.scrollIntoViewIfNeeded();
  await expect(recentMoves).toBeVisible({ timeout });
}

// ============================================================================
// Navigation Helpers
// ============================================================================

/**
 * Navigates to the lobby page.
 */
export async function goToLobby(page: Page): Promise<void> {
  await page.getByRole('link', { name: 'Lobby', exact: true }).click();
  await page.waitForURL('**/lobby', { timeout: 10_000 });
  await expect(page.getByRole('heading', { name: /Game Lobby/i })).toBeVisible();
}

/**
 * Navigates to the sandbox page.
 */
export async function goToSandbox(page: Page, url = '/sandbox'): Promise<void> {
  await page.addInitScript(
    ({ onboardingKey, onboardingValue, advancedSidebarKey }) => {
      try {
        if (window.location.pathname.startsWith('/sandbox')) {
          window.localStorage.setItem(onboardingKey, onboardingValue);
          window.localStorage.setItem(advancedSidebarKey, 'true');
        }
      } catch {
        // Ignore storage failures in locked-down browser contexts.
      }
    },
    {
      onboardingKey: 'ringrift_onboarding',
      onboardingValue: JSON.stringify({
        hasSeenWelcome: true,
        hasCompletedFirstGame: true,
        gamesPlayed: 1,
      }),
      advancedSidebarKey: 'ringrift_sandbox_sidebar_show_advanced',
    }
  );

  await page.goto(url);

  const setupHeading = page.getByRole('heading', { name: 'Start a game' });
  const boardView = page.getByTestId('board-view');

  if (/[?&]preset=/.test(url)) {
    await waitForSandboxPreset(page);
  } else {
    await expect(setupHeading.or(boardView)).toBeVisible({ timeout: 30_000 });
  }

  // The web fonts can change where lines break. If they arrive between a touch and its
  // click, the button has moved and the click misses it.
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
}

/**
 * Start a local game against level 2 from the setup screen, as a new guest would.
 * The guided game has its own opponent on the device, so tests of the service use this.
 */
export async function startAgainstLevel2(
  page: Page,
  board: 'square8' | 'hex8',
  rules: 'Standard' | 'Starter' = 'Standard'
): Promise<void> {
  await page.goto('/sandbox');
  // Fonts that arrive between aiming and clicking move the page, and the click misses.
  await expect(page.getByRole('heading', { name: 'Start a game' })).toBeVisible({
    timeout: 30_000,
  });
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  await page.locator(`input[type="radio"][value="${board}"]`).check({ force: true });
  await page.getByRole('radio', { name: /^Level 2,/ }).check({ force: true });
  if (rules === 'Starter') {
    await page.getByRole('button', { name: 'More options', exact: true }).click();
    await page.getByRole('radio', { name: /^Starter/ }).check({ force: true });
  }
  await page.getByRole('button', { name: 'Start game' }).click();
}

/** On the setup screen, start a game for two people sharing this device. */
export async function startSharedDeviceGame(page: Page): Promise<void> {
  await page.getByText('You and a friend', { exact: true }).click();
  await page.getByRole('button', { name: 'Start game' }).click();
}

/** On the setup screen, start a game against the computer at one level. */
export async function startComputerGame(page: Page, level: number): Promise<void> {
  await page.getByText('You and the computer', { exact: true }).click();
  await page.getByText(String(level), { exact: true }).click();
  await page.getByRole('button', { name: 'Start game' }).click();
}

/** Resolve a preset's opponent choice explicitly before using the board. */
export async function waitForSandboxPreset(page: Page): Promise<void> {
  const boardView = page.getByTestId('board-view');
  // Presets can name a private checkpoint. These board and replay scenarios
  // explicitly consent if that opponent is missing, before the first turn.
  const choice = page.getByRole('dialog', { name: 'Choose your opponent' });
  await expect(boardView.or(choice)).toBeVisible({ timeout: 30_000 });
  if (await choice.isVisible()) {
    await choice.getByRole('button', { name: 'Play a weaker opponent' }).click();
  }
  await expect(boardView).toBeVisible({ timeout: 30_000 });
}

/**
 * Navigates to a specific game by ID.
 */
export async function goToGame(page: Page, gameId: string): Promise<void> {
  await page.goto(`/game/${gameId}`);
  await waitForGameReady(page);
}

/**
 * Navigates to the root route ("/") and waits for whichever shell is appropriate
 * for the current authentication state:
 *
 * The root route is the public landing page for both authenticated users and
 * guests, so assert the brand link that both show.
 */
export async function goToHome(page: Page): Promise<void> {
  await page.goto('/');
  await expect(page.getByRole('link', { name: 'RingRift', exact: true })).toBeVisible({
    timeout: 10_000,
  });
}

// ============================================================================
// Error Handling Helpers
// ============================================================================

/**
 * Checks if an error message is displayed on the page.
 */
export async function assertErrorMessage(page: Page, errorPattern: RegExp): Promise<void> {
  // Both the elimination score and the low clock use red text. Check the
  // actual error surfaces, including accessible alerts and form errors.
  const errorElement = page.locator(
    '[role="alert"], [aria-invalid="true"], [data-testid*="error"], [class*="error"]'
  );
  await expect(errorElement.filter({ hasText: errorPattern })).toBeVisible({ timeout: 10_000 });
}

/**
 * Checks that no error messages are displayed.
 */
export async function assertNoErrors(page: Page): Promise<void> {
  const errorElement = page
    .locator('[role="alert"]:visible, [data-testid$="-error"]:visible')
    .or(page.getByText('Board rendering error', { exact: true }));
  await expect(errorElement).toHaveCount(0);
}

// ============================================================================
// Multi-Player Helpers (for multiple browser contexts)
// ============================================================================

import type { Browser, BrowserContext } from '@playwright/test';

/**
 * Context holder for a player in multiplayer tests.
 */
export interface PlayerContext {
  context: BrowserContext;
  page: Page;
  user: TestUser;
}

/**
 * Result of setting up a multiplayer game with two players.
 */
export interface MultiplayerGameSetup {
  player1: PlayerContext;
  player2: PlayerContext;
  gameId: string;
}

/**
 * Creates a new browser context with a fresh session.
 * Useful for testing multi-player scenarios.
 */
export async function createFreshContext(page: Page): Promise<BrowserContext> {
  const browser = page.context().browser();
  if (!browser) {
    throw new Error('Browser not available');
  }
  return browser.newContext();
}

/**
 * Creates a multiplayer game context with two registered players.
 * Player 1 creates the game, Player 2 joins it.
 *
 * @param browser - The Playwright Browser instance
 * @returns Promise containing both player contexts and the game ID
 *
 * @example
 * ```typescript
 * test('multiplayer scenario', async ({ browser }) => {
 *   const { player1, player2, gameId } = await setupMultiplayerGame(browser);
 *   // Both players are now in the same game
 *   await player1.page.close();
 *   await player2.page.close();
 * });
 * ```
 */
export async function setupMultiplayerGame(browser: Browser): Promise<MultiplayerGameSetup> {
  // Create two independent browser contexts
  const context1 = await browser.newContext();
  const context2 = await browser.newContext();
  const page1 = await context1.newPage();
  const page2 = await context2.newPage();

  // Generate unique users
  const user1 = generateTestUser();
  const user2 = generateTestUser();

  // Register and login both players
  await registerUser(page1, user1.username, user1.email, user1.password);
  await registerUser(page2, user2.username, user2.email, user2.password);

  // Player 1 creates a game
  await page1.getByRole('link', { name: 'Lobby', exact: true }).click();
  await page1.waitForURL('**/lobby', { timeout: 15_000 });
  await expect(page1.getByRole('heading', { name: /Game Lobby/i })).toBeVisible({
    timeout: 10_000,
  });

  await page1.getByRole('button', { name: /\+ Create Game/i }).click();
  await expect(page1.getByRole('heading', { name: /Create Backend Game/i })).toBeVisible({
    timeout: 5_000,
  });

  await page1.getByRole('button', { name: /^Create Game$/i }).click();
  await page1.waitForURL('**/game/**', { timeout: 30_000 });

  // Wait for Player 1's game view to be fully ready (board + connected HUD).
  const p1GamePage = new GamePage(page1);
  await p1GamePage.waitForReady(30_000);

  // Extract game ID
  const url = page1.url();
  const match = url.match(/\/game\/([a-zA-Z0-9-]+)/);
  if (!match) {
    throw new Error(`Could not extract game ID from URL: ${url}`);
  }
  const gameId = match[1];

  // Player 2 joins the game and waits for a fully ready view.
  await page2.goto(`/game/${gameId}`);
  const p2GamePage = new GamePage(page2);
  await p2GamePage.waitForReady(20_000);

  return {
    player1: { context: context1, page: page1, user: user1 },
    player2: { context: context2, page: page2, user: user2 },
    gameId,
  };
}

/**
 * Coordinates a turn between two players in a multiplayer game.
 * The current player makes a move, then we wait for the waiting player
 * to see the update via WebSocket.
 *
 * @param currentPlayer - The page of the player making the move
 * @param waitingPlayer - The page of the player waiting for the move
 * @param move - The move to make (from/to positions in "x,y" format)
 *
 * @example
 * ```typescript
 * await coordinateTurn(player1Page, player2Page, { from: '3,4', to: '5,4' });
 * ```
 */
export async function coordinateTurn(
  currentPlayer: Page,
  waitingPlayer: Page,
  move: { from: string; to: string }
): Promise<void> {
  const boardView = currentPlayer.getByTestId('board-view');

  // Parse positions
  const [fromX, fromY] = move.from.split(',').map(Number);
  const [toX, toY] = move.to.split(',').map(Number);

  // Make the move on current player's page
  const sourceCell = boardView.locator(`button[data-x="${fromX}"][data-y="${fromY}"]`);
  await sourceCell.click();

  const destCell = boardView.locator(`button[data-x="${toX}"][data-y="${toY}"]`);
  await destCell.click();

  // Wait for WebSocket to propagate the move to the waiting player
  // We look for the move to appear in their game log
  await waitingPlayer.waitForTimeout(2000); // Initial delay for WebSocket sync
  await waitForMoveLog(waitingPlayer, 15_000);
}

/**
 * Waits for a specific player's turn on a page.
 *
 * @param page - The page to check
 * @param playerNumber - The player number (1, 2, 3, or 4)
 * @param timeout - Maximum time to wait in milliseconds
 */
export async function waitForTurn(
  page: Page,
  playerNumber: number,
  timeout = 30_000
): Promise<void> {
  await expect(page.locator(`text=/P${playerNumber}/i`)).toBeVisible({ timeout });
}

/**
 * Checks if it's currently a specific player's turn.
 *
 * @param page - The page to check
 * @param playerNumber - The player number to check for
 * @returns true if it's that player's turn
 */
export async function isPlayerTurn(page: Page, playerNumber: number): Promise<boolean> {
  try {
    const turnIndicator = page.locator(`text=/P${playerNumber}/i`);
    return await turnIndicator.isVisible();
  } catch {
    return false;
  }
}

/**
 * Makes a ring placement move by clicking first valid target.
 * Useful during ring_placement phase of multiplayer games.
 *
 * @param page - The page to make the placement on
 * @param timeout - Maximum time to wait for valid targets
 */
export async function makeRingPlacement(page: Page, timeout = 25_000): Promise<void> {
  const validTargetSelector = '[data-testid="board-view"] .valid-move-cell';

  await page.waitForSelector(validTargetSelector, {
    state: 'visible',
    timeout,
  });

  const targetCell = page.locator(validTargetSelector).first();
  await targetCell.click();
}

/**
 * Cleans up multiplayer game contexts.
 * Call this in afterEach to properly close browser contexts.
 *
 * @param setup - The multiplayer game setup to clean up
 */
export async function cleanupMultiplayerGame(setup: MultiplayerGameSetup): Promise<void> {
  await setup.player1.context.close();
  await setup.player2.context.close();
}

// ============================================================================
// Test Fixture Helpers
// ============================================================================

export type FixtureScenario =
  | 'line_processing'
  | 'territory_processing'
  | 'chain_capture_choice'
  | 'near_victory_elimination'
  | 'near_victory_territory';

export interface CreateFixtureGameOptions {
  scenario: FixtureScenario;
  isRated?: boolean;
  /** Registered opponent to persist as Player 2 for multiplayer fixtures. */
  secondPlayerUsername?: string;
  /**
   * Optional short timeout for decision phase (milliseconds).
   * Used for testing timeout behavior without long waits.
   * Valid range: 1000-60000ms.
   */
  shortTimeoutMs?: number;
  /**
   * Optional short warning time before timeout (milliseconds).
   * Valid range: 500-30000ms.
   */
  shortWarningBeforeMs?: number;
}

export interface FixtureGameResult {
  gameId: string;
  scenario: FixtureScenario;
}

/**
 * Creates a fixture game via the test API endpoint.
 * This bypasses normal game flow to set up specific game states for testing.
 *
 * Available scenarios:
 * - 'line_processing': Game in line processing decision phase
 * - 'territory_processing': Game in territory processing decision phase
 * - 'chain_capture_choice': Game in chain capture choice phase
 * - 'near_victory_elimination': Game one marker landing away from elimination victory
 * - 'near_victory_territory': Game one region resolution away from territory victory
 *
 * NOTE: Only available in test/development environments.
 *
 * @param page - Playwright page with authenticated session
 * @param options - Fixture configuration
 * @returns The created game ID and scenario
 *
 * @example
 * ```typescript
 * const { gameId } = await createFixtureGame(page, { scenario: 'near_victory_elimination' });
 * await page.goto(`/game/${gameId}`);
 * // Player can now make the winning move
 * ```
 */
export async function createFixtureGame(
  page: Page,
  options: CreateFixtureGameOptions
): Promise<FixtureGameResult> {
  const apiBaseUrl = process.env.E2E_API_BASE_URL || 'http://localhost:3000';
  const url = `${apiBaseUrl.replace(/\/$/, '')}/api/games/fixtures/decision-phase`;
  const token = await page.evaluate(() => window.localStorage.getItem('token'));

  if (!token) {
    throw new Error('Cannot create fixture game without an authenticated browser token');
  }

  const response = await page.request.post(url, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
    data: {
      scenario: options.scenario,
      isRated: options.isRated ?? false,
      ...(options.secondPlayerUsername !== undefined && {
        secondPlayerUsername: options.secondPlayerUsername,
      }),
      ...(options.shortTimeoutMs !== undefined && { shortTimeoutMs: options.shortTimeoutMs }),
      ...(options.shortWarningBeforeMs !== undefined && {
        shortWarningBeforeMs: options.shortWarningBeforeMs,
      }),
    },
  });

  if (!response.ok()) {
    const body = await response.text();
    throw new Error(`Failed to create fixture game: ${response.status()} - ${body}`);
  }

  const json = await response.json();

  if (!json.success || !json.data?.gameId) {
    throw new Error(`Unexpected fixture response: ${JSON.stringify(json)}`);
  }

  return {
    gameId: json.data.gameId,
    scenario: json.data.scenario,
  };
}

/**
 * Creates a near-victory fixture game and navigates to it.
 * This sets up a game state where Player 1 is one capture away from
 * winning by ring elimination.
 *
 * The fixture places:
 * - Player 1 one-ring stack at (3,3)
 * - Player 2 marker at (4,3)
 * - Player 1 has victoryThreshold - 1 elimination credits
 * - Game in 'movement' phase, Player 1's turn
 *
 * @param page - Playwright page with authenticated session
 * @returns The game ID
 *
 * @example
 * ```typescript
 * const gameId = await createNearVictoryGame(page);
 * // Game is now ready - make the winning marker landing at (4,3)
 * await makeMove(page, '3,3', '4,3');
 * // Victory modal should appear
 * ```
 */
export async function createNearVictoryGame(page: Page): Promise<string> {
  const { gameId } = await createFixtureGame(page, {
    scenario: 'near_victory_elimination',
    isRated: false,
  });

  await page.goto(`/game/${gameId}`);
  await waitForGameReady(page);

  return gameId;
}
