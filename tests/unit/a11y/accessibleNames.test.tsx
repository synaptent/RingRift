/**
 * Accessible-name check for the main client screens (no extra dependency).
 *
 * Renders each screen and fails when
 *   1. a button, link, textbox, searchbox, checkbox, radio, combobox, slider, switch, tab or
 *      menuitem has no accessible name (a placeholder alone does not count), or
 *   2. an element with an onClick handler is not reachable by Tab: it must be a natively focusable
 *      tag (a, button, input, select, textarea, summary; an a needs href or tabindex), or have
 *      tabindex >= 0, or have tabindex = -1 inside a composite widget (role grid, listbox, menu,
 *      menubar, radiogroup, tablist, toolbar, tree, treegrid) that is itself tabbable or holds a
 *      tabindex >= 0 item (roving tabindex), or
 *   3. a non-native element with a role and an onClick has no onKeyDown/onKeyUp/onKeyPress handler.
 *
 * Not covered: that the key handler handles Enter/Space, that arrow keys really move roving
 * focus, tab order, focus traps, contrast and anything not rendered by the screens below.
 * Native controls (button, input, select, textarea, summary, a[href]) are not checked, even
 * with tabIndex -1, and neither is the disabled attribute.
 * Elements inside aria-hidden="true" and role presentation/none are skipped.
 */
import { act, fireEvent, render, screen, waitFor, within, cleanup } from '@testing-library/react';
import { BrowserRouter, MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';
// dom-accessibility-api is a dependency of @testing-library/dom (the library
// testing-library uses to compute names for getByRole), not a direct one.
import { computeAccessibleName } from 'dom-accessibility-api';

import HelpPage from '../../../src/client/pages/HelpPage';
import LobbyPage from '../../../src/client/pages/LobbyPage';
import LeaderboardPage from '../../../src/client/pages/LeaderboardPage';
import { ScenarioPickerModal } from '../../../src/client/components/ScenarioPickerModal';
import { SandboxGameConfig } from '../../../src/client/components/SandboxGameConfig';
import { ChoiceDialog } from '../../../src/client/components/ChoiceDialog';
import { VictoryModal } from '../../../src/client/components/VictoryModal';
import { GameHUD } from '../../../src/client/components/GameHUD';
import { BoardView } from '../../../src/client/components/BoardView';
import { gameApi, userApi } from '../../../src/client/services/api';
import * as scenarioLoader from '../../../src/client/sandbox/scenarioLoader';
import type { HUDViewModel } from '../../../src/client/adapters/gameViewModels';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';
import type {
  BoardState,
  GameResult,
  GameState,
  Player,
  PlayerChoice,
} from '../../../src/shared/types/game';

jest.mock('../../../src/client/services/api');
jest.mock('socket.io-client', () => ({
  io: jest.fn(() => ({
    io: { on: jest.fn(), off: jest.fn() },
    auth: {},
    connect: jest.fn(),
    on: jest.fn(),
    off: jest.fn(),
    emit: jest.fn(),
    disconnect: jest.fn(),
  })),
}));
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'test-user', username: 'Tester', rating: 1700 } }),
}));
jest.mock('../../../src/client/hooks/useDocumentTitle', () => ({ useDocumentTitle: jest.fn() }));
jest.mock('../../../src/client/sandbox/scenarioLoader', () => ({
  loadVectorScenarios: jest.fn(),
  loadCuratedScenarios: jest.fn(),
  loadCustomScenarios: jest.fn(),
  deleteCustomScenario: jest.fn(),
  filterScenarios: jest.fn((scenarios: unknown) => scenarios),
}));
jest.mock('../../../src/client/sandbox/statePersistence', () => ({
  importScenarioFromFile: jest.fn(),
  exportScenarioToFile: jest.fn(),
}));

// ---------------------------------------------------------------------------
// The check
// ---------------------------------------------------------------------------

const NAMED_ROLES = [
  'button',
  'link',
  'textbox',
  'searchbox',
  'checkbox',
  'radio',
  'combobox',
  'slider',
  'switch',
  'tab',
  'menuitem',
];

const NATIVELY_FOCUSABLE = new Set(['A', 'BUTTON', 'INPUT', 'SELECT', 'TEXTAREA', 'SUMMARY']);

function describeElement(el: Element): string {
  const text = (el.textContent ?? '').trim().replace(/\s+/g, ' ').slice(0, 40);
  const cls = (el.getAttribute('class') ?? '').split(/\s+/).slice(0, 3).join('.');
  const type = el.getAttribute('type') ? `[type=${el.getAttribute('type')}]` : '';
  const ph = el.getAttribute('placeholder')
    ? `[placeholder="${el.getAttribute('placeholder')}"]`
    : '';
  return `<${el.tagName.toLowerCase()}${type}${ph}${cls ? '.' + cls : ''}> "${text}"`;
}

function accessibleNameWithoutPlaceholder(el: Element): string {
  const placeholder = el.getAttribute('placeholder');
  if (placeholder !== null) el.removeAttribute('placeholder');
  try {
    return computeAccessibleName(el).trim();
  } finally {
    if (placeholder !== null) el.setAttribute('placeholder', placeholder);
  }
}

/** Interactive elements without a non-empty accessible name. */
function findUnnamedControls(root: HTMLElement = document.body): string[] {
  const seen = new Set<Element>();
  const problems: string[] = [];
  for (const role of NAMED_ROLES) {
    for (const el of within(root).queryAllByRole(role)) {
      if (seen.has(el)) continue;
      seen.add(el);
      if (accessibleNameWithoutPlaceholder(el) === '') {
        problems.push(`unnamed ${role}: ${describeElement(el)}`);
      }
    }
  }
  return problems;
}

function reactProps(el: Element): Record<string, unknown> | undefined {
  const key = Object.keys(el).find((k) => k.startsWith('__reactProps$'));
  return key
    ? ((el as unknown as Record<string, Record<string, unknown>>)[key] ?? undefined)
    : undefined;
}

const COMPOSITE_ROLES = [
  'grid',
  'listbox',
  'menu',
  'menubar',
  'radiogroup',
  'tablist',
  'toolbar',
  'tree',
  'treegrid',
];
const COMPOSITE_SELECTOR = COMPOSITE_ROLES.map((r) => `[role="${r}"]`).join(',');

function tabindexOf(el: Element): number | null {
  const raw = el.getAttribute('tabindex');
  if (raw === null) return null;
  const n = Number.parseInt(raw, 10);
  return Number.isNaN(n) ? null : n;
}

/**
 * Roving-tabindex check: a tabindex=-1 element is only reachable through a composite widget
 * (an ancestor with a composite role) that is itself in the Tab order or contains an element
 * that is (tabindex >= 0), so the arrow keys can move focus to the -1 item.
 */
function isManagedByComposite(el: Element): boolean {
  for (
    let c = el.parentElement?.closest(COMPOSITE_SELECTOR) ?? null;
    c;
    c = c.parentElement?.closest(COMPOSITE_SELECTOR) ?? null
  ) {
    if ((tabindexOf(c) ?? -1) >= 0) return true;
    if (Array.from(c.querySelectorAll('[tabindex]')).some((d) => (tabindexOf(d) ?? -1) >= 0)) {
      return true;
    }
  }
  return false;
}

/**
 * Elements with an onClick handler that a keyboard cannot reach or activate:
 *   - native A (needs href or tabindex), BUTTON, INPUT, SELECT, TEXTAREA, SUMMARY are reachable;
 *   - other tags need tabindex >= 0, or tabindex = -1 inside a composite widget (see above);
 *   - a non-native element with a role (other than presentation/none) also needs an
 *     onKeyDown/onKeyUp/onKeyPress handler.
 * Not covered: whether the key handler reacts to Enter/Space, focus order, and whether
 * a composite widget actually implements arrow-key navigation.
 */
function findUnfocusableClickTargets(root: HTMLElement = document.body): string[] {
  const problems: string[] = [];
  for (const el of Array.from(root.querySelectorAll('*'))) {
    const props = reactProps(el);
    if (typeof props?.onClick !== 'function') continue;
    if (NATIVELY_FOCUSABLE.has(el.tagName)) {
      if (el.tagName === 'A' && !el.hasAttribute('href') && !el.hasAttribute('tabindex')) {
        problems.push(`unfocusable click target: ${describeElement(el)}`);
      }
      continue;
    }
    // Pointer-only conveniences that duplicate a keyboard path are hidden from assistive tech.
    if (el.closest('[aria-hidden="true"]')) continue;
    const role = el.getAttribute('role');
    if (role === 'presentation' || role === 'none') continue;
    const tabindex = tabindexOf(el);
    if (tabindex === null || (tabindex < 0 && !isManagedByComposite(el))) {
      problems.push(`unfocusable click target: ${describeElement(el)}`);
      continue;
    }
    if (role && !props.onKeyDown && !props.onKeyUp && !props.onKeyPress) {
      problems.push(`click target without keyboard handler: ${describeElement(el)}`);
    }
  }
  return problems;
}

function findAllProblems(): string[] {
  return [...findUnnamedControls(), ...findUnfocusableClickTargets()];
}

// ---------------------------------------------------------------------------
// Fixtures (copied from the existing component tests)
// ---------------------------------------------------------------------------

function emptyBoard(): BoardState {
  return {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8',
  };
}

function createPlayers(): Player[] {
  return [
    {
      id: 'p1',
      username: 'Alice',
      playerNumber: 1,
      type: 'human',
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 5,
      eliminatedRings: 10,
      territorySpaces: 8,
    },
    {
      id: 'p2',
      username: 'Bob',
      playerNumber: 2,
      type: 'human',
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 3,
      eliminatedRings: 8,
      territorySpaces: 4,
    },
  ];
}

function createGameState(players: Player[]): GameState {
  return {
    id: 'game-1',
    boardType: 'square8',
    board: { ...emptyBoard(), eliminatedRings: { 1: 10, 2: 8 } },
    players,
    currentPhase: 'movement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'completed',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: players.length,
    totalRingsInPlay: 36,
    totalRingsEliminated: 18,
    victoryThreshold: 18,
    territoryVictoryThreshold: 33,
  };
}

function createGameResult(): GameResult {
  return {
    winner: 1,
    reason: 'ring_elimination',
    finalScore: {
      ringsEliminated: { 1: 10, 2: 8 },
      territorySpaces: { 1: 8, 2: 4 },
      ringsRemaining: { 1: 5, 2: 3 },
    },
  };
}

function createHUDViewModel(): HUDViewModel {
  return {
    phase: {
      phaseKey: 'movement',
      label: 'Movement Phase',
      description: 'Move a stack or capture opponent pieces',
      icon: '⚡',
      colorClass: 'bg-green-500',
      actionHint: 'Select your stack, then click a destination to move',
      spectatorHint: 'Player is choosing a move',
    },
    players: [
      {
        id: 'p1',
        username: 'Alice',
        playerNumber: 1,
        colorClass: 'bg-blue-500',
        isCurrentPlayer: true,
        isUserPlayer: true,
        timeRemaining: 120_000,
        ringStats: { inHand: 5, onBoard: 3, eliminated: 1, total: 9 },
        territorySpaces: 2,
        aiInfo: {
          isAI: false,
          difficulty: 0,
          difficultyLabel: '',
          difficultyColor: '',
          difficultyBgColor: '',
          aiTypeLabel: '',
        },
      },
      {
        id: 'p2',
        username: 'Bot',
        playerNumber: 2,
        colorClass: 'bg-red-500',
        isCurrentPlayer: false,
        isUserPlayer: false,
        timeRemaining: 90_000,
        ringStats: { inHand: 4, onBoard: 4, eliminated: 2, total: 10 },
        territorySpaces: 0,
        aiInfo: {
          isAI: true,
          difficulty: 3,
          difficultyLabel: 'Advanced · Minimax',
          difficultyColor: 'text-blue-300',
          difficultyBgColor: 'bg-blue-900/40',
          aiTypeLabel: 'Minimax',
        },
      },
    ],
    turnNumber: 3,
    moveNumber: 7,
    instruction: 'Select a stack to move.',
    connectionStatus: 'connected',
    isConnectionStale: false,
    isSpectator: false,
    spectatorCount: 1,
    subPhaseDetail: 'Sub-phase detail',
    decisionPhase: undefined,
  };
}

const choices = {
  line_order: {
    id: 'c1',
    gameId: 'game-1',
    playerNumber: 1,
    type: 'line_order',
    prompt: 'Choose which line to process first',
    timeoutMs: 30000,
    options: [
      {
        lineId: 'line-1',
        markerPositions: [
          { x: 0, y: 0 },
          { x: 1, y: 1 },
          { x: 2, y: 2 },
        ],
        moveId: 'move-1',
      },
      {
        lineId: 'line-2',
        markerPositions: [
          { x: 3, y: 0 },
          { x: 3, y: 1 },
          { x: 3, y: 2 },
          { x: 3, y: 3 },
        ],
        moveId: 'move-2',
      },
    ],
  },
  line_reward_option: {
    id: 'c2',
    gameId: 'game-1',
    playerNumber: 1,
    type: 'line_reward_option',
    prompt: 'Choose your line reward option',
    timeoutMs: 30000,
    options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
  },
  ring_elimination: {
    id: 'c3',
    gameId: 'game-1',
    playerNumber: 1,
    type: 'ring_elimination',
    prompt: 'Choose which stack to eliminate rings from',
    timeoutMs: 30000,
    options: [
      { stackPosition: { x: 2, y: 3 }, capHeight: 2, totalHeight: 4, moveId: 'move-3' },
      { stackPosition: { x: 5, y: 6 }, capHeight: 1, totalHeight: 3, moveId: 'move-4' },
    ],
  },
  region_order: {
    id: 'c4',
    gameId: 'game-1',
    playerNumber: 1,
    type: 'region_order',
    prompt: 'Choose which region to process first',
    timeoutMs: 30000,
    options: [
      {
        regionId: 'region-1',
        size: 5,
        representativePosition: { x: 1, y: 1 },
        moveId: 'move-5',
      },
      {
        regionId: 'region-2',
        size: 3,
        representativePosition: { x: 4, y: 4 },
        moveId: 'move-6',
      },
    ],
  },
  capture_direction: {
    id: 'c5',
    gameId: 'game-1',
    playerNumber: 1,
    type: 'capture_direction',
    prompt: 'Choose capture direction',
    timeoutMs: 30000,
    options: [
      {
        targetPosition: { x: 2, y: 2 },
        landingPosition: { x: 3, y: 3 },
        capturedCapHeight: 2,
      },
      {
        targetPosition: { x: 2, y: 4 },
        landingPosition: { x: 2, y: 5 },
        capturedCapHeight: 1,
      },
    ],
  },
} as unknown as Record<string, PlayerChoice>;

function scenario(id: string, name: string, category: string): LoadableScenario {
  return {
    id,
    name,
    description: `Description for ${name}`,
    category,
    boardType: 'square8',
    playerCount: 2,
    tags: [],
    difficulty: 'beginner',
    createdAt: '2025-01-01T00:00:00.000Z',
    source: 'custom',
    state: {},
  } as unknown as LoadableScenario;
}

function gameRow(overrides = {}) {
  return {
    id: 'game-1',
    boardType: 'square8',
    maxPlayers: 2,
    isRated: true,
    allowSpectators: true,
    status: 'waiting',
    timeControl: { type: 'blitz', initialTime: 600, increment: 0 },
    player1: { id: 'user-1', username: 'Player1', rating: 1500 },
    player1Id: 'user-1',
    player2Id: null,
    player3Id: null,
    player4Id: null,
    createdAt: new Date(),
    updatedAt: new Date(),
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// Screens
// ---------------------------------------------------------------------------

describe('accessible names on the main client screens', () => {
  let consoleErrorSpy: jest.SpyInstance;
  beforeAll(() => {
    consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterAll(() => consoleErrorSpy.mockRestore());

  beforeEach(() => {
    jest.clearAllMocks();
    localStorage.setItem('token', btoa(JSON.stringify({ userId: 'test-user' })));
    (scenarioLoader.loadCuratedScenarios as jest.Mock).mockResolvedValue([
      scenario('curated-1', 'Ring Placement Tutorial', 'basics'),
    ]);
    (scenarioLoader.loadVectorScenarios as jest.Mock).mockResolvedValue([
      scenario('vector-1', 'Capture Test', 'capture'),
    ]);
    (scenarioLoader.loadCustomScenarios as jest.Mock).mockReturnValue([
      scenario('custom-1', 'My Saved Game', 'custom'),
    ]);
    (gameApi.getGames as jest.Mock).mockResolvedValue({ games: [] });
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({ games: [] });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
      games: [gameRow(), gameRow({ id: 'game-2', maxPlayers: 3, player2Id: 'test-user' })],
    });
  });

  afterEach(() => {
    cleanup();
    localStorage.clear();
  });

  it('HelpPage', () => {
    render(
      <MemoryRouter>
        <HelpPage />
      </MemoryRouter>
    );
    expect(findAllProblems()).toEqual([]);
  });

  it('ScenarioPickerModal (open)', async () => {
    await act(async () => {
      render(<ScenarioPickerModal isOpen onClose={jest.fn()} onSelectScenario={jest.fn()} />);
    });
    await waitFor(() => expect(screen.getByRole('dialog')).toBeInTheDocument());
    await screen.findByText('Ring Placement Tutorial');
    expect(findAllProblems()).toEqual([]);
  });

  it('LobbyPage', async () => {
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    await screen.findAllByText(/Player1.s Game/);
    expect(findAllProblems()).toEqual([]);
  });

  it('LobbyPage (create-game form)', async () => {
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    await screen.findAllByText(/Player1.s Game/);
    fireEvent.click(screen.getByRole('button', { name: '+ Create Game' }));
    await screen.findByRole('button', { name: /Back to Lobby/ });
    expect(findAllProblems()).toEqual([]);
  });

  it('Sandbox setup (SandboxGameConfig)', () => {
    render(
      <MemoryRouter>
        <SandboxGameConfig
          config={{
            numPlayers: 2,
            boardType: 'square8',
            playerTypes: ['human', 'ai', 'ai', 'ai'],
            aiDifficulties: [5, 5, 5, 5],
          }}
          onConfigChange={jest.fn()}
          onPlayerTypeChange={jest.fn()}
          onAIDifficultyChange={jest.fn()}
          clockEnabled
          onClockEnabledChange={jest.fn()}
          timeControl={{ initialTimeMs: 600000, incrementMs: 0 }}
          onResetPlayerTimes={jest.fn()}
          onStartGame={jest.fn()}
          onQuickStartPreset={jest.fn()}
          onShowScenarioPicker={jest.fn()}
          onShowSelfPlayBrowser={jest.fn()}
          onShowIntro={jest.fn()}
          isBeginnerMode={false}
          onModeChange={jest.fn()}
          developerToolsEnabled
          isLoggedIn
          backendSandboxError={null}
        />
      </MemoryRouter>
    );
    fireEvent.click(screen.getByRole('button', { name: 'More options' }));
    expect(findAllProblems()).toEqual([]);
  });

  it.each(Object.keys(choices))('ChoiceDialog (%s)', (kind) => {
    render(<ChoiceDialog choice={choices[kind]} onSelectOption={jest.fn()} onCancel={jest.fn()} />);
    expect(findAllProblems()).toEqual([]);
  });

  it('VictoryModal', () => {
    const players = createPlayers();
    render(
      <VictoryModal
        isOpen
        gameResult={createGameResult()}
        players={players}
        gameState={createGameState(players)}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(findAllProblems()).toEqual([]);
  });

  it('GameHUD', () => {
    render(
      <MemoryRouter>
        <GameHUD
          viewModel={createHUDViewModel()}
          timeControl={{ type: 'rapid', initialTime: 600, increment: 0 }}
        />
      </MemoryRouter>
    );
    expect(findAllProblems()).toEqual([]);
  });

  it('BoardView', () => {
    render(
      <BoardView
        boardType="square8"
        board={emptyBoard()}
        onCellClick={jest.fn()}
        onShowKeyboardHelp={jest.fn()}
      />
    );
    expect(findAllProblems()).toEqual([]);
  });

  // LeaderboardPage is owned by another lane: its failures are reported here but not fixed.
  it('LeaderboardPage (known failure: the player search box has only a placeholder)', async () => {
    (userApi.getLeaderboard as jest.Mock).mockResolvedValue({
      users: [{ id: 'u1', username: 'TopPlayer', rating: 2100, gamesPlayed: 100, gamesWon: 75 }],
    });
    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );
    await screen.findByText('TopPlayer');
    const problems = findAllProblems();
    // Pinned known problem. If this fails because `problems` is now empty, the
    // search box was given a name: replace this expectation with
    // `expect(problems).toEqual([])` like the other screens.
    expect(problems).toEqual([expect.stringContaining('[placeholder="Search players..."]')]);
  });

  it('the check itself flags an unnamed button, a placeholder-only input and a bare click target', () => {
    render(
      <div>
        <button type="button">
          <svg />
        </button>
        <input type="text" placeholder="Search..." />
        <div onClick={() => undefined}>click me</div>
        <div onClick={() => undefined} tabIndex={-1}>
          standalone
        </div>
        <div onClick={() => undefined} tabIndex={0} role="button" onKeyDown={() => undefined}>
          ok
        </div>
        <div onClick={() => undefined} tabIndex={0} role="button">
          mouse only
        </div>
        <div role="listbox" aria-label="Roving">
          <div
            role="option"
            aria-selected
            onClick={() => undefined}
            tabIndex={0}
            onKeyDown={() => undefined}
          >
            active
          </div>
          <div
            role="option"
            aria-selected={false}
            onClick={() => undefined}
            tabIndex={-1}
            onKeyDown={() => undefined}
          >
            roving
          </div>
        </div>
        <button type="button" aria-label="Named" />
      </div>
    );
    expect(findAllProblems()).toEqual([
      expect.stringContaining('unnamed button: <button'),
      expect.stringContaining('unnamed textbox: <input'),
      expect.stringContaining('unfocusable click target: <div> "click me"'),
      expect.stringContaining('unfocusable click target: <div> "standalone"'),
      expect.stringContaining('click target without keyboard handler: <div> "mouse only"'),
    ]);
  });
});
