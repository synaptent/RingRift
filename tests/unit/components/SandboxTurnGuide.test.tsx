import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { getTurnGuide } from '../../../src/client/components/game/turnGuide';
import { SandboxTurnGuide } from '../../../src/client/components/sandbox/SandboxTurnGuide';
import {
  lastTurnScore,
  toSandboxVictoryViewModel,
} from '../../../src/client/components/sandbox/lastTurnScore';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import type { GameState, Move } from '../../../src/shared/types/game';
import {
  addStack,
  createTestGameState,
  createTestMove,
  createTestPlayer,
} from '../../utils/fixtures';

it('explains a marker payment after a complete reply including automatic phase records', async () => {
  const game = new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerKinds: ['human', 'human'],
      rulesOptions: rulesForNewGame('square8', 2),
    },
    interactionHandler: { requestChoice: jest.fn() },
  });
  // As in the engine scoring example, the single ring landing back on h5
  // disappears, leaving the stack on h3. Play the reply by hand as well.
  for (const [x, y, toX, toY, count] of [
    [7, 4, 7, 2, 1],
    [6, 5, 0, 5, 2],
    [1, 4, 7, 4, 1],
    [3, 7, 3, 6, 1],
  ]) {
    expect(await game.tryPlaceRings({ x, y }, count)).toBe(true);
    await game.handleHumanCellClick({ x: toX, y: toY });
  }
  expect(game.getGameState().currentPlayer).toBe(1);
  expect(lastTurnScore(game.getGameState(), (step) => game.getStateAtMoveIndex(step))).toEqual({
    points: 1,
    text: 'Your last turn: 1 ring out × 1 stack = 1 point.',
  });
});

function position(rings = 2, stacks = 3) {
  const moves: Move[] = [
    { ...createTestMove(1), type: 'move_stack' },
    { ...createTestMove(1), type: 'eliminate_rings_from_stack' },
    { ...createTestMove(2), type: 'place_ring' },
    { ...createTestMove(2), type: 'move_stack' },
  ];
  const frame = (step: number, score: number, out: number, start: number) =>
    createTestGameState({
      players: [createTestPlayer(1, { eliminatedRings: out }), createTestPlayer(2, { type: 'ai' })],
      rulesOptions: { scoring: 'multiplier', pointsTarget: 48 },
      currentPlayer: step === 2 ? 2 : 1,
      currentPhase: step === 1 ? 'territory_processing' : 'ring_placement',
      moveHistory: moves.slice(0, step),
      turnPoints: { points: [score, 0], ringsAtTurnStart: start },
    });
  const earned = rings * stacks;
  const before = frame(1, 4, 2 + rings - 1, 2);
  const after = frame(2, 4 + earned, 2 + rings, 0);
  for (let x = 0; x < stacks; x++) addStack(after.board, { x, y: 0 }, 1);
  addStack(after.board, { x: 4, y: 4 }, 2);
  const live = frame(4, 4 + earned, 2 + rings, 2 + rings);
  addStack(live.board, { x: 0, y: 0 }, 1);
  const at = (step: number): GameState | null => [null, before, after][step] ?? null;
  return { before, after, live, at };
}

it('shows the pre-reply calculation alongside the computer turn only when guiding the player', () => {
  const { live, at } = position();
  const props = {
    state: live,
    engine: { getStateAtMoveIndex: at },
    nameOf: (seat: number) => (seat === 1 ? 'You' : 'Computer'),
    guide: { title: 'Your turn', text: 'Place a ring.', topic: null },
    paused: false,
    playing: false,
    showLastTurn: true,
    beginner: true,
  };
  const { rerender } = render(<SandboxTurnGuide {...props} />);
  const guide = screen.getByTestId('turn-guide');
  expect(guide).toHaveTextContent('Computer placed 1 ring and moved a stack.');
  expect(guide).toHaveTextContent('Your last turn: 2 rings out × 3 stacks = 6 points.');
  // The total is 10. The phone cue reports only the six points just earned.
  expect(screen.getByText('+6 pts')).toHaveAttribute('aria-hidden', 'true');
  const gain = screen.getByText(/^Your last turn:/);
  const reply = screen.getByText(/^Computer placed/);
  expect(
    screen.getByRole('status').compareDocumentPosition(gain) & Node.DOCUMENT_POSITION_FOLLOWING
  ).toBeTruthy();
  expect(gain.compareDocumentPosition(reply) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  rerender(<SandboxTurnGuide {...props} beginner={false} />);
  expect(guide).not.toHaveTextContent('Your last turn');
  expect(screen.queryByText('+6 pts')).toBeNull();
  expect(guide).toHaveTextContent('Computer placed 1 ring and moved a stack.');
  rerender(<SandboxTurnGuide {...props} playing />);
  expect(guide).not.toHaveTextContent('Your last turn');
  rerender(<SandboxTurnGuide {...props} showLastTurn={false} />);
  expect(guide).not.toHaveTextContent('Computer placed');
  expect(guide).not.toHaveTextContent('Your last turn');
  rerender(<SandboxTurnGuide {...props} paused playing />);
  expect(guide).toHaveTextContent('Pausing after this turn');
  expect(guide).not.toHaveTextContent('Your last turn');
});

it('explains a takeover without hiding points or later actions', () => {
  const { live, at, after } = position();
  const from = { x: 0, y: 0 };
  const to = { x: 2, y: 3 };
  live.moveHistory[2].to = from;
  live.moveHistory[3].from = from;
  live.moveHistory[3].to = to;
  live.board.stacks.clear();
  addStack(live.board, to, 2);
  const props = {
    state: live,
    placementTargets: [to],
    engine: { getStateAtMoveIndex: at },
    nameOf: () => 'Computer',
    guide: { title: 'Your turn', text: 'Place a ring.', topic: null },
    paused: false,
    playing: false,
    showLastTurn: true,
    beginner: true,
  };
  const { rerender } = render(<SandboxTurnGuide {...props} />);
  const guide = screen.getByTestId('turn-guide');
  expect(guide).toHaveTextContent('Computer put its ring on top, so it could move your stack.');
  expect(guide).toHaveTextContent('To take it back, press the stack on c5, then press it again.');
  expect(
    screen
      .getByText(/^Your last turn:/)
      .compareDocumentPosition(screen.getByText(/^Computer put/)) & Node.DOCUMENT_POSITION_FOLLOWING
  ).toBeTruthy();
  expect(guide).toHaveTextContent('Your last turn: 2 rings out × 3 stacks = 6 points.');
  rerender(<SandboxTurnGuide {...props} placementTargets={[from]} />);
  expect(guide).toHaveTextContent('Computer put its ring on top');
  expect(guide).not.toHaveTextContent('take it back');
  rerender(<SandboxTurnGuide {...props} playing />);
  expect(guide).not.toHaveTextContent('take it back');
  rerender(<SandboxTurnGuide {...props} beginner={false} />);
  expect(guide).toHaveTextContent('Computer placed 1 ring and moved a stack.');
  expect(guide).not.toHaveTextContent('take it back');
  addStack(live.board, to, 1);
  rerender(<SandboxTurnGuide {...props} state={{ ...live }} />);
  expect(guide).toHaveTextContent('Computer put its ring on top');
  expect(guide).not.toHaveTextContent('take it back');
  rerender(<SandboxTurnGuide {...props} engine={null} />);
  expect(guide).not.toHaveTextContent('your stack');
  rerender(<SandboxTurnGuide {...props} engine={{ getStateAtMoveIndex: () => null }} />);
  expect(guide).toHaveTextContent('Computer placed 1 ring and moved a stack.');
  const line: Move = { ...createTestMove(2), type: 'process_line' };
  const state = { ...live, moveHistory: [...live.moveHistory, line] };
  rerender(<SandboxTurnGuide {...props} state={state} />);
  expect(guide).toHaveTextContent('Computer placed 1 ring, moved a stack and made a line.');
  addStack(after.board, from, 2);
  rerender(<SandboxTurnGuide {...props} />);
  expect(guide).toHaveTextContent('Computer placed 1 ring and moved a stack.');
});

it('uses singular units and follows the seat across reordered snapshots', () => {
  const { live, at, after } = position(1, 1);
  after.players.reverse();
  after.turnPoints?.points.reverse();
  expect(lastTurnScore(live, at)).toEqual({
    points: 1,
    text: 'Your last turn: 1 ring out × 1 stack = 1 point.',
  });
});

it('omits a missing or inconsistent score instead of guessing', () => {
  const { live, at, after, before } = position();
  expect(lastTurnScore(live, () => null)).toBeNull();
  expect(lastTurnScore(live, (step) => (step === 1 ? before : null))).toBeNull();
  after.board.stacks.clear();
  expect(lastTurnScore(live, at)).toBeNull();
  delete before.turnPoints;
  expect(lastTurnScore(live, at)).toBeNull();
});

it('does not report a previous gain twice or explain an unfinished or classic turn', () => {
  const { live, at } = position(0, 2);
  expect(lastTurnScore(live, at)).toBeNull();
  const { live: next, at: read } = position();
  expect(lastTurnScore({ ...next, currentPhase: 'movement' }, read)).toBeNull();
  expect(lastTurnScore({ ...next, rulesOptions: {} }, read)).toBeNull();
});

it.each(['forced_elimination', 'swap_sides', 'resign'] as const)('skips %s', (type) => {
  const { live, at } = position();
  live.moveHistory[1].type = type;
  expect(lastTurnScore(live, at)).toBeNull();
});

it('explains the winning payment only for a confirmed points finish with matching history', () => {
  const { before, after, at } = position();
  before.turnPoints = { points: [44, 8], ringsAtTurnStart: 2 };
  after.turnPoints = { points: [50, 8], ringsAtTurnStart: 0 };
  after.gameStatus = 'completed';
  after.currentPhase = 'game_over';
  after.winner = 1;
  const result = {
    winner: 1,
    reason: 'ring_elimination' as const,
    finalScore: {
      ringsEliminated: { 1: 4, 2: 0 },
      ringsRemaining: { 1: 3, 2: 1 },
      territorySpaces: { 1: 0, 2: 0 },
    },
  };
  const history = { getStateAtMoveIndex: at };
  const view = () => toSandboxVictoryViewModel(result, after, { you: 1 }, history);
  const reason = 'You scored 50 points. The first to 48 wins.';
  expect(view()?.description).toBe(`${reason} Winning turn: 2 rings out × 3 stacks = 6 points.`);
  expect(toSandboxVictoryViewModel(result, after, { you: 1 }, null)?.description).toBe(reason);
  expect(toSandboxVictoryViewModel(result, after, {}, history)?.description).not.toContain(
    'Winning turn'
  );
  for (const other of ['territory_control', 'timeout'] as const) {
    const different = { ...result, reason: other };
    const otherView = toSandboxVictoryViewModel(different, after, { you: 1 }, history);
    expect(otherView?.description).not.toContain('Winning turn');
  }
  before.turnPoints.points = [45, 8];
  expect(view()?.description).toBe(reason);
  delete before.turnPoints;
  expect(view()?.description).toBe(reason);
});

it('waits for the previous move to finish before inviting the next player to place', () => {
  const state = createTestGameState({
    players: [createTestPlayer(1), createTestPlayer(2)],
    currentPlayer: 2,
    currentPhase: 'ring_placement',
    moveHistory: [{ ...createTestMove(1), type: 'move_stack' }],
  });
  const props = {
    state,
    engine: null,
    nameOf: (seat: number) => `Player ${seat}`,
    guide: { title: 'Player 2: place a ring', text: 'Press any marked space.', topic: null },
    paused: false,
    playing: true,
    showLastTurn: true,
    beginner: false,
  };
  const { rerender } = render(<SandboxTurnGuide {...props} />);
  const guide = screen.getByTestId('turn-guide');
  expect(guide).not.toHaveTextContent('place a ring');
  expect(guide).not.toHaveTextContent('marked space');
  expect(guide).toHaveTextContent('Player 2');
  expect(guide).toHaveTextContent('skips the animation');

  rerender(<SandboxTurnGuide {...props} playing={false} />);
  expect(guide).toHaveTextContent('Player 2: place a ring');
  expect(guide).toHaveTextContent('Press any marked space.');
  expect(guide).not.toHaveTextContent('skips the animation');
});

it.each([
  ['You can claim an area', 'Press a marked area.', true],
  ['Pay with a buried ring', 'Press a marked stack.', false],
] as const)('waits for board targets before showing “%s”', (title, text, optional) => {
  const state = createTestGameState({ currentPlayer: 1, currentPhase: 'territory_processing' });
  const props = {
    state,
    engine: null,
    nameOf: (seat: number) => `Player ${seat}`,
    guide: { title, text, topic: 'territory' as const },
    paused: false,
    playing: true,
    showLastTurn: true,
    beginner: false,
    actions: optional && <button>Leave it for now</button>,
    onHelp: jest.fn(),
  };
  const { rerender } = render(<SandboxTurnGuide {...props} />);
  const panel = screen.getByTestId('turn-guide');
  expect(panel).toHaveTextContent('skips the animation');
  expect(panel).not.toHaveTextContent(text);
  expect(panel).not.toHaveTextContent('Leave it for now');
  expect(panel).not.toHaveTextContent('How this works');

  rerender(<SandboxTurnGuide {...props} playing={false} />);
  expect(panel).toHaveTextContent(title);
  expect(panel).toHaveTextContent(text);
  expect(panel).not.toHaveTextContent('skips the animation');
  expect(panel).toHaveTextContent('How this works');
  if (optional) expect(panel).toHaveTextContent('Leave it for now');
});

it('keeps the line reward available but waits for the paying stack to be marked', () => {
  const state = createTestGameState({ currentPlayer: 1, currentPhase: 'line_processing' });
  const props = {
    state,
    engine: null,
    nameOf: (seat: number) => `Player ${seat}`,
    paused: false,
    playing: true,
    showLastTurn: true,
    beginner: true,
    onHelp: jest.fn(),
  };
  const input = {
    phase: state.currentPhase,
    actor: { name: 'Player 1', kind: 'you' as const },
    canPlace: false,
    canMoveNow: false,
    mustSlide: false,
  };
  const choice = { gameId: state.id, id: 'line', playerNumber: 1, prompt: '' };
  const reward = getTurnGuide({
    ...input,
    choice: {
      ...choice,
      type: 'line_reward_option',
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    },
  });
  const payment = getTurnGuide({
    ...input,
    choice: {
      ...choice,
      type: 'ring_elimination',
      eliminationContext: 'line',
      options: [
        {
          stackPosition: { x: 4, y: 3 },
          capHeight: 2,
          totalHeight: 2,
          ringsToEliminate: 1,
          moveId: 'line-payment',
        },
      ],
    },
  });
  const { rerender } = render(
    <SandboxTurnGuide {...props} guide={reward}>
      <button>Take all</button>
    </SandboxTurnGuide>
  );
  const panel = screen.getByTestId('turn-guide');
  expect(panel).toHaveTextContent('Take all or part?');
  expect(screen.getByRole('button', { name: 'Take all' })).toBeEnabled();
  expect(panel).toHaveTextContent('How this works');

  rerender(<SandboxTurnGuide {...props} guide={payment} />);
  expect(panel).toHaveTextContent('skips the animation');
  expect(panel).not.toHaveTextContent('Pay for your line');
  expect(panel).not.toHaveTextContent('How this works');

  rerender(<SandboxTurnGuide {...props} guide={payment} playing={false} />);
  expect(panel).toHaveTextContent('Pay for your line');
  expect(panel).toHaveTextContent('Only the marked stack can pay');
  expect(panel).toHaveTextContent('How this works');
});
