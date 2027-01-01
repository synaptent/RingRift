import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { BackendTurnGuide } from '../../../src/client/components/backend/BackendTurnGuide';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import type { GamePhase, Move, RegionOrderChoice } from '../../../src/shared/types/game';
import { createTestGameState, createTestMove } from '../../utils/fixtures';

// Supply the real panel without the socket countdown.
jest.mock('../../../src/client/components/backend/BackendDecisionClock', () => ({
  TimedTurnGuide: jest.requireActual('../../../src/client/components/game/TurnGuidePanel')
    .TurnGuidePanel,
}));

function claim(x: number): RegionOrderChoice {
  return {
    gameId: 'game',
    id: 'regions',
    type: 'region_order',
    playerNumber: 1,
    prompt: 'Choose a region',
    options: [
      { regionId: '0', size: 2, representativePosition: { x, y: 1 }, moveId: 'claim-' + x },
      { regionId: 'skip', size: 0, representativePosition: { x: 0, y: 0 }, moveId: 'leave' },
    ],
  };
}

function guide(
  choice: RegionOrderChoice | null,
  onDecline: () => void,
  moveHistory: Move[] = [],
  update?: {
    phase: GamePhase;
    moves: Move[];
    myTurn?: boolean;
    blocked?: boolean;
    selected?: Move['from'];
  }
) {
  const gameState = createTestGameState({
    id: 'game',
    currentPlayer: 1,
    moveHistory,
    currentPhase: update?.phase ?? (choice ? 'territory_processing' : 'capture'),
  });
  const viewModel = toHUDViewModel(gameState, {
    connectionStatus: 'connected',
    lastHeartbeatAt: null,
    isSpectator: false,
    pendingChoice: choice,
  });
  if (update?.blocked) {
    viewModel.weirdState = {
      type: 'active-no-moves-movement',
      title: 'No move',
      body: 'No stack can move.',
      tone: 'info',
    };
  }
  return (
    <AccessibilityProvider>
      <BackendTurnGuide
        gameState={gameState}
        viewModel={viewModel}
        helpContext={{}}
        mySeat={1}
        isMyTurn={update?.myTurn ?? true}
        isConnected
        isSendingMove={false}
        result={null}
        validMoves={update?.moves ?? []}
        pendingChoice={choice}
        onChoose={jest.fn()}
        selected={update?.selected}
        landings={[]}
        placement={null}
        onPlacementCount={jest.fn()}
        onCancelPlacement={jest.fn()}
        mustPay={false}
        optionalStep={choice ? 'territory' : update ? null : 'capture'}
        onDecline={onDecline}
        onSwapColours={undefined}
        warning={null}
        isTimeNearlyUp={!!update}
        autoResolved={null}
        thinkingAI={null}
      />
    </AccessibilityProvider>
  );
}

it('warns about a marker strike before the player picks the stack', () => {
  const selected = { x: 2, y: 2 };
  const strike: Move = {
    ...createTestMove(1, { from: selected, to: { x: 3, y: 2 } }),
    type: 'recovery_slide',
    recoveryMode: 'stack_strike',
    extractionStacks: ['3,2'],
  };
  const onDecline = jest.fn();
  render(guide(null, onDecline, [], { phase: 'movement', moves: [strike], selected }));
  expect(screen.getByRole('heading', { name: 'Slide costs 1 ring' })).toBeVisible();
  expect(screen.getByText(/one buried ring.*your marker.*top ring/i)).toBeVisible();
  expect(onDecline).not.toHaveBeenCalled();
});

describe('explaining a forced step', () => {
  it.each([
    ['chain_capture', 'Jumping again', 'Keep using the stack that just landed'],
    ['forced_elimination', 'Giving up rings when stuck', 'settle a line or claim an area'],
  ] as const)('opens the explanation for %s without answering', async (phase, title, reason) => {
    const user = userEvent.setup();
    const onDecline = jest.fn();
    render(guide(null, onDecline, [], { phase, moves: [] }));
    await user.click(screen.getByRole('button', { name: 'Why is this forced?' }));
    expect(await screen.findByRole('dialog', { name: title })).toHaveTextContent(reason);
    expect(onDecline).not.toHaveBeenCalled();
  });

  it.each([
    ['forced_elimination', 'Why is this forced?'],
    ['movement', 'Why this happens'],
  ] as const)('restores focus after %s help without making a move', async (phase, label) => {
    const user = userEvent.setup();
    const onDecline = jest.fn();
    render(guide(null, onDecline, [], { phase, moves: [], blocked: phase === 'movement' }));
    const why = screen.getByRole('button', { name: label });
    why.focus();
    await user.keyboard(' ');
    const close = screen.getByRole('button', { name: 'Close' });
    expect(close).toHaveFocus();
    await user.keyboard('{Escape}');
    expect(close).not.toBeInTheDocument();
    expect(why).toHaveFocus();
    expect(onDecline).not.toHaveBeenCalled();
  });

  it('keeps the first jump optional', () => {
    render(guide(null, jest.fn()));
    expect(screen.queryByText('Why is this forced?')).toBeNull();
    expect(screen.getByRole('button', { name: "Don't jump" })).toBeVisible();
    expect(screen.getByRole('button', { name: 'How this works' })).toBeVisible();
  });
});

describe('automatic steps in the turn guide', () => {
  const passes: [GamePhase, Move['type'], string][] = [
    ['ring_placement', 'no_placement_action', 'No ring can be placed'],
    ['movement', 'no_movement_action', 'No stack can move'],
    ['line_processing', 'no_line_action', 'No line to settle'],
    ['territory_processing', 'no_territory_action', 'No area to claim'],
  ];

  it.each(passes)('explains the forced step in %s', (phase, type, title) => {
    const moves = [{ ...createTestMove(), type }];
    render(guide(null, jest.fn(), [], { phase, moves }));
    expect(screen.getByRole('heading', { name: title })).toBeVisible();
    expect(screen.getByText('Play continues automatically.')).toBeVisible();
    expect(screen.queryByText(/Time is nearly up/)).not.toBeInTheDocument();
  });

  it('respects stale move lists, other players and real decisions', () => {
    const pass: Move = { ...createTestMove(), type: 'no_territory_action' };
    const phase = 'territory_processing';
    const next = (moves: Move[], myTurn = true) =>
      guide(null, jest.fn(), [], { phase, moves, myTurn });
    const automatic = () => screen.queryByText('Play continues automatically.');
    const { rerender } = render(next([{ ...pass, type: 'no_line_action' }]));
    expect(automatic()).toBeNull();
    rerender(next([{ ...pass, player: 2 }]));
    expect(automatic()).toBeNull();
    rerender(next([pass], false));
    expect(automatic()).toBeNull();
    rerender(next([pass, { ...pass, type: 'choose_territory_option' }]));
    expect(automatic()).toBeNull();
    rerender(next([pass]));
    expect(automatic()).toBeVisible();
    rerender(guide(claim(1), jest.fn(), [], { phase, moves: [pass] }));
    expect(automatic()).toBeNull();
    expect(screen.getByRole('button', { name: 'Leave it for now' })).toBeVisible();
  });
});

describe('turn guide decisions during a socket update', () => {
  const leave = () => screen.getByRole('button', { name: 'Leave it for now' });

  it.each([
    ['a jump', null],
    ['another claim', claim(1)],
  ] as const)('does not give up territory on release of a press for %s', async (_, initial) => {
    const user = userEvent.setup();
    const before = jest.fn();
    const after = jest.fn();
    const { rerender } = render(guide(initial, before));
    const target = initial ? leave() : screen.getByRole('button', { name: "Don't jump" });
    await user.pointer({ target, keys: '[MouseLeft>]' });
    rerender(guide(claim(3), after));
    await user.pointer({ target: leave(), keys: '[/MouseLeft]' });
    expect(before).not.toHaveBeenCalled();
    expect(after).not.toHaveBeenCalled();
    await user.click(leave());
    expect(after).toHaveBeenCalledTimes(1);
  });

  it('does not decline a later jump after play has advanced', async () => {
    const user = userEvent.setup();
    const decline = jest.fn();
    const jump = () => screen.getByRole('button', { name: "Don't jump" });
    const { rerender } = render(guide(null, jest.fn()));
    await user.pointer({ target: jump(), keys: '[MouseLeft>]' });
    rerender(
      guide(null, decline, [
        { type: 'move_stack', player: 1, from: { x: 0, y: 0 }, to: { x: 1, y: 0 } } as Move,
      ])
    );
    await user.pointer({ target: jump(), keys: '[/MouseLeft]' });
    expect(decline).not.toHaveBeenCalled();
    await user.click(jump());
    expect(decline).toHaveBeenCalledTimes(1);
  });

  it('preserves a press across an update to the same claim', async () => {
    const user = userEvent.setup();
    const same = claim(2);
    const decline = jest.fn();
    const { rerender } = render(guide(same, jest.fn()));
    await user.pointer({ target: leave(), keys: '[MouseLeft>]' });
    rerender(guide(same, decline));
    await user.pointer({ target: leave(), keys: '[/MouseLeft]' });
    expect(decline).toHaveBeenCalledTimes(1);
  });
});

it.each([
  ['reopened at a jump', false, 0, 90, 48],
  ['already scrolled', false, 5, 90, 5],
  ['no room above the board', false, 0, 20, 0],
  ['jump offered during play', true, 0, 90, 0],
] as const)(
  'keeps the board in view with the decline button when %s',
  (_scenario, movingFirst, start, top, expected) => {
    const descriptor = Object.getOwnPropertyDescriptor(document, 'scrollingElement');
    const page = document.createElement('div');
    page.scrollTop = start;
    Object.defineProperty(document, 'scrollingElement', { configurable: true, value: page });
    const bounds = jest
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function (this: HTMLElement) {
        if (this.getAttribute('role') === 'grid') return { top } as DOMRect;
        return { bottom: window.innerHeight + 40 } as DOMRect;
      });
    const decline = jest.fn();
    const board = (moving: boolean) => (
      <main>
        <div role="grid" />
        {guide(null, decline, [], moving ? { phase: 'movement', moves: [] } : undefined)}
      </main>
    );
    try {
      const { rerender } = render(board(movingFirst));
      rerender(board(false));
      expect(screen.getByTestId('backend-skip-capture-button')).toBeTruthy();
      expect(page.scrollTop).toBe(expected);
      page.scrollTop = 0;
      rerender(board(false));
      expect(page.scrollTop).toBe(0);
      expect(decline).not.toHaveBeenCalled();
    } finally {
      bounds.mockRestore();
      if (descriptor) Object.defineProperty(document, 'scrollingElement', descriptor);
      else Reflect.deleteProperty(document, 'scrollingElement');
    }
  }
);
