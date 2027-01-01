import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import { BoardView, type MoveAnimationData } from '../../../src/client/components/BoardView';
import { RulesPicker } from '../../../src/client/components/RulesPicker';
import { WayChoiceDialog } from '../../../src/client/components/WayChoiceDialog';
import { createBoardLayout, legLines } from '../../../src/client/components/board/geometry';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { useSandboxMoveHandlers } from '../../../src/client/hooks/useSandboxMoveHandlers';
import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../../src/client/sandbox/ClientSandboxEngine';
import { resetSandboxAIStallCounters } from '../../../src/client/sandbox/sandboxAI';
import { moveCostsLastStack } from '../../../src/client/utils/lastStack';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { formatMove } from '../../../src/shared/engine/notation';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import type { Move, Position, RingStack } from '../../../src/shared/types/game';

const handler: SandboxInteractionHandler = {
  async requestChoice(choice) {
    return {
      choiceId: choice.id,
      playerNumber: choice.playerNumber,
      choiceType: choice.type,
      selectedOption: choice.options[0],
    } as unknown as Awaited<ReturnType<SandboxInteractionHandler['requestChoice']>>;
  },
};

function newGame(
  kind: 'human' | 'ai' = 'human',
  seed?: number,
  edges: 'sides' | 'corners' = 'corners'
) {
  const rulesOptions = rulesForNewGame('square8', 2, { edges });
  return new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerKinds: [kind, kind],
      aiDifficulties: [4, 4],
      ...(rulesOptions && { rulesOptions }),
    },
    interactionHandler: handler,
    ...(seed !== undefined && { rngSeed: seed }),
  });
}

const stack = (x: number, y: number, rings: number[]): [string, RingStack] => [
  `${x},${y}`,
  {
    position: { x, y },
    rings,
    stackHeight: rings.length,
    capHeight: rings.length,
    controllingPlayer: rings[0],
  },
];

/** Player 1 to move, two rings at a8 (0,0): 4 spaces to either side lies (4,0). */
function withStacks(
  stacks: Array<[string, RingStack]>,
  phase: 'movement' | 'ring_placement' = 'movement',
  markers: Position[] = [],
  edges?: 'sides'
) {
  const engine = newGame('human', undefined, edges);
  const saved = serializeGameState(engine.getGameState());
  saved.board.stacks = Object.fromEntries(stacks);
  saved.board.markers = Object.fromEntries(
    markers.map((position) => [
      `${position.x},${position.y}`,
      { position, player: 1, type: 'regular' },
    ])
  );
  saved.currentPhase = phase;
  engine.initFromSerializedState(saved, ['human', 'human'], handler);
  return engine;
}

const A8 = { x: 0, y: 0 };
const E8 = { x: 4, y: 0 };

async function flush() {
  for (let i = 0; i < 40; i++) await Promise.resolve();
}

function clicks(engine: ClientSandboxEngine, answer: (moves: Move[]) => Move | null) {
  const ask = jest.fn(async (moves: Move[]) => answer(moves));
  const { result } = renderHook(() =>
    useSandboxMoveHandlers({
      sandboxEngine: engine,
      selected: A8,
      setSelected: jest.fn(),
      validTargets: [E8],
      setValidTargets: jest.fn(),
      bumpSandboxTurn: jest.fn(),
      setSandboxStateVersion: jest.fn(),
      maybeRunSandboxAiIfNeeded: jest.fn(),
      requestRecoveryChoice: ask,
      analyzeInvalidMove: jest.fn(),
      triggerInvalidMove: jest.fn(),
    })
  );
  return { ask, handlers: result.current };
}

const goingLeft = (moves: Move[]) => moves.find((m) => m.direction?.x === -1) ?? null;
const played = (engine: ClientSandboxEngine, type: Move['type']) =>
  engine.getGameState().moveHistory.find((m) => m.type === type);

describe('the board with joined edges', () => {
  it('can be picked and explains itself', () => {
    const onChange = jest.fn();
    const picker = (edges?: 'sides' | 'corners') => (
      <RulesPicker boardType="square8" numPlayers={2} value={{ edges }} onChange={onChange} />
    );
    const { rerender } = render(picker());
    fireEvent.click(screen.getByLabelText(/^Joined sides and corners/));
    expect(onChange).toHaveBeenCalledWith({ edges: 'corners' });
    rerender(picker('corners'));
    expect(screen.getByText(/go over the edges/)).toHaveTextContent('at most 7 spaces');
    rerender(picker());
    expect(screen.queryByText(/go over the edges/)).toBeNull();
  });

  it('gives the practice board joined edges', () => {
    expect(newGame().getGameState().board).toMatchObject({ edges: 'joined' });
  });
});

describe('choosing the way', () => {
  it('asks when two ways lead to a space and plays the one chosen', async () => {
    const engine = withStacks([stack(0, 0, [1, 1]), stack(3, 5, [2])]);
    expect(engine.getValidLandingPositionsForCurrentPlayer(A8)).toContainEqual(E8);
    await engine.handleHumanCellClick(A8);
    const { ask, handlers } = clicks(engine, goingLeft);
    await act(async () => {
      handlers.handleTargetClick(E8);
      await flush();
    });
    expect(ask).toHaveBeenCalledTimes(1);
    expect(ask.mock.calls[0][0].map((m) => m.direction?.x).sort()).toEqual([-1, 1]);
    expect(played(engine, 'move_stack')).toMatchObject({ to: E8, direction: { x: -1, y: 0 } });
  });

  it('plays nothing when the question is closed', async () => {
    const engine = withStacks([stack(0, 0, [1, 1]), stack(3, 5, [2])], 'ring_placement');
    const { ask, handlers } = clicks(engine, () => null);
    await act(async () => {
      handlers.handleRingPlacementClick(E8);
      await flush();
    });
    expect(ask).toHaveBeenCalledTimes(1);
    expect(engine.getGameState().moveHistory).toHaveLength(0);
  });

  it('also asks when a stack moves instead of a placement', async () => {
    const engine = withStacks([stack(0, 0, [1, 1]), stack(3, 5, [2])], 'ring_placement');
    const { handlers } = clicks(engine, goingLeft);
    await act(async () => {
      handlers.handleRingPlacementClick(E8);
      await flush();
    });
    expect(engine.getGameState().moveHistory.map((m) => m.type)).toContain('skip_placement');
    expect(played(engine, 'move_stack')).toMatchObject({ direction: { x: -1, y: 0 } });
  });

  it('asks between a move and a jump, and between two jumps', async () => {
    // Right: a plain move. Left: over the stack at h8.
    const mixed = withStacks([stack(0, 0, [1, 1]), stack(7, 0, [2])]);
    expect(
      mixed
        .getWaysTo(A8, E8)
        .map((m) => m.type)
        .sort()
    ).toEqual(['move_stack', 'overtaking_capture']);

    const jumps = withStacks([stack(0, 0, [1, 1]), stack(7, 0, [2]), stack(2, 0, [2])]);
    await jumps.handleHumanCellClick(A8);
    const { handlers } = clicks(jumps, goingLeft);
    await act(async () => {
      handlers.handleTargetClick(E8);
      await flush();
    });
    expect(played(jumps, 'overtaking_capture')).toMatchObject({ captureTarget: { x: 7, y: 0 } });
  });

  it('does not ask when a ring is placed where another stack could go', () => {
    for (const phase of ['ring_placement', 'movement'] as const) {
      const engine = withStacks([stack(0, 0, [1])], phase);
      expect(engine.getWaysTo(A8, E8)).toHaveLength(2);
      expect(engine.getWaysTo(undefined, E8)).toHaveLength(0);
    }
  });

  it('asks for the way of a step that leaves a ring, also straight from the placement', async () => {
    for (const phase of ['movement', 'ring_placement'] as const) {
      const engine = withStacks([stack(0, 0, [1, 1]), stack(3, 5, [2])], phase, [], 'sides');
      if (phase === 'movement') await engine.handleHumanCellClick(A8);
      const { ask, handlers } = clicks(engine, goingLeft);
      await act(async () => {
        const click =
          phase === 'movement' ? handlers.handleTargetClick : handlers.handleRingPlacementClick;
        click(E8, { leaves: 'top' });
        await flush();
      });
      expect(ask.mock.calls.map(([moves]) => moves.map((m) => m.leaves))).toEqual([['top', 'top']]);
      expect(played(engine, 'move_stack')).toMatchObject({
        direction: { x: -1, y: 0 },
        leaves: 'top',
      });
      expect(engine.getGameState().board.stacks.get('0,0')?.rings).toEqual([1]);
    }
  });

  it('does not warn of a last stack when a ring stays', () => {
    const own = stack(0, 0, [1, 2]);
    own[1].capHeight = 1;
    const engine = withStacks([own, stack(3, 5, [2])], 'movement', [E8], 'sides');
    const state = engine.getGameState();
    expect(moveCostsLastStack(state, A8, E8)).toMatchObject({ by: 'marker' });
    expect(moveCostsLastStack(state, A8, E8, 0, { leaves: 'top' })).toBeNull();
  });

  it('does not ask when there is one way', () => {
    const engine = withStacks([stack(0, 0, [1, 1, 1, 1, 1]), stack(3, 5, [2])]);
    expect(engine.getWaysTo(A8, { x: 7, y: 0 })).toHaveLength(0);
  });

  it('shows both ways in words', () => {
    const engine = withStacks([stack(0, 0, [1, 1]), stack(7, 0, [2])]);
    const choices = engine.getWaysTo(A8, E8);
    const onChoose = jest.fn();
    render(<WayChoiceDialog boardType="square8" choices={choices} onChoose={onChoose} />);
    expect(screen.getByRole('dialog', { name: 'Which way?' })).toHaveTextContent('from a8 to e8');
    expect(screen.getByRole('button', { name: /^Go right/ })).toHaveTextContent('4 spaces.');
    const left = screen.getByRole('button', { name: /^Go left, over the edge/ });
    expect(left).toHaveTextContent('4 spaces, jumping h8.');
    fireEvent.click(left);
    expect(onChoose).toHaveBeenCalledWith(goingLeft(choices));
    expect(formatMove(goingLeft(choices) as Move, { boardType: 'square8' })).toMatch(/ ←$/);
  });

  it('does not jump on a release over a reissued route', async () => {
    const user = userEvent.setup();
    const engine = withStacks([stack(0, 0, [1, 1]), stack(7, 0, [2])]);
    const choices = engine.getWaysTo(A8, E8);
    const onChoose = jest.fn();
    const prompt = (moves: Move[]) => (
      <WayChoiceDialog boardType="square8" choices={moves} onChoose={onChoose} />
    );
    const { rerender } = render(prompt(choices));
    const jump = () => screen.getByRole('button', { name: /^Go left/ });
    const old = jump();
    await user.pointer({ target: old, keys: '[MouseLeft>]' });
    rerender(prompt(choices));
    expect(jump()).toBe(old);
    rerender(prompt(choices.slice()));
    await user.pointer({ target: jump(), keys: '[/MouseLeft]' });
    expect(onChoose).not.toHaveBeenCalled();
    expect(fireEvent.keyDown(jump(), { key: 'Enter', repeat: true })).toBe(false);
    fireEvent.click(jump());
    expect(onChoose).toHaveBeenCalledWith(goingLeft(choices));
  });

  it('offers the shortest way first', () => {
    const engine = withStacks([stack(0, 0, [1])]);
    const choices = engine.getWaysTo(A8, { x: 5, y: 0 });
    render(<WayChoiceDialog boardType="square8" choices={choices} onChoose={jest.fn()} />);
    const [first, second] = screen.getAllByRole('button', { name: /^Go / });
    expect(first).toHaveTextContent('Go left, over the edge3 spaces.');
    expect(first).toHaveFocus();
    expect(second).toHaveTextContent('Go right5 spaces.');
  });

  it('warns of the way that costs the last stack', () => {
    // Landing on the marker at e8 takes the only ring.
    const engine = withStacks([stack(0, 0, [1]), stack(3, 5, [2])], 'movement', [E8]);
    expect(moveCostsLastStack(engine.getGameState(), A8, E8)).toMatchObject({ by: 'marker' });
    expect(moveCostsLastStack(engine.getGameState(), A8, { x: 5, y: 0 })).toBeNull();
  });
});

describe('drawing a move over an edge', () => {
  const layout = createBoardLayout('square8', 8);
  const at = (x: number, y: number) => {
    const place = layout.byKey.get(`${x},${y}`);
    if (!place) throw new Error('No such space');
    return place;
  };
  const points = (from: [number, number], to: [number, number], by: Position | undefined) =>
    legLines(layout, at(...from), at(...to), by).map((line) => line.map(({ x, y }) => [x, y]));

  it('leaves at one edge and comes in at the other', () => {
    expect(points([1, 2], [6, 2], { x: -1, y: 0 })).toEqual([
      [
        [100, 200],
        [-50, 200],
      ],
      [
        [750, 200],
        [600, 200],
      ],
    ]);
    // A diagonal can cross one edge and then the other.
    expect(points([6, 5], [1, 0], { x: 1, y: 1 })).toHaveLength(3);
    expect(points([1, 2], [6, 2], { x: 1, y: 0 })).toHaveLength(1);
    expect(points([1, 2], [6, 2], undefined)).toHaveLength(1);
  });

  const show = (joined: boolean, pendingAnimation?: MoveAnimationData) => {
    const { board } = withStacks([stack(6, 2, [1])]).getGameState();
    const { edges: _edges, territoryJoins: _joins, ...normal } = board;
    return render(
      <AccessibilityProvider>
        <BoardView
          boardType="square8"
          board={joined ? board : normal}
          pendingAnimation={pendingAnimation}
        />
      </AccessibilityProvider>
    );
  };

  it('shows the last move in two strokes', () => {
    show(true, {
      type: 'move',
      from: { x: 1, y: 2 },
      to: { x: 6, y: 2 },
      direction: { x: -1, y: 0 },
      playerNumber: 1,
      id: 'over',
      settled: true,
    });
    expect(screen.getByTestId('last-move-trace').querySelectorAll('polyline')).toHaveLength(2);
  });

  it('draws a move inside the board in one stroke, not once around', () => {
    show(true, {
      type: 'move',
      from: { x: 1, y: 2 },
      to: { x: 6, y: 2 },
      direction: { x: 1, y: 0 },
      playerNumber: 1,
      id: 'inside',
      settled: true,
    });
    const strokes = screen.getByTestId('last-move-trace').querySelectorAll('polyline');
    expect(Array.from(strokes, (stroke) => stroke.getAttribute('points'))).toEqual([
      '100,200 600,200',
    ]);
  });

  it('marks the frame of a joined board only', () => {
    const { unmount } = show(true);
    expect(screen.getByTestId('joined-edges')).toBeInTheDocument();
    expect(screen.getByRole('region', { name: /Its edges are joined/ })).toBeInTheDocument();
    unmount();
    show(false);
    expect(screen.queryByTestId('joined-edges')).toBeNull();
    expect(screen.queryByRole('region', { name: /edges are joined/ })).toBeNull();
  });
});

describe('the local computer players', () => {
  it.each([
    ['corners', 1, undefined],
    ['corners', 2, undefined],
    ['corners', 3, undefined],
    ['sides', 1, undefined],
    ['sides', 2, undefined],
    ['sides', 1, 'best_of_2'],
    ['sides', 2, 'best_of_2'],
  ] as const)(
    'finish a game on joined edges with %s (seed %i, %s)',
    async (edges, seed, practice) => {
      resetSandboxAIStallCounters();
      const errors = jest.spyOn(console, 'error').mockImplementation(() => undefined);
      const warnings = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
      let z = seed * 7919 + 1;
      const rng = () => ((z = (z * 48271) % 2147483647), z / 2147483647);
      try {
        const engine = newGame('ai', seed, edges);
        engine.configureOpponents(true, practice);
        for (let i = 0; i < 1500 && engine.getGameState().gameStatus === 'active'; i++) {
          await engine.maybeRunAITurn(rng);
        }
        const { gameStatus, moveHistory } = engine.getGameState();
        expect(gameStatus).toBe('completed');
        expect(errors).not.toHaveBeenCalled();
        expect(warnings).not.toHaveBeenCalled();
        // Every stack that travelled says which way, and some went over an edge.
        const travels = moveHistory.filter((m) => m.type === 'move_stack' || m.captureTarget);
        expect(travels.every((m) => m.direction)).toBe(true);
        expect(travels.some((m) => m.leaves)).toBe(edges === 'sides');
        expect(travels.some((m) => m.from && (m.to.x - m.from.x) * (m.direction?.x ?? 0) < 0)).toBe(
          true
        );
      } finally {
        errors.mockRestore();
        warnings.mockRestore();
      }
    },
    60000
  );
});
