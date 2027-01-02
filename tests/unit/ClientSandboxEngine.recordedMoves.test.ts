import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { GameState, Move, Position, RulesOptions } from '../../src/shared/types/game';
import { addMarker, addStack, pos } from '../utils/fixtures';

/**
 * Single moves given to the sandbox through `applyCanonicalMove`, the entry its
 * computer players use: what it accepts, what it refuses, and that a refused
 * move leaves the game untouched.
 */

/** The classic rules for two players, written out so that new defaults don't change these games. */
const CLASSIC: RulesOptions = { swapRuleEnabled: false };

function newGame({
  rules = CLASSIC,
  traceMode = false,
}: { rules?: RulesOptions; traceMode?: boolean } = {}) {
  const handler = { requestChoice: jest.fn() };
  const engine = new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerKinds: ['human', 'human'],
      rulesOptions: rules,
    },
    interactionHandler: handler,
    traceMode,
  });
  return { engine, handler };
}

function setState(engine: ClientSandboxEngine, state: GameState): void {
  (engine as unknown as { gameState: GameState }).gameState = state;
}

/** Changes the position of a game that has just started. */
function arrange(engine: ClientSandboxEngine, change: (state: GameState) => void): void {
  const state = engine.getGameState();
  change(state);
  setState(engine, state);
}

function moveOf(move: Partial<Move> & Pick<Move, 'type' | 'to'>): Move {
  return {
    id: `recorded-${move.type}`,
    player: 1,
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
    ...move,
  } as Move;
}

async function expectRefused(
  engine: ClientSandboxEngine,
  move: Move,
  reason: string
): Promise<void> {
  // The saved form copies every stack but leaves out the history, so compare both.
  const look = () => ({ state: engine.getGameState(), saved: engine.getSerializedState() });
  const before = look();
  await expect(engine.applyCanonicalMove(move)).rejects.toThrow(reason);
  expect(look()).toEqual(before);
}

const typesOf = (engine: ClientSandboxEngine) =>
  engine.getGameState().moveHistory.map((m) => m.type);

const ROW: Position[] = [pos(0, 0), pos(1, 0), pos(2, 0), pos(3, 0)];
const ROW_LINE = { positions: ROW, player: 1, length: 4, direction: pos(1, 0) };

describe('ClientSandboxEngine: recorded moves it accepts (classic rules)', () => {
  // Trace mode, because a live game asks for the payment within the same call.
  it.each([
    { length: 4, type: 'process_line' },
    { length: 5, type: 'choose_line_option' },
  ])('applies one recorded choice for a line of $length markers', async ({ length, type }) => {
    const { engine, handler } = newGame({ traceMode: true });
    arrange(engine, (state) => {
      state.currentPhase = 'line_processing';
      for (let x = 1; x <= length; x++) addMarker(state.board, pos(x, 2), 1);
      addStack(state.board, pos(0, 0), 1);
      state.players[0].ringsInHand--;
    });
    // A longer line names its reward in the same move (RR-CANON-R122).
    const choice = engine
      .getValidMoves(1)
      .find((m) => m.type === type && (length === 4 || m.collapsedMarkers?.length === 4));
    expect(choice).toBeDefined();

    await engine.applyCanonicalMove(choice!);

    const after = engine.getGameState();
    expect(after.board.collapsedSpaces.size).toBe(4);
    expect(after.board.markers.size).toBe(length - 4);
    expect(typesOf(engine)).toEqual([type]);
    expect(handler.requestChoice).not.toHaveBeenCalled();
  });

  it('lets a player with a movable stack skip placement', async () => {
    const { engine } = newGame();
    arrange(engine, (state) => {
      addStack(state.board, pos(0, 0), 1);
      state.players[0].ringsInHand--;
    });
    const skip = engine.getValidMoves(1).find((m) => m.type === 'skip_placement');
    expect(skip).toBeDefined();

    await engine.applyCanonicalMove(skip!);

    expect(engine.getGameState().currentPhase).toBe('movement');
    expect(typesOf(engine)).toEqual(['skip_placement']);
  });

  it('swaps the two players and records it', async () => {
    const { engine } = newGame({ rules: { swapRuleEnabled: true } });
    arrange(engine, (state) => {
      state.moveHistory = [
        moveOf({ type: 'place_ring', to: pos(3, 3), placementCount: 1 }),
        moveOf({ type: 'move_stack', from: pos(3, 3), to: pos(3, 4), moveNumber: 2 }),
      ];
      state.currentPlayer = 2;
      state.currentPhase = 'ring_placement';
    });
    expect(engine.canCurrentPlayerSwapSides()).toBe(true);
    const seat = (n: number) => engine.getGameState().players.find((p) => p.playerNumber === n)!.id;
    const [first, second] = [seat(1), seat(2)];

    await engine.applyCanonicalMove(
      moveOf({ type: 'swap_sides', player: 2, to: pos(0, 0), moveNumber: 3 })
    );

    expect(engine.getGameState().moveHistory.at(-1)).toMatchObject({
      type: 'swap_sides',
      player: 2,
    });
    expect(engine.getGameState().currentPlayer).toBe(2);
    expect([seat(1), seat(2)]).toEqual([second, first]);
  });

  it.each([
    { seed: 1, answer: 'skip_recovery', rng: 0 },
    { seed: 2, answer: 'recovery_slide', rng: 0.5 },
  ])("plays a computer player's $answer again with the same result", async (example) => {
    const { engine, handler } = newGame();
    const start = engine.getSerializedState();
    start.currentPlayer = 2;
    start.players[1].ringsInHand = 0;
    start.players[0].ringsInHand = 17;
    start.players[0].eliminatedRings = 14;
    start.totalRingsEliminated = 14;
    start.board.eliminatedRings = { 1: 0, 2: 14 };
    start.board.stacks['7,7'] = {
      position: pos(7, 7),
      rings: [1, 2, 2, 2, 2],
      controllingPlayer: 1,
      stackHeight: 5,
      capHeight: 1,
    };
    start.board.markers['2,3'] = { position: pos(2, 3), player: 2, type: 'regular' };
    start.rngSeed = example.seed;
    engine.initFromSerializedState(start, ['human', 'ai'], handler, [1, 2]);
    engine.configureOpponents(true);
    await engine.maybeRunAITurn(() => 0);
    const legal = engine.getValidMoves(2);
    expect(new Set(legal.map((m) => m.type))).toEqual(new Set(['recovery_slide', 'skip_recovery']));
    await engine.maybeRunAITurn(() => example.rng);
    const played = engine.getGameState();
    expect(played.moveHistory.map((m) => [m.type, m.player, m.moveNumber])).toEqual([
      ['no_placement_action', 2, 1],
      [example.answer, 2, 2],
      ['no_line_action', 2, 3],
      ['no_territory_action', 2, 4],
    ]);

    const { type, to } = played.moveHistory[1];
    expect(legal).toContainEqual(expect.objectContaining({ type, to }));

    const { engine: again } = newGame({ traceMode: true });
    again.initFromSerializedState(start, ['human', 'ai'], handler, [1, 2]);
    for (const move of played.moveHistory) await again.applyCanonicalMove(move);

    expect(typesOf(again)).toEqual(typesOf(engine));
    expect(again.getGameState().board.markers).toEqual(played.board.markers);
    expect(played.board.markers.has('2,3')).toBe(example.answer === 'skip_recovery');
    expect(handler.requestChoice).not.toHaveBeenCalled();
  });
});

describe('ClientSandboxEngine: recorded moves it refuses (classic rules)', () => {
  it('refuses a placement while a line is being decided', async () => {
    const { engine } = newGame();
    arrange(engine, (state) => {
      state.currentPhase = 'line_processing';
    });

    await expectRefused(
      engine,
      moveOf({ type: 'place_ring', to: pos(0, 0) }),
      "'place_ring' is not valid for phase 'line_processing'"
    );
  });

  it('refuses a line without markers', async () => {
    const { engine } = newGame();
    arrange(engine, (state) => {
      state.currentPhase = 'line_processing';
    });

    await expectRefused(
      engine,
      moveOf({ type: 'process_line', to: pos(0, 0), formedLines: [ROW_LINE] }),
      'Invalid line decision'
    );
  });

  it('refuses a line reward without any line', async () => {
    const { engine } = newGame();
    arrange(engine, (state) => {
      state.currentPhase = 'line_processing';
    });

    await expectRefused(
      engine,
      moveOf({
        type: 'choose_line_option',
        to: pos(0, 0),
        formedLines: [ROW_LINE],
        collapsedMarkers: ROW,
      }),
      'Invalid line decision'
    );
  });

  it('refuses an area without a border', async () => {
    const { engine } = newGame();
    arrange(engine, (state) => {
      state.currentPhase = 'territory_processing';
    });

    await expectRefused(
      engine,
      moveOf({
        type: 'choose_territory_option',
        to: pos(3, 3),
        disconnectedRegions: [{ spaces: [pos(3, 3)], controllingPlayer: 1, isDisconnected: true }],
      }),
      'Invalid territory decision'
    );
  });

  it('refuses a placement skip without a movable stack', async () => {
    const { engine } = newGame();

    await expectRefused(
      engine,
      moveOf({ type: 'skip_placement', to: pos(0, 0) }),
      'Cannot skip placement'
    );
  });

  // The same rule for a single ring and for a stack of two.
  it.each([
    { height: 1, from: pos(2, 2), over: pos(3, 2), to: pos(4, 2) },
    { height: 2, from: pos(3, 3), over: pos(4, 3), to: pos(5, 3) },
  ])(
    'refuses a capture with $height ring(s) when the stack has not moved yet',
    async ({ height, from, over, to }) => {
      const { engine } = newGame();
      arrange(engine, (state) => {
        addStack(state.board, from, 1, height);
        addStack(state.board, over, 2);
        state.currentPhase = 'capture';
      });

      await expectRefused(
        engine,
        moveOf({ type: 'overtaking_capture', from, captureTarget: over, to }),
        'Missing prior capture or movement landing'
      );
    }
  );

  it('refuses a chain landing shorter than the stack is high', async () => {
    const { engine } = newGame();
    arrange(engine, (state) => {
      state.board.stacks.set('5,3', {
        position: pos(5, 3),
        rings: [1, 1, 2],
        stackHeight: 3,
        capHeight: 2,
        controllingPlayer: 1,
      });
      addStack(state.board, pos(6, 3), 2);
      state.currentPhase = 'chain_capture';
      state.chainCapturePosition = pos(5, 3);
    });

    await expectRefused(
      engine,
      moveOf({
        type: 'continue_capture_segment',
        from: pos(5, 3),
        captureTarget: pos(6, 3),
        to: pos(7, 3),
      }),
      'Invalid capture move according to core rules'
    );
  });
});
