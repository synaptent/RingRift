import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type {
  BoardType,
  GameState,
  Move,
  PlayerChoice,
  PlayerChoiceResponseFor,
  Position,
  RulesOptions,
} from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { addMarker, addStack, pos } from '../utils/fixtures';
import { findMatchingBackendMove } from '../utils/moveMatching';
import {
  createBackendEngineFromInitialState,
  createSandboxEngineFromInitialState,
  runSandboxAITrace,
} from '../utils/traces';

/**
 * Whole turns in the sandbox that end with a claim for a cut-off area, or with
 * none. One real move starts each turn; a person answers every question.
 */

/** The classic rules, written out so that new defaults don't change these games. */
const CLASSIC_TWO: RulesOptions = { swapRuleEnabled: false };
const CLASSIC_THREE: RulesOptions = { departureProtocol: 'play-on-v1' };

type Answer = (choice: PlayerChoice) => unknown;

function newGame(boardType: BoardType, rules: RulesOptions, numPlayers: number, answer: Answer) {
  const asked: PlayerChoice[] = [];
  const engine = new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers,
      playerKinds: Array(numPlayers).fill('human'),
      rulesOptions: rules,
    },
    interactionHandler: {
      async requestChoice<T extends PlayerChoice>(choice: T) {
        asked.push(choice);
        return {
          choiceId: choice.id,
          playerNumber: choice.playerNumber,
          choiceType: choice.type,
          selectedOption: answer(choice),
        } as PlayerChoiceResponseFor<T>;
      },
    },
  });
  return { engine, asked };
}

/** Sets up the board with player 1 about to move. */
function arrange(engine: ClientSandboxEngine, change: (state: GameState) => void): void {
  const state = engine.getGameState();
  change(state);
  for (const stack of state.board.stacks.values()) {
    for (const owner of stack.rings) state.players[owner - 1].ringsInHand--;
  }
  state.currentPhase = 'movement';
  (engine as unknown as { gameState: GameState }).gameState = state;
}

const step = (from: Position, to: Position): Move =>
  ({
    id: 'first-move',
    type: 'move_stack',
    player: 1,
    from,
    to,
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  }) as Move;

const keys = (spaces: Position[] = []) => spaces.map(positionToString).sort();

/** The stack option at this position, for a payment. */
function stackAt(choice: PlayerChoice, where: Position): unknown {
  if (choice.type !== 'ring_elimination') throw new Error(`Unexpected question: ${choice.type}`);
  return choice.options.find((o) => positionToString(o.stackPosition) === positionToString(where));
}

describe('ClientSandboxEngine: claiming cut-off areas (classic rules)', () => {
  it('combines a line and an area in one turn', async () => {
    const mover = pos(3, 12);
    const other = pos(15, 15);
    const { engine, asked } = newGame('square19', CLASSIC_THREE, 3, (choice) =>
      choice.type === 'ring_elimination'
        ? stackAt(choice, choice.eliminationContext === 'line' ? mover : other)
        : choice.options[0]
    );
    const border = [pos(5, 4), pos(5, 6), pos(4, 5), pos(6, 5)];
    const line = [pos(0, 10), pos(1, 10), pos(2, 10), pos(3, 10)];
    arrange(engine, ({ board }) => {
      addStack(board, pos(5, 5), 2);
      border.forEach((p) => addMarker(board, p, 1));
      addStack(board, pos(0, 0), 3);
      // The stack that moves leaves the fourth marker of the line behind.
      line.slice(0, 3).forEach((p) => addMarker(board, p, 1));
      addStack(board, line[3], 1, 2);
      addStack(board, other, 1, 2);
    });

    await engine.applyCanonicalMove(step(line[3], mover));

    const after = engine.getGameState();
    expect(after.moveHistory.map((m) => m.type)).toEqual([
      'move_stack',
      'process_line',
      'eliminate_rings_from_stack',
      'no_line_action',
      'choose_territory_option',
      'eliminate_rings_from_stack',
    ]);
    expect(asked.map((c) => c.type)).toEqual([
      'line_order',
      'ring_elimination',
      'region_order',
      'ring_elimination',
    ]);
    const claimed = [pos(5, 5), ...border, ...line];
    expect([...after.board.collapsedSpaces.keys()].sort()).toEqual(keys(claimed));
    expect(new Set(after.board.collapsedSpaces.values())).toEqual(new Set([1]));
    expect(after.players[0].territorySpaces).toBe(claimed.length);
    expect(after.board.stacks.has('5,5')).toBe(false);
    // One ring in the area, one for the line, and the whole cap of two for the area.
    expect(after.board.stacks.get(positionToString(mover))?.rings).toEqual([1]);
    expect(after.board.stacks.has(positionToString(other))).toBe(false);
    expect(after.players.map((p) => p.eliminatedRings)).toEqual([4, 0, 0]);
    expect(after.board.eliminatedRings[1]).toBe(4);
    expect(after.totalRingsEliminated).toBe(4);
    expect([after.currentPlayer, after.currentPhase]).toEqual([2, 'ring_placement']);
  });

  it('claims the second of two areas when the player picks it', async () => {
    const first = [pos(2, 2), pos(2, 3)];
    const second = [pos(5, 5), pos(5, 6)];
    const { engine, asked } = newGame('square8', CLASSIC_TWO, 2, (choice) => {
      if (choice.type !== 'region_order') return stackAt(choice, pos(7, 7));
      const areas = choice.options.filter((o) => o.regionId !== 'skip');
      return areas.length === 2
        ? choice.options[1]
        : choice.options.find((o) => o.regionId === 'skip');
    });
    arrange(engine, ({ board }) => {
      [...first, ...second].forEach((p) => addStack(board, p, 2));
      [
        ...[pos(1, 2), pos(3, 2), pos(1, 3), pos(3, 3), pos(2, 1), pos(2, 4)],
        ...[pos(4, 5), pos(6, 5), pos(4, 6), pos(6, 6), pos(5, 4), pos(5, 7)],
      ].forEach((p) => addMarker(board, p, 1));
      addStack(board, pos(0, 0), 1, 2);
      addStack(board, pos(7, 7), 1, 2);
      addStack(board, pos(7, 0), 1);
    });

    await engine.applyCanonicalMove(step(pos(7, 0), pos(6, 0)));

    const offered = asked.map((c) =>
      c.type === 'region_order' ? c.options.map((o) => keys(o.spaces)) : c.type
    );
    expect(offered).toEqual([
      [keys(first), keys(second), []],
      'ring_elimination',
      [keys(first), []],
    ]);
    const after = engine.getGameState();
    expect(after.moveHistory.map((m) => m.type)).toEqual([
      'move_stack',
      'no_line_action',
      'choose_territory_option',
      'eliminate_rings_from_stack',
      'skip_territory_processing',
    ]);
    for (const p of second) {
      expect(after.board.collapsedSpaces.get(positionToString(p))).toBe(1);
      expect(after.board.stacks.has(positionToString(p))).toBe(false);
    }
    for (const p of first) {
      expect(after.board.collapsedSpaces.has(positionToString(p))).toBe(false);
      expect(after.board.stacks.has(positionToString(p))).toBe(true);
    }
    expect(after.currentPlayer).toBe(2);
  });

  // The ring that moves lands on its own marker and is lost, so player 1 may have no stack left.
  it.each([
    { title: 'offers no area without a stack to pay with', canPay: false },
    { title: 'offers the same area with a stack to pay with', canPay: true },
  ])('$title', async ({ canPay }) => {
    const area = [pos(2, 2), pos(2, 3), pos(3, 2), pos(3, 3)];
    const { engine, asked } = newGame('square8', CLASSIC_TWO, 2, (choice) =>
      choice.type === 'region_order' ? choice.options.find((o) => o.regionId === 'skip') : undefined
    );
    arrange(engine, ({ board }) => {
      area.forEach((p) => addStack(board, p, 2, 2));
      [
        ...[pos(2, 1), pos(3, 1), pos(2, 4), pos(3, 4)],
        ...[pos(1, 2), pos(1, 3), pos(4, 2), pos(4, 3)],
      ].forEach((p) => addMarker(board, p, 1));
      // Player 1 needs a ring outside for the area to count as cut off. This one is buried.
      board.stacks.set('7,0', {
        position: pos(7, 0),
        rings: [2, 1],
        stackHeight: 2,
        capHeight: 1,
        controllingPlayer: 2,
      });
      addStack(board, pos(6, 6), 1);
      addMarker(board, pos(6, 7), 1);
      if (canPay) addStack(board, pos(0, 7), 1);
    });

    await engine.applyCanonicalMove(step(pos(6, 6), pos(6, 7)));

    const after = engine.getGameState();
    expect(after.players[0].eliminatedRings).toBe(1);
    expect([...after.board.stacks.values()].some((s) => s.controllingPlayer === 1)).toBe(canPay);
    expect(
      asked.map((c) => (c.type === 'region_order' ? c.options.map((o) => keys(o.spaces)) : c.type))
    ).toEqual(canPay ? [[keys(area), []]] : []);
    expect(after.moveHistory.map((m) => m.type)).toEqual([
      'move_stack',
      'no_line_action',
      canPay ? 'skip_territory_processing' : 'no_territory_action',
    ]);
    expect(after.board.collapsedSpaces.size).toBe(0);
    expect(area.every((p) => after.board.stacks.has(positionToString(p)))).toBe(true);
    expect(after.players[0].territorySpaces).toBe(0);
    expect(after.currentPlayer).toBe(2);
  });
});

describe('Areas on offer in a whole game between computer players (classic rules)', () => {
  it('are the same in the sandbox and on the server', async () => {
    const trace = await runSandboxAITrace('square8', 2, 5, 60, CLASSIC_TWO);
    const claim = trace.entries.findIndex(
      ({ action }) => action.type === 'choose_territory_option' && action.player === 2
    );
    expect(claim).toBeGreaterThanOrEqual(0);

    const sandbox = createSandboxEngineFromInitialState(trace.initialState, CLASSIC_TWO);
    const server = createBackendEngineFromInitialState(trace.initialState, CLASSIC_TWO);
    for (const state of [trace.initialState, sandbox.getGameState(), server.getGameState()]) {
      expect(state.rulesOptions).toEqual(CLASSIC_TWO);
    }
    for (const { action } of trace.entries.slice(0, claim)) {
      await sandbox.applyCanonicalMove(action);
      const legal = server.getValidMoves(server.getGameState().currentPlayer);
      const same = findMatchingBackendMove(action, legal);
      expect(same).not.toBeNull();
      expect(await server.makeMove(same!)).toMatchObject({ success: true });
    }

    const offers = [sandbox, server].map((game) => {
      const { currentPlayer, currentPhase } = game.getGameState();
      expect([currentPlayer, currentPhase]).toEqual([2, 'territory_processing']);
      return game
        .getValidMoves(2)
        .filter((m) => m.type === 'choose_territory_option')
        .map((m) => keys(m.disconnectedRegions?.[0]?.spaces).join(' '))
        .sort();
    });
    expect(offers[0]).toEqual(offers[1]);
    expect(offers[0]).toContain(
      keys(trace.entries[claim].action.disconnectedRegions?.[0]?.spaces).join(' ')
    );
  });
});
