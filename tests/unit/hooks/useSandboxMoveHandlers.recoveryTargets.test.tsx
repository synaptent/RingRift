/**
 * @jest-environment jsdom
 *
 * Sandbox: every legal recovery slide can be made by clicking.
 *
 * The sandbox's landing helper listed only recovery slides that complete a
 * line, while the rules (RR-CANON-R112) also allow fallback and stack-strike
 * slides. Clicking the marker for one of those showed no targets, so a human
 * could not make a legal move. Position from a random 4-player click game:
 * player 3 controls no stack; its only recovery slide is a stack strike from
 * g4 onto the stack at h5.
 */

import { renderHook, act } from '@testing-library/react';
import { useSandboxMoveHandlers } from '../../../src/client/hooks/useSandboxMoveHandlers';
import type { UseSandboxMoveHandlersOptions } from '../../../src/client/hooks/useSandboxMoveHandlers';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import type { SandboxInteractionHandler } from '../../../src/client/sandbox/ClientSandboxEngine';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import type { Position } from '../../../src/shared/types/game';

const POSITION = {
  stacks: {
    '7,3': {
      position: { x: 7, y: 3 },
      rings: [2, 3],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    },
  },
  markers: {
    '7,4': { position: { x: 7, y: 4 }, player: 2, type: 'regular' },
    '6,4': { position: { x: 6, y: 4 }, player: 3, type: 'regular' },
    '6,3': { position: { x: 6, y: 3 }, player: 1, type: 'regular' },
    '7,5': { position: { x: 7, y: 5 }, player: 2, type: 'regular' },
  },
  collapsedSpaces: {
    '2,4': 2,
    '3,2': 1,
    '1,1': 3,
    '4,5': 1,
    '0,0': 2,
    '0,1': 2,
    '1,0': 2,
    '0,2': 2,
    '1,2': 4,
    '2,2': 4,
    '1,3': 4,
    '6,7': 1,
    '4,7': 1,
    '2,3': 1,
    '3,3': 1,
    '7,7': 1,
    '7,6': 1,
    '0,3': 1,
    '0,4': 1,
    '6,0': 2,
    '6,1': 2,
    '6,2': 2,
    '5,2': 3,
    '2,0': 3,
    '2,1': 3,
    '3,0': 3,
    '3,1': 3,
    '4,1': 3,
    '5,1': 3,
    '5,0': 3,
    '4,0': 3,
    '4,2': 3,
    '5,3': 1,
    '3,6': 4,
    '4,3': 3,
    '4,4': 3,
    '3,4': 3,
    '5,4': 3,
    '0,5': 4,
    '0,6': 4,
    '1,5': 4,
    '0,7': 4,
    '1,6': 4,
    '2,5': 4,
    '1,4': 4,
    '1,7': 4,
    '2,6': 4,
    '2,7': 4,
    '3,7': 4,
    '3,5': 4,
    '7,0': 1,
    '7,1': 1,
    '7,2': 1,
    '4,6': 2,
    '5,6': 2,
    '5,7': 2,
    '6,6': 2,
    '5,5': 2,
    '6,5': 2,
  },
  eliminatedRings: { '1': 12, '2': 9, '3': 9, '4': 21 },
  players: [
    { playerNumber: 1, ringsInHand: 5, eliminatedRings: 12, territorySpaces: 14 },
    { playerNumber: 2, ringsInHand: 7, eliminatedRings: 9, territorySpaces: 14 },
    { playerNumber: 3, ringsInHand: 6, eliminatedRings: 9, territorySpaces: 15 },
    { playerNumber: 4, ringsInHand: 1, eliminatedRings: 21, territorySpaces: 16 },
  ],
};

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

async function flush() {
  for (let i = 0; i < 30; i++) await Promise.resolve();
}

function setup() {
  const engine = new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 4,
      playerKinds: ['human', 'human', 'human', 'human'],
    },
    interactionHandler: handler,
  });
  const serialized = serializeGameState(engine.getGameState()) as unknown as {
    board: Record<string, unknown>;
    players: Array<Record<string, unknown>>;
    currentPlayer: number;
    currentPhase: string;
  };
  serialized.board = {
    ...serialized.board,
    stacks: POSITION.stacks,
    markers: POSITION.markers,
    collapsedSpaces: POSITION.collapsedSpaces,
    eliminatedRings: POSITION.eliminatedRings,
  };
  serialized.players = serialized.players.map((p, i) => ({ ...p, ...POSITION.players[i] }));
  serialized.currentPlayer = 3;
  serialized.currentPhase = 'movement';
  engine.initFromSerializedState(
    serialized as never,
    ['human', 'human', 'human', 'human'],
    handler
  );
  return engine;
}

describe('sandbox recovery slide targets', () => {
  it('offers and applies a stack-strike recovery slide by clicking', async () => {
    const engine = setup();
    const from: Position = { x: 6, y: 4 };
    const to: Position = { x: 7, y: 3 };

    const legal = engine
      .getValidMoves(3)
      .filter((m) => m.type === 'recovery_slide' && m.from?.x === 6 && m.from?.y === 4);
    expect(legal.map((m) => m.to)).toEqual([to]);

    expect(engine.getValidLandingPositionsForCurrentPlayer(from)).toEqual([to]);

    let selected: Position | undefined;
    let targets: Position[] = [];
    const options = (): UseSandboxMoveHandlersOptions => ({
      sandboxEngine: engine,
      selected,
      setSelected: ((p: Position | undefined) => {
        selected = p;
      }) as UseSandboxMoveHandlersOptions['setSelected'],
      validTargets: targets,
      setValidTargets: ((t: Position[]) => {
        targets = t;
      }) as UseSandboxMoveHandlersOptions['setValidTargets'],
      bumpSandboxTurn: jest.fn(),
      setSandboxStateVersion: jest.fn(),
      maybeRunSandboxAiIfNeeded: jest.fn(),
      requestRecoveryChoice: jest.fn(() => Promise.resolve('option1' as const)),
      analyzeInvalidMove: jest.fn(() => 'no_valid_move_here' as never),
      triggerInvalidMove: jest.fn(),
    });
    const hook = renderHook(() => useSandboxMoveHandlers(options()));

    await act(async () => {
      hook.result.current.handleFirstClick(from);
      await flush();
    });
    expect(targets).toEqual([to]);

    hook.rerender();
    await act(async () => {
      hook.result.current.handleTargetClick(to);
      await flush();
    });
    const history = engine.getGameState().moveHistory;
    expect(history[0]?.type).toBe('recovery_slide');
    expect(history[0]?.from).toEqual(from);
    expect(history[0]?.to).toEqual(to);
  });
});
