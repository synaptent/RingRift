/**
 * @jest-environment jsdom
 *
 * Sandbox: a player with no rings in hand is asked for the right thing.
 *
 * The engine records the empty-hand placement step on a timer after the
 * previous player's turn has been drawn. The page was not told, so it kept
 * showing "Place Rings" for the whole turn. A player who also controlled no
 * stacks was given no hint that a marker could be slid.
 */

import { useMemo } from 'react';
import { act, renderHook, waitFor } from '@testing-library/react';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import { getTurnGuide } from '../../../src/client/components/game/turnGuide';
import { analyzeInvalidMove } from '../../../src/client/hooks/useInvalidMoveFeedback';
import type { SandboxInteractionHandler } from '../../../src/client/sandbox/ClientSandboxEngine';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';

const handler: SandboxInteractionHandler = {
  requestChoice: jest.fn(async () => {
    throw new Error('no choice expected');
  }) as unknown as SandboxInteractionHandler['requestChoice'],
};

const stack = (x: number, y: number, rings: number[]) => ({
  position: { x, y },
  rings,
  stackHeight: rings.length,
  capHeight: rings.findIndex((r) => r !== rings[0]) < 0 ? rings.length : 1,
  controllingPlayer: rings[0],
});

/** Reads the game the way the sandbox page does: only when the version changes. */
function useDisplayedTurn() {
  const sandbox = useSandbox();
  const { sandboxEngine: engine, sandboxStateVersion: version } = sandbox;
  const state = useMemo(() => engine?.getGameState() ?? null, [engine, version]);
  const moves = state && engine ? engine.getValidMoves(state.currentPlayer) : [];
  const guide =
    state &&
    getTurnGuide({
      phase: state.currentPhase,
      actor: { name: 'You', kind: 'you' },
      canPlace: moves.some((move) => move.type === 'place_ring'),
      canMoveNow: true,
      mustSlide: moves.some((move) => move.type === 'recovery_slide'),
    });
  const phase =
    state && toHUDViewModel(state, { connectionStatus: 'connected', isSpectator: false }).phase;
  return { sandbox, state, phase, guide };
}

/** Player 1 moves; player 2 then starts a turn with an empty hand. */
async function startEmptyHandTurn(board: { stacks: unknown; markers: unknown }) {
  const view = renderHook(useDisplayedTurn, { wrapper: SandboxProvider });
  act(() => {
    view.result.current.sandbox.initLocalSandboxEngine({
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'human'],
      interactionHandler: handler,
    });
  });
  const engine = view.result.current.sandbox.sandboxEngine!;
  const serialized = serializeGameState(engine.getGameState()) as unknown as {
    board: Record<string, unknown>;
    players: Array<Record<string, unknown>>;
    currentPlayer: number;
    currentPhase: string;
  };
  serialized.board = { ...serialized.board, ...board };
  serialized.players = serialized.players.map((p, i) => ({ ...p, ringsInHand: i === 0 ? 5 : 0 }));
  serialized.currentPlayer = 1;
  serialized.currentPhase = 'movement';
  engine.initFromSerializedState(serialized as never, ['human', 'human'], handler);

  const move = engine
    .getValidMoves(1)
    .find((m) => m.type === 'move_stack' && m.from?.x === 0 && m.to.x === 1 && m.to.y === 0)!;
  await act(async () => {
    await engine.applyCanonicalMove(move);
    // The page redraws once when the move is done, before the timer runs.
    view.result.current.sandbox.setSandboxStateVersion((v) => v + 1);
  });
  expect(view.result.current.state?.currentPlayer).toBe(2);
  return { view, engine };
}

describe('sandbox prompt for a player with no rings in hand', () => {
  it('asks for a stack to move once the empty placement step is recorded', async () => {
    const { view, engine } = await startEmptyHandTurn({
      stacks: { '0,0': stack(0, 0, [1]), '5,5': stack(5, 5, [2]) },
      markers: {},
    });

    await waitFor(() => expect(view.result.current.state?.currentPhase).toBe('movement'));
    expect(engine.getGameState().moveHistory.at(-1)?.type).toBe('no_placement_action');
    expect(view.result.current.phase?.label).toBe('Move');
    expect(view.result.current.phase?.actionHint).toMatch(/Select your stack/);
    expect(view.result.current.guide?.title).toBe('Your turn: pick a stack');
  });

  it('asks for a marker when the player controls no stacks', async () => {
    const { view, engine } = await startEmptyHandTurn({
      stacks: { '0,0': stack(0, 0, [1]), '5,1': stack(5, 1, [1, 2]) },
      markers: { '4,6': { position: { x: 4, y: 6 }, player: 2, type: 'regular' } },
    });

    await waitFor(() => expect(view.result.current.state?.currentPhase).toBe('movement'));
    expect(view.result.current.phase).toMatchObject({
      phaseKey: 'movement',
      label: 'Slide a Marker',
      actionHint: 'Click one of your markers, then a highlighted space',
    });
    expect(view.result.current.guide).toMatchObject({
      title: 'Your turn: slide a marker',
      topic: 'recovery_action',
    });
    // Neither an empty space nor an opponent's stack can be picked up.
    for (const pos of [
      { x: 2, y: 2 },
      { x: 5, y: 1 },
    ]) {
      expect(
        analyzeInvalidMove(engine.getGameState(), pos, { validMoves: engine.getValidMoves(2) })
      ).toBe('must_slide_marker');
    }
  });
});
