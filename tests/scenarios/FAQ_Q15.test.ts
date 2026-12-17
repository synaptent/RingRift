/** FAQ Q15.3 and RR-CANON-R093, R101–R103. */
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { GameEngine } from '../../src/server/game/GameEngine';
import { validateCaptureMove } from '../../src/shared/engine/aggregates/CaptureAggregate';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import type { Move, Position } from '../../src/shared/types/game';
import { createTestPlayer, pos } from '../utils/fixtures';

type Host = GameEngine | ClientSandboxEngine;
const handler = {
  requestChoice: async (): Promise<never> => {
    throw new Error('Unexpected choice');
  },
};

function backend(players: number) {
  const engine = new GameEngine(
    'faq-q15',
    'square8',
    Array.from({ length: players }, (_, i) => createTestPlayer(i + 1)),
    { initialTime: 600, increment: 0, type: 'blitz' },
    false
  );
  expect(engine.startGame()).toBe(true);
  return engine;
}

function sandbox(players: number, boardType: 'square8' | 'square19' = 'square8') {
  return new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers: players,
      playerKinds: Array.from({ length: players }, () => 'human' as const),
    },
    interactionHandler: handler,
  });
}

function choice(engine: Host, player: number, type: Move['type'], to?: Position, count?: number) {
  const selected = engine
    .getValidMoves(player)
    .find(
      (m) =>
        m.type === type &&
        (!to || (m.to?.x === to.x && m.to.y === to.y)) &&
        (count === undefined || m.placementCount === count)
    );
  if (!selected)
    throw new Error(
      'Missing legal ' + type + ' for P' + player + ' in ' + engine.getGameState().currentPhase
    );
  return selected;
}

async function play(engine: Host, move: Move) {
  if (engine instanceof GameEngine) {
    expect(await engine.makeMove(move)).toMatchObject({ success: true });
  } else {
    await engine.applyCanonicalMove(move);
  }
}

// Start both engines on an empty board. The optional capture after P2's
// movement in the two-player opening is different from P1's first jump.
async function open(engine: Host, players: number) {
  const rows = players === 2 ? [2, 3] : [2, 3, 5];
  for (const [index, y] of rows.entries()) {
    const player = index + 1;
    const count = player === 1 || players === 2 ? 2 : 1;
    await play(engine, choice(engine, player, 'place_ring', pos(0, y), count));
    await play(engine, choice(engine, player, 'move_stack', pos(2, y)));
  }
  if (players === 2) {
    expect(engine.getGameState().currentPhase).toBe('capture');
    await play(engine, choice(engine, 2, 'skip_capture'));
  }
  await play(engine, choice(engine, 1, 'skip_placement'));
  expect(engine.getGameState().currentPhase).toBe('movement');
  return choice(engine, 1, 'overtaking_capture', pos(2, 4));
}

describe('FAQ Q15: Chain Capture Patterns', () => {
  describe.each([
    ['backend', backend],
    ['sandbox', sandbox],
  ] as const)('%s', (_name, create) => {
    it.each([
      { pattern: '180-degree reversal', players: 2, target: 3, end: 1, lastRing: 2 },
      { pattern: 'multi-step capture in line', players: 3, target: 5, end: 7, lastRing: 3 },
    ])('requires the continuation for a $pattern', async ({ players, target, end, lastRing }) => {
      const engine = create(players);
      try {
        const jump = await open(engine, players);
        expect(jump).toMatchObject({ from: pos(2, 2), captureTarget: pos(2, 3) });
        await play(engine, jump);
        const pending = engine.getGameState();
        expect(pending.currentPhase).toBe('chain_capture');
        expect(pending.board.stacks.get('2,4')?.rings).toEqual([1, 1, 2]);
        const moves = engine.getValidMoves(1);
        expect(moves.length).toBeGreaterThan(0);
        for (const move of moves) {
          expect(move).toMatchObject({
            type: 'continue_capture_segment',
            from: pos(2, 4),
            captureTarget: pos(2, target),
          });
        }
        await play(engine, choice(engine, 1, 'continue_capture_segment', pos(2, end)));
        const final = engine.getGameState();
        expect(final.currentPhase).toBe('ring_placement');
        expect(final.currentPlayer).toBe(2);
        expect(final.board.stacks.size).toBe(1);
        expect(final.board.stacks.get('2,' + end)).toMatchObject({
          stackHeight: 4,
          controllingPlayer: 1,
          rings: [1, 1, 2, lastRing],
        });
        expect(
          final.moveHistory.filter((m) => m.player === 1 && m.captureTarget).map((m) => m.type)
        ).toEqual(['overtaking_capture', 'continue_capture_segment']);
      } finally {
        if (engine instanceof GameEngine) engine.stopClocks();
      }
    });
  });

  it('rejects a post-movement jump with no prior landing and rejects a skip during the chain', async () => {
    const engine = backend(2);
    try {
      const jump = await open(engine, 2);
      // The old FAQ fixtures started in capture with no move_stack landing.
      expect(
        validateCaptureMove(
          { ...engine.getGameState(), currentPhase: 'capture', moveHistory: [] },
          jump
        )
      ).toMatchObject({ valid: false, reason: 'Missing prior capture or movement landing' });
      await play(engine, jump);
      const pending = engine.getGameState();
      expect(await engine.makeMove({ ...jump, type: 'skip_capture' })).toMatchObject({
        success: false,
        error: expect.stringContaining('must continue capturing'),
      });
      expect(engine.getGameState().moveHistory).toEqual(pending.moveHistory);
      await play(engine, choice(engine, 1, 'continue_capture_segment', pos(2, 1)));
      expect(engine.getGameState().currentPlayer).toBe(2);
    } finally {
      engine.stopClocks();
    }
  });

  it('ends a diagonal jump when the only target is consumed', async () => {
    const engine = backend(2);
    try {
      for (const [player, origin, landing] of [
        [1, pos(0, 1), pos(0, 0)],
        [2, pos(2, 1), pos(1, 1)],
      ] as const) {
        await play(engine, choice(engine, player, 'place_ring', origin, 1));
        await play(engine, choice(engine, player, 'move_stack', landing));
      }
      await play(engine, choice(engine, 1, 'skip_placement'));
      const jump = choice(engine, 1, 'overtaking_capture', pos(2, 2));
      expect(jump).toMatchObject({ from: pos(0, 0), captureTarget: pos(1, 1) });
      await play(engine, jump);
      const final = engine.getGameState();
      expect(final.board.stacks.get('2,2')?.rings).toEqual([1, 2]);
      expect(final.board.stacks.size).toBe(1);
      expect(final.currentPhase).toBe('ring_placement');
      expect(final.currentPlayer).toBe(2);
      expect(final.moveHistory.some((move) => move.type === 'continue_capture_segment')).toBe(
        false
      );
    } finally {
      engine.stopClocks();
    }
  });

  it('executes the four-ring square19 sandbox reversal', async () => {
    const engine = sandbox(2, 'square19');
    const state = engine.getGameState();
    state.currentPhase = 'movement';
    for (const [player, x, h] of [
      [1, 4, 4],
      [2, 6, 3],
    ] as const) {
      const seat = state.players.find((p) => p.playerNumber === player);
      if (!seat) throw new Error('Missing opening seat');
      seat.ringsInHand -= h;
      state.board.stacks.set(x + ',4', {
        position: pos(x, 4),
        rings: Array(h).fill(player),
        stackHeight: h,
        capHeight: h,
        controllingPlayer: player,
      });
    }
    engine.initFromSerializedState(serializeGameState(state), ['human', 'human'], handler);
    await play(engine, choice(engine, 1, 'overtaking_capture', pos(8, 4)));
    expect(engine.getGameState().currentPhase).toBe('chain_capture');
    await play(engine, choice(engine, 1, 'continue_capture_segment', pos(3, 4)));
    const board = engine.getGameState().board;
    expect(board.stacks.get('3,4')?.rings).toEqual([1, 1, 1, 1, 2, 2]);
    expect(board.stacks.get('6,4')?.rings).toEqual([2]);
  });
});
