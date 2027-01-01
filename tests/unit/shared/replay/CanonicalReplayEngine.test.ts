import { runInNewContext } from 'node:vm';
import { serializeGameState } from '../../../../src/shared/engine/contracts/serialization';
import { getValidMoves } from '../../../../src/shared/engine/orchestration/turnOrchestrator';
import { CanonicalReplayEngine } from '../../../../src/shared/replay';
import { validateMove } from '../../../../src/shared/engine/contracts/validators';
import type { GameState, Move, RulesOptions } from '../../../../src/shared/types/game';

describe('CanonicalReplayEngine', () => {
  it.each([
    ['standard', {}, undefined],
    ['joined', { boardEdges: 'joined' }, undefined],
    ['leave top', { leaveRing: 'either' }, 'top'],
    ['leave bottom', { leaveRing: 'either' }, 'bottom'],
  ] as const)(
    'keeps the %s starting position when the caller reuses it',
    async (_, rules, leaves) => {
      const options = {
        gameId: 'branches',
        boardType: 'square8',
        numPlayers: 2,
        strictReplay: true,
      } as const;
      const rulesOptions: RulesOptions = { ...rules };
      const seed: GameState = {
        ...new CanonicalReplayEngine(options).getState(),
        currentPhase: 'movement',
        rulesOptions,
        createdAt: new Date(1234),
      };
      seed.players[0].ringsInHand--;
      seed.players[1].ringsInHand--;
      if (rulesOptions.boardEdges) seed.board.edges = rulesOptions.boardEdges;
      const rings = [1, 2];
      seed.board.stacks.set('0,0', {
        position: { x: 0, y: 0 },
        rings,
        stackHeight: 2,
        capHeight: 1,
        controllingPlayer: 1,
      });
      const x = rulesOptions.boardEdges ? 6 : 2;
      const move = getValidMoves(seed).find(
        (m) =>
          m.type === 'move_stack' &&
          m.to.x === x &&
          m.to.y === 0 &&
          m.leaves === leaves &&
          (!rulesOptions.boardEdges || m.direction?.x === -1)
      );
      if (!move) throw new Error('Expected the recorded movement');
      const control = new CanonicalReplayEngine({
        ...options,
        initialState: serializeGameState(seed),
      });
      const replay = new CanonicalReplayEngine({ ...options, initialState: seed });
      const expected = await control.applyMove(move);
      expect(expected.success).toBe(true);

      // Prepare another branch using the same objects.
      rings[1] = 1;
      seed.players[1].ringsInHand = 0;
      seed.createdAt.setTime(4567);
      seed.board.collapsedSpaces.set(`${x},0`, 2);
      delete seed.board.edges;
      delete rulesOptions.leaveRing;
      delete rulesOptions.boardEdges;
      const result = await replay.applyMove(move);
      expect(result.success).toBe(true);
      expect(result.stateHash).toBe(expected.stateHash);
      expect(result.state.board.stacks).toEqual(expected.state.board.stacks);
      expect(result.state.createdAt).toEqual(new Date(1234));
    }
  );

  it('retains a Hex8 opening from another realm using local Maps, arrays and Dates', () => {
    const options = { gameId: 'foreign', boardType: 'hex8', numPlayers: 2 } as const;
    const seed = new CanonicalReplayEngine(options).getState();
    const foreign = runInNewContext('({ Map, Date, Array })') as Pick<
      typeof globalThis,
      'Map' | 'Date' | 'Array'
    >;
    const initialState: GameState = {
      ...seed,
      players: foreign.Array.from(seed.players),
      board: {
        ...seed.board,
        stacks: new foreign.Map(),
        markers: new foreign.Map(),
        collapsedSpaces: new foreign.Map(),
        territories: new foreign.Map(),
      },
      createdAt: new foreign.Date(1234),
    };
    initialState.board.markers.set('0,0,0', {
      position: { x: 0, y: 0, z: 0 },
      player: 2,
      type: 'regular',
    });
    initialState.players[0].rating = 1200;
    const replay = new CanonicalReplayEngine({ ...options, initialState });
    initialState.board.markers.clear();
    initialState.players[0].rating = 1300;
    expect(replay.getState().players[0].rating).toBe(1200);
    expect(replay.getState().players).toBeInstanceOf(Array);
    expect(replay.getState().board.markers).toBeInstanceOf(Map);
    expect(replay.getState().board.markers.get('0,0,0')?.player).toBe(2);
    expect(replay.getState().createdAt).toBeInstanceOf(Date);
    expect(replay.getState().createdAt.getTime()).toBe(1234);
  });

  it.each([
    ['square8', true],
    ['hex8', true],
    ['square8', false],
    ['hex8', false],
  ] as const)(
    'owns the submitted %s move before awaiting the adapter (native clone %s)',
    async (boardType, nativeClone) => {
      const engine = new CanonicalReplayEngine({
        gameId: 'submitted',
        boardType,
        numPlayers: 2,
        strictReplay: true,
      });
      const origin = boardType === 'hex8' ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
      const move: Move = {
        id: 'opening',
        type: 'place_ring',
        player: 1,
        placementCount: 1,
        to: { ...origin },
        timestamp: new Date(1234),
        thinkTime: 0,
        moveNumber: 1,
      };
      const clone = Object.getOwnPropertyDescriptor(globalThis, 'structuredClone');
      try {
        if (!nativeClone) {
          Object.defineProperty(globalThis, 'structuredClone', {
            value: undefined,
            configurable: true,
          });
        }
        const pending = engine.applyMove(move);
        move.id = 'next';
        move.timestamp.setTime(5678);
        expect(await pending).toMatchObject({ success: true });
      } finally {
        if (clone) Object.defineProperty(globalThis, 'structuredClone', clone);
        else Reflect.deleteProperty(globalThis, 'structuredClone');
      }
      move.to.x = 2;
      const recorded = engine.getState().moveHistory[0];
      expect(validateMove(recorded)).toMatchObject({ success: true });
      expect(recorded.timestamp).toBeInstanceOf(Date);
      expect(recorded).toMatchObject({
        id: 'opening',
        to: origin,
        timestamp: new Date(1234),
      });
      expect([...engine.getState().board.stacks.values()].map((s) => s.position)).toEqual([origin]);
    }
  );

  it('applies a no_placement_action in ring_placement and advances turn', async () => {
    const engine = new CanonicalReplayEngine({
      gameId: 'test-game',
      boardType: 'square8',
      numPlayers: 2,
    });

    const move: Move = {
      id: 'm1',
      type: 'no_placement_action',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };

    // Python recordings can add a null z to a two-dimensional sentinel.
    // Reproduce that wire input separately from the typed Square8 move.
    Object.assign(move.to, { z: null });
    const result = await engine.applyMove(move);

    expect(result.success).toBe(true);
    expect(result.state.currentPlayer).toBe(1);
    expect(result.state.currentPhase).toBe('movement');
    // CanonicalReplayEngine uses 'active' for parity with Python's selfplay state
    expect(result.state.gameStatus).toBe('active');
  });

  it.each(['finished', 'completed', 'abandoned'] as const)(
    'rejects actions against a %s recording even with a stale placement phase',
    async (gameStatus) => {
      const options = { gameId: 'terminal', boardType: 'square8', numPlayers: 2 } as const;
      const initial = new CanonicalReplayEngine(options).getState();
      const placement = getValidMoves(initial).find((move) => move.type === 'place_ring');
      if (!placement) throw new Error('Expected an opening placement');
      const saved = serializeGameState({ ...initial, gameStatus });

      for (const strictReplay of [false, true]) {
        const engine = new CanonicalReplayEngine({ ...options, initialState: saved, strictReplay });
        const before = engine.getStateHash();
        const result = await engine.applyMove(placement);
        expect(result).toMatchObject({
          success: false,
          isGameOver: true,
          stateHash: before,
          error: 'Cannot replay another action after game over',
        });
        expect(engine.getState().gameStatus).toBe(gameStatus);
        expect(engine.getMoveCount()).toBe(0);
        expect(engine.getState().moveHistory).toHaveLength(0);
      }
    }
  );

  it.each(['completed', 'finished'] as const)('scores buried rings (%s)', (gameStatus) => {
    const base = new CanonicalReplayEngine({
      gameId: 'buried-score-game',
      boardType: 'square8',
      numPlayers: 2,
    }).getState();

    // Completed state where player 1 won by elimination, with a mixed stack [1, 2, 2]
    // (player 1 controls cap, player 2 owns 2 buried rings)
    const stacks = new Map(base.board.stacks);
    stacks.set('3,3', {
      position: { x: 3, y: 3 },
      rings: [1, 2, 2],
      stackHeight: 3,
      capHeight: 1,
      controllingPlayer: 1,
    });
    const terminalState = {
      ...base,
      gameStatus,
      currentPhase: 'game_over' as const,
      winner: 1,
      board: {
        ...base.board,
        stacks,
      },
      players: base.players.map((p) =>
        p.playerNumber === 1
          ? { ...p, ringsInHand: 4, eliminatedRings: 18 }
          : { ...p, ringsInHand: 2, eliminatedRings: 5 }
      ),
    };

    const replay = new CanonicalReplayEngine({
      gameId: 'buried-score-game',
      boardType: 'square8',
      numPlayers: 2,
      initialState: terminalState,
    });

    const result = replay.getVictoryResult();
    expect(result).not.toBeNull();
    expect(result?.winner).toBe(1);
    // Player 1: 4 in hand + 1 ring in stack = 5 (NOT 4 + 3 = 7)
    // Player 2: 2 in hand + 2 buried rings in stack = 4 (NOT 2 + 0 = 2)
    expect(result?.finalScore.ringsRemaining[1]).toBe(5);
    expect(result?.finalScore.ringsRemaining[2]).toBe(4);
  });
});
