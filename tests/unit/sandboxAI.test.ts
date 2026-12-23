/**
 * Unit tests for sandboxAI.ts
 *
 * Tests for sandbox AI decision-making functions: buildSandboxMovementCandidates,
 * selectSandboxMovementMove, and maybeRunAITurnSandbox.
 */

import {
  resetSandboxAIStallCounters,
  buildSandboxMovementCandidates,
  selectSandboxMovementMove,
  maybeRunAITurnSandbox,
  SandboxAIHooks,
} from '../../src/client/sandbox/sandboxAI';
import { act, renderHook } from '@testing-library/react';
import { useSandboxAIServiceStatus } from '../../src/client/hooks/useSandboxAIServiceStatus';
import {
  getSandboxAiDiagnostics,
  recordSandboxAiDiagnostics,
} from '../../src/client/sandbox/sandboxAiDiagnostics';
import { SandboxOpponents } from '../../src/client/utils/aiOpponent';
import {
  createTestGameState,
  createTestPlayer,
  createTestBoard,
  pos,
  posStr,
} from '../utils/fixtures';
import type {
  GameState,
  Move,
  Position,
  BoardState,
  LocalAIRng,
} from '../../src/shared/types/game';

describe('sandboxAI', () => {
  // Create a mock RNG for deterministic tests
  // LocalAIRng is just () => number
  function createMockRng(values: number[] = [0.5]): LocalAIRng {
    let index = 0;
    return () => {
      const value = values[index % values.length];
      index++;
      return value;
    };
  }

  // Helper to create AI player
  function createAIPlayer(playerNumber: number, overrides: Partial<any> = {}) {
    return createTestPlayer(playerNumber, { type: 'ai', ...overrides });
  }

  // Helper to create human player
  function createHumanPlayer(playerNumber: number, overrides: Partial<any> = {}) {
    return createTestPlayer(playerNumber, { type: 'human', ...overrides });
  }

  // Create mock hooks with sensible defaults
  function createMockHooks(overrides: Partial<SandboxAIHooks> = {}): SandboxAIHooks {
    return {
      getPlayerStacks: jest.fn().mockReturnValue([]),
      hasAnyLegalMoveOrCaptureFrom: jest.fn().mockReturnValue(true),
      enumerateLegalRingPlacements: jest.fn().mockReturnValue([]),
      getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([]),
      createHypotheticalBoardWithPlacement: jest.fn().mockImplementation((board) => board),
      tryPlaceRings: jest.fn().mockResolvedValue(true),
      enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]),
      enumerateSimpleMovementLandings: jest.fn().mockReturnValue([]),
      maybeProcessForcedEliminationForCurrentPlayer: jest.fn().mockReturnValue(false),
      handleMovementClick: jest.fn().mockResolvedValue(undefined),
      appendHistoryEntry: jest.fn(),
      getGameState: jest.fn().mockReturnValue(
        createTestGameState({
          currentPlayer: 1,
          currentPhase: 'ring_placement',
          gameStatus: 'active',
          players: [createAIPlayer(1), createAIPlayer(2)],
        })
      ),
      setGameState: jest.fn(),
      setLastAIMove: jest.fn(),
      setSelectedStackKey: jest.fn(),
      getMustMoveFromStackKey: jest.fn().mockReturnValue(undefined),
      applyCanonicalMove: jest.fn().mockResolvedValue(undefined),
      hasPendingTerritorySelfElimination: jest.fn().mockReturnValue(false),
      hasPendingLineRewardElimination: jest.fn().mockReturnValue(false),
      canCurrentPlayerSwapSides: jest.fn().mockReturnValue(false),
      applySwapSidesForCurrentPlayer: jest.fn().mockReturnValue(false),
      ...overrides,
    };
  }

  describe('buildSandboxMovementCandidates', () => {
    it('returns empty candidates when no stacks available', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'movement',
        players: [createAIPlayer(1), createAIPlayer(2)],
      });
      const hooks = createMockHooks({
        getPlayerStacks: jest.fn().mockReturnValue([]),
        enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]),
        enumerateSimpleMovementLandings: jest.fn().mockReturnValue([]),
      });
      const rng = createMockRng();

      const result = buildSandboxMovementCandidates(gameState, hooks, rng);

      expect(result.candidates).toHaveLength(0);
      expect(result.debug.captureCount).toBe(0);
      expect(result.debug.simpleMoveCount).toBe(0);
    });

    it('builds capture candidates from player stacks', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'movement',
        players: [createAIPlayer(1), createAIPlayer(2)],
      });

      const stack = {
        position: pos(2, 2),
        rings: [1, 1, 1],
        stackHeight: 3,
        capHeight: 3,
        controllingPlayer: 1,
      };

      const captureSegment = {
        from: pos(2, 2),
        target: pos(3, 2),
        landing: pos(4, 2),
      };

      const hooks = createMockHooks({
        getPlayerStacks: jest.fn().mockReturnValue([stack]),
        enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([captureSegment]),
        enumerateSimpleMovementLandings: jest.fn().mockReturnValue([]),
      });
      const rng = createMockRng();

      const result = buildSandboxMovementCandidates(gameState, hooks, rng);

      expect(result.candidates).toHaveLength(1);
      expect(result.candidates[0].type).toBe('overtaking_capture');
      expect(result.debug.captureCount).toBe(1);
    });

    it('builds simple movement candidates', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'movement',
        players: [createAIPlayer(1), createAIPlayer(2)],
      });

      const hooks = createMockHooks({
        getPlayerStacks: jest.fn().mockReturnValue([]),
        enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]),
        enumerateSimpleMovementLandings: jest.fn().mockReturnValue([
          { fromKey: '2,2', to: pos(2, 4) },
          { fromKey: '2,2', to: pos(4, 2) },
        ]),
      });
      const rng = createMockRng();

      const result = buildSandboxMovementCandidates(gameState, hooks, rng);

      expect(result.candidates).toHaveLength(2);
      expect(result.candidates[0].type).toBe('move_stack');
      expect(result.debug.simpleMoveCount).toBe(2);
    });

    it('filters candidates by mustMoveFromStackKey', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'movement',
        players: [createAIPlayer(1), createAIPlayer(2)],
      });

      const stack1 = {
        position: pos(2, 2),
        rings: [1, 1],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      };
      const stack2 = {
        position: pos(4, 4),
        rings: [1, 1, 1],
        stackHeight: 3,
        capHeight: 3,
        controllingPlayer: 1,
      };

      const hooks = createMockHooks({
        getPlayerStacks: jest.fn().mockReturnValue([stack1, stack2]),
        getMustMoveFromStackKey: jest.fn().mockReturnValue('2,2'),
        enumerateCaptureSegmentsFrom: jest.fn().mockImplementation((position) => {
          // Only return captures from the must-move stack
          if (position.x === 2 && position.y === 2) {
            return [{ from: pos(2, 2), target: pos(3, 2), landing: pos(4, 2) }];
          }
          return [];
        }),
        enumerateSimpleMovementLandings: jest.fn().mockReturnValue([
          { fromKey: '2,2', to: pos(2, 4) },
          { fromKey: '4,4', to: pos(4, 6) }, // This should be filtered out
        ]),
      });
      const rng = createMockRng();

      const result = buildSandboxMovementCandidates(gameState, hooks, rng);

      // Only the stack at 2,2 should have its moves included
      expect(result.candidates.length).toBe(2); // 1 capture + 1 simple move from 2,2
      expect(result.candidates.every((c) => c.from?.x === 2 && c.from?.y === 2)).toBe(true);
    });

    it('handles hex positions with z coordinate in fromKey', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'movement',
        boardType: 'hexagonal',
        players: [createAIPlayer(1), createAIPlayer(2)],
      });

      const hooks = createMockHooks({
        getPlayerStacks: jest.fn().mockReturnValue([]),
        enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]),
        enumerateSimpleMovementLandings: jest
          .fn()
          .mockReturnValue([{ fromKey: '1,0,-1', to: { x: 2, y: 0, z: -2 } }]),
      });
      const rng = createMockRng();

      const result = buildSandboxMovementCandidates(gameState, hooks, rng);

      expect(result.candidates).toHaveLength(1);
      expect(result.candidates[0].from).toEqual({ x: 1, y: 0, z: -1 });
    });

    it('handles invalid fromKey format with fallback', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'movement',
        players: [createAIPlayer(1), createAIPlayer(2)],
      });

      const hooks = createMockHooks({
        getPlayerStacks: jest.fn().mockReturnValue([]),
        enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]),
        enumerateSimpleMovementLandings: jest
          .fn()
          .mockReturnValue([{ fromKey: 'invalid', to: pos(2, 4) }]),
      });
      const rng = createMockRng();

      const result = buildSandboxMovementCandidates(gameState, hooks, rng);

      expect(result.candidates).toHaveLength(1);
      // Invalid key should fallback to {0, 0}
      expect(result.candidates[0].from).toEqual({ x: 0, y: 0 });
    });
  });

  describe('selectSandboxMovementMove', () => {
    it('returns null when candidates are empty', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        players: [createAIPlayer(1), createAIPlayer(2)],
      });
      const rng = createMockRng();

      const result = selectSandboxMovementMove(gameState, [], rng, false);

      expect(result).toBeNull();
    });

    it('selects a move in parity mode', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        players: [createAIPlayer(1), createAIPlayer(2)],
      });
      const candidates: Move[] = [
        {
          type: 'move_stack',
          player: 1,
          from: pos(2, 2),
          to: pos(2, 4),
          id: '',
          timestamp: new Date(),
          thinkTime: 0,
          moveNumber: 1,
        },
      ];
      const rng = createMockRng([0.1]);

      const result = selectSandboxMovementMove(gameState, candidates, rng, true);

      expect(result).not.toBeNull();
      expect(result?.type).toBe('move_stack');
    });

    it('selects a move in default (non-parity) mode', () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        players: [createAIPlayer(1), createAIPlayer(2)],
      });
      const candidates: Move[] = [
        {
          type: 'overtaking_capture',
          player: 1,
          from: pos(2, 2),
          captureTarget: pos(3, 2),
          to: pos(4, 2),
          id: '',
          timestamp: new Date(),
          thinkTime: 0,
          moveNumber: 1,
        },
      ];
      const rng = createMockRng([0.5]);

      const result = selectSandboxMovementMove(gameState, candidates, rng, false);

      expect(result).not.toBeNull();
      expect(result?.type).toBe('overtaking_capture');
    });
  });

  describe('mandatory bookkeeping and opponent diagnostics', () => {
    const originalFetch = globalThis.fetch;
    beforeEach(() => {
      jest.useFakeTimers();
      resetSandboxAIStallCounters();
      delete window.__RINGRIFT_SANDBOX_AI_META__;
      globalThis.fetch = jest.fn();
    });
    afterEach(() => {
      jest.useRealTimers();
      resetSandboxAIStallCounters();
      delete window.__RINGRIFT_SANDBOX_AI_META__;
      globalThis.fetch = originalFetch;
    });

    function fixture(phase: 'ring_placement' | 'movement', type: Move['type']) {
      const state = createTestGameState({
        players: [createAIPlayer(1), createHumanPlayer(2)],
        currentPlayer: 1,
        currentPhase: phase,
        gameStatus: 'active',
      });
      const move: Move = {
        id: 'm1',
        type,
        to: pos(0, 0),
        player: 1,
        moveNumber: 1,
        timestamp: new Date(),
        thinkTime: 0,
      };
      const policy = new SandboxOpponents();
      const hooks = createMockHooks({
        getGameState: () => state,
        opponents: () => policy,
        getValidMovesForCurrentPlayer: () => [move],
      });
      const run = async () => {
        const turn = maybeRunAITurnSandbox(hooks, createMockRng());
        await jest.advanceTimersByTimeAsync(0);
        await turn;
      };
      return { run, hooks, policy, move, state };
    }

    it.each([
      ['ring_placement', 'no_placement_action'],
      ['movement', 'no_movement_action'],
    ] as const)(
      'records the required %s step without announcing a weaker opponent',
      async (phase, type) => {
        const { run, hooks, move } = fixture(phase, type);
        const { result } = renderHook(useSandboxAIServiceStatus);
        await act(async () => {
          await run();
          await jest.advanceTimersByTimeAsync(500);
        });
        expect(hooks.applyCanonicalMove).toHaveBeenCalledTimes(1);
        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(move);
        expect(hooks.setLastAIMove).toHaveBeenLastCalledWith(move);
        expect(globalThis.fetch).not.toHaveBeenCalled();
        expect(result.current.state).toMatchObject({
          status: 'unknown',
          message: null,
          failureCount: 0,
        });
        expect(getSandboxAiDiagnostics()[1]).toBeUndefined();
      }
    );

    describe('stall isolation', () => {
      function mockEngine(rebuildHooks: boolean) {
        const { hooks, state } = fixture('movement', 'no_movement_action');
        state.id = 'reused-scenario';
        const engine = {};
        async function step() {
          // The client builds a new hooks bag on each turn. The mock deliberately
          // leaves the position unchanged to exercise the existing no-op limit.
          const turnHooks = rebuildHooks ? { ...hooks, stallOwner: engine } : hooks;
          const turn = maybeRunAITurnSandbox(turnHooks, createMockRng());
          await jest.advanceTimersByTimeAsync(0);
          await turn;
        }
        return { hooks, step };
      }

      it.each([true, false])(
        'keeps the stop local to one engine (fresh hooks: %s)',
        async (fresh) => {
          const first = mockEngine(fresh);
          const other = mockEngine(fresh);
          for (let n = 0; n < 10; n++) await first.step();
          await first.step();
          expect(first.hooks.applyCanonicalMove).toHaveBeenCalledTimes(10);
          await other.step();
          expect(other.hooks.applyCanonicalMove).toHaveBeenCalledTimes(1);
          await first.step();
          expect(first.hooks.applyCanonicalMove).toHaveBeenCalledTimes(10);

          resetSandboxAIStallCounters();
          await first.step();
          expect(first.hooks.applyCanonicalMove).toHaveBeenCalledTimes(11);
          expect(globalThis.fetch).not.toHaveBeenCalled();
        }
      );
    });

    it('preserves genuine network warnings across a mandatory step before the next poll', async () => {
      const { run, state } = fixture('movement', 'no_movement_action');
      const { result } = renderHook(useSandboxAIServiceStatus);
      recordSandboxAiDiagnostics({
        timestamp: Date.now(),
        gameId: state.id,
        boardType: state.boardType,
        numPlayers: 2,
        playerNumber: 1,
        requestedDifficulty: 8,
        source: 'service',
        fallbackReason: 'requested_neural_net_unavailable',
      });
      const prior = getSandboxAiDiagnostics()[1];
      await act(async () => {
        await run();
        await jest.advanceTimersByTimeAsync(500);
      });
      expect(result.current.state.status).toBe('degraded');
      expect(result.current.state.message).toContain('could not be loaded');
      expect(getSandboxAiDiagnostics()[1]).toBe(prior);
    });

    it.each([true, false])(
      'reports a local opponent without claiming an outage (local at setup %s)',
      async (localOnly) => {
        const { run, hooks, state } = fixture('ring_placement', 'place_ring');
        const policy = new SandboxOpponents(localOnly, () => 4);
        hooks.opponents = () => policy;
        const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);
        globalThis.fetch = jest.fn().mockResolvedValue({ ok: false });
        try {
          const { result } = renderHook(useSandboxAIServiceStatus);
          await act(async () => {
            await run();
            await jest.advanceTimersByTimeAsync(500);
          });
          expect(policy.localAfterMove(state.players[0].id)).toBe(localOnly ? 0 : 4);
          expect(globalThis.fetch).toHaveBeenCalledTimes(localOnly ? 0 : 1);
          expect(confirm).toHaveBeenCalledTimes(localOnly ? 0 : 1);
          const diagnostic = getSandboxAiDiagnostics()[1];
          expect(diagnostic?.source).toBe('local');
          expect(diagnostic?.error).toBeUndefined();
          expect(result.current.state).toMatchObject({
            status: 'degraded',
            failureCount: 0,
            lastFailureAt: null,
            lastSuccessAt: null,
          });
          expect(result.current.state.message).toMatch(/Player 1: .*simpler computer player/);
        } finally {
          confirm.mockRestore();
        }
      }
    );

    it('keeps a retired trace entry out of the replacement sandbox', async () => {
      const previous = window.__RINGRIFT_SANDBOX_TRACE__;
      const env = jest.replaceProperty(process, 'env', {
        ...process.env,
        RINGRIFT_ENABLE_SANDBOX_AI_STALL_DIAGNOSTICS: '1',
      });
      try {
        await jest.isolateModulesAsync(async () => {
          const { maybeRunAITurnSandbox: runTurn } =
            await import('../../src/client/sandbox/sandboxAI');
          const { SandboxOpponents: Opponents } = await import('../../src/client/utils/aiOpponent');
          const retired = fixture('ring_placement', 'place_ring');
          const policy = new Opponents();
          let release: () => void = () => {
            throw new Error('missing pending reply');
          };
          const response = new Promise<void>((resolve) => {
            release = resolve;
          });
          globalThis.fetch = jest.fn().mockImplementation(async () => {
            await response;
            return { ok: false };
          });
          const turn = runTurn({ ...retired.hooks, opponents: () => policy }, createMockRng());
          await jest.advanceTimersByTimeAsync(0);
          expect(globalThis.fetch).toHaveBeenCalledTimes(1);
          policy.cancelPending();
          window.__RINGRIFT_SANDBOX_TRACE__ = [];
          release();
          await turn;
          expect(globalThis.fetch).toHaveBeenCalledTimes(1);
          expect(retired.hooks.applyCanonicalMove).not.toHaveBeenCalled();
          expect(window.__RINGRIFT_SANDBOX_TRACE__).toEqual([]);

          const fresh = fixture('movement', 'no_movement_action');
          const next = runTurn(fresh.hooks, createMockRng());
          await jest.advanceTimersByTimeAsync(0);
          await next;
          expect(window.__RINGRIFT_SANDBOX_TRACE__).toEqual([
            expect.objectContaining({ kind: 'ai_turn' }),
          ]);
        });
      } finally {
        env.restore();
        if (previous) window.__RINGRIFT_SANDBOX_TRACE__ = previous;
        else delete window.__RINGRIFT_SANDBOX_TRACE__;
      }
    });

    it.each([true, false])(
      'isolates traces without an opponent signal (enabled=%s)',
      async (enabled) => {
        const previous = window.__RINGRIFT_SANDBOX_TRACE__;
        const env = jest.replaceProperty(process, 'env', {
          ...process.env,
          RINGRIFT_ENABLE_SANDBOX_AI_STALL_DIAGNOSTICS: enabled ? '1' : '0',
        });
        delete window.__RINGRIFT_SANDBOX_TRACE__;
        try {
          await jest.isolateModulesAsync(async () => {
            const { maybeRunAITurnSandbox: runTurn } =
              await import('../../src/client/sandbox/sandboxAI');
            const step = async () => {
              const { hooks, move } = fixture('movement', 'no_movement_action');
              delete hooks.opponents;
              const turn = runTurn(hooks, createMockRng());
              await jest.advanceTimersByTimeAsync(0);
              await turn;
              expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(move);
            };
            await step();
            const original = window.__RINGRIFT_SANDBOX_TRACE__;
            if (!enabled) {
              expect(original).toBeUndefined();
              return;
            }
            expect(original).toEqual([expect.objectContaining({ kind: 'ai_turn' })]);
            const saved = JSON.stringify(original);
            const { hooks } = fixture('ring_placement', 'place_ring');
            delete hooks.opponents;
            let release!: () => void;
            const pending = new Promise<void>((resolve) => {
              release = resolve;
            });
            globalThis.fetch = jest.fn().mockImplementation(async () => {
              await pending;
              return { ok: false };
            });
            const turn = runTurn(hooks, createMockRng());
            await jest.advanceTimersByTimeAsync(0);
            expect(globalThis.fetch).toHaveBeenCalledTimes(1);
            window.__RINGRIFT_SANDBOX_TRACE__ = [];
            release();
            await turn;
            expect(window.__RINGRIFT_SANDBOX_TRACE__).toEqual([]);
            expect(JSON.stringify(original)).toBe(saved);
            await step();
            expect(window.__RINGRIFT_SANDBOX_TRACE__).toEqual([
              expect.objectContaining({ kind: 'ai_turn' }),
            ]);
          });
        } finally {
          env.restore();
          if (previous) window.__RINGRIFT_SANDBOX_TRACE__ = previous;
          else delete window.__RINGRIFT_SANDBOX_TRACE__;
        }
      }
    );

    it('keeps a pending turn without a policy out of replacement AI metadata', async () => {
      const { hooks } = fixture('ring_placement', 'place_ring');
      delete hooks.opponents;
      let release!: () => void;
      const pending = new Promise<void>((resolve) => {
        release = resolve;
      });
      globalThis.fetch = jest.fn().mockImplementation(async () => {
        await pending;
        return { ok: false };
      });
      const turn = maybeRunAITurnSandbox(hooks, createMockRng());
      await jest.advanceTimersByTimeAsync(0);
      expect(globalThis.fetch).toHaveBeenCalledTimes(1);
      const retired = getSandboxAiDiagnostics();
      window.__RINGRIFT_SANDBOX_AI_META__ = {};
      release();
      await turn;
      expect(getSandboxAiDiagnostics()).toEqual({});
      expect(retired).toEqual({});
    });

    it('does not report a cancelled service request as a local move', async () => {
      const { run, hooks, policy } = fixture('ring_placement', 'place_ring');
      globalThis.fetch = jest.fn().mockImplementation(() => {
        policy.cancelPending();
        return Promise.resolve({ ok: false });
      });
      await run();
      expect(globalThis.fetch).toHaveBeenCalledTimes(1);
      expect(hooks.applyCanonicalMove).not.toHaveBeenCalled();
      expect(getSandboxAiDiagnostics()[1]).toBeUndefined();
    });

    it('offers a retry for a malformed move and applies only the matched host choice', async () => {
      const { hooks, move, policy } = fixture('ring_placement', 'place_ring');
      const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
      globalThis.fetch = jest
        .fn()
        .mockResolvedValueOnce({
          ok: true,
          json: async () => ({ move: { player: 1, type: 'process_line', formedLines: [null] } }),
        })
        .mockResolvedValueOnce({
          ok: true,
          json: async () => ({ move: { ...move, id: 'remote', buildAmount: 9 } }),
        });
      try {
        const done = maybeRunAITurnSandbox(hooks, createMockRng());
        await Promise.all([done, jest.advanceTimersByTimeAsync(0)]);
        expect(confirm).toHaveBeenCalledTimes(1);
        expect(globalThis.fetch).toHaveBeenCalledTimes(2);
        expect(policy.localAfterMove(hooks.getGameState().players[0].id)).toBeUndefined();
        expect(hooks.applyCanonicalMove).toHaveBeenCalledTimes(1);
        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.not.objectContaining({ buildAmount: 9 })
        );
        expect(getSandboxAiDiagnostics()[1]?.source).toBe('service');
      } finally {
        confirm.mockRestore();
      }
    });

    it('handles a malformed move without throwing in the noninteractive path', async () => {
      const { hooks } = fixture('ring_placement', 'place_ring');
      delete hooks.opponents;
      globalThis.fetch = jest.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ move: { player: 1, type: 'recovery_slide', extractionStacks: 5 } }),
      });
      const done = maybeRunAITurnSandbox(hooks, createMockRng());
      await Promise.all([done, jest.advanceTimersByTimeAsync(0)]);
      expect(getSandboxAiDiagnostics()[1]?.source).toBe('unavailable');
    });

    it.each([
      { aiTier: 3 },
      { difficulty: '3' },
      { aiTier: 7, difficulty: 3, fallbackUsed: false },
      { fallbackUsed: 'true' },
      { fallbackReason: { reason: 'model_unavailable' } },
    ])(
      'requires a retry before applying a legal reply with invalid metadata %o',
      async (evidence) => {
        const { run, hooks, move, policy, state } = fixture('ring_placement', 'place_ring');
        hooks.getAIDifficulty = () => 7;
        const confirm = jest.spyOn(window, 'confirm').mockImplementation(() => {
          expect(hooks.applyCanonicalMove).not.toHaveBeenCalled();
          return false;
        });
        globalThis.fetch = jest
          .fn()
          .mockResolvedValueOnce({ ok: true, json: async () => ({ move, ...evidence }) })
          .mockResolvedValueOnce({
            ok: true,
            json: async () => ({ move, aiTier: 7, difficulty: 7, fallbackUsed: false }),
          });
        try {
          await run();
          expect(confirm).toHaveBeenCalledTimes(1);
          expect(globalThis.fetch).toHaveBeenCalledTimes(2);
          expect(hooks.applyCanonicalMove).toHaveBeenCalledTimes(1);
          expect(policy.localAfterMove(state.players[0].id)).toBeUndefined();
          expect(getSandboxAiDiagnostics()[1]).toMatchObject({ source: 'service', difficulty: 7 });
        } finally {
          confirm.mockRestore();
        }
      }
    );

    it('still reports a completed service decision', async () => {
      const { run, hooks, move } = fixture('ring_placement', 'place_ring');
      globalThis.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => ({ move }) });
      await run();
      expect(hooks.applyCanonicalMove).toHaveBeenCalledTimes(1);
      expect(getSandboxAiDiagnostics()[1]?.source).toBe('service');
    });
  });

  describe('maybeRunAITurnSandbox', () => {
    it('does nothing when current player is not AI', async () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        gameStatus: 'active',
        players: [createHumanPlayer(1), createAIPlayer(2)],
      });
      const hooks = createMockHooks({
        getGameState: jest.fn().mockReturnValue(gameState),
      });
      const rng = createMockRng();

      await maybeRunAITurnSandbox(hooks, rng);

      expect(hooks.applyCanonicalMove).not.toHaveBeenCalled();
    });

    it('does nothing when game is not active', async () => {
      const gameState = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        gameStatus: 'completed',
        players: [createAIPlayer(1), createAIPlayer(2)],
      });
      const hooks = createMockHooks({
        getGameState: jest.fn().mockReturnValue(gameState),
      });
      const rng = createMockRng();

      await maybeRunAITurnSandbox(hooks, rng);

      expect(hooks.applyCanonicalMove).not.toHaveBeenCalled();
    });

    describe('ring_placement phase', () => {
      it('applies placement move when candidates are available', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'ring_placement',
          gameStatus: 'active',
          players: [createAIPlayer(1, { ringsInHand: 18 }), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          enumerateLegalRingPlacements: jest.fn().mockReturnValue([pos(3, 3), pos(4, 4)]),
          getPlayerStacks: jest.fn().mockReturnValue([]),
          hasAnyLegalMoveOrCaptureFrom: jest.fn().mockReturnValue(true),
          createHypotheticalBoardWithPlacement: jest.fn().mockImplementation((board) => board),
        });
        const rng = createMockRng([0.1]);

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'place_ring',
            player: 1,
          })
        );
      });

      it('triggers forced elimination when no placements and cannot skip', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'ring_placement',
          gameStatus: 'active',
          players: [createAIPlayer(1, { ringsInHand: 5 }), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          enumerateLegalRingPlacements: jest.fn().mockReturnValue([]),
          getPlayerStacks: jest.fn().mockReturnValue([]),
          maybeProcessForcedEliminationForCurrentPlayer: jest.fn().mockReturnValue(true),
        });
        const rng = createMockRng();

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.maybeProcessForcedEliminationForCurrentPlayer).toHaveBeenCalled();
      });

      it('handles zero rings in hand by attempting forced elimination', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'ring_placement',
          gameStatus: 'active',
          players: [createAIPlayer(1, { ringsInHand: 0 }), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          getPlayerStacks: jest.fn().mockReturnValue([]),
          maybeProcessForcedEliminationForCurrentPlayer: jest.fn().mockReturnValue(false),
        });
        const rng = createMockRng();

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.maybeProcessForcedEliminationForCurrentPlayer).toHaveBeenCalled();
      });

      it('applies skip_placement when no placements but can skip', async () => {
        const board = createTestBoard('square8');
        board.stacks.set(posStr(3, 3), {
          position: pos(3, 3),
          rings: [1, 1],
          stackHeight: 2,
          capHeight: 2,
          controllingPlayer: 1,
        });

        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'ring_placement',
          gameStatus: 'active',
          board,
          players: [createAIPlayer(1, { ringsInHand: 5 }), createAIPlayer(2)],
        });

        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          enumerateLegalRingPlacements: jest.fn().mockReturnValue([]), // No placements
          getPlayerStacks: jest.fn().mockReturnValue([
            {
              position: pos(3, 3),
              rings: [1, 1],
              stackHeight: 2,
              capHeight: 2,
              controllingPlayer: 1,
            },
          ]),
          hasAnyLegalMoveOrCaptureFrom: jest.fn().mockReturnValue(true), // Can move from stack
        });
        const rng = createMockRng();

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'skip_placement',
          })
        );
      });
    });

    describe('movement phase', () => {
      it('applies move_stack when only simple moves available', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'movement',
          gameStatus: 'active',
          players: [createAIPlayer(1), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([
            {
              type: 'move_stack',
              player: 1,
              from: pos(2, 2),
              to: pos(2, 4),
              id: '',
              timestamp: new Date(),
              thinkTime: 0,
              moveNumber: 1,
            },
          ]),
        });
        const rng = createMockRng([0.1]);

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'move_stack',
            player: 1,
          })
        );
      });

      it('applies overtaking_capture when available', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'movement',
          gameStatus: 'active',
          players: [createAIPlayer(1), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([
            {
              type: 'overtaking_capture',
              player: 1,
              from: pos(2, 2),
              captureTarget: pos(3, 2),
              to: pos(4, 2),
              id: '',
              timestamp: new Date(),
              thinkTime: 0,
              moveNumber: 1,
            },
          ]),
          enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]), // No chain captures
        });
        const rng = createMockRng([0.1]);

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'overtaking_capture',
          })
        );
      });

      it('triggers forced elimination when no moves available', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'movement',
          gameStatus: 'active',
          players: [createAIPlayer(1), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([]),
          getPlayerStacks: jest.fn().mockReturnValue([]),
          enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]),
          enumerateSimpleMovementLandings: jest.fn().mockReturnValue([]),
          maybeProcessForcedEliminationForCurrentPlayer: jest.fn().mockReturnValue(true),
        });
        const rng = createMockRng();

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.maybeProcessForcedEliminationForCurrentPlayer).toHaveBeenCalled();
      });

      it('uses fallback when getValidMoves returns empty but helpers have moves', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'movement',
          gameStatus: 'active',
          players: [createAIPlayer(1), createAIPlayer(2)],
        });

        const stack = {
          position: pos(3, 3),
          rings: [1, 1],
          stackHeight: 2,
          capHeight: 2,
          controllingPlayer: 1,
        };

        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          // getValidMovesForCurrentPlayer returns empty to trigger fallback
          getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([]),
          getPlayerStacks: jest.fn().mockReturnValue([stack]),
          enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]),
          enumerateSimpleMovementLandings: jest
            .fn()
            .mockReturnValue([{ fromKey: '3,3', to: pos(3, 5) }]),
        });
        const rng = createMockRng([0.1]);

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'move_stack',
          })
        );
      });
    });

    describe('line_processing phase', () => {
      it('applies process_line move when available', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'line_processing',
          gameStatus: 'active',
          players: [createAIPlayer(1), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([
            {
              type: 'process_line',
              player: 1,
              id: '',
              timestamp: new Date(),
              thinkTime: 0,
              moveNumber: 1,
            },
          ]),
          hasPendingLineRewardElimination: jest.fn().mockReturnValue(false),
        });
        const rng = createMockRng([0.1]);

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'process_line',
          })
        );
      });

      it('applies eliminate_rings_from_stack when pending line reward elimination', async () => {
        const board = createTestBoard('square8');
        board.stacks.set(posStr(3, 3), {
          position: pos(3, 3),
          rings: [1, 1],
          stackHeight: 2,
          capHeight: 2,
          controllingPlayer: 1,
        });

        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'line_processing',
          gameStatus: 'active',
          board,
          players: [createAIPlayer(1), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          hasPendingLineRewardElimination: jest.fn().mockReturnValue(true),
          getPlayerStacks: jest.fn().mockReturnValue([
            {
              position: pos(3, 3),
              rings: [1, 1],
              stackHeight: 2,
              capHeight: 2,
              controllingPlayer: 1,
            },
          ]),
        });
        const rng = createMockRng([0.1]);

        await maybeRunAITurnSandbox(hooks, rng);

        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'eliminate_rings_from_stack',
          })
        );
      });

      it('records the required no_line_action when no decisions are available', async () => {
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'line_processing',
          gameStatus: 'active',
          players: [createAIPlayer(1), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
          getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([]),
          hasPendingLineRewardElimination: jest.fn().mockReturnValue(false),
        });
        const rng = createMockRng();

        await maybeRunAITurnSandbox(hooks, rng);

        // RR-CANON-R075 still requires a record for an empty line phase.
        expect(hooks.applyCanonicalMove).toHaveBeenCalledTimes(1);
        expect(hooks.applyCanonicalMove).toHaveBeenCalledWith(
          expect.objectContaining({ type: 'no_line_action', player: 1, moveNumber: 1 })
        );
      });
    });

    // Note: territory_processing phase tests are covered by sandbox AI
    // simulation suites (ClientSandboxEngine.aiSimulation.test.ts and
    // ClientSandboxEngine.aiStallDiagnostics.test.ts) due to module-level state
    // making isolated unit tests unreliable.

    describe('other phases', () => {
      it('does nothing when in chain_capture phase initially', async () => {
        // chain_capture is only handled as continuation after overtaking_capture
        const gameState = createTestGameState({
          currentPlayer: 1,
          currentPhase: 'chain_capture',
          gameStatus: 'active',
          players: [createAIPlayer(1), createAIPlayer(2)],
        });
        const hooks = createMockHooks({
          getGameState: jest.fn().mockReturnValue(gameState),
        });
        const rng = createMockRng();

        await maybeRunAITurnSandbox(hooks, rng);

        // chain_capture is not handled as an initial phase
        expect(hooks.applyCanonicalMove).not.toHaveBeenCalled();
      });
    });
  });
});
