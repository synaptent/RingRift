import {
  ClientSandboxEngine,
  SandboxConfig,
  SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import type { GameState, Move, Position, BoardType } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { lineAndTerritoryRuleScenarios, LineAndTerritoryRuleScenario } from './rulesMatrix';
import { SandboxOrchestratorAdapter } from '../../src/client/sandbox/SandboxOrchestratorAdapter';

/**
 * Orchestrator-centric sandbox multi-phase scenario tests.
 *
 * These suites exercise ClientSandboxEngine with the SandboxOrchestratorAdapter
 * enabled so that all rules processing goes through:
 *
 *   ClientSandboxEngine.applyCanonicalMove
 *     → SandboxOrchestratorAdapter.processMove
 *       → processTurnAsync (shared orchestrator)
 *         → shared aggregates
 *
 * No legacy sandbox-only helpers (processLinesForCurrentPlayer,
 * processDisconnectedRegionsForCurrentPlayer) are invoked in the core flow.
 */

function createSandboxEngineForTest(boardType: BoardType = 'square8'): ClientSandboxEngine {
  const config: SandboxConfig = {
    boardType,
    numPlayers: 2,
    playerKinds: ['human', 'human'],
  };

  const handler: SandboxInteractionHandler = {
    // For these orchestrator-driven tests we never rely on explicit
    // PlayerChoice handling; if the adapter ever surfaces a PendingDecision
    // the handler deterministically selects the first option.
    async requestChoice<TChoice>(_choice: TChoice) {
      return {
        choiceId: (_choice as any).id,
        playerNumber: (_choice as any).playerNumber,
        choiceType: (_choice as any).type,
        selectedOption: (Array.isArray((_choice as any).options as any[]) &&
          ((_choice as any).options as any[])[0]) as any,
      } as any;
    },
  };

  // Orchestrator adapter is permanently enabled as of Phase 3 migration.
  const engine = new ClientSandboxEngine({ config, interactionHandler: handler });
  return engine;
}

function getSandboxAdapter(engine: ClientSandboxEngine): SandboxOrchestratorAdapter {
  const anyEngine = engine as any;
  // getOrchestratorAdapter is a private helper; tests access it via any-cast.
  return anyEngine.getOrchestratorAdapter() as SandboxOrchestratorAdapter;
}

function keyFromPositions(positions: Position[]): string {
  return positions
    .map((p) => positionToString(p))
    .sort()
    .join('|');
}

describe('Orchestrator.Sandbox multi-phase scenarios (ClientSandboxEngine + SandboxOrchestratorAdapter)', () => {
  /**
   * Scenario B (sandbox) – choose_territory_option + explicit
   * eliminate_rings_from_stack via orchestrator adapter.
   *
   * This mirrors the backend Scenario B for
   * Rules_11_2_12_2_Q7_Q20_overlength_line_then_single_cell_region_square8
   * but drives the sequence entirely through the sandbox host:
   *
   *   1) Seed a minimal disconnected region containing victim stacks for
   *      Player 2 and an outside stack for Player 1.
   *   2) Enter territory_processing for Player 1.
   *   3) Use SandboxOrchestratorAdapter.getValidMoves() to surface
   *      choose_territory_option Moves and assert no elimination
   *      decisions appear before a region is processed.
   *   4) Apply a choose_territory_option Move via
   *      ClientSandboxEngine.applyCanonicalMove (orchestrator-backed).
   *   5) Assert that region spaces collapse to Player 1's territory and
   *      victim stacks are removed.
   *   6) Assert that eliminate_rings_from_stack Moves are now surfaced,
   *      apply one targeting the outside stack, and verify elimination
   *      counts and phase/turn sequencing.
   *   7) At each step, assert that all moves returned by the orchestrator
   *      validate successfully (no phantom moves).
   */
  it('Scenario B – sandbox territory region + self-elimination via orchestrator adapter', async () => {
    const scenario: LineAndTerritoryRuleScenario | undefined = lineAndTerritoryRuleScenarios.find(
      (s) => s.ref.id === 'Rules_11_2_12_2_Q7_Q20_overlength_line_then_single_cell_region_square8'
    );
    expect(scenario).toBeDefined();
    if (!scenario) return;

    const engine = createSandboxEngineForTest('square8');
    const engineAny: any = engine;
    const state: GameState = engineAny.gameState as GameState;

    const territory = scenario.territoryRegion;
    const regionSpaces = territory.spaces;
    const controllingPlayer = territory.controllingPlayer;
    const victimPlayer = territory.victimPlayer;
    const outsideStackPos = territory.outsideStackPosition;
    const outsideHeight = territory.selfEliminationStackHeight ?? 2;

    const board = state.board;
    board.stacks.clear();
    board.markers.clear();
    board.collapsedSpaces.clear();

    // Place victim stacks inside the region (height 1 each) for the victim player.
    for (const pos of regionSpaces) {
      const key = positionToString(pos);
      board.stacks.set(key, {
        position: pos,
        rings: [victimPlayer],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: victimPlayer,
      } as any);
    }

    // Outside stack for the controlling player used to pay the self-elimination cost.
    const outsideKey = positionToString(outsideStackPos);
    const outsideRings = Array(outsideHeight).fill(controllingPlayer);
    board.stacks.set(outsideKey, {
      position: outsideStackPos,
      rings: outsideRings,
      stackHeight: outsideRings.length,
      capHeight: outsideRings.length,
      controllingPlayer,
    } as any);

    state.currentPlayer = controllingPlayer;
    state.currentPhase = 'territory_processing';
    state.gameStatus = 'active';

    const adapter = getSandboxAdapter(engine);

    const beforeState = engine.getGameState();

    const movesBefore = adapter.getValidMoves();
    const fabricated: Move = {
      type: 'choose_territory_option',
      id: 'open-board',
      moveNumber: 1,
      player: controllingPlayer,
      timestamp: new Date(0),
      thinkTime: 0,
      to: regionSpaces[0],
      disconnectedRegions: [{ spaces: regionSpaces, controllingPlayer, isDisconnected: true }],
    };
    expect(adapter.validateMove(fabricated).valid).toBe(false);
    expect(movesBefore.some((m) => m.type === 'choose_territory_option')).toBe(false);
    // The rule-matrix example specifies only the interior. Supply a real
    // boundary and a second victim stack outside it to disconnect the colours.
    for (const position of [
      { x: 4, y: 5 },
      { x: 6, y: 5 },
      { x: 5, y: 4 },
      { x: 5, y: 6 },
    ]) {
      board.markers.set(positionToString(position), {
        position,
        player: victimPlayer,
        type: 'regular',
      });
    }
    board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [victimPlayer],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: victimPlayer,
    });
    state.players[controllingPlayer - 1].ringsInHand -= outsideHeight;
    state.players[victimPlayer - 1].ringsInHand -= 2;
    const legal = adapter.getValidMoves();
    expect(legal.some((m) => m.type === 'eliminate_rings_from_stack')).toBe(false);
    for (const move of legal) expect(adapter.validateMove(move).valid).toBe(true);
    const regionMove = legal.find(
      (m) =>
        m.type === 'choose_territory_option' &&
        keyFromPositions(m.disconnectedRegions?.[0]?.spaces ?? []) ===
          keyFromPositions(regionSpaces)
    );
    expect(regionMove).toBeDefined();
    await engine.applyCanonicalMove(regionMove!);

    const afterRegion = engine.getGameState();

    // Region interior must be collapsed for the controlling player and victim stacks removed.
    for (const pos of regionSpaces) {
      const key = positionToString(pos);
      expect(afterRegion.board.collapsedSpaces.get(key)).toBe(controllingPlayer);
      expect(afterRegion.board.stacks.get(key)).toBeUndefined();
    }

    // After processing the region, the sandbox orchestrator completes the
    // territory-processing cycle (including mandatory self-elimination) and
    // rotates to the next player's ring_placement turn.
    expect(afterRegion.currentPhase).toBe('ring_placement');
    expect(afterRegion.currentPlayer).not.toBe(controllingPlayer);

    const beforePlayer = beforeState.players.find((p) => p.playerNumber === controllingPlayer)!;
    const afterPlayer = afterRegion.players.find((p) => p.playerNumber === controllingPlayer)!;

    expect(afterRegion.totalRingsEliminated - beforeState.totalRingsEliminated).toBe(
      outsideHeight + regionSpaces.length
    );
    expect(afterPlayer.eliminatedRings - beforePlayer.eliminatedRings).toBe(
      outsideHeight + regionSpaces.length
    );
    expect(afterRegion.board.stacks.has(outsideKey)).toBe(false);
    expect(afterRegion.moveHistory.map((m) => m.type).slice(0, 2)).toEqual([
      'choose_territory_option',
      'eliminate_rings_from_stack',
    ]);
    for (const move of adapter.getValidMoves()) expect(adapter.validateMove(move).valid).toBe(true);
  });

  // Enter capture through a real movement landing. Each successive jump
  // must travel at least as far as the height of the newly enlarged stack.
  it.each([
    {
      scenario: 'C – sandbox complex chain capture',
      from: [3, 2],
      path: [
        [3, 3],
        [3, 5],
        [5, 3],
        [2, 3],
      ],
      victims: [
        [3, 4],
        [4, 4],
        [4, 3],
      ],
    },
    {
      scenario: 'C – sandbox return to the departure marker (R102)',
      from: [2, 3],
      path: [
        [3, 3],
        [3, 5],
        [5, 3],
        [2, 3],
      ],
      victims: [
        [3, 4],
        [4, 4],
        [4, 3],
      ],
    },
    {
      scenario: 'D – sandbox zig-zag chain capture',
      from: [1, 0],
      path: [
        [0, 0],
        [2, 2],
        [4, 2],
        [4, 5],
      ],
      victims: [
        [1, 1],
        [3, 2],
        [4, 3],
      ],
    },
  ])('Scenario $scenario via orchestrator adapter', async ({ from, path, victims }) => {
    const pos = ([x, y]: number[]): Position => ({ x, y });
    const engine = createSandboxEngineForTest();
    const state: GameState = (engine as any).gameState;
    const adapter = getSandboxAdapter(engine);
    for (const [i, cell] of [from, ...victims].entries()) {
      const owner = i === 0 ? 1 : 2;
      state.board.stacks.set(cell.join(','), {
        position: pos(cell),
        rings: [owner],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: owner,
      });
      state.players[owner - 1].ringsInHand--;
    }
    state.currentPhase = 'movement';
    const first: Move = {
      id: 'start',
      type: 'move_stack',
      from: pos(from),
      to: pos(path[0]),
      player: 1,
      moveNumber: 1,
      thinkTime: 0,
      timestamp: new Date(0),
    };
    expect(adapter.validateMove(first).valid).toBe(true);
    await engine.applyCanonicalMove(first);
    // Landing back on the departure marker eliminates the top ring.
    const returnToMarker = from.join(',') === path[3].join(',');
    for (let i = 0; i < 3; i++) {
      const current = engine.getGameState();
      expect(current.currentPhase).toBe(i ? 'chain_capture' : 'capture');
      const legal = adapter.getValidMoves();
      for (const move of legal) expect(adapter.validateMove(move).valid).toBe(true);
      const chosen = legal.find(
        (m) =>
          m.type === (i ? 'continue_capture_segment' : 'overtaking_capture') &&
          positionToString(m.to) === path[i + 1].join(',')
      );
      expect(chosen).toMatchObject({ from: pos(path[i]), captureTarget: pos(victims[i]) });
      await engine.applyCanonicalMove(chosen!);
      expect(engine.getGameState().board.stacks.get(path[i + 1].join(','))?.stackHeight).toBe(
        i === 2 && returnToMarker ? 3 : i + 2
      );
    }
    const final = engine.getGameState();
    expect(final.board.stacks.size).toBe(1);
    expect(final.board.stacks.get(path[3].join(','))).toMatchObject({
      controllingPlayer: returnToMarker ? 2 : 1,
      rings: returnToMarker ? [2, 2, 2] : [1, 2, 2, 2],
    });
    expect(final.players[0].eliminatedRings).toBe(returnToMarker ? 1 : 0);
    expect(final.board.markers.has(path[3].join(','))).toBe(false);
    expect(final.moveHistory.map((m) => m.type).slice(0, 4)).toEqual([
      'move_stack',
      'overtaking_capture',
      'continue_capture_segment',
      'continue_capture_segment',
    ]);
  });
});
