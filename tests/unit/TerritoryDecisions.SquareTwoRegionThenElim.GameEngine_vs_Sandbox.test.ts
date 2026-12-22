import { GameEngine } from '../../src/server/game/GameEngine';
import { PlayerInteractionManager } from '../../src/server/game/PlayerInteractionManager';
import {
  ClientSandboxEngine,
  SandboxConfig,
  SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import {
  type GameState,
  type Move,
  type Player,
  type Position,
  type RegionOrderChoice,
  type RingEliminationChoice,
  type Territory,
  positionToString,
} from '../../src/shared/types/game';
import { enumerateProcessTerritoryRegionMoves } from '../../src/shared/engine/territoryDecisionHelpers';
import { createSquareTwoRegionTerritoryScenario } from '../helpers/squareTerritoryScenario';
import { addMarker, addStack } from '../utils/fixtures';
import { snapshotFromGameState, snapshotsEqual, diffSnapshots } from '../utils/stateSnapshots';

/**
 * Square8 two-region territory decisions: backend GameEngine vs ClientSandboxEngine.
 * Both regions are found by the shared detector (findDisconnectedRegions) from
 * the board itself: each holds only Player 2 stacks and is fenced on every side
 * by Player 1 markers. Nothing is injected through testOverrideRegions.
 *
 * Layout note: the scenario helper puts Region A on the board edge at (1,1),(1,2); fencing
 * it would close an empty pocket at (0,0) that is itself a region. Region A is
 * therefore placed at (2,2),(2,3), clear of the edge.
 *
 * Canonical flow on a real board (R145): after a region is processed the mover
 * must pay a self-elimination before the next region is offered, so the cycle is
 * Region B, eliminate, Region A, eliminate. The test pays from a different
 * outside stack each time.
 *
 * Host difference (kept as is, src/ untouched): given an interaction manager, the
 * backend GameEngine drives the whole territory phase inside one makeMove call:
 * it pays for Region B, raises a region_order choice for the next region, pays
 * for Region A, and only then returns. The sandbox exposes each step as its own
 * canonical move. So the backend's pending decisions are observed as the
 * region_order and ring_elimination choices it raises, the sandbox is stepped
 * through the same decisions, and the two hosts are compared at the end.
 */
describe('Square8 two-region territory + elimination parity (GameEngine vs ClientSandboxEngine)', () => {
  const key = (p: Position): string => positionToString(p);
  const keyFromSpaces = (spaces: Position[]): string => spaces.map(key).sort().join('|');

  function clonePlayers(players: Player[]): Player[] {
    return players.map((p) => ({ ...p }));
  }

  function findMoveForRegion(moves: Move[], region: Territory): Move {
    const targetKey = keyFromSpaces(region.spaces);
    const match = moves.find(
      (m) => keyFromSpaces(m.disconnectedRegions?.[0]?.spaces ?? []) === targetKey
    );
    if (!match) {
      throw new Error(`No move found for region with key ${targetKey}`);
    }
    return match;
  }

  /** Von Neumann border of a region: every neighbouring cell that is not in it. */
  function fenceCells(spaces: Position[]): Position[] {
    const inRegion = new Set(spaces.map(key));
    const border = new Map<string, Position>();
    for (const p of spaces) {
      for (const [dx, dy] of [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ]) {
        const n = { x: p.x + dx, y: p.y + dy };
        if (!inRegion.has(key(n))) border.set(key(n), n);
      }
    }
    return [...border.values()];
  }

  test('backend and sandbox stay in parity through two-region processing (B then A) and self-elimination', async () => {
    const {
      initialState,
      regionA: scenarioRegionA,
      regionB: scenarioRegionB,
    } = createSquareTwoRegionTerritoryScenario('square-two-region-territory-region-then-elim');

    // Rebuild the stacks so that each region can be fenced without leaving an
    // empty pocket or touching an outside stack.
    const regionA: Territory = {
      ...scenarioRegionA,
      spaces: [
        { x: 2, y: 2 },
        { x: 2, y: 3 },
      ],
    };
    const regionB: Territory = { ...scenarioRegionB, spaces: scenarioRegionB.spaces };
    const outsideStackPositions: Position[] = [
      { x: 0, y: 0 },
      { x: 7, y: 7 },
    ];
    const board0 = initialState.board;
    board0.stacks.clear();
    for (const p of [...regionA.spaces, ...regionB.spaces]) addStack(board0, p, 2, 1);
    for (const p of outsideStackPositions) addStack(board0, p, initialState.currentPlayer, 2);
    for (const r of [regionA, regionB]) {
      fenceCells(r.spaces).forEach((p) => addMarker(board0, p, initialState.currentPlayer));
    }

    const basePlayers = initialState.players;
    const boardType = initialState.board.type;
    const movingPlayer = initialState.currentPlayer;
    const [firstPay, secondPay] = outsideStackPositions.map(key);

    const cloneBoard = () => ({
      ...initialState.board,
      stacks: new Map(initialState.board.stacks),
      markers: new Map(initialState.board.markers),
      collapsedSpaces: new Map(initialState.board.collapsedSpaces),
      territories: new Map(initialState.board.territories),
      formedLines: [...initialState.board.formedLines],
      eliminatedRings: { ...initialState.board.eliminatedRings },
    });

    // --- Backend setup: records each self-elimination choice, pays first from
    // the first outside stack, then from the second ---
    const eliminationChoices: RingEliminationChoice[] = [];
    // Every choice the backend raises, in order (R145: payment is asked before the next region).
    const choiceOrder: string[] = [];
    const regionChoices: RegionOrderChoice[] = [];
    const payOrder = [firstPay, secondPay];
    const interaction = new PlayerInteractionManager({
      async requestChoice(choice: any) {
        choiceOrder.push(choice.type);
        if (choice.type === 'region_order') {
          regionChoices.push(choice as RegionOrderChoice);
          const selectedOption = (choice.options as RegionOrderChoice['options']).find(
            (o) => o.spaces && keyFromSpaces(o.spaces) === keyFromSpaces(regionA.spaces)
          );
          return {
            choiceId: choice.id,
            playerNumber: choice.playerNumber,
            choiceType: choice.type,
            selectedOption,
          } as any;
        }
        eliminationChoices.push(choice as RingEliminationChoice);
        const wanted = payOrder[eliminationChoices.length - 1];
        const selectedOption = (choice.options as RingEliminationChoice['options']).find(
          (o) => key(o.stackPosition) === wanted
        );
        return {
          choiceId: choice.id,
          playerNumber: choice.playerNumber,
          choiceType: choice.type,
          selectedOption,
        } as any;
      },
    });

    const backendPlayers = clonePlayers(basePlayers);
    const backendEngine = new GameEngine(
      'square-two-region-territory-region-then-elim-backend',
      boardType,
      backendPlayers,
      initialState.timeControl,
      true,
      interaction
    );
    backendEngine.enableMoveDrivenDecisionPhases();

    const backendAny: any = backendEngine;
    backendAny.gameState = {
      ...backendEngine.getGameState(),
      board: cloneBoard(),
      players: backendPlayers,
      currentPlayer: movingPlayer,
      currentPhase: 'territory_processing',
      gameStatus: 'active',
      history: [],
      moveHistory: [],
      totalRingsEliminated: initialState.totalRingsEliminated,
    } as GameState;

    // --- Sandbox setup ---
    const sandboxConfig: SandboxConfig = {
      boardType,
      numPlayers: basePlayers.length,
      playerKinds: basePlayers.map((p) => p.type as 'human' | 'ai'),
    };

    const sandboxHandler: SandboxInteractionHandler = {
      async requestChoice(choice: any) {
        const options = ((choice as any).options as any[]) ?? [];
        const selectedOption = options.length > 0 ? options[0] : undefined;
        return {
          choiceId: (choice as any).id,
          playerNumber: (choice as any).playerNumber,
          choiceType: (choice as any).type,
          selectedOption,
        } as any;
      },
    };

    const sandboxEngine = new ClientSandboxEngine({
      config: sandboxConfig,
      interactionHandler: sandboxHandler,
      traceMode: true,
    });
    const sandboxAny: any = sandboxEngine;
    const sandboxPlayers = clonePlayers(basePlayers);

    sandboxAny.gameState = {
      ...sandboxEngine.getGameState(),
      board: cloneBoard(),
      players: sandboxPlayers,
      currentPlayer: movingPlayer,
      currentPhase: 'territory_processing',
      gameStatus: 'active',
      history: [],
      moveHistory: [],
      totalRingsEliminated: initialState.totalRingsEliminated,
    } as GameState;

    // Sanity: initial snapshots identical.
    expect(
      snapshotsEqual(
        snapshotFromGameState('backend-initial', backendEngine.getGameState()),
        snapshotFromGameState('sandbox-initial', sandboxEngine.getGameState())
      )
    ).toBe(true);

    // --- Step 1: both hosts derive both regions from the board itself ---
    const backendMoves: Move[] = enumerateProcessTerritoryRegionMoves(
      backendEngine.getGameState(),
      movingPlayer
    );
    const sandboxMoves: Move[] = enumerateProcessTerritoryRegionMoves(
      sandboxEngine.getGameState(),
      movingPlayer
    );
    const expectedKeys = [keyFromSpaces(regionA.spaces), keyFromSpaces(regionB.spaces)].sort();
    for (const moves of [backendMoves, sandboxMoves]) {
      expect(
        moves.map((m) => keyFromSpaces(m.disconnectedRegions?.[0]?.spaces ?? [])).sort()
      ).toEqual(expectedKeys);
    }

    const backendBMove = findMoveForRegion(backendMoves, regionB);
    const sandboxBMove = findMoveForRegion(sandboxMoves, regionB);
    expect(backendBMove.type).toBe(sandboxBMove.type);
    expect(backendBMove.player).toBe(sandboxBMove.player);

    // --- Step 2: backend. One makeMove(Region B) drives the whole territory phase:
    // it pays for B, asks which region is next (only A remains), then pays for A. ---
    {
      const { id, timestamp, moveNumber, ...payload } = backendBMove as any;
      const result = await backendEngine.makeMove(
        payload as Omit<Move, 'id' | 'timestamp' | 'moveNumber'>
      );
      expect(result.success).toBe(true);
    }

    expect(regionChoices.length).toBe(1);
    expect(choiceOrder).toEqual(['ring_elimination', 'region_order', 'ring_elimination']);
    expect(
      regionChoices[0].options
        .filter((o) => o.spaces)
        .map((o) => keyFromSpaces(o.spaces as Position[]))
    ).toEqual([keyFromSpaces(regionA.spaces)]);

    expect(eliminationChoices.length).toBe(2);
    for (const choice of eliminationChoices) {
      expect(choice.eliminationContext).toBe('territory');
      expect(choice.playerNumber).toBe(movingPlayer);
    }
    const backendTargetsFor = (i: number): string[] =>
      eliminationChoices[i].options.map((o) => key(o.stackPosition)).sort();
    // Region B: both outside stacks are offered; the test pays from the first.
    expect(backendTargetsFor(0)).toEqual([firstPay, secondPay].sort());
    // Region A: only the second outside stack is left to pay from.
    expect(backendTargetsFor(1)).toEqual([secondPay]);

    // --- Step 3: sandbox, one explicit decision at a time, must offer the same
    // targets and pay the same stacks. ---
    async function sandboxCycle(move: Move, index: number): Promise<void> {
      await sandboxEngine.applyCanonicalMove(move);

      expect(sandboxEngine.getGameState().currentPhase).toBe('territory_processing');
      expect(sandboxEngine.getGameState().currentPlayer).toBe(movingPlayer);
      // While payment is owed the only legal moves are eliminations: no skip, no region offer.
      const legalMoves: Move[] = sandboxEngine.getValidMoves(movingPlayer);
      expect(Array.from(new Set(legalMoves.map((m) => m.type)))).toEqual([
        'eliminate_rings_from_stack',
      ]);
      const elimMoves: Move[] = legalMoves.filter((m) => m.type === 'eliminate_rings_from_stack');
      const targets = elimMoves
        .map((m) => (m.to ? key(m.to) : ''))
        .filter((k) => k.length > 0)
        .sort();
      expect(targets).toEqual(backendTargetsFor(index));

      const elimMove = elimMoves.find((m) => m.to && key(m.to) === payOrder[index]);
      expect(elimMove).toBeDefined();
      await sandboxEngine.applyCanonicalMove(elimMove as Move);
    }

    await sandboxCycle(sandboxBMove, 0);

    // Region B is gone, Region A is untouched and still on offer to the mover.
    for (const p of regionB.spaces) {
      expect(sandboxEngine.getGameState().board.stacks.has(key(p))).toBe(false);
    }
    for (const p of regionA.spaces) {
      expect(sandboxEngine.getGameState().board.stacks.has(key(p))).toBe(true);
    }
    expect(sandboxEngine.getGameState().board.eliminatedRings[movingPlayer]).toBe(4);
    const sandboxAMoves = enumerateProcessTerritoryRegionMoves(
      sandboxEngine.getGameState(),
      movingPlayer
    );
    expect(sandboxAMoves.length).toBe(1);

    await sandboxCycle(findMoveForRegion(sandboxAMoves, regionA), 1);

    // --- Step 4: end states match ---
    const backendFinal = backendEngine.getGameState();
    const sandboxFinal = sandboxEngine.getGameState();
    for (const p of [...regionA.spaces, ...regionB.spaces, ...outsideStackPositions]) {
      expect(backendFinal.board.stacks.has(key(p))).toBe(false);
      expect(sandboxFinal.board.stacks.has(key(p))).toBe(false);
    }
    expect(sandboxFinal.board.eliminatedRings[movingPlayer]).toBe(8);
    expect(backendFinal.board.eliminatedRings[movingPlayer]).toBe(8);

    // Everything is processed: both hosts left territory_processing, same next player.
    expect(backendFinal.currentPhase).not.toBe('territory_processing');
    expect(sandboxFinal.currentPhase).not.toBe('territory_processing');
    expect(backendFinal.currentPlayer).toBe(sandboxFinal.currentPlayer);

    const backendFinalSnap = snapshotFromGameState('backend-final', backendFinal);
    const sandboxFinalSnap = snapshotFromGameState('sandbox-final', sandboxFinal);
    if (!snapshotsEqual(backendFinalSnap, sandboxFinalSnap)) {
      console.error('[TerritoryDecisions.SquareTwoRegionThenElim] final snapshot mismatch', {
        diff: diffSnapshots(backendFinalSnap, sandboxFinalSnap),
      });
    }
    expect(snapshotsEqual(backendFinalSnap, sandboxFinalSnap)).toBe(true);
  });
});
