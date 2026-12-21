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
  type RingEliminationChoice,
  positionToString,
} from '../../src/shared/types/game';
import { enumerateProcessTerritoryRegionMoves } from '../../src/shared/engine/territoryDecisionHelpers';
import { createHexTerritoryRegionScenario } from '../helpers/hexTerritoryScenario';
import { addMarker, addStack } from '../utils/fixtures';
import { snapshotFromGameState, snapshotsEqual, diffSnapshots } from '../utils/stateSnapshots';

/**
 * The region here is found by the shared detector (findDisconnectedRegions) from
 * the board itself: three hex cells around the origin holding only Player 2
 * stacks, fenced on every side by Player 1 markers. Nothing is injected through
 * testOverrideRegions. The scenario's outside stack at (2,-2,0) touches the
 * region, so it is moved to (-3,3,0) to keep the fence closed.
 *
 * Host difference (kept as is, src/ untouched): the backend GameEngine finishes
 * choose_territory_option and the mandatory self-elimination inside one
 * makeMove call, asking the interaction manager which stack to pay from. The
 * sandbox exposes the elimination as a separate eliminate_rings_from_stack
 * move. So the backend's pending elimination is observed as the ring_elimination
 * choice it raises, and the two hosts are compared again at the end.
 */
describe('Hex territory region + elimination parity (GameEngine vs ClientSandboxEngine)', () => {
  function clonePlayers(players: Player[]): Player[] {
    return players.map((p) => ({ ...p }));
  }

  const key = (p: Position): string => positionToString(p);
  const regionKey = (spaces: Position[]): string => spaces.map(key).sort().join('|');

  test('backend and sandbox stay in parity through hex region processing and self-elimination', async () => {
    const { initialState, region, outsideStackPosition } = createHexTerritoryRegionScenario(
      'hex-territory-region-then-elim'
    );

    // The scenario helper only places stacks. Move the outside stack off the
    // region's border, then fence the region with Player 1 markers on every
    // hex neighbour.
    initialState.board.stacks.delete(key(outsideStackPosition));
    const outsideStack: Position = { x: -3, y: 3, z: 0 };
    addStack(initialState.board, outsideStack, initialState.currentPlayer, 1);
    const hexDirs = [
      { x: 1, y: 0, z: -1 },
      { x: 1, y: -1, z: 0 },
      { x: 0, y: -1, z: 1 },
      { x: -1, y: 0, z: 1 },
      { x: -1, y: 1, z: 0 },
      { x: 0, y: 1, z: -1 },
    ];
    const inRegion = new Set(region.spaces.map(key));
    const borderCells = new Map<string, Position>();
    for (const p of region.spaces) {
      for (const d of hexDirs) {
        const n = { x: p.x + d.x, y: p.y + d.y, z: (p.z ?? 0) + d.z };
        if (!inRegion.has(key(n))) borderCells.set(key(n), n);
      }
    }
    borderCells.forEach((p) => addMarker(initialState.board, p, initialState.currentPlayer));

    const basePlayers = initialState.players;
    const boardType = initialState.board.type;
    const movingPlayer = initialState.currentPlayer;
    const outsideKey = key(outsideStack);

    const cloneBoard = () => ({
      ...initialState.board,
      stacks: new Map(initialState.board.stacks),
      markers: new Map(initialState.board.markers),
      collapsedSpaces: new Map(initialState.board.collapsedSpaces),
      territories: new Map(initialState.board.territories),
      formedLines: [...initialState.board.formedLines],
      eliminatedRings: { ...initialState.board.eliminatedRings },
    });

    // --- Backend setup: records the self-elimination choice and pays from the outside stack ---
    const eliminationChoices: RingEliminationChoice[] = [];
    // Every choice the backend raises, in order (R145: payment is asked before the next region).
    const choiceOrder: string[] = [];
    const interaction = new PlayerInteractionManager({
      async requestChoice(choice: any) {
        choiceOrder.push(choice.type);
        eliminationChoices.push(choice as RingEliminationChoice);
        const selectedOption = (choice.options as RingEliminationChoice['options']).find(
          (o) => key(o.stackPosition) === outsideKey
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
      'hex-territory-region-then-elim-backend',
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
        snapshotFromGameState('backend-hex-initial', backendEngine.getGameState()),
        snapshotFromGameState('sandbox-hex-initial', sandboxEngine.getGameState())
      )
    ).toBe(true);

    // --- Step 1: both hosts derive the one region from the board itself ---
    const backendRegionMoves: Move[] = enumerateProcessTerritoryRegionMoves(
      backendEngine.getGameState(),
      movingPlayer
    );
    const sandboxRegionMoves: Move[] = enumerateProcessTerritoryRegionMoves(
      sandboxEngine.getGameState(),
      movingPlayer
    );

    expect(backendRegionMoves.length).toBe(1);
    expect(sandboxRegionMoves.length).toBe(1);

    const backendRegionMove = backendRegionMoves[0];
    const sandboxRegionMove = sandboxRegionMoves[0];

    expect(regionKey(backendRegionMove.disconnectedRegions?.[0]?.spaces ?? [])).toBe(
      regionKey(region.spaces)
    );
    expect(regionKey(sandboxRegionMove.disconnectedRegions?.[0]?.spaces ?? [])).toBe(
      regionKey(region.spaces)
    );

    // --- Step 2: apply the region decision in both hosts ---
    {
      const { id, timestamp, moveNumber, ...payload } = backendRegionMove as any;
      const result = await backendEngine.makeMove(
        payload as Omit<Move, 'id' | 'timestamp' | 'moveNumber'>
      );
      expect(result.success).toBe(true);
    }

    await sandboxEngine.applyCanonicalMove(sandboxRegionMove as Move);

    // The sandbox now waits for the mandatory self-elimination (R145).
    const sandboxAfterRegion = sandboxEngine.getGameState();
    expect(sandboxAfterRegion.currentPhase).toBe('territory_processing');
    expect(sandboxAfterRegion.currentPlayer).toBe(movingPlayer);
    // Only the region's three rings are eliminated so far, credited to the mover.
    expect(sandboxAfterRegion.board.eliminatedRings[movingPlayer]).toBe(3);
    for (const p of region.spaces) {
      expect(sandboxAfterRegion.board.stacks.has(key(p))).toBe(false);
    }

    // --- Step 3: the sandbox's elimination decisions match what the backend asked ---
    expect(eliminationChoices.length).toBe(1);
    expect(choiceOrder).toEqual(['ring_elimination']);
    expect(eliminationChoices[0].eliminationContext).toBe('territory');
    expect(eliminationChoices[0].playerNumber).toBe(movingPlayer);

    // While payment is owed the only legal moves are eliminations: no skip, no region offer.
    const legalMoves: Move[] = sandboxEngine.getValidMoves(movingPlayer);
    expect(Array.from(new Set(legalMoves.map((m) => m.type)))).toEqual([
      'eliminate_rings_from_stack',
    ]);
    const sandboxElimMoves: Move[] = legalMoves.filter(
      (m) => m.type === 'eliminate_rings_from_stack'
    );
    expect(sandboxElimMoves.length).toBeGreaterThan(0);

    const backendTargets = eliminationChoices[0].options.map((o) => key(o.stackPosition)).sort();
    const sandboxTargets = sandboxElimMoves
      .map((m) => (m.to ? key(m.to) : ''))
      .filter((k) => k.length > 0)
      .sort();

    expect(backendTargets).toEqual(sandboxTargets);
    expect(backendTargets).toEqual([outsideKey]);

    const sandboxElimMove = sandboxElimMoves.find((m) => m.to && key(m.to) === outsideKey);
    expect(sandboxElimMove).toBeDefined();
    await sandboxEngine.applyCanonicalMove(sandboxElimMove as Move);

    const backendFinalSnap = snapshotFromGameState(
      'backend-hex-final',
      backendEngine.getGameState()
    );
    const sandboxFinalSnap = snapshotFromGameState(
      'sandbox-hex-final',
      sandboxEngine.getGameState()
    );

    if (!snapshotsEqual(backendFinalSnap, sandboxFinalSnap)) {
      console.error(
        '[HexTerritoryParity] mismatch after eliminate_rings_from_stack',
        diffSnapshots(backendFinalSnap, sandboxFinalSnap)
      );
    }

    expect(snapshotsEqual(backendFinalSnap, sandboxFinalSnap)).toBe(true);
    expect(sandboxEngine.getGameState().currentPhase).not.toBe('territory_processing');
    expect(backendEngine.getGameState().currentPhase).not.toBe('territory_processing');
    expect(sandboxEngine.getGameState().board.stacks.has(outsideKey)).toBe(false);
    expect(sandboxEngine.getGameState().board.eliminatedRings[movingPlayer]).toBe(4);
  });
});
