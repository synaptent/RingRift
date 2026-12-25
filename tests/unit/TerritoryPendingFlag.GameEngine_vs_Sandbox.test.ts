import {
  BoardState,
  BoardType,
  GameState,
  Move,
  Player,
  Position,
  RingEliminationChoice,
  positionToString,
} from '../../src/shared/types/game';
import { BoardManager } from '../../src/server/game/BoardManager';
import { GameEngine } from '../../src/server/game/GameEngine';
import { PlayerInteractionManager } from '../../src/server/game/PlayerInteractionManager';
import {
  ClientSandboxEngine,
  SandboxConfig,
  SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import { enumerateProcessTerritoryRegionMoves } from '../../src/shared/engine/territoryDecisionHelpers';
import {
  snapshotFromBoardAndPlayers,
  snapshotsEqual,
  diffSnapshots,
} from '../utils/stateSnapshots';

/**
 * Focused parity test for the pending territory self-elimination and the
 * territory-processing phase transitions (C4).
 *
 * Scenario:
 *   - A two-cell region at (2,2),(3,2) holds only Player 2 stacks and is fenced
 *     on every side by Player 1 markers, so the shared detector
 *     (findDisconnectedRegions) finds it from the board. Nothing is injected.
 *     (The earlier fixture also put a Player 1 stack inside the region, which made
 *     Player 1 represented there, so it was not disconnected at all.)
 *   - Player 1 has a stack outside the region, satisfying the self-elimination
 *     prerequisite.
 *   - Both hosts apply the region decision from their own enumeration. Then the
 *     elimination from the outside stack.
 *
 * Expectations:
 *   - After choose_territory_option the mover still owes a self-elimination:
 *       - sandbox: still in territory_processing for player 1 and offers
 *         eliminate_rings_from_stack for the outside stack;
 *       - backend: raised a territory ring_elimination choice for player 1
 *         offering the same stack (see below).
 *   - After eliminate_rings_from_stack both hosts left territory_processing and
 *     their board+player snapshots match.
 *
 * The seats are human: for an AI seat the backend resolves the elimination decision
 * itself and never raises the choice.
 *
 * Host difference (kept as is, src/ untouched): the backend GameEngine has no
 * separate pending flag or decision entry point any more. It finishes
 * choose_territory_option and the elimination inside one makeMove call, asking
 * the interaction manager which stack to pay from. The sandbox exposes the
 * elimination as its own canonical move. The old tests called
 * GameEngine.applyDecisionMove, which no longer exists.
 */

describe('Territory pending self-elimination flag & phase parity (backend vs sandbox)', () => {
  const boardType: BoardType = 'square8';
  const key = (p: Position): string => positionToString(p);

  function makeDummyPlayers(): Player[] {
    return [1, 2].map((n) => ({
      id: `p${n}`,
      username: `P${n}`,
      type: 'human' as const,
      playerNumber: n,
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 0,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));
  }

  function cloneBoard(board: BoardState): BoardState {
    return {
      ...board,
      stacks: new Map(board.stacks),
      markers: new Map(board.markers),
      collapsedSpaces: new Map(board.collapsedSpaces),
      territories: new Map(board.territories),
      formedLines: [...board.formedLines],
      eliminatedRings: { ...board.eliminatedRings },
    };
  }

  /**
   * - regionSpaces: a 2-cell region holding only Player 2 stacks.
   * - borderMarkers: Player 1 markers on every von Neumann neighbour of the region.
   * - outsidePos: a Player 1 stack that pays for the self-elimination.
   */
  function buildRegionFixture() {
    const bm = new BoardManager(boardType);
    const baseBoard = bm.createBoard();

    const regionSpaces: Position[] = [
      { x: 2, y: 2 },
      { x: 3, y: 2 },
    ];

    const borderMarkers: Position[] = [
      { x: 1, y: 2 },
      { x: 4, y: 2 },
      { x: 2, y: 1 },
      { x: 3, y: 1 },
      { x: 2, y: 3 },
      { x: 3, y: 3 },
    ];

    bm.setStack(
      regionSpaces[0],
      {
        position: regionSpaces[0],
        rings: [2, 2],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 2,
      },
      baseBoard
    );
    bm.setStack(
      regionSpaces[1],
      { position: regionSpaces[1], rings: [2], stackHeight: 1, capHeight: 1, controllingPlayer: 2 },
      baseBoard
    );

    const outsidePos: Position = { x: 0, y: 0 };
    bm.setStack(
      outsidePos,
      { position: outsidePos, rings: [1], stackHeight: 1, capHeight: 1, controllingPlayer: 1 },
      baseBoard
    );

    for (const pos of borderMarkers) {
      bm.setMarker(pos, 1, baseBoard);
    }

    return { baseBoard, players: makeDummyPlayers(), regionSpaces, movingPlayer: 1, outsidePos };
  }

  test('pending flag and elimination semantics match across territory decision cycle', async () => {
    const { baseBoard, players, regionSpaces, movingPlayer, outsidePos } = buildRegionFixture();
    const outsideKey = key(outsidePos);
    const regionKeys = regionSpaces.map(key).sort().join('|');

    // --- Sandbox ---
    const sandboxConfig: SandboxConfig = {
      boardType,
      numPlayers: players.length,
      playerKinds: players.map((p) => p.type as 'human' | 'ai'),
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
    sandboxAny.gameState = {
      ...sandboxEngine.getGameState(),
      board: cloneBoard(baseBoard),
      players: players.map((p) => ({ ...p })),
      currentPlayer: movingPlayer,
      currentPhase: 'territory_processing',
    } as GameState;

    // --- Backend, with an interaction manager that records the elimination choice ---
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
    const backendEngine = new GameEngine(
      'territory-pending-flag-test',
      boardType,
      players.map((p) => ({ ...p })),
      { initialTime: 0, increment: 0, type: 'rapid' as const },
      false,
      interaction
    );
    backendEngine.enableMoveDrivenDecisionPhases();
    const backendAny: any = backendEngine;
    backendAny.gameState = {
      ...backendEngine.getGameState(),
      board: cloneBoard(baseBoard),
      players: players.map((p) => ({ ...p })),
      currentPlayer: movingPlayer,
      currentPhase: 'territory_processing',
    } as GameState;

    // --- Region decision: both hosts derive the region from the board ---
    const sandboxRegionMoves = enumerateProcessTerritoryRegionMoves(
      sandboxEngine.getGameState(),
      movingPlayer
    );
    const backendRegionMoves = enumerateProcessTerritoryRegionMoves(
      backendEngine.getGameState(),
      movingPlayer
    );
    expect(sandboxRegionMoves.length).toBe(1);
    expect(backendRegionMoves.length).toBe(1);
    for (const m of [sandboxRegionMoves[0], backendRegionMoves[0]]) {
      expect((m.disconnectedRegions?.[0]?.spaces ?? []).map(key).sort().join('|')).toBe(regionKeys);
    }

    await sandboxEngine.applyCanonicalMove(sandboxRegionMoves[0]);

    const sandboxAfterRegion: GameState = sandboxEngine.getGameState();
    expect(sandboxAfterRegion.currentPhase).toBe('territory_processing');
    expect(sandboxAfterRegion.currentPlayer).toBe(movingPlayer);
    // Region rings (3) are eliminated and credited to the mover; the self-elimination is still owed.
    expect(sandboxAfterRegion.board.eliminatedRings[movingPlayer]).toBe(3);
    expect(sandboxAfterRegion.board.stacks.has(outsideKey)).toBe(true);

    {
      const { id, timestamp, moveNumber, ...payload } = backendRegionMoves[0] as any;
      const result = await backendEngine.makeMove(
        payload as Omit<Move, 'id' | 'timestamp' | 'moveNumber'>
      );
      expect(result.success).toBe(true);
    }

    // The backend's pending self-elimination shows up as the choice it raised.
    expect(eliminationChoices.length).toBe(1);
    expect(choiceOrder).toEqual(['ring_elimination']);
    expect(eliminationChoices[0].eliminationContext).toBe('territory');
    expect(eliminationChoices[0].playerNumber).toBe(movingPlayer);

    // --- Elimination step: the outside stack at outsidePos ---
    // While payment is owed the only legal moves are eliminations: no skip, no region offer.
    const legalMoves: Move[] = sandboxEngine.getValidMoves(movingPlayer);
    expect(Array.from(new Set(legalMoves.map((m) => m.type)))).toEqual([
      'eliminate_rings_from_stack',
    ]);
    const sandboxElimMoves: Move[] = legalMoves.filter(
      (m) => m.type === 'eliminate_rings_from_stack'
    );
    expect(sandboxElimMoves.length).toBeGreaterThan(0);
    expect(sandboxElimMoves.map((m) => (m.to ? key(m.to) : '')).sort()).toEqual(
      eliminationChoices[0].options.map((o) => key(o.stackPosition)).sort()
    );
    expect(sandboxElimMoves.map((m) => (m.to ? key(m.to) : ''))).toEqual([outsideKey]);

    await sandboxEngine.applyCanonicalMove(sandboxElimMoves[0]);

    const sandboxAfterElim: GameState = sandboxEngine.getGameState();
    const backendAfterElim: GameState = backendEngine.getGameState();

    // Both hosts left the dedicated territory_processing phase, the debt is paid.
    expect(backendAfterElim.currentPhase).not.toBe('territory_processing');
    expect(sandboxAfterElim.currentPhase).not.toBe('territory_processing');
    expect(sandboxAfterElim.board.stacks.has(outsideKey)).toBe(false);
    expect(backendAfterElim.board.stacks.has(outsideKey)).toBe(false);
    expect(sandboxAfterElim.board.eliminatedRings[movingPlayer]).toBe(4);
    expect(backendAfterElim.board.eliminatedRings[movingPlayer]).toBe(4);

    const backendFinalSnap = snapshotFromBoardAndPlayers(
      'backend-after-elim',
      backendAfterElim.board,
      backendAfterElim.players
    );
    const sandboxFinalSnap = snapshotFromBoardAndPlayers(
      'sandbox-after-elim',
      sandboxAfterElim.board,
      sandboxAfterElim.players
    );

    if (!snapshotsEqual(backendFinalSnap, sandboxFinalSnap)) {
      console.error(
        '[TerritoryPendingFlag] mismatch after eliminate_rings_from_stack',
        diffSnapshots(backendFinalSnap, sandboxFinalSnap)
      );
    }

    expect(snapshotsEqual(backendFinalSnap, sandboxFinalSnap)).toBe(true);
  });
});
