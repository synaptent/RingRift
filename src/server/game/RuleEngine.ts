import type {
  GameState,
  Move,
  Position,
  BoardState,
  RingStack,
  Territory,
  MovementBoardView,
  PlacementAggregateContext,
} from '../../shared/engine';
import { getEffectiveRingsPerPlayer } from '../../shared/engine/rulesConfig';
import {
  BOARD_CONFIGS,
  positionToString,
  calculateCapHeight,
  calculateDistance,
  getPathPositions,
  hasAnyLegalMoveOrCaptureFromOnBoard,
  evaluateVictory,
  canProcessTerritoryRegion,
  claimLimits,
  // Canonical placement validation (TS SSOT)
  validatePlacementOnBoardAggregate,
  evaluateSkipPlacementEligibilityAggregate,
  // Recovery action (RR-CANON-R110–R115)
  isEligibleForRecovery,
  validateRecoverySlide as validateRecoverySlideAggregate,
} from '../../shared/engine';
import { getMovementDirectionsForBoardType } from '../../shared/engine/core';
import { getValidMoves as getOrchestratorMoves } from '../../shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../shared/engine/fsm/FSMAdapter';
import { BoardManager } from './BoardManager';

/**
 * Backend `RuleEngine` adapter around the shared TS rules engine.
 *
 * This class is allowed to compose shared helpers and aggregates but must
 * not define independent rules semantics. When in doubt, change the shared
 * engine under `src/shared/engine/**` and update this adapter to call into
 * it, following the ownership documented in
 * `docs/rules/RULES_ENGINE_SURFACE_AUDIT.md` (§0 Rules Entry Surfaces).
 */

export class RuleEngine {
  private boardManager: BoardManager;
  private boardConfig: (typeof BOARD_CONFIGS)[keyof typeof BOARD_CONFIGS];
  private boardType: keyof typeof BOARD_CONFIGS;

  constructor(boardManager: BoardManager, boardType: keyof typeof BOARD_CONFIGS) {
    this.boardManager = boardManager;
    this.boardConfig = BOARD_CONFIGS[boardType];
    this.boardType = boardType;

    // Keep selected internal helpers referenced so ts-node/TypeScript with
    // noUnusedLocals enabled does not treat them as dead code. This has
    // no runtime effect; it only preserves helpers for diagnostics and
    // future rule-engine extensions.
    this._debugUseInternalHelpers();
  }

  /**
   * Validates a move according to RingRift rules.
   *
   * @deprecated Use `validateMoveWithFSM` from `../../shared/engine/fsm/FSMAdapter`
   * for canonical FSM-based validation per RR-CANON-R070. This method is maintained
   * for backward compatibility but FSM validation is the authoritative validator.
   */
  validateMove(move: Move, gameState: GameState): boolean {
    // Use FSM validation as the canonical source (RR-CANON-R070)
    const fsmResult = validateMoveWithFSM(gameState, move);
    if (!fsmResult.valid) {
      return false;
    }

    // Legacy detailed validation kept for additional checks
    // Basic validation
    if (!this.isValidPlayer(move.player, gameState)) {
      return false;
    }

    if (!this.isPlayerTurn(move.player, gameState)) {
      return false;
    }

    // Validate based on move type and game phase
    switch (move.type) {
      case 'place_ring':
        return this.validateRingPlacement(move, gameState);
      case 'move_stack':
      case 'overtaking_capture':
      case 'continue_capture_segment':
        // The FSM already checked the complete route, stack and ring choice.
        return true;
      case 'process_line':
      case 'choose_line_option':
        // The FSM has matched the live marker set and selection, in either traversal order.
        return gameState.currentPhase === 'line_processing';
      case 'choose_territory_option':
      case 'process_territory_region':
        return this.validateTerritoryProcessingMove(move, gameState);
      case 'eliminate_rings_from_stack':
        // R123 line payments are already checked by the FSM against the eligible stacks.
        if (gameState.currentPhase === 'line_processing') return true;
        return this.validateEliminationMove(move, gameState);
      case 'skip_placement':
        // Trivial validation: skipping placement is only allowed during the
        // ring_placement phase, and only when placement is optional under
        // the rules (i.e. the player has rings in hand *and* at least one
        // controlled stack with a legal move or capture available).
        return this.validateSkipPlacement(move, gameState);
      case 'recovery_slide':
        // Recovery slide (RR-CANON-R110–R115): marker slide that completes a
        // line, allowing temporarily eliminated players to remain active.
        return this.validateRecoverySlide(move, gameState);
      case 'skip_recovery':
        // RR-CANON-R115: Recovery-eligible player may explicitly skip recovery
        // unless movement is constrained to a specific placed stack.
        return (
          gameState.currentPhase === 'movement' &&
          !gameState.mustMoveFromStackKey &&
          isEligibleForRecovery(gameState, move.player)
        );
      case 'skip_capture':
      case 'skip_territory_processing':
      case 'no_placement_action':
      case 'no_movement_action':
      case 'no_line_action':
      case 'no_territory_action':
      case 'swap_sides':
      case 'forced_elimination':
        // Authoritatively validated by validateMoveWithFSM above (RR-CANON-R070/R073/R075/R100/R180).
        return true;
      default:
        return false;
    }
  }

  /**
   * Validates a skip_placement move. This is a no-op move that is only
   * legal during the ring_placement phase when placement is *optional*:
   * the player has rings in hand, controls at least one stack on the
   * board, and has at least one legal move or capture from some
   * controlled stack. It is *not* allowed to skip when placement is
   * mandatory (no stacks on board, or stacks with no legal moves).
   *
   * Backend-specific tightening:
   * - Reject skip_placement when the active player has no rings in hand,
   *   even though the shared aggregate helper treats that case as
   *   semantically fine. When ringsInHand === 0 the TurnEngine is
   *   responsible for advancing phases without requiring an explicit
   *   bookkeeping move.
   *
   * Rule Reference: RR‑CANON‑R080 (optional placement) and related notes in
   * SHARED_ENGINE_CONSOLIDATION_PLAN §Placement Canonical Semantics.
   */
  private validateSkipPlacement(move: Move, gameState: GameState): boolean {
    const playerState = gameState.players.find((p) => p.playerNumber === move.player);
    if (!playerState || playerState.ringsInHand <= 0) {
      return false;
    }

    const eligibility = evaluateSkipPlacementEligibilityAggregate(gameState, move.player);
    return eligibility.eligible;
  }

  /**
   * Validates ring placement according to RingRift rules.
   *
   * This delegates capacity, invariant, and no-dead-placement checks to the
   * shared {@link validatePlacementOnBoardAggregate} helper so that the
   * backend RuleEngine, shared GameEngine, orchestrator, and sandbox all
   * share a single source of truth for placement semantics:
   *
   * - Board geometry / collapsed-space / marker-stack exclusivity.
   * - Per-player ring cap + ringsInHand supply.
   * - Single vs multi-ring placement rules (stacks vs empty cells).
   * - No-dead-placement via hasAnyLegalMoveOrCaptureFromOnBoard.
   *
   * Rule Reference: RR‑CANON‑R070–R072, R080–R082 – placement legality and
   * no-dead-placement.
   */
  private validateRingPlacement(move: Move, gameState: GameState): boolean {
    // Ring placement is only allowed during the ring_placement phase.
    if (gameState.currentPhase !== 'ring_placement') {
      return false;
    }

    const playerState = gameState.players.find((p) => p.playerNumber === move.player);
    if (!playerState || playerState.ringsInHand <= 0) {
      return false;
    }

    const boardType = gameState.board.type;
    const requestedCount = move.placementCount ?? 1;

    const ctx: PlacementAggregateContext = {
      boardType,
      player: move.player,
      ringsInHand: playerState.ringsInHand,
      ringsPerPlayerCap: getEffectiveRingsPerPlayer(boardType, gameState.rulesOptions),
    };

    const result = validatePlacementOnBoardAggregate(gameState.board, move.to, requestedCount, ctx);
    return result.valid;
  }

  /**
   * Checks if the path between two positions is clear
   * Rule Reference: Section 8.1, Section 8.2
   */
  private isPathClear(from: Position, to: Position, board: BoardState): boolean {
    // Get path positions (excluding start and end)
    const pathPositions = getPathPositions(from, to).slice(1, -1);

    // Check each position along the path
    for (const pos of pathPositions) {
      const posKey = positionToString(pos);

      // Cannot pass through collapsed spaces
      if (this.boardManager.isCollapsedSpace(pos, board)) {
        return false;
      }

      // Cannot pass through other rings/stacks
      const stack = board.stacks.get(posKey);
      if (stack && stack.rings.length > 0) {
        return false;
      }

      // Markers are OK to pass through - they get flipped/collapsed
    }

    return true;
  }

  /**
   * Validates a recovery slide move according to RR-CANON-R110–R115.
   *
   * A recovery slide is legal when:
   * - The game is in movement phase
   * - The player is eligible for recovery (no stacks, no rings in hand,
   *   has markers, has buried rings)
   * - The slide from→to completes a line of at least lineLength markers
   * - The player has sufficient buried rings to pay the cost (1 for
   *   exact-length or Option 1; 0 for Option 2 on overlength)
   *
   * Delegates to the shared RecoveryAggregate for canonical validation.
   */
  private validateRecoverySlide(move: Move, gameState: GameState): boolean {
    // Recovery slides are only allowed during movement phase
    if (gameState.currentPhase !== 'movement') {
      return false;
    }

    if (!move.from) {
      return false;
    }

    // Delegate to shared aggregate for canonical validation
    // Build the RecoverySlideMove object conditionally to handle exactOptionalPropertyTypes
    const recoveryMove: Parameters<typeof validateRecoverySlideAggregate>[1] = {
      ...move,
      type: 'recovery_slide' as const,
      from: move.from,
      to: move.to,
      extractionStacks: move.extractionStacks ?? [],
    };

    // Only set option if defined (exactOptionalPropertyTypes compliance)
    if (move.recoveryOption !== undefined) {
      recoveryMove.option = move.recoveryOption;
    }

    const result = validateRecoverySlideAggregate(gameState, recoveryMove);
    return result.valid;
  }

  /**
   * Checks for game end conditions using the shared, canonical victory helper
   * from src/shared/engine/victoryLogic so that backend RuleEngine, shared
   * GameEngine, and sandbox all share a single source of truth for
   * ring-elimination, territory-control, and stalemate ladder semantics.
   */
  checkGameEnd(gameState: GameState): { isGameOver: boolean; winner?: number; reason?: string } {
    const result = evaluateVictory(gameState);

    if (!result.isGameOver) {
      return { isGameOver: false };
    }

    const response: { isGameOver: boolean; winner?: number; reason?: string } = {
      isGameOver: true,
    };

    if (result.winner !== undefined) {
      response.winner = result.winner;
    }
    if (result.reason !== undefined) {
      response.reason = result.reason;
    }

    return response;
  }

  /**
   * Preserve the orchestrator's exact choices, including routes on joined
   * boards, leave-ring options and voluntary skips (R074, R093, R144).
   */
  getValidMoves(gameState: GameState): Move[] {
    return getOrchestratorMoves(gameState);
  }

  /**
   * Local self-elimination prerequisite check for RulesEngine-based
   * territory-processing enumeration: the moving player must control at
   * least one stack/cap outside the disconnected region.
   */
  private canProcessDisconnectedRegionForRules(
    gameState: GameState,
    region: Territory,
    player: number
  ): boolean {
    // Thin wrapper around the shared self-elimination prerequisite helper
    // so RulesEngine-based tests can continue to call this method directly
    // while the actual gating semantics remain centralised in
    // src/shared/engine/territoryProcessing.
    return canProcessTerritoryRegion(gameState.board, region, {
      player,
      ...claimLimits(gameState),
    });
  }

  /**
   * Directions along which captures may occur, based on board type.
   * For square boards we use the 8 Moore directions; for hex we use
   * the 6 standard cube-coordinate directions.
   */
  private getCaptureDirections(): { x: number; y: number; z?: number }[] {
    // Capture directions mirror movement directions: 8-direction Moore
    // adjacency for square boards and the 6 standard cube directions for hex.
    return getMovementDirectionsForBoardType(this.boardType);
  }

  /**
   * Helper methods
   */
  private isValidPlayer(player: number, gameState: GameState): boolean {
    return gameState.players.some((p) => p.playerNumber === player);
  }

  private isPlayerTurn(player: number, gameState: GameState): boolean {
    return gameState.currentPlayer === player;
  }

  private getPlayerStats(gameState: GameState): {
    [player: number]: { totalRings: number; controlledPositions: number };
  } {
    const stats: { [player: number]: { totalRings: number; controlledPositions: number } } = {};

    // Initialize stats
    for (const player of gameState.players) {
      stats[player.playerNumber] = { totalRings: 0, controlledPositions: 0 };
    }

    // Count rings and controlled positions
    for (const [, stack] of gameState.board.stacks) {
      if (stack.rings.length > 0) {
        const player = stack.controllingPlayer;
        stats[player].totalRings += stack.rings.length;
        stats[player].controlledPositions += 1;
      }
    }

    return stats;
  }

  private calculateDistance(from: Position, to: Position): number {
    // Delegate to the shared core helper so distance semantics match
    // ClientSandboxEngine and capture validation (Chebyshev for
    // square boards, cube distance for hex).
    return calculateDistance(this.boardType, from, to);
  }

  private areAdjacent(pos1: Position, pos2: Position): boolean {
    const distance = this.calculateDistance(pos1, pos2);
    return distance === 1;
  }

  /**
   * True if the move from `from` to `to` is along a straight ray consistent
   * with the board's movement directions (8-direction Moore for square,
   * 6 cube-coordinate axes for hex). This mirrors the directional checks
   * used by the shared capture validator and sandbox movement.
   */
  private isStraightLineMovement(from: Position, to: Position): boolean {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const dz = (to.z || 0) - (from.z || 0);

    if (this.boardConfig.type === 'hexagonal') {
      // In cube coordinates, an axis-aligned ray changes exactly two
      // coordinates (the third is implied by x + y + z = 0).
      const coordChanges = [dx !== 0, dy !== 0, dz !== 0].filter(Boolean).length;
      return coordChanges === 2;
    }

    // Square boards: orthogonal or diagonal only.
    if (dx === 0 && dy === 0) {
      return false;
    }
    if (dx !== 0 && dy !== 0 && Math.abs(dx) !== Math.abs(dy)) {
      return false;
    }
    return true;
  }

  /**
   * Checks if a stack at the given position has any legal moves or captures.
   * Used for placement validation to ensure rings aren't placed in positions
   * with no legal moves.
   *
   * Rule Reference: Section 7.1 - Must have at least one legal move or capture
   */
  private hasAnyLegalMoveOrCaptureFrom(from: Position, player: number, board: BoardState): boolean {
    const view: MovementBoardView = {
      isValidPosition: (pos: Position) => this.boardManager.isValidPosition(pos),
      isCollapsedSpace: (pos: Position) => this.boardManager.isCollapsedSpace(pos, board),
      getStackAt: (pos: Position) => {
        const key = positionToString(pos);
        const stack = board.stacks.get(key);
        if (!stack) return undefined;
        return {
          controllingPlayer: stack.controllingPlayer,
          capHeight: stack.capHeight,
          stackHeight: stack.stackHeight,
        };
      },
      getMarkerOwner: (pos: Position) => this.boardManager.getMarker(pos, board),
    };

    return hasAnyLegalMoveOrCaptureFromOnBoard(this.boardType, from, player, view);
  }

  /**
   * Helper for hypothetical move checking - simpler path validation
   * that works with a board state rather than game state.
   */
  private isPathClearForHypothetical(from: Position, to: Position, board: BoardState): boolean {
    const pathPositions = getPathPositions(from, to).slice(1, -1);

    for (const pos of pathPositions) {
      if (this.boardManager.isCollapsedSpace(pos, board)) {
        return false;
      }

      const posKey = positionToString(pos);
      const stack = board.stacks.get(posKey);
      if (stack && stack.rings.length > 0) {
        return false;
      }
    }

    return true;
  }

  /**
   * Validate territory-processing decision moves (`choose_territory_option`)
   * during the dedicated 'territory_processing' phase.
   *
   * A move is considered valid when:
   * - The game is in territory_processing phase,
   * - The move is made by the current player, and
   * - When disconnectedRegions[0] is provided, its space set matches one of
   *   the regions currently reported by BoardManager.findDisconnectedRegions
   *   for the moving player.
   *
   * The stricter self-elimination prerequisite (having an outside stack) is
   * enforced by GameEngine.canProcessDisconnectedRegion when enumerating
   * these moves; here we focus on structural identity.
   */
  private validateTerritoryProcessingMove(move: Move, gameState: GameState): boolean {
    if (gameState.currentPhase !== 'territory_processing') {
      return false;
    }

    if (move.player !== gameState.currentPlayer) {
      return false;
    }

    const disconnectedRegions = this.boardManager.findDisconnectedRegions(
      gameState.board,
      move.player
    );

    if (!disconnectedRegions || disconnectedRegions.length === 0) {
      return false;
    }

    if (move.disconnectedRegions && move.disconnectedRegions.length > 0) {
      const target = move.disconnectedRegions[0];
      const targetKeySet = new Set(target.spaces.map((pos: Position) => positionToString(pos)));

      const matchesExisting = disconnectedRegions.some((region: Territory) => {
        if (region.spaces.length !== target.spaces.length) {
          return false;
        }

        const regionKeySet = new Set(region.spaces.map((pos: Position) => positionToString(pos)));

        if (regionKeySet.size !== targetKeySet.size) {
          return false;
        }

        for (const key of targetKeySet) {
          if (!regionKeySet.has(key)) {
            return false;
          }
        }

        return true;
      });

      if (!matchesExisting) {
        return false;
      }
    }

    return true;
  }

  /**
   * Validate explicit elimination decision moves ('eliminate_rings_from_stack').
   *
   * Currently scoped to the territory_processing phase where the moving
   * player is required to self-eliminate from one of their controlled
   * stacks (or hand) after processing a disconnected region. The Move
   * identifies the target stack via `to`; eliminatedRings, when present,
   * is treated as diagnostic and checked for consistency with the cap
   * geometry.
   */
  private validateEliminationMove(move: Move, gameState: GameState): boolean {
    if (gameState.currentPhase !== 'territory_processing') {
      return false;
    }

    if (move.player !== gameState.currentPlayer) {
      return false;
    }

    if (!move.to) {
      return false;
    }

    const toKey = positionToString(move.to);
    const stack = gameState.board.stacks.get(toKey);
    if (!stack || stack.controllingPlayer !== move.player) {
      return false;
    }

    const capHeight = calculateCapHeight(stack.rings);
    if (capHeight <= 0) {
      return false;
    }

    // Optional diagnostic consistency: when eliminatedRings carries an
    // entry for the moving player, ensure it does not exceed the current
    // cap height and is strictly positive.
    if (move.eliminatedRings && move.eliminatedRings.length > 0) {
      const entry = move.eliminatedRings.find((e) => e.player === move.player);
      if (entry && (entry.count <= 0 || entry.count > capHeight)) {
        return false;
      }
    }

    return true;
  }

  /**
   * Internal no-op hook to keep selected helper methods referenced so that
   * ts-node/TypeScript with noUnusedLocals can compile the server in dev
   * without treating them as dead code. This has no runtime impact; it
   * simply preserves helpers for parity/debug tooling and future rules
   * extensions.
   */
  private _debugUseInternalHelpers(): void {
    void this.getPlayerStats;
    void this.areAdjacent;
    void this.isPathClearForHypothetical;
    void this.getCaptureDirections;
    // Also keep legacy path/geometry helpers referenced so TypeScript
    // does not flag them as unused while they remain valuable for
    // diagnostics and future rule-engine extensions.
    void this.isPathClear;
    void this.isStraightLineMovement;

    // Keep diagnostics-only helpers and type adapters referenced so that
    // ts-node/TypeScript with noUnusedLocals can compile backend entrypoints
    // (including orchestrator soak harnesses) without treating them as dead code.
    void this.canProcessDisconnectedRegionForRules;
    void this.hasAnyLegalMoveOrCaptureFrom;

    const _debugRingStack: RingStack | null = null;
    void _debugRingStack;
  }
}
