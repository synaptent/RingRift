/**
 * @fileoverview Local Sandbox Controller - DIAGNOSTICS-ONLY, NOT CANONICAL
 *
 * SSoT alignment: This module is a **LEGACY DIAGNOSTICS HARNESS**, NOT for production.
 *
 * Canonical SSoT:
 * - Production sandbox: `src/client/sandbox/ClientSandboxEngine.ts`
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 * - Orchestrator adapter: `src/client/sandbox/SandboxOrchestratorAdapter.ts`
 *
 * This module:
 * - Implements minimal, browser-safe local sandbox rules subset
 * - Used ONLY for diagnostics, experimentation, and migration work
 * - NOT used by /sandbox route or GamePage in normal operation
 * - Must NOT be reintroduced as production rules host
 *
 * DO NOT add rules logic here. DO NOT use in production.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 * @see docs/architecture/ORCHESTRATOR_ROLLOUT_PLAN.md Phase B/C
 */

import {
  BoardState,
  BoardType,
  BOARD_CONFIGS,
  GamePhase,
  GameState,
  Player,
  Position,
  RingStack,
  positionToString,
} from '../../shared/types/game';
import { calculateCapHeight, getPathPositions } from '../../shared/engine/core';
import { isValidPosition } from '../../shared/engine/validators/utils';

function isCollinearRayMove(boardType: BoardType, from: Position, to: Position): boolean {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  if (boardType === 'hexagonal' || boardType === 'hex8') {
    const fromZ = typeof from.z === 'number' ? from.z : -from.x - from.y;
    const toZ = typeof to.z === 'number' ? to.z : -to.x - to.y;
    const dz = toZ - fromZ;
    if (dx === 0 && dy === 0 && dz === 0) return false;
    return dx === 0 || dy === 0 || dz === 0;
  }
  if (dx === 0 && dy === 0) return false;
  return dx === 0 || dy === 0 || Math.abs(dx) === Math.abs(dy);
}

export interface LocalSandboxConfig {
  boardType: BoardType;
  numPlayers: number;
}

export interface LocalSandboxState {
  board: BoardState;
  players: Player[];
  currentPlayer: number;
  currentPhase: GamePhase;
  /**
   * Optional selection used during the movement phase to remember the
   * currently selected stack. This is confined to the sandbox and does
   * not affect the shared GameState shape.
   *
   * @remarks With `exactOptionalPropertyTypes`, this must be typed as
   * `Position | undefined` to permit explicit `undefined` assignment.
   */
  selectedStack?: Position | undefined;
}

/**
 * Create an empty BoardState for the given boardType, mirroring the
 * server-side BoardManager.createBoard shape but without importing the
 * server module into the client bundle.
 */
export function createEmptyBoard(boardType: BoardType): BoardState {
  const config = BOARD_CONFIGS[boardType];
  return {
    stacks: new Map<string, RingStack>(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: config.size,
    type: boardType,
  };
}

/**
 * Initialize a minimal local sandbox state. Players are given
 * placeholder identities; the sandbox currently focuses on board
 * behaviour rather than authentication.
 */
export function createInitialLocalSandboxState(config: LocalSandboxConfig): LocalSandboxState {
  const players: Player[] = Array.from({ length: config.numPlayers }, (_, idx) => {
    const playerNumber = idx + 1;
    return {
      id: `local-${playerNumber}`,
      username: `Player ${playerNumber}`,
      type: 'human' as const,
      playerNumber,
      isReady: true,
      timeRemaining: 0,
      // aiDifficulty intentionally omitted for human players
      ringsInHand: BOARD_CONFIGS[config.boardType].ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    };
  });

  return {
    board: createEmptyBoard(config.boardType),
    players,
    currentPlayer: 1,
    currentPhase: 'ring_placement',
    selectedStack: undefined,
  };
}

/**
 * Very small subset of GameState projected for the sandbox UI. This
 * allows us to reuse some HUD components later if needed without
 * claiming full rules fidelity.
 */
export function toSandboxGameState(
  state: LocalSandboxState
): Pick<GameState, 'board' | 'players' | 'currentPlayer' | 'currentPhase'> {
  return {
    board: state.board,
    players: state.players,
    currentPlayer: state.currentPlayer,
    currentPhase: state.currentPhase,
  } as Pick<GameState, 'board' | 'players' | 'currentPlayer' | 'currentPhase'>;
}

/**
 * Handle a cell click in the local sandbox. For now, this implements
 * a very small, explicitly experimental rule subset:
 *
 * - In the ring_placement phase, clicking an empty cell places a
 *   single ring for the current player (if they still have rings in
 *   hand) and advances to the next player.
 * - Other phases are currently treated as no-ops; future work will
 *   extend this function to call into a shared GameEngine wrapper.
 */
export function handleLocalSandboxCellClick(
  state: LocalSandboxState,
  position: Position
): LocalSandboxState {
  if (state.currentPhase === 'ring_placement') {
    if (!isValidPosition(position, state.board.type, state.board.size)) {
      return state;
    }

    const key = positionToString(position);
    if (state.board.collapsedSpaces.has(key)) {
      return state;
    }
    const existingStack = state.board.stacks.get(key);
    if (existingStack) {
      // Do not stack in the simplistic placement phase; future work can
      // evolve this into full placement rules.
      return state;
    }

    const player = state.players.find((p) => p.playerNumber === state.currentPlayer);
    if (!player || player.ringsInHand <= 0) {
      // No rings left to place for this player; ignore the click for now.
      return state;
    }

    const rings = [state.currentPlayer];
    const newStack: RingStack = {
      position,
      rings,
      stackHeight: rings.length,
      capHeight: calculateCapHeight(rings),
      controllingPlayer: state.currentPlayer,
    };

    const nextStacks = new Map(state.board.stacks);
    nextStacks.set(key, newStack);

    const nextBoard: BoardState = {
      ...state.board,
      stacks: nextStacks,
    };

    const updatedPlayers = state.players.map((p) =>
      p.playerNumber === state.currentPlayer
        ? { ...p, ringsInHand: Math.max(0, p.ringsInHand - 1) }
        : p
    );

    const allRingsExhausted = updatedPlayers.every((p) => p.ringsInHand <= 0);
    const currentIdx = updatedPlayers.findIndex((p) => p.playerNumber === state.currentPlayer);
    let nextPlayer = state.currentPlayer;
    if (updatedPlayers.length > 0) {
      const startIdx = currentIdx >= 0 ? currentIdx : 0;
      if (allRingsExhausted) {
        nextPlayer = updatedPlayers[(startIdx + 1) % updatedPlayers.length].playerNumber;
      } else {
        for (let offset = 1; offset <= updatedPlayers.length; offset++) {
          const candidate = updatedPlayers[(startIdx + offset) % updatedPlayers.length];
          if (candidate.ringsInHand > 0) {
            nextPlayer = candidate.playerNumber;
            break;
          }
        }
      }
    }

    return {
      board: nextBoard,
      players: updatedPlayers,
      currentPlayer: nextPlayer,
      currentPhase: allRingsExhausted ? 'movement' : 'ring_placement',
      selectedStack: undefined,
    };
  }

  if (state.currentPhase === 'movement') {
    if (!isValidPosition(position, state.board.type, state.board.size)) {
      return state;
    }

    const key = positionToString(position);
    const stackAtPos = state.board.stacks.get(key);

    // If clicking on a stack belonging to the current player, (re)select it.
    if (stackAtPos && stackAtPos.controllingPlayer === state.currentPlayer) {
      return {
        ...state,
        selectedStack: position,
      };
    }

    // If we don't have a selected stack yet, nothing to do.
    if (!state.selectedStack) {
      return state;
    }

    const fromKey = positionToString(state.selectedStack);
    const movingStack = state.board.stacks.get(fromKey);
    if (!movingStack || movingStack.controllingPlayer !== state.currentPlayer) {
      return state;
    }

    // Disallow moves onto occupied stacks or collapsed spaces in this
    // minimal sandbox movement phase.
    if (stackAtPos || state.board.collapsedSpaces.has(key)) {
      return state;
    }

    // Only allow orthogonal/diagonal (or hex axial) ray moves.
    if (!isCollinearRayMove(state.board.type, state.selectedStack, position)) {
      return state;
    }

    // Use the shared path helper to ensure the path is unobstructed by
    // stacks or collapsed spaces. This is intentionally simpler than
    // the full RuleEngine but grounded in the same geometry.
    const path = getPathPositions(state.selectedStack, position).slice(1, -1);
    for (const pos of path) {
      const pathKey = positionToString(pos);
      if (state.board.collapsedSpaces.has(pathKey) || state.board.stacks.has(pathKey)) {
        return state;
      }
    }

    const nextStacks = new Map(state.board.stacks);
    nextStacks.delete(fromKey);
    nextStacks.set(key, {
      ...movingStack,
      position,
    });

    const nextBoard: BoardState = {
      ...state.board,
      stacks: nextStacks,
    };

    const currentIdx = state.players.findIndex((p) => p.playerNumber === state.currentPlayer);
    const nextPlayer =
      state.players.length > 0
        ? state.players[((currentIdx >= 0 ? currentIdx : 0) + 1) % state.players.length]
            .playerNumber
        : state.currentPlayer;

    return {
      ...state,
      board: nextBoard,
      currentPlayer: nextPlayer,
      selectedStack: undefined,
    };
  }

  // Other phases are currently treated as no-ops; future work will
  // extend this function to call into a shared GameEngine wrapper.
  return state;
}
