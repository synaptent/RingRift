import {
  GameState,
  GameAction,
  GameEvent,
  ValidationResult,
  BoardType,
  Position,
  MoveStackAction,
  PlaceRingAction,
  OvertakingCaptureAction,
  ContinueChainAction,
  ProcessLineAction,
  ChooseLineRewardAction,
  ProcessTerritoryAction,
  EliminateStackAction,
  SkipPlacementAction,
} from './types';
import { validateMovement } from './validators/MovementValidator';
import { validatePlacement, validateSkipPlacement } from './validators/PlacementValidator';
import { validateProcessLine, validateChooseLineReward } from './validators/LineValidator';
import { validateCapture } from './validators/CaptureValidator';
import { validateProcessTerritory, validateEliminateStack } from './validators/TerritoryValidator';

import { mutateMovement } from './mutators/MovementMutator';
import { mutatePlacement } from './mutators/PlacementMutator';
import { mutateCapture } from './mutators/CaptureMutator';
import { mutateProcessLine, mutateChooseLineReward } from './mutators/LineMutator';
import { mutateProcessTerritory, mutateEliminateStack } from './mutators/TerritoryMutator';
import { mutateTurnChange, mutatePhaseChange } from './mutators/TurnMutator';
import { findLinesForPlayer } from './lineDetection';
import { getProcessableTerritoryRegions } from './territoryProcessing';
import { claimLimits } from './claimLimits';
import { enumerateCaptureMoves } from './captureLogic';
import { createMovementBoardView, matchesStackKey } from './movementBoardView';
import { positionToString } from '../types/game';

function normalizePositionForBoard(pos: Position, boardType: BoardType): Position {
  if ((boardType === 'hexagonal' || boardType === 'hex8') && pos.z === undefined) {
    return { x: pos.x, y: pos.y, z: -(pos.x + pos.y) };
  }
  return pos;
}

function normalizePositionKey(pos: Position, boardType: BoardType): string {
  return positionToString(normalizePositionForBoard(pos, boardType));
}

function normalizeActionForBoard(action: GameAction, boardType: BoardType): GameAction {
  if (boardType !== 'hexagonal' && boardType !== 'hex8') {
    return action;
  }
  switch (action.type) {
    case 'PLACE_RING':
      return { ...action, position: normalizePositionForBoard(action.position, boardType) };
    case 'MOVE_STACK':
      return {
        ...action,
        from: normalizePositionForBoard(action.from, boardType),
        to: normalizePositionForBoard(action.to, boardType),
      };
    case 'OVERTAKING_CAPTURE':
    case 'CONTINUE_CHAIN':
      return {
        ...action,
        from: normalizePositionForBoard(action.from, boardType),
        to: normalizePositionForBoard(action.to, boardType),
        captureTarget: normalizePositionForBoard(action.captureTarget, boardType),
      };
    case 'ELIMINATE_STACK':
      return {
        ...action,
        stackPosition: normalizePositionForBoard(action.stackPosition, boardType),
      };
    default:
      return action;
  }
}

export class GameEngine {
  private state: GameState;

  constructor(initialState: GameState) {
    this.state = initialState;
  }

  public getGameState(): GameState {
    return this.state;
  }

  public processAction(action: GameAction): GameEvent {
    const normalizedAction = normalizeActionForBoard(action, this.state.board.type);

    // 1. Validate Action
    const validation = this.validateAction(normalizedAction);
    if (!validation.valid) {
      return {
        type: 'ERROR_OCCURRED',
        gameId: this.state.id,
        timestamp: Date.now(),
        payload: {
          error: validation.reason,
          code: validation.code,
        },
      };
    }

    // 2. Apply Mutation
    try {
      const newState = this.applyMutation(normalizedAction);
      this.state = newState;

      // 3. Check for State Transitions (Turn End, Phase Change, Win Condition)
      // This is where the "Orchestrator" logic lives.
      // For now, we'll do simple transitions.
      this.checkStateTransitions(normalizedAction);
      if (this.state.currentPhase !== 'chain_capture' && this.state.chainCapturePosition) {
        this.state = { ...this.state, chainCapturePosition: undefined };
      }

      return {
        type: 'ACTION_PROCESSED',
        gameId: this.state.id,
        timestamp: Date.now(),
        payload: {
          action: normalizedAction,
          newState: this.state,
        },
      };
    } catch (error: unknown) {
      const errorMessage =
        error instanceof Error
          ? error.message
          : typeof error === 'string'
            ? error
            : 'Unknown error';
      return {
        type: 'ERROR_OCCURRED',
        gameId: this.state.id,
        timestamp: Date.now(),
        payload: {
          error: errorMessage,
          code: 'MUTATION_ERROR',
        },
      };
    }
  }

  private validateAction(action: GameAction): ValidationResult {
    if (
      this.state.gameStatus === 'completed' ||
      this.state.gameStatus === 'finished' ||
      this.state.gameStatus === 'abandoned'
    ) {
      return {
        valid: false,
        code: 'GAME_NOT_ACTIVE',
        reason: 'Game is not active',
      };
    }
    if (
      this.state.currentPhase === 'movement' &&
      this.state.mustMoveFromStackKey &&
      (action.type === 'MOVE_STACK' || action.type === 'OVERTAKING_CAPTURE') &&
      !matchesStackKey(action.from, this.state.mustMoveFromStackKey, this.state.board.type)
    ) {
      return {
        valid: false,
        code: 'MOVEMENT_MUST_MOVE_FROM_STACK',
        reason: 'Move the stack that received the placement',
      };
    }
    if (
      this.state.currentPhase === 'chain_capture' &&
      this.state.chainCapturePosition &&
      (action.type === 'CONTINUE_CHAIN' || action.type === 'OVERTAKING_CAPTURE') &&
      normalizePositionKey(action.from, this.state.board.type) !==
        normalizePositionKey(this.state.chainCapturePosition, this.state.board.type)
    ) {
      return {
        valid: false,
        code: 'CAPTURE_CHAIN_REQUIRED',
        reason: 'Chain capture must continue from the capturing stack',
      };
    }
    switch (action.type) {
      case 'PLACE_RING':
        return validatePlacement(this.state, action as PlaceRingAction);
      case 'MOVE_STACK':
        return validateMovement(this.state, action as MoveStackAction);
      case 'OVERTAKING_CAPTURE':
      case 'CONTINUE_CHAIN':
        // Capture validation is shared between initial and chain segments
        return validateCapture(this.state, action as OvertakingCaptureAction);
      case 'PROCESS_LINE':
        return validateProcessLine(this.state, action as ProcessLineAction);
      case 'CHOOSE_LINE_REWARD':
        return validateChooseLineReward(this.state, action as ChooseLineRewardAction);
      case 'PROCESS_TERRITORY':
        return validateProcessTerritory(this.state, action as ProcessTerritoryAction);
      case 'ELIMINATE_STACK':
        return validateEliminateStack(this.state, action as EliminateStackAction);
      case 'SKIP_PLACEMENT':
        return validateSkipPlacement(this.state, action as SkipPlacementAction);
      default:
        return { valid: false, reason: 'Unknown action type', code: 'UNKNOWN_ACTION' };
    }
  }

  private applyMutation(action: GameAction): GameState {
    switch (action.type) {
      case 'PLACE_RING':
        return mutatePlacement(this.state, action as PlaceRingAction);
      case 'MOVE_STACK':
        return mutateMovement(this.state, action as MoveStackAction);
      case 'OVERTAKING_CAPTURE':
      case 'CONTINUE_CHAIN':
        return mutateCapture(this.state, action as OvertakingCaptureAction | ContinueChainAction);
      case 'PROCESS_LINE':
        return mutateProcessLine(this.state, action as ProcessLineAction);
      case 'CHOOSE_LINE_REWARD':
        return mutateChooseLineReward(this.state, action as ChooseLineRewardAction);
      case 'PROCESS_TERRITORY':
        return mutateProcessTerritory(this.state, action as ProcessTerritoryAction);
      case 'ELIMINATE_STACK':
        return mutateEliminateStack(this.state, action as EliminateStackAction);
      case 'SKIP_PLACEMENT':
        // No board mutation, just phase transition (handled in checkStateTransitions)
        return this.state;
      default:
        throw new Error('Unknown action type');
    }
  }

  private checkStateTransitions(action: GameAction) {
    // This is a simplified state machine.
    // Real implementation needs to check for:
    // - Line formation (after placement/move/capture)
    // - Territory formation/disconnection (after line collapse)
    // - Win conditions
    // - Next phase logic

    // Example: After placement, go to movement
    if (action.type === 'PLACE_RING' || action.type === 'SKIP_PLACEMENT') {
      this.state = {
        ...mutatePhaseChange(this.state, 'movement'),
        mustMoveFromStackKey:
          action.type === 'PLACE_RING'
            ? normalizePositionKey(action.position, this.state.board.type)
            : undefined,
      };
    } else if (action.type === 'MOVE_STACK' || action.type === 'OVERTAKING_CAPTURE') {
      this.state = { ...this.state, mustMoveFromStackKey: undefined };
    }

    if (action.type === 'OVERTAKING_CAPTURE' || action.type === 'CONTINUE_CHAIN') {
      // Check if chain continues
      const boardType = this.state.board.type;
      const nextCaptures = enumerateCaptureMoves(
        boardType,
        action.to,
        action.playerId,
        createMovementBoardView(this.state.board),
        this.state.moveHistory.length + 1
      );

      if (nextCaptures.length > 0) {
        // R103 applies across saves. Keep the landing in the existing replay
        // field so constructing a new engine preserves the required stack.
        this.state = {
          ...mutatePhaseChange(this.state, 'chain_capture'),
          chainCapturePosition: { ...action.to },
          currentPlayer: action.playerId,
        };
        return;
      }
    }

    // Movement and the last jump use the same R120 threshold. The detector's
    // default is for three players, even on a two-player square8 or hex8.
    if (
      action.type === 'MOVE_STACK' ||
      action.type === 'OVERTAKING_CAPTURE' ||
      action.type === 'CONTINUE_CHAIN'
    ) {
      const { board, players } = this.state;
      const formedLines = findLinesForPlayer(board, action.playerId, players.length);
      if (formedLines.length > 0) {
        this.state = mutatePhaseChange(
          { ...this.state, board: { ...board, formedLines } },
          'line_processing'
        );
        return;
      }

      const regions = getProcessableTerritoryRegions(board, {
        player: action.playerId,
        eliminationContext: 'territory',
        ...claimLimits(this.state),
      });
      if (regions.length > 0) {
        const territories = new Map(board.territories);
        regions.forEach((region, index) => {
          territories.set(`disconnected-${index}`, region);
        });
        this.state = mutatePhaseChange(
          { ...this.state, board: { ...board, territories } },
          'territory_processing'
        );
      } else {
        this.state = mutateTurnChange(this.state);
      }
    }

    // Example: After elimination, end turn
    if (action.type === 'ELIMINATE_STACK') {
      this.state = mutateTurnChange(this.state);
    }
  }
}
