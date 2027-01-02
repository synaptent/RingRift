/**
 * @fileoverview useBackendBoardHandlers Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for backend game interactions.
 * It manages board click/interaction handlers, not rules logic.
 *
 * Canonical SSoT:
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 * - Movement logic: `src/shared/engine/aggregates/Movement.ts`
 * - Capture logic: `src/shared/engine/aggregates/Capture.ts`
 * - Placement logic: `src/shared/engine/aggregates/Placement.ts`
 *
 * This adapter:
 * - Handles cell click interactions for backend games
 * - Handles double-click for 2-ring placement
 * - Handles context-menu for ring placement count selection
 * - Manages ring placement count prompt state
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/BACKEND_GAME_HOST_DECOMPOSITION_PLAN.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useState, useCallback, useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import { toast } from 'react-hot-toast';
import { canEliminateInPhase, isMoveValidInPhase } from '../../shared/engine/phaseValidation';
import type {
  Position,
  GameState,
  Move,
  BoardState,
  PlayerChoice,
  BoardType,
  RingStack,
} from '../../shared/types/game';
import { positionToString, positionsEqual } from '../../shared/types/game';
import {
  enumerateSimpleMoveTargetsFromStack,
  enumerateCaptureMoves,
  isValidPosition,
  type MovementBoardView,
  type CaptureBoardAdapters,
} from '../../shared/engine';
import type { PartialMove, SubmitMove } from './useGameActions';
import {
  analyzeInvalidMove as analyzeInvalid,
  missedDropReason,
  type InvalidMoveReason,
} from './useInvalidMoveFeedback';
import type { TerritoryRegionOption } from '../components/TerritoryRegionChoiceDialog';
import { lineRewardFromClick } from '../utils/lineRewardClick';
import { territoryChoicesAt } from '../utils/territoryChoiceSpaces';
import {
  lineRewardTouchKey,
  onlineBoardCell,
  onlineCellMatch,
  onlinePlacementTargets,
  onlineRegionForDisplay,
  onlineTerritoryMoves,
  territoryTouchKey,
} from '../utils/onlineChoice';
import { useOnlineRecovery } from './useOnlineRecovery';
import { usePendingMovement } from './usePendingMovement';
import { moveLeaving } from '../../shared/engine/leaveRing';
import { useRingToLeave, type Leaving } from './useRingToLeave';

/**
 * Extract captureTarget from a move object if it's a capture move.
 * Mirrors how sandbox naturally gets captureTarget from aggregates.
 */
function extractCaptureTarget(move: Move | PartialMove): Position | undefined {
  if ('captureTarget' in move && move.captureTarget) {
    return move.captureTarget as Position;
  }
  return undefined;
}

/**
 * Create a MovementBoardView adapter from a BoardState for computing valid landing positions.
 * Used by skip_placement shortcut to validate targets before sending to server.
 */
function createMovementBoardView(board: BoardState): MovementBoardView {
  const boardType = board.type as BoardType;
  const size = board.size;

  return {
    isValidPosition: (pos: Position) => isValidPosition(pos, boardType, size),
    isCollapsedSpace: (pos: Position) => board.collapsedSpaces.has(positionToString(pos)),
    getStackAt: (pos: Position) => {
      const key = positionToString(pos);
      const stack = board.stacks.get(key);
      if (!stack) {
        return undefined;
      }
      return {
        controllingPlayer: stack.controllingPlayer,
        capHeight: stack.capHeight,
        stackHeight: stack.stackHeight,
      };
    },
    getMarkerOwner: (pos: Position) => {
      const key = positionToString(pos);
      const marker = board.markers.get(key);
      return marker?.player;
    },
  };
}

/**
 * Create a MovementBoardView adapter with a simulated stack at a given position.
 * Used for computing valid landing positions during pending ring placement,
 * where no actual stack exists yet on the board.
 */
function createMovementBoardViewWithSimulatedStack(
  board: BoardState,
  simulatedPos: Position,
  simulatedPlayer: number,
  simulatedStackHeight: number
): MovementBoardView {
  const boardType = board.type as BoardType;
  const size = board.size;
  const simulatedPosKey = positionToString(simulatedPos);

  return {
    isValidPosition: (pos: Position) => isValidPosition(pos, boardType, size),
    isCollapsedSpace: (pos: Position) => board.collapsedSpaces.has(positionToString(pos)),
    getStackAt: (pos: Position) => {
      const key = positionToString(pos);
      // Return simulated stack for the pending position
      if (key === simulatedPosKey) {
        return {
          controllingPlayer: simulatedPlayer,
          capHeight: simulatedStackHeight,
          stackHeight: simulatedStackHeight,
        };
      }
      const stack = board.stacks.get(key);
      if (!stack) {
        return undefined;
      }
      return {
        controllingPlayer: stack.controllingPlayer,
        capHeight: stack.capHeight,
        stackHeight: stack.stackHeight,
      };
    },
    getMarkerOwner: (pos: Position) => {
      const key = positionToString(pos);
      const marker = board.markers.get(key);
      return marker?.player;
    },
  };
}

/**
 * Compute all valid landing positions from a simulated stack, including both
 * simple movement targets and capture landing positions.
 *
 * Per RR-CANON rules, direct capture is allowed immediately after placement -
 * the player doesn't need to make a simple move first.
 */
function computeValidLandingsWithCaptures(
  board: BoardState,
  fromPos: Position,
  playerNumber: number,
  simulatedStackHeight: number
): Position[] {
  const boardType = board.type as BoardType;

  // Create simulated board view for this pending placement
  const simulatedBoardView = createMovementBoardViewWithSimulatedStack(
    board,
    fromPos,
    playerNumber,
    simulatedStackHeight
  );

  // Get simple movement targets
  const simpleLandings = enumerateSimpleMoveTargetsFromStack(
    boardType,
    fromPos,
    playerNumber,
    simulatedBoardView
  );

  // Get capture landing targets using the same simulated view
  // (CaptureBoardAdapters is compatible with MovementBoardView)
  const captureMoves = enumerateCaptureMoves(
    boardType,
    fromPos,
    playerNumber,
    simulatedBoardView as CaptureBoardAdapters,
    0 // moveNumber not used for enumeration
  );

  // Combine both sets of landing positions, deduplicating
  const landingSet = new Set<string>();
  const allLandings: Position[] = [];

  for (const landing of simpleLandings) {
    const key = positionToString(landing.to);
    if (!landingSet.has(key)) {
      landingSet.add(key);
      allLandings.push(landing.to);
    }
  }

  for (const capture of captureMoves) {
    const key = positionToString(capture.to);
    if (!landingSet.has(key)) {
      landingSet.add(key);
      allLandings.push(capture.to);
    }
  }

  return allLandings;
}

/**
 * Compute all valid landing positions from an existing stack on the board,
 * including both simple movement targets and capture landing positions.
 *
 * Unlike computeValidLandingsWithCaptures, this uses the actual board state
 * rather than a simulated stack, since the stack already exists on the board.
 */
function computeValidLandingsForExistingStack(
  board: BoardState,
  fromPos: Position,
  playerNumber: number
): Position[] {
  const boardType = board.type as BoardType;

  // Use the real board view (stack already exists)
  const boardView = createMovementBoardView(board);

  // Get simple movement targets
  const simpleLandings = enumerateSimpleMoveTargetsFromStack(
    boardType,
    fromPos,
    playerNumber,
    boardView
  );

  // Get capture landing targets
  const captureMoves = enumerateCaptureMoves(
    boardType,
    fromPos,
    playerNumber,
    boardView as CaptureBoardAdapters,
    0 // moveNumber not used for enumeration
  );

  // Combine both sets of landing positions, deduplicating
  const landingSet = new Set<string>();
  const allLandings: Position[] = [];

  for (const landing of simpleLandings) {
    const key = positionToString(landing.to);
    if (!landingSet.has(key)) {
      landingSet.add(key);
      allLandings.push(landing.to);
    }
  }

  for (const capture of captureMoves) {
    const key = positionToString(capture.to);
    if (!landingSet.has(key)) {
      landingSet.add(key);
      allLandings.push(capture.to);
    }
  }

  return allLandings;
}

// Each gesture should offer the same counts in ascending order. Keep the
// first matching move for each count without sorting the shared move list.
function placementsAt(
  moves: readonly Move[],
  pos: Position,
  player: number,
  boardType: BoardType
): Move[] {
  const sameCell = onlineCellMatch(boardType);
  const byCount = new Map<number, Move>();
  for (const move of moves) {
    if (move.type !== 'place_ring' || move.player !== player || !move.to || !sameCell(move.to, pos))
      continue;
    const count = move.placementCount ?? 1;
    if (!byCount.has(count)) byCount.set(count, move);
  }
  return [...byCount.values()].sort((a, b) => (a.placementCount ?? 1) - (b.placementCount ?? 1));
}

// The server may reorder or reissue moves without changing the choices.
// Compare only this player's sorted, distinct placements on the chosen cell.
function refreshedPlacements(
  displayed: Move[],
  validMoves: readonly Move[] | null,
  boardType: BoardType | undefined
): Move[] | null {
  const first = displayed[0];
  if (!first || !validMoves || !boardType) return null;
  const current = placementsAt(validMoves, first.to, first.player, boardType);
  if (
    current.length !== displayed.length ||
    current.some(
      (move, i) =>
        (move.placementCount ?? 1) !== (displayed[i].placementCount ?? 1) ||
        !!move.placedOnStack !== !!displayed[i].placedOnStack
    )
  )
    return null;
  // A reissued cell can change representation without changing the menu.
  // Keep the selected count but reply with the coordinates now on offer.
  return current.some((move, i) => move.to.z !== displayed[i].to.z) ? current : displayed;
}

/**
 * Ring placement prompt state for the context-menu dialog.
 */
export interface RingPlacementPrompt {
  gameId: string;
  playerNumber: number;
  historyLength: number;
  maxCount: number;
  hasStack: boolean;
  placeMovesAtPos: Move[];
}

/**
 * Pending ring placement state for click-to-increment feature.
 * Each click on the same cell increments the count before submitting.
 */
export interface PendingRingPlacement {
  gameId: string;
  playerNumber: number;
  historyLength: number;
  position: Position;
  positionKey: string;
  currentCount: number;
  maxCount: number;
  placeMovesAtPos: Move[];
}

/**
 * Dependencies required by the board handlers hook.
 */
export interface UseBackendBoardHandlersDeps {
  /** Current game state */
  gameState: GameState | null;
  /** Valid moves from the server */
  validMoves: Move[] | null;
  /** Currently selected position */
  selected: Position | undefined;
  /** Valid target positions */
  validTargets: Position[];
  /** Must-move-from position (when all moves from same source) */
  mustMoveFrom: Position | undefined;
  /** Function to set the selected position */
  setSelected: (pos: Position | undefined) => void;
  /** Function to set valid targets */
  setValidTargets: (targets: Position[]) => void;
  /** Function to submit a move to the backend */
  submitMove: SubmitMove;
  /** Function to submit an authoritative move from validMoves by id */
  submitMoveById: (moveId: string) => void;
  /** Whether the current user is a player (not spectator) */
  isPlayer: boolean;
  /** Whether the WebSocket connection is active */
  isConnectionActive: boolean;
  /** Whether it's the current user's turn */
  isMyTurn: boolean;
  /** Function to trigger invalid move feedback */
  triggerInvalidMove: (pos: Position, reason: InvalidMoveReason) => void;
  /** Ask which segment to collapse or which stack should pay. */
  requestRecoveryChoice?: (moves: Move[]) => Promise<Move | null>;
  /** Pending player choice from server (for territory region selection, etc.) */
  pendingChoice?: PlayerChoice | null;
  choiceUnavailable?: boolean;
  /** Function to respond to a player choice */
  onRespondToChoice?: <TChoice extends PlayerChoice>(
    choice: TChoice,
    option: TChoice['options'][number]
  ) => void;
}

/**
 * Territory region prompt state for disambiguation dialog.
 */
export interface TerritoryRegionPromptState {
  options: TerritoryRegionOption[];
  clickedPosition: Position;
}

/**
 * Return type for useBackendBoardHandlers hook.
 */
export interface UseBackendBoardHandlersReturn {
  /** Which placement, claim or payment this touch can commit. */
  placementTouchKey: (pos: Position) => string | null;
  /** Server moves shared by board highlights and direct elimination clicks. */
  eliminationMoves: readonly Move[];
  territoryMoves: ReturnType<typeof onlineTerritoryMoves>;
  /** Current ring placement count prompt state */
  ringPlacementCountPrompt: RingPlacementPrompt | null;
  /** Current territory region prompt state (for disambiguation) */
  territoryRegionPrompt: TerritoryRegionPromptState | null;
  /** Pending ring placement for click-to-increment feature */
  pendingRingPlacement: PendingRingPlacement | null;
  /** Handle cell click */
  handleCellClick: (pos: Position, board: BoardState, leaving?: Leaving) => void;
  /** What the chosen stack will leave on its space, where the rules give a choice. */
  ringToLeave: ReturnType<typeof useRingToLeave>;
  /** Handle cell double-click */
  handleCellDoubleClick: (pos: Position, board: BoardState) => void;
  /** Handle cell context-menu (right-click) */
  handleCellContextMenu: (pos: Position, board: BoardState) => void;
  /** Handle confirming ring placement count from dialog */
  handleConfirmRingPlacementCount: (count: number) => void;
  /** Close the ring placement prompt dialog */
  closeRingPlacementPrompt: () => void;
  /** Handle confirming territory region selection from dialog */
  handleConfirmTerritoryRegion: (option: TerritoryRegionOption) => void;
  /** Close the territory region prompt dialog */
  closeTerritoryRegionPrompt: () => void;
  /** Confirm the pending ring placement */
  confirmPendingRingPlacement: () => void;
  /** Cancel the pending ring placement */
  clearPendingRingPlacement: () => void;
  /** Change how many rings the pending placement holds */
  choosePlacementCount: (count: number) => void;
}

/**
 * Custom hook for managing backend game board interaction handlers.
 *
 * Handles:
 * - Cell click for selection and move execution
 * - Double-click for 2-ring placement
 * - Context-menu for custom ring placement counts
 * - Ring placement count dialog state
 *
 * Extracted from BackendGameHost to reduce component complexity.
 *
 * @param deps - Dependencies including game state, selection state, and actions
 * @returns Object with handlers and prompt state
 */
export function useBackendBoardHandlers(
  deps: UseBackendBoardHandlersDeps
): UseBackendBoardHandlersReturn {
  const {
    gameState,
    validMoves: offeredMoves,
    selected,
    mustMoveFrom,
    setSelected,
    setValidTargets,
    submitMove,
    submitMoveById,
    isPlayer,
    isConnectionActive,
    isMyTurn,
    triggerInvalidMove,
    pendingChoice,
    choiceUnavailable = false,
    onRespondToChoice,
  } = deps;

  // The turn and the move list may arrive separately on reconnect.
  // Keep the original move objects for ID lookup and recovery choices.
  const actor = gameState?.currentPlayer;
  const validMoves = useMemo(
    () => offeredMoves?.filter((move) => move.player === actor) ?? null,
    [offeredMoves, actor]
  );
  const chooseRecovery = useOnlineRecovery(deps);

  // On reconnect, game_state can arrive without a separate ring_elimination
  // question. A forced cap and a line or territory payment use different IDs.
  const currentPhase = gameState?.currentPhase;
  const eliminationMoves = useMemo(() => {
    if (pendingChoice || !validMoves || !currentPhase || !canEliminateInPhase(currentPhase)) {
      return [];
    }
    return validMoves.filter(
      (move) =>
        (move.type === 'forced_elimination' || move.type === 'eliminate_rings_from_stack') &&
        isMoveValidInPhase(move.type, currentPhase) &&
        move.to &&
        move.id
    );
  }, [currentPhase, pendingChoice, validMoves]);

  // Ring placement count prompt state
  const [ringPlacementCountPrompt, setRingPlacementCountPrompt] =
    useState<RingPlacementPrompt | null>(null);

  const answeringChoice = !!pendingChoice || choiceUnavailable;
  const territoryMoves = useMemo(() => {
    if (
      answeringChoice ||
      !validMoves ||
      !isMyTurn ||
      !isPlayer ||
      !isConnectionActive ||
      gameState?.gameStatus !== 'active' ||
      gameState.currentPhase !== 'territory_processing'
    )
      return null;
    return onlineTerritoryMoves(validMoves, gameState.board.type);
  }, [answeringChoice, validMoves, isMyTurn, isPlayer, isConnectionActive, gameState]);

  // Territory region prompt state (for disambiguation when multiple regions overlap)
  const [territoryRegionPrompt, setTerritoryRegionPrompt] = useState<
    | (TerritoryRegionPromptState & { choice: PlayerChoice; originals: TerritoryRegionOption[] })
    | (TerritoryRegionPromptState & { moves: NonNullable<typeof territoryMoves> })
    | null
  >(null);
  const openRegionPrompt = useRef(territoryRegionPrompt);
  useLayoutEffect(() => {
    // Reissued choices can reuse an ID. Only the exact choice that supplied
    // these options may receive the answer.
    if (
      territoryRegionPrompt &&
      ('moves' in territoryRegionPrompt
        ? territoryRegionPrompt.moves !== territoryMoves
        : territoryRegionPrompt.choice !== pendingChoice ||
          pendingChoice?.gameId !== gameState?.id ||
          !isPlayer ||
          !isConnectionActive ||
          !onRespondToChoice)
    ) {
      setTerritoryRegionPrompt(null);
      openRegionPrompt.current = null;
      return;
    }
    openRegionPrompt.current = territoryRegionPrompt;
    return () => {
      openRegionPrompt.current = null;
    };
  }, [
    territoryRegionPrompt,
    territoryMoves,
    pendingChoice,
    gameState?.id,
    isPlayer,
    isConnectionActive,
    onRespondToChoice,
  ]);

  // Pending ring placement for click-to-increment feature
  // Each click on the same cell increments the count before confirming
  const [pendingRingPlacement, setPendingRingPlacement] = useState<PendingRingPlacement | null>(
    null
  );
  const openPendingPlacement = useRef(pendingRingPlacement);

  // Rings chosen for an empty space are not on the board yet, but may already move on from it.
  const choosing = useMemo(() => {
    if (!gameState || !isPlayer || !isMyTurn) return null;
    if (!pendingRingPlacement) return gameState;
    const { position, positionKey, currentCount, playerNumber } = pendingRingPlacement;
    const placed: RingStack = {
      position,
      rings: Array<number>(currentCount).fill(playerNumber),
      stackHeight: currentCount,
      capHeight: currentCount,
      controllingPlayer: playerNumber,
    };
    const stacks = new Map(gameState.board.stacks).set(positionKey, placed);
    return { ...gameState, board: { ...gameState.board, stacks } };
  }, [gameState, isPlayer, isMyTurn, pendingRingPlacement]);
  const phaseNow = gameState?.currentPhase;
  const jumper =
    phaseNow === 'capture' || phaseNow === 'chain_capture'
      ? gameState?.moveHistory[gameState.moveHistory.length - 1]?.to
      : undefined;
  const moving = selected ?? mustMoveFrom ?? jumper;
  const ringToLeave = useRingToLeave(
    choosing,
    moving && gameState ? onlineBoardCell(moving, gameState.boardType) : undefined
  );

  // Pending movement handler for skip_placement + movement shortcut
  // When user clicks a valid landing during placement phase, we submit skip_placement
  // and store the intended movement here. After phase changes to movement, the hook auto-submits.
  // A server question can precede the board update. Retire both placement
  // controls and any queued landing even if the old legal moves still match.
  const movementOwner = useMemo(() => {
    if (answeringChoice) return null;
    if (
      !gameState ||
      !isPlayer ||
      !isMyTurn ||
      !isConnectionActive ||
      gameState.gameStatus !== 'active'
    )
      return null;
    const placing = gameState.currentPhase === 'ring_placement';
    if (!placing && gameState.currentPhase !== 'movement') return null;
    return {
      gameId: gameState.id,
      boardType: gameState.boardType,
      playerNumber: gameState.currentPlayer,
      movementIndex: gameState.moveHistory.length + (placing ? 1 : 0),
    };
  }, [gameState, isPlayer, isMyTurn, isConnectionActive, answeringChoice]);

  // A server question and its legal moves can arrive separately, even
  // while a finger is down. Never claim or pay for a different offer.
  const placementTouchKey = useCallback(
    (pos: Position) => {
      if (!gameState || !isPlayer || !isConnectionActive) return null;
      if (pendingChoice?.type === 'line_reward_option') {
        return lineRewardTouchKey(gameState, pendingChoice);
      }
      const regions = pendingChoice?.type === 'region_order' ? pendingChoice : territoryMoves;
      if (regions) return territoryTouchKey(gameState, regions);
      if (pendingChoice?.type === 'ring_elimination' || eliminationMoves.length > 0) {
        // Reconnects may reorder offers. A move ID can name the same stack
        // even after the number of rings it costs has changed.
        const turn = [
          gameState.id,
          gameState.currentPlayer,
          gameState.currentPhase,
          gameState.moveHistory.length,
          gameState.board.stacks.get(positionToString(pos))?.capHeight,
        ];
        if (pendingChoice?.type === 'ring_elimination') {
          const choices = pendingChoice.options.map((option) =>
            JSON.stringify([
              positionToString(option.stackPosition),
              option.moveId,
              option.ringsToEliminate,
            ])
          );
          return JSON.stringify([
            ...turn,
            pendingChoice.gameId,
            pendingChoice.id,
            pendingChoice.playerNumber,
            pendingChoice.eliminationContext,
            choices.sort(),
          ]);
        }
        if (!isMyTurn || gameState.gameStatus !== 'active') return null;
        const payments = eliminationMoves.map((move) =>
          JSON.stringify([
            positionToString(move.to),
            move.id,
            move.type,
            move.eliminationContext,
            move.eliminatedRings?.map(({ player, count }) => [player, count]),
            move.eliminationFromStack?.capHeight,
          ])
        );
        return JSON.stringify([...turn, payments.sort()]);
      }
      // A long press can commit the only legal count immediately.
      if (
        !movementOwner ||
        gameState?.currentPhase !== 'ring_placement' ||
        !Array.isArray(validMoves)
      )
        return null;
      const options = placementsAt(
        validMoves,
        pos,
        movementOwner.playerNumber,
        movementOwner.boardType
      );
      return JSON.stringify([
        movementOwner.gameId,
        movementOwner.playerNumber,
        movementOwner.movementIndex,
        options.map((move) => [move.placementCount ?? 1, !!move.placedOnStack]),
      ]);
    },
    [
      movementOwner,
      gameState,
      validMoves,
      pendingChoice,
      territoryMoves,
      eliminationMoves,
      isPlayer,
      isMyTurn,
      isConnectionActive,
    ]
  );

  const openCountPrompt = useRef(ringPlacementCountPrompt);
  useLayoutEffect(() => {
    const prompt = ringPlacementCountPrompt;
    if (!prompt) return;
    const refreshed = refreshedPlacements(prompt.placeMovesAtPos, validMoves, gameState?.boardType);
    if (
      !movementOwner ||
      gameState?.currentPhase !== 'ring_placement' ||
      gameState.id !== prompt.gameId ||
      gameState.currentPlayer !== prompt.playerNumber ||
      gameState.moveHistory.length !== prompt.historyLength ||
      !refreshed
    ) {
      setRingPlacementCountPrompt(null);
      return;
    }
    if (refreshed !== prompt.placeMovesAtPos) {
      setRingPlacementCountPrompt({ ...prompt, placeMovesAtPos: refreshed });
      return;
    }
    openCountPrompt.current = prompt;
    return () => {
      openCountPrompt.current = null;
    };
  }, [ringPlacementCountPrompt, movementOwner, gameState, validMoves]);

  const pendingMovementRef = usePendingMovement({
    owner: movementOwner,
    lastMove: gameState?.moveHistory[gameState.moveHistory.length - 1],
    currentPhase: gameState?.currentPhase,
    validMoves,
    submitMove,
    setSelected,
    setValidTargets,
  });

  const submitWithLanding = useCallback(
    (move: PartialMove, placement: Move, from: Position, to: Position, { leaves }: Leaving) => {
      if (!movementOwner) return;
      const landing = {
        owner: movementOwner,
        placement,
        from,
        to,
        ...(leaves && { leaves }),
        timestamp: Date.now(),
      };
      // A suppressed second press must leave the first destination intact.
      // A later refusal must forget only the shortcut that actually went out.
      let cancelled = false;
      submitMove(move, () => {
        cancelled = true;
        if (pendingMovementRef.current === landing) pendingMovementRef.current = null;
      });
      if (!cancelled) pendingMovementRef.current = landing;
    },
    [movementOwner, pendingMovementRef, submitMove]
  );

  // Refs for pendingChoice and onRespondToChoice to avoid stale closure issues
  // The handleCellClick callback can capture stale values; refs always have current values
  // Use useLayoutEffect to ensure refs are updated synchronously before any user interaction
  const pendingChoiceRef = useRef(pendingChoice);
  const onRespondToChoiceRef = useRef(onRespondToChoice);
  useLayoutEffect(() => {
    pendingChoiceRef.current = pendingChoice;
    onRespondToChoiceRef.current = onRespondToChoice;
  }, [pendingChoice, onRespondToChoice]);

  // A reload or another tab can return directly to placement on a later
  // turn. Never apply a preview built from a different set of choices.
  useLayoutEffect(() => {
    if (!pendingRingPlacement) {
      openPendingPlacement.current = null;
      return;
    }
    const refreshed = refreshedPlacements(
      pendingRingPlacement.placeMovesAtPos,
      validMoves,
      gameState?.boardType
    );
    if (
      !movementOwner ||
      !gameState ||
      gameState.gameStatus !== 'active' ||
      gameState.currentPhase !== 'ring_placement' ||
      gameState.id !== pendingRingPlacement.gameId ||
      gameState.currentPlayer !== pendingRingPlacement.playerNumber ||
      gameState.moveHistory.length !== pendingRingPlacement.historyLength ||
      !refreshed
    ) {
      openPendingPlacement.current = null;
      setPendingRingPlacement(null);
      setSelected(undefined);
      if (answeringChoice) setValidTargets([]);
      return;
    }
    if (refreshed !== pendingRingPlacement.placeMovesAtPos) {
      setPendingRingPlacement({ ...pendingRingPlacement, placeMovesAtPos: refreshed });
      return;
    }
    openPendingPlacement.current = pendingRingPlacement;
    return () => {
      openPendingPlacement.current = null;
    };
  }, [
    gameState,
    movementOwner,
    answeringChoice,
    setValidTargets,
    pendingRingPlacement,
    setSelected,
    validMoves,
  ]);

  // Effect to auto-select capture source when entering capture or chain_capture phase
  // Mirrors sandbox's direct landing click pattern - user only needs to click the target
  useEffect(() => {
    const boardType = gameState?.boardType;
    if (!boardType) return;
    const phase = gameState?.currentPhase;
    if (
      isPlayer &&
      isMyTurn &&
      gameState?.gameStatus === 'active' &&
      (phase === 'chain_capture' || phase === 'capture') &&
      Array.isArray(validMoves) &&
      validMoves.length > 0
    ) {
      // Filter for capture moves based on phase
      const captureMoves = validMoves.filter((m) =>
        phase === 'chain_capture'
          ? m.type === 'continue_capture_segment' || m.type === 'overtaking_capture'
          : m.type === 'overtaking_capture'
      );

      if (captureMoves.length > 0 && captureMoves[0].from) {
        // The same stack may be offered in both axial and cube coordinates.
        // Keep board markings in board coordinates, without changing the moves.
        const from = onlineBoardCell(captureMoves[0].from, boardType);
        const sameCell = onlineCellMatch(boardType);
        const landings = new Map<string, Position>();
        for (const move of captureMoves) {
          if (!move.from || !move.to || !sameCell(move.from, from)) continue;
          const cell = onlineBoardCell(move.to, boardType);
          landings.set(positionToString(cell), cell);
        }
        setSelected(from);
        setValidTargets([...landings.values()]);
      }
    }
  }, [
    gameState?.currentPhase,
    gameState?.boardType,
    gameState?.gameStatus,
    isPlayer,
    isMyTurn,
    validMoves,
    setSelected,
    setValidTargets,
  ]);

  // Confirm the pending ring placement
  const confirmPendingRingPlacement = useCallback(() => {
    if (!pendingRingPlacement || openPendingPlacement.current !== pendingRingPlacement) return;
    openPendingPlacement.current = null;

    const chosen = pendingRingPlacement.placeMovesAtPos.find(
      (m) => (m.placementCount ?? 1) === pendingRingPlacement.currentCount
    );

    if (chosen) {
      submitMove({
        type: 'place_ring',
        to: chosen.to,
        placementCount: chosen.placementCount,
        placedOnStack: chosen.placedOnStack,
      } as PartialMove);
    }

    setPendingRingPlacement(null);
    setSelected(undefined);
    setValidTargets([]);
  }, [pendingRingPlacement, submitMove, setSelected, setValidTargets]);

  // Cancel/clear the pending ring placement
  const clearPendingRingPlacement = useCallback(() => {
    openPendingPlacement.current = null;
    setPendingRingPlacement(null);
    setSelected(undefined);
    setValidTargets(
      gameState?.currentPhase === 'ring_placement'
        ? onlinePlacementTargets(gameState, validMoves)
        : []
    );
  }, [gameState, setSelected, setValidTargets, validMoves]);

  // Change how many rings the pending placement holds. A taller stack has to
  // travel further, so the landings change with it.
  const choosePlacementCount = useCallback(
    (count: number) => {
      if (
        !gameState ||
        openPendingPlacement.current !== pendingRingPlacement ||
        !pendingRingPlacement?.placeMovesAtPos.some((m) => (m.placementCount ?? 1) === count)
      )
        return;
      setPendingRingPlacement({ ...pendingRingPlacement, currentCount: count });
      setValidTargets(
        computeValidLandingsWithCaptures(
          gameState.board,
          pendingRingPlacement.position,
          gameState.currentPlayer,
          count
        )
      );
    },
    [gameState, pendingRingPlacement, setValidTargets]
  );

  // Close the ring placement prompt
  const closeRingPlacementPrompt = useCallback(() => {
    if (!ringPlacementCountPrompt || openCountPrompt.current !== ringPlacementCountPrompt) return;
    openCountPrompt.current = null;
    setRingPlacementCountPrompt(null);
  }, [ringPlacementCountPrompt]);

  // Close the territory region prompt
  const closeTerritoryRegionPrompt = useCallback(() => {
    if (!territoryRegionPrompt || openRegionPrompt.current !== territoryRegionPrompt) return;
    openRegionPrompt.current = null;
    setTerritoryRegionPrompt(null);
  }, [territoryRegionPrompt]);

  const submitTerritory = useCallback(
    (option: TerritoryRegionOption) => {
      submitMoveById(option.moveId);
      setSelected(undefined);
      setValidTargets([]);
    },
    [submitMoveById, setSelected, setValidTargets]
  );

  // Handle confirming territory region selection from dialog
  const handleConfirmTerritoryRegion = useCallback(
    (selectedOption: TerritoryRegionOption) => {
      if (!territoryRegionPrompt || openRegionPrompt.current !== territoryRegionPrompt) return;
      closeTerritoryRegionPrompt();
      if ('moves' in territoryRegionPrompt) {
        if (territoryRegionPrompt.options.includes(selectedOption)) submitTerritory(selectedOption);
        return;
      }
      const { choice, options, originals } = territoryRegionPrompt;
      // Only a button from this prompt can select the corresponding wire option.
      const original = originals[options.indexOf(selectedOption)];
      if (choice.type === 'region_order' && original) {
        onRespondToChoiceRef.current?.(choice, original);
      }
    },
    [territoryRegionPrompt, closeTerritoryRegionPrompt, submitTerritory]
  );

  // Handle cell click
  const handleCellClick = useCallback(
    (pos: Position, board: BoardState, leaving: Leaving = ringToLeave.now()) => {
      if (!gameState) return;
      const posKey = positionToString(pos);

      if (!isPlayer) {
        toast.error('Spectators cannot submit moves', { id: 'interaction-locked' });
        return;
      }

      if (!isConnectionActive) {
        toast.error('Moves paused while disconnected', { id: 'interaction-locked' });
        return;
      }

      // Handle pending player choice (region_order, ring_elimination, line_reward_option)
      // Use refs to avoid stale closure issues - the callback may have captured old values
      const currentPendingChoice = pendingChoiceRef.current;
      const currentRespondToChoice = onRespondToChoiceRef.current;
      const sameCell = onlineCellMatch(board.type);
      if (currentPendingChoice?.type === 'line_reward_option') {
        const option = lineRewardFromClick(currentPendingChoice, pos, sameCell);
        if (option) currentRespondToChoice?.(currentPendingChoice, option);
        // A missed or shared marker must not submit a separate elimination.
        return;
      }
      if (currentPendingChoice && currentRespondToChoice) {
        // Handle region_order choice (territory region selection)
        if (currentPendingChoice.type === 'region_order') {
          const matches = territoryChoicesAt(
            currentPendingChoice,
            pos,
            board.territories,
            sameCell
          );
          if (matches.length === 1) {
            currentRespondToChoice(currentPendingChoice, matches[0]);
          } else if (matches.length > 1) {
            setTerritoryRegionPrompt({
              choice: currentPendingChoice,
              options: matches.map((option) => onlineRegionForDisplay(option, board)),
              originals: matches,
              clickedPosition: pos,
            });
          }
          // Only an offered region answers this prompt. A miss must not
          // submit a regular move while the server awaits the choice.
          return;
        }

        // Handle ring_elimination choice
        if (currentPendingChoice.type === 'ring_elimination') {
          const options = currentPendingChoice.options ?? [];
          const matching = options.find(
            (opt) => opt.stackPosition && sameCell(opt.stackPosition, pos)
          );
          if (matching) {
            currentRespondToChoice(currentPendingChoice, matching);
          } else if (options.length > 0) {
            triggerInvalidMove(pos, 'must_choose_payment_stack');
          }
          return;
        }
      }

      // Server questions above have their own recipient. Regular moves
      // belong only to the active player, even for a single legal placement.
      if (gameState.gameStatus !== 'active') return;
      if (!isMyTurn) {
        triggerInvalidMove(pos, 'not_your_turn');
        return;
      }

      // Ring placement phase: attempt canonical 1-ring placement on empties
      if (gameState.currentPhase === 'ring_placement') {
        if (!movementOwner || currentPendingChoice) return;
        // A delayed tap must not revive an old preview or use its landings.
        if (openPendingPlacement.current !== pendingRingPlacement) return;
        if (!Array.isArray(validMoves) || validMoves.length === 0) {
          return;
        }

        const hasStack = !!board.stacks.get(posKey);

        let movingStack = false;
        // Skip placement + movement shortcut: if user has selected a stack they control
        // and clicks on a valid landing position, chain skip/no_placement + move_stack
        if (selected && !positionsEqual(selected, pos)) {
          const selectedKey = positionToString(selected);
          const selectedStack = board.stacks.get(selectedKey);

          if (selectedStack && selectedStack.controllingPlayer === gameState.currentPlayer) {
            // Check for skip_placement (has rings) OR no_placement_action (0 rings)
            const skipPlacementMove = validMoves.find((m) => m.type === 'skip_placement');
            const noPlacementMove = validMoves.find((m) => m.type === 'no_placement_action');
            const placementSkipMove = skipPlacementMove || noPlacementMove;

            // Compute valid landing positions including captures
            const landings = computeValidLandingsForExistingStack(
              board,
              selected,
              gameState.currentPlayer
            );
            const isValidLanding = landings.some((landing) => positionsEqual(landing, pos));

            movingStack = !!placementSkipMove && landings.length > 0;
            if (placementSkipMove && isValidLanding && movementOwner) {
              submitWithLanding(
                { type: placementSkipMove.type, to: { x: 0, y: 0 } } as PartialMove,
                placementSkipMove,
                selected,
                pos,
                leaving
              );

              // Keep selection for the movement phase
              return;
            }
          }
        }

        // Click-to-accumulate ring placement:
        // - First click on empty cell: start with the smallest legal count
        // - Additional clicks on same cell: increment count (up to max)
        // - Click on valid landing position: submit placement + movement chain
        // - Click elsewhere: show error or start new pending at that position
        // - Press Enter/Escape: confirm or cancel pending (handled in keyboard effect)

        const placeMovesAtPos = placementsAt(
          validMoves,
          pos,
          gameState.currentPlayer,
          gameState.boardType
        );

        // A different placement or friendly stack is still a valid new choice.
        if (
          movingStack &&
          !placeMovesAtPos.length &&
          board.stacks.get(posKey)?.controllingPlayer !== gameState.currentPlayer
        ) {
          triggerInvalidMove(pos, 'out_of_range');
          return;
        }

        // Case 1: Clicking on same position as pending placement - increment count
        if (pendingRingPlacement && positionsEqual(pendingRingPlacement.position, pos)) {
          const counts = pendingRingPlacement.placeMovesAtPos.map((m) => m.placementCount ?? 1);
          choosePlacementCount(
            counts[(counts.indexOf(pendingRingPlacement.currentCount) + 1) % counts.length]
          );
          return;
        }

        // Case 2: There's a pending placement at different position - check if this click is a valid landing
        if (pendingRingPlacement) {
          const pendingPlaceMove = pendingRingPlacement.placeMovesAtPos.find(
            (m) => (m.placementCount ?? 1) === pendingRingPlacement.currentCount
          );

          let validLandings: Position[] = [];
          if (pendingPlaceMove) {
            // After placement, we'd need to move from pendingRingPlacement.position
            // Check if clicked position is a valid landing (movement or capture)
            validLandings = computeValidLandingsWithCaptures(
              board,
              pendingRingPlacement.position,
              gameState.currentPlayer,
              pendingRingPlacement.currentCount
            );
            const isValidLanding = validLandings.some((landing) => positionsEqual(landing, pos));

            if (isValidLanding && movementOwner) {
              openPendingPlacement.current = null;
              submitWithLanding(
                {
                  type: 'place_ring',
                  to: pendingPlaceMove.to,
                  placementCount: pendingRingPlacement.currentCount,
                  placedOnStack: pendingPlaceMove.placedOnStack,
                } as PartialMove,
                pendingPlaceMove,
                pendingRingPlacement.position,
                pos,
                leaving
              );
              setPendingRingPlacement(null);
              setSelected(undefined);
              setValidTargets([]);
              return;
            }
          }

          // An empty legal cell starts a new choice below.
          if (hasStack || !placeMovesAtPos.length) {
            triggerInvalidMove(pos, missedDropReason(gameState.currentPhase, validLandings));
            return;
          }
        }

        // Case 3: No pending - start new pending placement on empty cell
        if (!hasStack) {
          if (placeMovesAtPos.length === 0) {
            const reason = analyzeInvalid(gameState, pos, {
              isPlayer,
              isMyTurn,
              isConnected: isConnectionActive,
              selectedPosition: selected,
              validMoves: validMoves ?? undefined,
              mustMoveFrom,
            });
            triggerInvalidMove(pos, reason);
            return;
          }

          const counts = placeMovesAtPos.map((m) => m.placementCount ?? 1);
          const maxCount = Math.max(...counts);
          const currentCount = counts[0];
          if (counts.length === 1) {
            const chosen = placeMovesAtPos[0];
            // A direct placement replaces any preview still listening for Enter.
            openPendingPlacement.current = null;
            setPendingRingPlacement(null);
            submitMove({
              type: 'place_ring',
              to: chosen.to,
              placementCount: currentCount,
              placedOnStack: chosen.placedOnStack,
            } as PartialMove);
            setSelected(undefined);
            setValidTargets([]);
            return;
          }

          // Start pending state for click-to-accumulate
          setPendingRingPlacement({
            gameId: gameState.id,
            playerNumber: gameState.currentPlayer,
            historyLength: gameState.moveHistory.length,
            position: pos,
            positionKey: posKey,
            currentCount,
            maxCount,
            placeMovesAtPos,
          });
          setSelected(pos);
          // Show only landings for the selected stack height.
          const landings = computeValidLandingsWithCaptures(
            board,
            pos,
            gameState.currentPlayer,
            currentCount
          );
          setValidTargets(landings);
          return;
        }

        // First tap selects a controlled stack for movement. A second tap
        // can add a ring. An opponent's stack can only be a placement target.
        const ownStack = board.stacks.get(posKey)?.controllingPlayer === gameState.currentPlayer;
        if (ownStack && (!selected || !positionsEqual(selected, pos))) {
          setSelected(pos);
          setValidTargets(
            computeValidLandingsForExistingStack(board, pos, gameState.currentPlayer)
          );
          setPendingRingPlacement(null);
          return;
        }

        const chosen = placeMovesAtPos[0];
        if (!chosen && ownStack && ringToLeave.canChoose) {
          ringToLeave.next();
          return;
        }
        if (!chosen) {
          // Leave an existing selection intact when there are no rings to add.
          if (!ownStack) {
            const reason = analyzeInvalid(gameState, pos, {
              isPlayer,
              isMyTurn,
              isConnected: isConnectionActive,
              selectedPosition: selected,
              validMoves,
              mustMoveFrom,
            });
            triggerInvalidMove(pos, reason);
          }
          return;
        }
        submitMove({
          type: 'place_ring',
          to: chosen.to,
          placementCount: chosen.placementCount,
          placedOnStack: chosen.placedOnStack,
        } as PartialMove);
        setSelected(undefined);
        setValidTargets([]);
        setPendingRingPlacement(null);
        return;
      }

      // Pressing the jumping stack changes what it leaves behind.
      if (
        (gameState.currentPhase === 'chain_capture' || gameState.currentPhase === 'capture') &&
        ringToLeave.canChoose &&
        moving &&
        sameCell(moving, pos)
      ) {
        ringToLeave.next();
        return;
      }

      if (gameState.currentPhase === 'chain_capture') {
        // Offers can arrive after the board on reconnect. Only prompt for a
        // landing once there is a jump to make. A mandatory jump has no skip.
        const jumps = validMoves?.filter(
          (m) => (m.type === 'continue_capture_segment' || m.type === 'overtaking_capture') && m.to
        );
        if (!jumps?.length) return;

        const chainMoves = jumps.filter((m) => sameCell(m.to, pos));
        if (chainMoves.length === 0) {
          triggerInvalidMove(pos, 'chain_capture_must_continue');
          return;
        }

        const preferredOrigin = selected ?? mustMoveFrom;
        const fromOrigin = preferredOrigin
          ? chainMoves.filter((m) => m.from && sameCell(m.from, preferredOrigin))
          : [];
        const chainMove = moveLeaving(fromOrigin.length ? fromOrigin : chainMoves, leaving.leaves);
        if (!chainMove) return;
        submitMove({
          type: chainMove.type,
          from: chainMove.from,
          to: chainMove.to,
          captureTarget: extractCaptureTarget(chainMove),
          ...(chainMove.leaves && { leaves: chainMove.leaves }),
        } as PartialMove);
        return;
      }

      // Capture phase: direct landing click support (like sandbox)
      // The auto-selection effect already sets selected and validTargets
      if (gameState.currentPhase === 'capture') {
        if (!Array.isArray(validMoves) || validMoves.length === 0) {
          return;
        }

        // Look for overtaking_capture moves to this position (direct landing click)
        const captureMoves = validMoves.filter(
          (m) => m.type === 'overtaking_capture' && m.to && sameCell(m.to, pos)
        );

        if (captureMoves.length > 0) {
          const preferredOrigin = selected ?? mustMoveFrom;
          const fromOrigin = preferredOrigin
            ? captureMoves.filter((m) => m.from && sameCell(m.from, preferredOrigin))
            : [];
          const captureMove = moveLeaving(
            fromOrigin.length ? fromOrigin : captureMoves,
            leaving.leaves
          );
          if (!captureMove) return;
          const captureTarget = extractCaptureTarget(captureMove);
          submitMove({
            type: captureMove.type,
            from: captureMove.from,
            to: captureMove.to,
            captureTarget,
            ...(captureMove.leaves && { leaves: captureMove.leaves }),
          } as PartialMove);
          // Don't clear selection - let the auto-selection effect handle the next state
          return;
        }

        // Clicking elsewhere during capture phase - show feedback
        const reason = analyzeInvalid(gameState, pos, {
          isPlayer,
          isMyTurn,
          isConnected: isConnectionActive,
          selectedPosition: selected,
          validMoves: validMoves ?? undefined,
          mustMoveFrom,
        });
        triggerInvalidMove(pos, reason);
        return;
      }

      // A shared cell must not silently choose the first region in wire order.
      if (territoryMoves) {
        if (currentPendingChoice) return;
        const matches = territoryMoves.options.filter((option) =>
          option.spaces.some((space) => sameCell(space, pos))
        );
        if (matches.length === 1 && matches[0]) {
          submitTerritory(matches[0]);
        } else if (matches.length > 1) {
          setTerritoryRegionPrompt({
            moves: territoryMoves,
            options: matches,
            clickedPosition: pos,
          });
        } else {
          const reason = analyzeInvalid(gameState, pos, {
            isPlayer,
            isMyTurn,
            isConnected: isConnectionActive,
            selectedPosition: selected,
            validMoves: validMoves ?? undefined,
            mustMoveFrom,
          });
          triggerInvalidMove(pos, reason);
        }
        return;
      }

      if (canEliminateInPhase(gameState.currentPhase)) {
        if (!validMoves?.length || currentPendingChoice) return;

        const elimMove = eliminationMoves.find((move) => sameCell(move.to, pos));
        if (elimMove) {
          submitMoveById(elimMove.id);
          setSelected(undefined);
          setValidTargets([]);
          return;
        }

        // On reconnect the same marked stacks can arrive as moves alone.
        if (eliminationMoves.length === validMoves.length) {
          triggerInvalidMove(pos, 'must_choose_payment_stack');
          return;
        }

        const reason = analyzeInvalid(gameState, pos, {
          isPlayer,
          isMyTurn,
          isConnected: isConnectionActive,
          selectedPosition: selected,
          validMoves: validMoves ?? undefined,
          mustMoveFrom,
        });
        triggerInvalidMove(pos, reason);
        return;
      }

      // Recovery originates at a marker. Each destination may have several
      // different legal payments, but only one cell should be highlighted.
      const fromHere = (validMoves ?? []).filter(
        (m) =>
          m.from &&
          sameCell(m.from, pos) &&
          (board.stacks.has(posKey) || m.type === 'recovery_slide')
      );
      const selectSource = () => {
        setSelected(pos);
        const cells = fromHere.map((move) => onlineBoardCell(move.to, board.type));
        setValidTargets([...new Map(cells.map((cell) => [positionToString(cell), cell])).values()]);
      };

      // Movement/capture phases: select source, then target.
      if (!selected) {
        // When there are no valid moves at all, keep the previous behaviour and
        // simply allow selection without special feedback.
        if (!Array.isArray(validMoves) || validMoves.length === 0) {
          setSelected(pos);
          setValidTargets([]);
          return;
        }

        if (fromHere.length) {
          selectSource();
        } else {
          const reason = analyzeInvalid(gameState, pos, {
            isPlayer,
            isMyTurn,
            isConnected: isConnectionActive,
            selectedPosition: null,
            validMoves: validMoves ?? undefined,
            mustMoveFrom,
          });
          triggerInvalidMove(pos, reason);
        }
        return;
      }

      // Clicking the same cell clears selection, except for the one stack that has to move.
      if (sameCell(selected, pos)) {
        if (ringToLeave.canChoose) {
          ringToLeave.next();
          return;
        }
        if (mustMoveFrom && sameCell(mustMoveFrom, pos)) return;
        setSelected(undefined);
        setValidTargets([]);
        return;
      }

      // Check for recovery_slide moves first (may need disambiguation)
      if (Array.isArray(validMoves) && validMoves.length > 0) {
        const recoveryMoves = validMoves.filter(
          (m) =>
            m.type === 'recovery_slide' &&
            m.from &&
            sameCell(m.from, selected) &&
            m.to &&
            sameCell(m.to, pos)
        );

        if (recoveryMoves.length > 0) {
          chooseRecovery(recoveryMoves);
          return;
        }
      }

      // If highlighted and a matching move exists, submit.
      if (Array.isArray(validMoves) && validMoves.length > 0) {
        const matching = moveLeaving(
          validMoves.filter((m) => m.from && sameCell(m.from, selected) && sameCell(m.to, pos)),
          leaving.leaves
        );

        if (matching) {
          // Include captureTarget for capture moves
          const captureTarget = extractCaptureTarget(matching);
          submitMove({
            type: matching.type,
            from: matching.from,
            to: matching.to,
            captureTarget,
            ...(matching.leaves && { leaves: matching.leaves }),
          } as PartialMove);

          setSelected(undefined);
          setValidTargets([]);
          return;
        }
      }

      // Otherwise, treat either as a new (valid) selection or as an invalid
      // landing/selection and surface feedback.
      if (fromHere.length) {
        selectSource();
      } else {
        const reason = analyzeInvalid(gameState, pos, {
          isPlayer,
          isMyTurn,
          isConnected: isConnectionActive,
          selectedPosition: selected ?? null,
          validMoves: validMoves ?? undefined,
          mustMoveFrom,
        });
        triggerInvalidMove(pos, reason);
      }
    },
    [
      gameState,
      validMoves,
      selected,
      moving,
      ringToLeave,
      mustMoveFrom,
      setSelected,
      setValidTargets,
      submitMove,
      submitMoveById,
      isPlayer,
      isConnectionActive,
      isMyTurn,
      triggerInvalidMove,
      chooseRecovery,
      eliminationMoves,
      territoryMoves,
      submitTerritory,
      movementOwner,
      submitWithLanding,
      pendingChoice,
      onRespondToChoice,
      pendingRingPlacement,
      choosePlacementCount,
      setPendingRingPlacement,
    ]
  );

  // Handle double-click: confirm pending placement with accumulated count, or place 2 rings on empty cells
  const handleCellDoubleClick = useCallback(
    (pos: Position, board: BoardState) => {
      if (!gameState) return;
      if (!isPlayer || !isConnectionActive) {
        toast.error('Cannot modify placements while disconnected or spectating', {
          id: 'interaction-locked',
        });
        return;
      }
      if (!movementOwner || gameState.currentPhase !== 'ring_placement') {
        return;
      }

      const posKey = positionToString(pos);

      if (openPendingPlacement.current !== pendingRingPlacement) return;
      if (pendingRingPlacement && positionsEqual(pendingRingPlacement.position, pos)) {
        confirmPendingRingPlacement();
        return;
      }

      // No pending placement - use default double-click behavior (place 2 rings on empty cell)
      if (!Array.isArray(validMoves) || validMoves.length === 0) {
        return;
      }

      const hasStack = !!board.stacks.get(posKey);

      const placeMovesAtPos = placementsAt(
        validMoves,
        pos,
        gameState.currentPlayer,
        gameState.boardType
      );
      if (placeMovesAtPos.length === 0) {
        return;
      }

      // Prefer two rings only if that placement is actually playable.
      const chosen = placeMovesAtPos.find((m) => m.placementCount === 2) ?? placeMovesAtPos[0];
      const placementCount = chosen.placementCount ?? 1;

      openPendingPlacement.current = null;
      submitMove({
        type: 'place_ring',
        to: chosen.to,
        placementCount,
        placedOnStack: chosen.placedOnStack ?? hasStack,
      } as PartialMove);

      setPendingRingPlacement(null);
      setSelected(undefined);
      setValidTargets([]);
    },
    [
      gameState,
      validMoves,
      movementOwner,
      isPlayer,
      isConnectionActive,
      submitMove,
      setSelected,
      setValidTargets,
      confirmPendingRingPlacement,
      pendingRingPlacement,
      setPendingRingPlacement,
    ]
  );

  // Handle context-menu for ring placement count selection
  const handleCellContextMenu = useCallback(
    (pos: Position, board: BoardState) => {
      if (!gameState) return;
      if (!isPlayer || !isConnectionActive) {
        toast.error('Cannot modify placements while disconnected or spectating', {
          id: 'interaction-locked',
        });
        return;
      }
      // Holding down on the chosen stack changes what it leaves, also while a press would add a ring.
      if (ringToLeave.canChoose && moving && onlineCellMatch(gameState.boardType)(moving, pos)) {
        ringToLeave.next();
        return;
      }
      if (!movementOwner || gameState.currentPhase !== 'ring_placement') {
        return;
      }

      if (!Array.isArray(validMoves) || validMoves.length === 0) {
        return;
      }

      const key = positionToString(pos);
      const hasStack = !!board.stacks.get(key);

      const placeMovesAtPos = placementsAt(
        validMoves,
        pos,
        gameState.currentPlayer,
        gameState.boardType
      );
      if (placeMovesAtPos.length === 0) {
        return;
      }

      const counts = placeMovesAtPos.map((m) => m.placementCount ?? 1);
      const maxCount = Math.max(...counts);

      if (counts.length === 1) {
        const chosen =
          placeMovesAtPos.find((m) => (m.placementCount ?? 1) === 1) || placeMovesAtPos[0];
        if (!chosen) return;

        openPendingPlacement.current = null;
        setPendingRingPlacement(null);
        submitMove({
          type: 'place_ring',
          to: chosen.to,
          placementCount: chosen.placementCount,
          placedOnStack: chosen.placedOnStack,
        } as PartialMove);

        setSelected(undefined);
        setValidTargets([]);
        return;
      }

      setRingPlacementCountPrompt({
        gameId: gameState.id,
        playerNumber: gameState.currentPlayer,
        historyLength: gameState.moveHistory.length,
        maxCount,
        hasStack,
        placeMovesAtPos,
      });
    },
    [
      gameState,
      validMoves,
      movementOwner,
      isPlayer,
      isConnectionActive,
      ringToLeave,
      moving,
      submitMove,
      setSelected,
      setValidTargets,
    ]
  );

  // Handle confirming ring placement count from dialog
  const handleConfirmRingPlacementCount = useCallback(
    (count: number) => {
      const prompt = ringPlacementCountPrompt;
      if (!prompt || openCountPrompt.current !== prompt) return;
      openCountPrompt.current = null;

      const chosen = prompt.placeMovesAtPos.find((m) => (m.placementCount ?? 1) === count);
      if (!chosen) {
        setRingPlacementCountPrompt(null);
        return;
      }

      openPendingPlacement.current = null;
      setPendingRingPlacement(null);
      submitMove({
        type: 'place_ring',
        to: chosen.to,
        placementCount: chosen.placementCount,
        placedOnStack: chosen.placedOnStack,
      } as PartialMove);

      setSelected(undefined);
      setValidTargets([]);
      setRingPlacementCountPrompt(null);
    },
    [ringPlacementCountPrompt, submitMove, setSelected, setValidTargets]
  );

  return {
    placementTouchKey,
    eliminationMoves,
    territoryMoves,
    ringToLeave,
    ringPlacementCountPrompt,
    territoryRegionPrompt,
    pendingRingPlacement,
    handleCellClick,
    handleCellDoubleClick,
    handleCellContextMenu,
    handleConfirmRingPlacementCount,
    closeRingPlacementPrompt,
    handleConfirmTerritoryRegion,
    closeTerritoryRegionPrompt,
    confirmPendingRingPlacement,
    clearPendingRingPlacement,
    choosePlacementCount,
  };
}

export default useBackendBoardHandlers;
