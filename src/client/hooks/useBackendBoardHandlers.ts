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
import type {
  Position,
  GameState,
  Move,
  BoardState,
  PlayerChoice,
  BoardType,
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
  type InvalidMoveReason,
} from './useInvalidMoveFeedback';
import type { TerritoryRegionOption } from '../components/TerritoryRegionChoiceDialog';
import { usePendingMovement } from './usePendingMovement';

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
  /** Current ring placement count prompt state */
  ringPlacementCountPrompt: RingPlacementPrompt | null;
  /** Current territory region prompt state (for disambiguation) */
  territoryRegionPrompt: TerritoryRegionPromptState | null;
  /** Pending ring placement for click-to-increment feature */
  pendingRingPlacement: PendingRingPlacement | null;
  /** Handle cell click */
  handleCellClick: (pos: Position, board: BoardState) => void;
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
    validMoves,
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
    requestRecoveryChoice,
    pendingChoice,
    onRespondToChoice,
  } = deps;

  // Ring placement count prompt state
  const [ringPlacementCountPrompt, setRingPlacementCountPrompt] =
    useState<RingPlacementPrompt | null>(null);

  // Territory region prompt state (for disambiguation when multiple regions overlap)
  const [territoryRegionPrompt, setTerritoryRegionPrompt] = useState<
    (TerritoryRegionPromptState & { choice: PlayerChoice }) | null
  >(null);
  const openRegionPrompt = useRef(territoryRegionPrompt);
  useLayoutEffect(() => {
    // Reissued choices can reuse an ID. Only the exact choice that supplied
    // these options may receive the answer.
    if (
      territoryRegionPrompt &&
      (territoryRegionPrompt.choice !== pendingChoice ||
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
  const isMountedRef = useRef(true);
  const recoveryRequestIdRef = useRef(0);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      recoveryRequestIdRef.current += 1;
    };
  }, []);

  // Pending movement handler for skip_placement + movement shortcut
  // When user clicks a valid landing during placement phase, we submit skip_placement
  // and store the intended movement here. After phase changes to movement, the hook auto-submits.
  const movementOwner = useMemo(() => {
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
      playerNumber: gameState.currentPlayer,
      movementIndex: gameState.moveHistory.length + (placing ? 1 : 0),
    };
  }, [gameState, isPlayer, isMyTurn, isConnectionActive]);
  const openCountPrompt = useRef(ringPlacementCountPrompt);
  useLayoutEffect(() => {
    const prompt = ringPlacementCountPrompt;
    if (!prompt) return;
    // A refresh can replace move IDs without changing the choices offered.
    // Keep the dialog only while each displayed placement is still legal.
    if (
      !movementOwner ||
      gameState?.currentPhase !== 'ring_placement' ||
      gameState.id !== prompt.gameId ||
      gameState.currentPlayer !== prompt.playerNumber ||
      gameState.moveHistory.length !== prompt.historyLength ||
      !prompt.placeMovesAtPos.every((option) =>
        validMoves?.some(
          (move) =>
            move.type === 'place_ring' &&
            move.player === prompt.playerNumber &&
            positionsEqual(move.to, option.to) &&
            (move.placementCount ?? 1) === (option.placementCount ?? 1) &&
            !!move.placedOnStack === !!option.placedOnStack
        )
      )
    ) {
      setRingPlacementCountPrompt(null);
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
    (move: PartialMove, placement: Move, from: Position, to: Position) => {
      if (!movementOwner) return;
      const landing = { owner: movementOwner, placement, from, to, timestamp: Date.now() };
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
  const liveTurnRef = useRef({
    gameId: gameState?.id,
    currentPlayer: gameState?.currentPlayer,
    currentPhase: gameState?.currentPhase,
    historyLength: gameState?.moveHistory.length ?? 0,
    gameStatus: gameState?.gameStatus,
    isPlayer,
    isMyTurn,
    isConnectionActive,
  });
  useLayoutEffect(() => {
    pendingChoiceRef.current = pendingChoice;
    onRespondToChoiceRef.current = onRespondToChoice;
  }, [pendingChoice, onRespondToChoice]);

  useLayoutEffect(() => {
    const prev = liveTurnRef.current;
    const next = {
      gameId: gameState?.id,
      currentPlayer: gameState?.currentPlayer,
      currentPhase: gameState?.currentPhase,
      historyLength: gameState?.moveHistory.length ?? 0,
      gameStatus: gameState?.gameStatus,
      isPlayer,
      isMyTurn,
      isConnectionActive,
    };
    if (
      prev.gameId !== next.gameId ||
      prev.currentPlayer !== next.currentPlayer ||
      prev.currentPhase !== next.currentPhase ||
      prev.historyLength !== next.historyLength ||
      prev.gameStatus !== next.gameStatus ||
      prev.isPlayer !== next.isPlayer ||
      prev.isMyTurn !== next.isMyTurn ||
      prev.isConnectionActive !== next.isConnectionActive
    ) {
      recoveryRequestIdRef.current += 1;
    }
    liveTurnRef.current = next;
  }, [
    gameState?.id,
    gameState?.currentPlayer,
    gameState?.currentPhase,
    gameState?.moveHistory.length,
    gameState?.gameStatus,
    isPlayer,
    isMyTurn,
    isConnectionActive,
  ]);

  // A reload or another tab can return directly to placement on a later
  // turn. Never apply a preview built from a different set of choices.
  useLayoutEffect(() => {
    if (!pendingRingPlacement) {
      openPendingPlacement.current = null;
      return;
    }
    if (
      !isPlayer ||
      !isConnectionActive ||
      !isMyTurn ||
      !gameState ||
      gameState.gameStatus !== 'active' ||
      gameState.currentPhase !== 'ring_placement' ||
      gameState.id !== pendingRingPlacement.gameId ||
      gameState.currentPlayer !== pendingRingPlacement.playerNumber ||
      gameState.moveHistory.length !== pendingRingPlacement.historyLength
    ) {
      openPendingPlacement.current = null;
      setPendingRingPlacement(null);
      setSelected(undefined);
      return;
    }
    openPendingPlacement.current = pendingRingPlacement;
    return () => {
      openPendingPlacement.current = null;
    };
  }, [gameState, isPlayer, isConnectionActive, isMyTurn, pendingRingPlacement, setSelected]);

  // Effect to auto-select capture source when entering capture or chain_capture phase
  // Mirrors sandbox's direct landing click pattern - user only needs to click the target
  useEffect(() => {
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
        const from = captureMoves[0].from as Position;

        // RR-FIX-2026-01-15: Filter to only moves from the expected position.
        // During chain_capture, all moves MUST come from the chain capture position.
        // Use positionsEqual so 2D and 3D hex coordinates match consistently.
        const movesFromPosition = captureMoves.filter(
          (m) => m.from && positionsEqual(m.from, from)
        );

        // Deduplicate landing positions
        const landings: Position[] = [];
        for (const m of movesFromPosition) {
          if (m.to && !landings.some((existing) => positionsEqual(existing, m.to))) {
            landings.push(m.to);
          }
        }
        setSelected(from);
        setValidTargets(landings);
      }
    }
  }, [
    gameState?.currentPhase,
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
    if (gameState?.currentPhase !== 'ring_placement') {
      setValidTargets([]);
      return;
    }
    const dedupedTargets: Position[] = [];
    for (const move of validMoves ?? []) {
      if (
        move.type === 'place_ring' &&
        move.to &&
        !dedupedTargets.some((existing) => positionsEqual(existing, move.to))
      ) {
        dedupedTargets.push(move.to);
      }
    }
    setValidTargets(dedupedTargets);
  }, [gameState?.currentPhase, setSelected, setValidTargets, validMoves]);

  // Change how many rings the pending placement holds. A taller stack has to
  // travel further, so the landings change with it.
  const choosePlacementCount = useCallback(
    (count: number) => {
      if (
        !gameState ||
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

  // Handle confirming territory region selection from dialog
  const handleConfirmTerritoryRegion = useCallback(
    (selectedOption: TerritoryRegionOption) => {
      if (!territoryRegionPrompt || openRegionPrompt.current !== territoryRegionPrompt) return;
      const { choice, options } = territoryRegionPrompt;
      closeTerritoryRegionPrompt();
      if (choice.type === 'region_order' && options.includes(selectedOption)) {
        onRespondToChoiceRef.current?.(choice, selectedOption);
      }
    },
    [territoryRegionPrompt, closeTerritoryRegionPrompt]
  );

  // Handle cell click
  const handleCellClick = useCallback(
    (pos: Position, board: BoardState) => {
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
      if (currentPendingChoice && currentRespondToChoice) {
        // Handle region_order choice (territory region selection)
        if (currentPendingChoice.type === 'region_order') {
          const options = (currentPendingChoice.options ?? []) as TerritoryRegionOption[];
          if (options.length === 0) {
            // No options - let other handlers try
          } else {
            // Find which options contain the clicked position using spaces
            const optionsWithSpaces = options.filter(
              (opt): opt is TerritoryRegionOption & { spaces: Position[] } =>
                opt.spaces != null && opt.spaces.length > 0
            );
            if (optionsWithSpaces.length > 0) {
              const matchingBySpaces = optionsWithSpaces.filter((opt) =>
                opt.spaces.some((space) => positionsEqual(space, pos))
              );

              if (matchingBySpaces.length === 1) {
                // Single match - respond directly
                currentRespondToChoice(currentPendingChoice, matchingBySpaces[0]);
                return;
              } else if (matchingBySpaces.length > 1) {
                // Multiple regions overlap - show disambiguation dialog
                setTerritoryRegionPrompt({
                  choice: currentPendingChoice,
                  options: matchingBySpaces,
                  clickedPosition: pos,
                });
                return;
              }
            }

            // 2nd tier fallback: Look up from territories map (may have stale regionIds)
            // This mirrors the sandbox's more robust territory matching pattern
            const territories = board.territories;
            if (territories && territories.size > 0) {
              // Identify which territory region(s) contain the clicked cell
              const clickedRegionIds: string[] = [];
              territories.forEach((territory, regionId) => {
                const spaces = territory.spaces ?? [];
                if (spaces.some((space) => positionsEqual(space, pos))) {
                  clickedRegionIds.push(regionId);
                }
              });

              // Find all options whose regions contain the clicked cell
              const matchingByRegion = options.filter((opt) =>
                clickedRegionIds.includes(opt.regionId)
              );

              if (matchingByRegion.length === 1) {
                currentRespondToChoice(currentPendingChoice, matchingByRegion[0]);
                return;
              } else if (matchingByRegion.length > 1) {
                // Multiple regions overlap at this cell - show disambiguation dialog
                setTerritoryRegionPrompt({
                  choice: currentPendingChoice,
                  options: matchingByRegion,
                  clickedPosition: pos,
                });
                return;
              }

              // 3rd tier: Representative position heuristic from territories
              let matchedOption: TerritoryRegionOption | undefined;
              territories.forEach((territory, regionId) => {
                if (matchedOption) return;
                const spaces = territory.spaces ?? [];
                const containsClick = spaces.some((space) => positionsEqual(space, pos));
                if (!containsClick) return;

                const hasRepresentative = spaces.some((space) =>
                  options.some((opt) => positionsEqual(opt.representativePosition, space))
                );
                if (hasRepresentative) {
                  matchedOption = options.find((opt) =>
                    spaces.some((space) => positionsEqual(space, opt.representativePosition))
                  );
                } else {
                  matchedOption = options.find((opt) => opt.regionId === regionId);
                }
              });

              if (matchedOption) {
                currentRespondToChoice(currentPendingChoice, matchedOption);
                return;
              }
            }

            // Final fallback: check direct representative position match
            const matchingByRepresentative = options.find((opt) =>
              positionsEqual(opt.representativePosition, pos)
            );
            if (matchingByRepresentative) {
              currentRespondToChoice(currentPendingChoice, matchingByRepresentative);
              return;
            }

            // Click was not on any region - don't block other handlers
          }
        }

        // Handle ring_elimination choice
        if (currentPendingChoice.type === 'ring_elimination') {
          const options = currentPendingChoice.options ?? [];
          const matching = options.find(
            (opt) => opt.stackPosition && positionsEqual(opt.stackPosition, pos)
          );
          if (matching) {
            currentRespondToChoice(currentPendingChoice, matching);
            return;
          }
          // If valid options exist, block fall-through (must click a valid target)
          if (options.length > 0) {
            return;
          }
        }

        // Handle line_reward_option choice with segments
        if (
          currentPendingChoice.type === 'line_reward_option' &&
          currentPendingChoice.segments &&
          currentPendingChoice.segments.length > 0
        ) {
          const segments = currentPendingChoice.segments;
          const clickedSegment = segments.find((segment) =>
            segment.positions.some((p) => positionsEqual(p, pos))
          );
          if (clickedSegment) {
            // When using segments, optionId is a move ID that maps to one of the canonical options
            currentRespondToChoice(
              currentPendingChoice,
              clickedSegment.optionId as
                'option_1_collapse_all_and_eliminate' | 'option_2_min_collapse_no_elimination'
            );
            return;
          }
          // Click was not on a highlighted segment - don't block other handlers
        }
      }

      // Ring placement phase: attempt canonical 1-ring placement on empties
      if (gameState.currentPhase === 'ring_placement') {
        if (!Array.isArray(validMoves) || validMoves.length === 0) {
          return;
        }

        const hasStack = !!board.stacks.get(posKey);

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

            if (placementSkipMove && isValidLanding && movementOwner) {
              submitWithLanding(
                { type: placementSkipMove.type, to: { x: 0, y: 0 } } as PartialMove,
                placementSkipMove,
                selected,
                pos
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

        const placeMovesAtPos = validMoves.filter(
          (m) => m.type === 'place_ring' && positionsEqual(m.to, pos)
        );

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

          if (pendingPlaceMove) {
            // After placement, we'd need to move from pendingRingPlacement.position
            // Check if clicked position is a valid landing (movement or capture)
            const validLandings = computeValidLandingsWithCaptures(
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
                pos
              );
              setPendingRingPlacement(null);
              setSelected(undefined);
              setValidTargets([]);
              return;
            }
          }

          // An empty legal cell starts a new choice below.
          if (hasStack || !placeMovesAtPos.length) {
            const reason = analyzeInvalid(gameState, pos, {
              isPlayer,
              isMyTurn,
              isConnected: isConnectionActive,
              selectedPosition: pendingRingPlacement.position,
              validMoves: validMoves ?? undefined,
              mustMoveFrom,
            });
            triggerInvalidMove(pos, reason);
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

        // Case 4: Clicking on existing stack
        // - First click on own stack: SELECT it (show valid landings for movement)
        // - Second click on same selected stack: PLACE ring (if rings in hand)
        // - Click on opponent stack: PLACE ring immediately (take control)
        const clickedStack = board.stacks.get(posKey);
        const isOwnStack =
          clickedStack && clickedStack.controllingPlayer === gameState.currentPlayer;

        if (isOwnStack) {
          const isAlreadySelected = selected && positionsEqual(selected, pos);

          if (!isAlreadySelected) {
            // First click on own stack: SELECT it and show valid landings for movement
            setSelected(pos);
            const landings = computeValidLandingsForExistingStack(
              board,
              pos,
              gameState.currentPlayer
            );
            setValidTargets(landings);
            setPendingRingPlacement(null);
            return;
          }

          // Second click on same stack (already selected): attempt placement if possible
          const stackPlaceMoves = validMoves.filter(
            (m) => m.type === 'place_ring' && positionsEqual(m.to, pos)
          );
          if (stackPlaceMoves.length > 0) {
            const chosen =
              stackPlaceMoves.find((m) => (m.placementCount ?? 1) === 1) || stackPlaceMoves[0];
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

          // No placement possible (0 rings in hand) - keep selected
          return;
        }

        // Opponent stack: place ring immediately (taking control)
        const stackPlaceMoves = validMoves.filter(
          (m) => m.type === 'place_ring' && positionsEqual(m.to, pos)
        );
        if (stackPlaceMoves.length > 0) {
          const chosen =
            stackPlaceMoves.find((m) => (m.placementCount ?? 1) === 1) || stackPlaceMoves[0];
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

        // No placement moves available - select for potential skip_placement + move
        setSelected(pos);
        const landings = computeValidLandingsForExistingStack(board, pos, gameState.currentPlayer);
        setValidTargets(landings);
        setPendingRingPlacement(null);
        return;
      }

      // Chain capture phase: clicking valid landing positions continues the chain
      if (gameState.currentPhase === 'chain_capture') {
        if (!Array.isArray(validMoves) || validMoves.length === 0) {
          return;
        }

        // Look for continue_capture_segment or overtaking_capture moves to this position
        const chainMoves = validMoves.filter(
          (m) =>
            (m.type === 'continue_capture_segment' || m.type === 'overtaking_capture') &&
            m.to &&
            positionsEqual(m.to, pos)
        );

        if (chainMoves.length > 0) {
          const preferredOrigin = selected ?? mustMoveFrom;
          const chainMove =
            (preferredOrigin
              ? chainMoves.find((m) => m.from && positionsEqual(m.from, preferredOrigin))
              : undefined) ?? chainMoves[0];
          // Include captureTarget for capture moves
          const captureTarget = extractCaptureTarget(chainMove);
          submitMove({
            type: chainMove.type,
            from: chainMove.from,
            to: chainMove.to,
            captureTarget,
          } as PartialMove);
          // Don't clear selection - let the auto-selection effect handle the next capture
          return;
        }

        // Also check for skip_capture move if clicking outside valid targets
        const skipMove = validMoves.find((m) => m.type === 'skip_capture');
        if (skipMove) {
          // Let user click elsewhere to potentially skip (or just don't submit)
          // For now, show feedback that this isn't a valid chain capture target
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
          (m) => m.type === 'overtaking_capture' && m.to && positionsEqual(m.to, pos)
        );

        if (captureMoves.length > 0) {
          const preferredOrigin = selected ?? mustMoveFrom;
          const captureMove =
            (preferredOrigin
              ? captureMoves.find((m) => m.from && positionsEqual(m.from, preferredOrigin))
              : undefined) ?? captureMoves[0];
          const captureTarget = extractCaptureTarget(captureMove);
          submitMove({
            type: captureMove.type,
            from: captureMove.from,
            to: captureMove.to,
            captureTarget,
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

      // Territory choices are already canonical moves supplied by the backend.
      // Match the clicked cell against the move's region payload and submit that
      // exact move rather than re-deriving any territory rules in the adapter.
      if (gameState.currentPhase === 'territory_processing') {
        const territoryMoves = Array.isArray(validMoves)
          ? validMoves.filter((m) => m.type === 'choose_territory_option')
          : [];
        const territoryMove = territoryMoves.find((move) => {
          const regionSpaces = move.disconnectedRegions?.[0]?.spaces ?? [];
          return (
            regionSpaces.some((space) => positionsEqual(space, pos)) ||
            (move.to != null && positionsEqual(move.to, pos))
          );
        });

        if (territoryMove) {
          submitMoveById(territoryMove.id);
          setSelected(undefined);
          setValidTargets([]);
          return;
        }

        // While a region decision is pending, clicks outside its canonical
        // region are invalid and must not fall through to elimination handling.
        if (territoryMoves.length > 0) {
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
      }

      // Elimination phases: clicking valid elimination targets submits the elimination
      if (
        gameState.currentPhase === 'forced_elimination' ||
        gameState.currentPhase === 'line_processing' ||
        gameState.currentPhase === 'territory_processing'
      ) {
        if (!Array.isArray(validMoves) || validMoves.length === 0) {
          return;
        }

        // Check for eliminate_rings_from_stack moves targeting this position
        const elimMoves = validMoves.filter(
          (m) => m.type === 'eliminate_rings_from_stack' && m.to && positionsEqual(m.to, pos)
        );

        if (elimMoves.length > 0) {
          const elimMove = elimMoves[0];
          submitMoveById(elimMove.id);
          setSelected(undefined);
          setValidTargets([]);
          return;
        }

        // If clicking elsewhere during elimination, show feedback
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
          positionsEqual(m.from, pos) &&
          (board.stacks.has(posKey) || m.type === 'recovery_slide')
      );
      const selectSource = () => {
        setSelected(pos);
        setValidTargets([...new Map(fromHere.map((m) => [positionToString(m.to), m.to])).values()]);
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
      if (positionsEqual(selected, pos)) {
        if (mustMoveFrom && positionsEqual(mustMoveFrom, pos)) return;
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
            positionsEqual(m.from, selected) &&
            m.to &&
            positionsEqual(m.to, pos)
        );

        if (recoveryMoves.length > 0) {
          const submit = (move: Move | null) => {
            if (!move) return;
            submitMove(move);
            setSelected(undefined);
            setValidTargets([]);
          };
          if (recoveryMoves.length === 1) {
            submit(recoveryMoves[0]);
          } else if (requestRecoveryChoice) {
            const reqId = ++recoveryRequestIdRef.current;
            const snap = { ...liveTurnRef.current };
            void Promise.resolve(requestRecoveryChoice(recoveryMoves))
              .then((move) => {
                if (!isMountedRef.current || recoveryRequestIdRef.current !== reqId) {
                  return;
                }
                const cur = liveTurnRef.current;
                if (
                  !cur.isPlayer ||
                  !cur.isMyTurn ||
                  !cur.isConnectionActive ||
                  cur.gameStatus !== 'active' ||
                  cur.gameId !== snap.gameId ||
                  cur.currentPlayer !== snap.currentPlayer ||
                  cur.currentPhase !== snap.currentPhase ||
                  cur.historyLength !== snap.historyLength
                ) {
                  return;
                }
                submit(move);
              })
              .catch(() => {
                // Swallow rejected recovery modal promises to avoid unhandled rejections
              });
          }
          return;
        }
      }

      // If highlighted and a matching move exists, submit.
      if (Array.isArray(validMoves) && validMoves.length > 0) {
        const matching = validMoves.find(
          (m) => m.from && positionsEqual(m.from, selected) && positionsEqual(m.to, pos)
        );

        if (matching) {
          // Include captureTarget for capture moves
          const captureTarget = extractCaptureTarget(matching);
          submitMove({
            type: matching.type,
            from: matching.from,
            to: matching.to,
            captureTarget,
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
      mustMoveFrom,
      setSelected,
      setValidTargets,
      submitMove,
      submitMoveById,
      isPlayer,
      isConnectionActive,
      isMyTurn,
      triggerInvalidMove,
      requestRecoveryChoice,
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

      // If there's a pending placement at this position, confirm it with accumulated count
      if (
        pendingRingPlacement &&
        openPendingPlacement.current === pendingRingPlacement &&
        positionsEqual(pendingRingPlacement.position, pos)
      ) {
        const chosen =
          pendingRingPlacement.placeMovesAtPos.find(
            (m) => (m.placementCount ?? 1) === pendingRingPlacement.currentCount
          ) ?? pendingRingPlacement.placeMovesAtPos[0];
        if (chosen) {
          openPendingPlacement.current = null;
          submitMove({
            type: 'place_ring',
            to: chosen.to,
            placementCount: pendingRingPlacement.currentCount,
            placedOnStack: chosen.placedOnStack,
          } as PartialMove);
          setPendingRingPlacement(null);
          setSelected(undefined);
          setValidTargets([]);
        }
        return;
      }

      // No pending placement - use default double-click behavior (place 2 rings on empty cell)
      if (!Array.isArray(validMoves) || validMoves.length === 0) {
        return;
      }

      const hasStack = !!board.stacks.get(posKey);

      const placeMovesAtPos = validMoves.filter(
        (m) =>
          m.type === 'place_ring' &&
          m.player === gameState.currentPlayer &&
          positionsEqual(m.to, pos)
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
      if (!movementOwner || gameState.currentPhase !== 'ring_placement') {
        return;
      }

      if (!Array.isArray(validMoves) || validMoves.length === 0) {
        return;
      }

      const key = positionToString(pos);
      const hasStack = !!board.stacks.get(key);

      const placeMovesAtPos = validMoves.filter(
        (m) =>
          m.type === 'place_ring' &&
          m.player === gameState.currentPlayer &&
          positionsEqual(m.to, pos)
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
