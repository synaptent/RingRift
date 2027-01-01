/**
 * @fileoverview useSandboxMoveHandlers Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** over the sandbox engine.
 * It handles UI for movement and capture clicks, not rules logic.
 *
 * Canonical SSoT:
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 * - Movement: `src/shared/engine/aggregates/Movement.ts`
 * - Capture: `src/shared/engine/aggregates/Capture.ts`
 *
 * This adapter:
 * - Ring placement phase clicks
 * - Movement/capture phase selection and execution
 * - Chain capture continuation
 * - Recovery slide handling
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useCallback, useLayoutEffect, useMemo, useRef } from 'react';
import type { Position } from '../../shared/types/game';
import { positionToString, positionsEqual } from '../../shared/types/game';
import type { InvalidMoveReason, AnalyzeInvalidMoveOptions } from './useInvalidMoveFeedback';
import type { GameState, Move } from '../../shared/types/game';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { goesBy, type MoveChoice } from '../sandbox/joinedEdgeWays';
import type { Leaving } from './useRingToLeave';

export interface UseSandboxMoveHandlersOptions {
  sandboxEngine: ClientSandboxEngine | null;
  selected: Position | undefined;
  setSelected: (pos: Position | undefined) => void;
  validTargets: Position[];
  setValidTargets: (cells: Position[]) => void;
  bumpSandboxTurn: () => void;
  setSandboxStateVersion: (fn: (v: number) => number) => void;
  maybeRunSandboxAiIfNeeded: () => void;
  /** Asks which of several moves to the same space is meant: a payment or a way to go. */
  requestRecoveryChoice: (moves: Move[]) => Promise<Move | null>;
  analyzeInvalidMove: (
    state: GameState,
    pos: Position,
    opts: AnalyzeInvalidMoveOptions
  ) => InvalidMoveReason;
  triggerInvalidMove: (pos: Position, reason: InvalidMoveReason) => void;
}

export interface UseSandboxMoveHandlersReturn {
  handleRingPlacementClick: (pos: Position, leaving?: Leaving) => void;
  handleChainCaptureClick: (pos: Position, leaving?: Leaving) => void;
  handleFirstClick: (pos: Position, leaving?: Leaving) => void;
  handleTargetClick: (pos: Position, leaving?: Leaving) => void;
}

const click = (engine: ClientSandboxEngine, pos: Position, way: MoveChoice | undefined) =>
  way ? engine.handleHumanCellClick(pos, way) : engine.handleHumanCellClick(pos);

export function useSandboxMoveHandlers({
  sandboxEngine,
  selected,
  setSelected,
  validTargets,
  setValidTargets,
  bumpSandboxTurn,
  setSandboxStateVersion,
  maybeRunSandboxAiIfNeeded,
  requestRecoveryChoice,
  analyzeInvalidMove,
  triggerInvalidMove,
}: UseSandboxMoveHandlersOptions): UseSandboxMoveHandlersReturn {
  // A choice can outlive the page that requested it. Only the current page
  // may publish the result or start an AI turn, even if it reuses this engine.
  const owner = useMemo(() => ({ engine: sandboxEngine }), [sandboxEngine]);
  const activeOwner = useRef<typeof owner | null>(null);
  useLayoutEffect(() => {
    activeOwner.current = owner;
    return () => {
      activeOwner.current = null;
    };
  }, [owner]);

  const handleRingPlacementClick = useCallback(
    (pos: Position, way?: MoveChoice) => {
      const engine = owner.engine;
      if (!engine || activeOwner.current !== owner) return;

      const stateBefore = engine.getGameState();
      const board = stateBefore.board;

      // After a placement this turn the sandbox stays in ring_placement so a
      // second click can add a ring; a click on a landing cell then moves the
      // placed stack. The engine records that as place_ring + move_stack.
      // skip_placement is not legal once the ring is placed, so the shortcut
      // below must not run here.
      const lastMove = stateBefore.moveHistory[stateBefore.moveHistory.length - 1];
      const placedThisTurn =
        lastMove?.type === 'place_ring' && lastMove.player === stateBefore.currentPlayer;
      if (placedThisTurn && selected && !positionsEqual(selected, pos)) {
        const landing = engine.getValidLandingPositionsForCurrentPlayer(selected);
        if (landing.some((t: Position) => positionsEqual(t, pos))) {
          void (async () => {
            await click(engine, pos, way);
            if (activeOwner.current !== owner) return;
            setSelected(undefined);
            setValidTargets([]);
            bumpSandboxTurn();
            setSandboxStateVersion((v) => v + 1);
            maybeRunSandboxAiIfNeeded();
          })();
          return;
        }
      }

      // Check for skip_placement + movement shortcut (no placement this turn)
      if (selected && !placedThisTurn) {
        const selectedKey = positionToString(selected);
        const selectedStack = board.stacks.get(selectedKey);

        if (selectedStack && selectedStack.controllingPlayer === stateBefore.currentPlayer) {
          const landingPositions = engine.getValidLandingPositionsForCurrentPlayer(selected);
          const isValidLanding = landingPositions.some((t: Position) => positionsEqual(t, pos));

          if (isValidLanding && !positionsEqual(selected, pos)) {
            void (async () => {
              const skipMove = {
                id: `skip-placement-${Date.now()}`,
                type: 'skip_placement' as const,
                player: stateBefore.currentPlayer,
                to: { x: 0, y: 0 },
                timestamp: new Date(),
                thinkTime: 0,
                moveNumber:
                  Math.max(stateBefore.history.length, stateBefore.moveHistory.length) + 1,
              };
              await engine.applyCanonicalMove(skipMove);
              if (activeOwner.current !== owner) return;

              const afterSkip = engine.getGameState();
              if (afterSkip.gameStatus !== 'active') {
                setSelected(undefined);
                setValidTargets([]);
                bumpSandboxTurn();
                setSandboxStateVersion((v) => v + 1);
                return;
              }

              const validMoves = engine.getValidMoves(afterSkip.currentPlayer);
              const moveFromSelected = validMoves.find(
                (m: Move) =>
                  m.from &&
                  positionsEqual(m.from, selected) &&
                  m.to &&
                  positionsEqual(m.to, pos) &&
                  goesBy(m, way, afterSkip.rulesOptions)
              );
              if (moveFromSelected) await engine.applyCanonicalMove(moveFromSelected);
              if (activeOwner.current !== owner) return;

              setSelected(undefined);
              setValidTargets([]);
              bumpSandboxTurn();
              setSandboxStateVersion((v) => v + 1);
              maybeRunSandboxAiIfNeeded();
            })();
            return;
          }
        }
      }

      // Preserve stack selection and movement shortcuts. Reject a dead
      // placement before entering the asynchronous click handler.
      if (
        !board.stacks.has(positionToString(pos)) &&
        stateBefore.players.some(
          (p) => p.playerNumber === stateBefore.currentPlayer && p.ringsInHand > 0
        ) &&
        engine.getLegalPlacementCounts(pos).length === 0
      ) {
        triggerInvalidMove(
          pos,
          analyzeInvalidMove(stateBefore, pos, {
            isPlayer: true,
            isMyTurn: true,
            isConnected: true,
            selectedPosition: selected ?? null,
            validMoves: engine.getValidMoves(stateBefore.currentPlayer),
          })
        );
        return;
      }

      // Standard ring placement click
      void (async () => {
        await click(engine, pos, way);
        if (activeOwner.current !== owner) return;
        setSelected(pos);
        const targets = engine.getValidLandingPositionsForCurrentPlayer(pos);
        setValidTargets(targets);
        bumpSandboxTurn();
        setSandboxStateVersion((v) => v + 1);
        maybeRunSandboxAiIfNeeded();
      })();
    },
    [
      owner,
      selected,
      setSelected,
      setValidTargets,
      bumpSandboxTurn,
      setSandboxStateVersion,
      maybeRunSandboxAiIfNeeded,
      triggerInvalidMove,
      analyzeInvalidMove,
    ]
  );

  const handleChainCaptureClick = useCallback(
    (pos: Position, way?: MoveChoice) => {
      const engine = owner.engine;
      if (!engine || activeOwner.current !== owner) return;

      const stateBefore = engine.getGameState();
      const validMoves = engine.getValidMoves(stateBefore.currentPlayer);
      const isTarget = validTargets.some((t) => positionsEqual(t, pos));

      if (!isTarget) {
        const reason = analyzeInvalidMove(stateBefore, pos, {
          isPlayer: true,
          isMyTurn: true,
          isConnected: true,
          selectedPosition: selected ?? null,
          validMoves,
        });
        triggerInvalidMove(pos, reason);
        return;
      }

      setSelected(undefined);
      setValidTargets([]);

      void (async () => {
        await click(engine, pos, way);
        if (activeOwner.current !== owner) return;
        const after = engine.getGameState();
        if (after.gameStatus === 'active' && after.currentPhase === 'chain_capture') {
          const ctx = engine.getChainCaptureContextForCurrentPlayer();
          if (ctx) {
            setSelected(ctx.from);
            setValidTargets(ctx.landings);
          }
        }
        bumpSandboxTurn();
        setSandboxStateVersion((v) => v + 1);
        maybeRunSandboxAiIfNeeded();
      })();
    },
    [
      owner,
      selected,
      validTargets,
      setSelected,
      setValidTargets,
      bumpSandboxTurn,
      setSandboxStateVersion,
      maybeRunSandboxAiIfNeeded,
      analyzeInvalidMove,
      triggerInvalidMove,
    ]
  );

  const handleFirstClick = useCallback(
    (pos: Position, way?: MoveChoice) => {
      const engine = owner.engine;
      if (!engine || activeOwner.current !== owner) return;

      const stateBefore = engine.getGameState();
      const phaseBefore = stateBefore.currentPhase;
      const board = stateBefore.board;
      const validMoves = engine.getValidMoves(stateBefore.currentPlayer);

      if (phaseBefore !== 'movement' && phaseBefore !== 'capture') {
        setSelected(pos);
        const targets = engine.getValidLandingPositionsForCurrentPlayer(pos);
        setValidTargets(targets);
        engine.handleHumanCellClick(pos);
        return;
      }

      // Capture phase: direct landing click
      if (phaseBefore === 'capture') {
        const captureMoves = validMoves.filter((m: Move) => m.type === 'overtaking_capture');
        const isCaptureLanding = captureMoves.some(
          (m: Move) => m.to && positionsEqual(m.to as Position, pos)
        );
        if (isCaptureLanding) {
          setSelected(undefined);
          setValidTargets([]);
          void (async () => {
            await click(engine, pos, way);
            if (activeOwner.current !== owner) return;
            const after = engine.getGameState();
            // DEBUG: Log post-move state for chain capture debugging
            if (after.gameStatus === 'active' && after.currentPhase === 'chain_capture') {
              const ctx = engine.getChainCaptureContextForCurrentPlayer();
              // DEBUG: Log context result
              if (ctx) {
                setSelected(ctx.from);
                setValidTargets(ctx.landings);
              }
            }
            bumpSandboxTurn();
            setSandboxStateVersion((v) => v + 1);
            maybeRunSandboxAiIfNeeded();
          })();
          return;
        }
      }

      const key = positionToString(pos);
      const hasStack = !!board.stacks.get(key);
      const hasMovesFromHere = validMoves.some((m: Move) => m.from && positionsEqual(m.from, pos));
      const hasRecoveryFromHere = validMoves.some(
        (m: Move) => m.type === 'recovery_slide' && m.from && positionsEqual(m.from, pos)
      );

      if ((hasStack && hasMovesFromHere) || hasRecoveryFromHere) {
        setSelected(pos);
        const targets = engine.getValidLandingPositionsForCurrentPlayer(pos);
        setValidTargets(targets);
        engine.handleHumanCellClick(pos);
      } else {
        const reason = analyzeInvalidMove(stateBefore, pos, {
          isPlayer: true,
          isMyTurn: true,
          isConnected: true,
          selectedPosition: null,
          validMoves,
        });
        triggerInvalidMove(pos, reason);
      }
    },
    [
      owner,
      setSelected,
      setValidTargets,
      bumpSandboxTurn,
      setSandboxStateVersion,
      maybeRunSandboxAiIfNeeded,
      analyzeInvalidMove,
      triggerInvalidMove,
    ]
  );

  const handleTargetClick = useCallback(
    (pos: Position, way?: MoveChoice) => {
      const engine = owner.engine;
      if (!engine || !selected || activeOwner.current !== owner) return;

      const sourcePos = selected;
      const validMoves = engine.getValidMoves(engine.getGameState().currentPlayer);

      void (async () => {
        // Check for recovery_slide moves
        const matchingRecoveryMoves = validMoves.filter(
          (m: Move) =>
            m.type === 'recovery_slide' &&
            m.from &&
            positionsEqual(m.from, sourcePos) &&
            m.to &&
            positionsEqual(m.to, pos)
        );

        const slide =
          matchingRecoveryMoves.length > 1
            ? await requestRecoveryChoice(matchingRecoveryMoves)
            : matchingRecoveryMoves[0];
        if (slide === null || activeOwner.current !== owner) return;
        setSelected(undefined);
        setValidTargets([]);
        if (slide) {
          await engine.applyCanonicalMove(slide);
        } else {
          await click(engine, pos, way);
        }
        if (activeOwner.current !== owner) return;

        const after = engine.getGameState();
        if (after.gameStatus === 'active' && after.currentPhase === 'chain_capture') {
          const ctx = engine.getChainCaptureContextForCurrentPlayer();
          if (ctx) {
            setSelected(ctx.from);
            setValidTargets(ctx.landings);
          }
        }

        bumpSandboxTurn();
        setSandboxStateVersion((v) => v + 1);
        maybeRunSandboxAiIfNeeded();
      })();
    },
    [
      owner,
      selected,
      setSelected,
      setValidTargets,
      bumpSandboxTurn,
      setSandboxStateVersion,
      maybeRunSandboxAiIfNeeded,
      requestRecoveryChoice,
    ]
  );

  /** With joined edges, first asks which way to go when two lead to the space. */
  const askingTheWay = useCallback(
    (play: (pos: Position, way?: MoveChoice) => void) => (pos: Position, leaving?: Leaving) => {
      const engine = owner.engine;
      const ways =
        engine && activeOwner.current === owner && engine.getGameState().board.edges
          ? engine.getWaysTo(selected, pos, leaving?.leaves)
          : [];
      if (ways.length === 0) {
        if (leaving?.leaves) play(pos, leaving);
        else play(pos);
        return;
      }
      void requestRecoveryChoice(ways).then((move) => {
        if (move) play(pos, move.direction && { ...leaving, direction: move.direction });
      });
    },
    [owner, selected, requestRecoveryChoice]
  );

  return useMemo(
    () => ({
      handleRingPlacementClick: askingTheWay(handleRingPlacementClick),
      handleChainCaptureClick: askingTheWay(handleChainCaptureClick),
      handleFirstClick: askingTheWay(handleFirstClick),
      handleTargetClick: askingTheWay(handleTargetClick),
    }),
    [
      askingTheWay,
      handleRingPlacementClick,
      handleChainCaptureClick,
      handleFirstClick,
      handleTargetClick,
    ]
  );
}

export default useSandboxMoveHandlers;
