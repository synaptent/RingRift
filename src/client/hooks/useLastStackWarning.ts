import { useState } from 'react';
import {
  positionToString,
  positionsEqual,
  type GameState,
  type Move,
  type PlayerChoice,
  type Position,
} from '../../shared/types/game';
import { moveCostsLastStack, type LastStackLoss } from '../utils/lastStack';
import { canPickStacks } from './useInvalidMoveFeedback';

interface LastStackWarningOptions {
  state: GameState | null | undefined;
  /** The person at this screen is the one to act. */
  canAct: boolean;
  pendingChoice: PlayerChoice | null;
  from: Position | undefined;
  /** Rings put down at `from` that the game does not hold yet. */
  ringsAdded?: number | undefined;
  landings: readonly Position[];
  validMoves: readonly Move[] | null | undefined;
  /** The rings just put down can still change in number. */
  canChangeRings?: boolean | undefined;
  play: (to: Position) => void;
}

/**
 * Holds back a move that costs the player their last stack until they confirm it.
 *
 * It stays out of the way when every move on offer costs that stack, and when
 * the position changes while the question is open.
 */
export function useLastStackWarning({
  state,
  canAct,
  pendingChoice,
  from,
  ringsAdded = 0,
  landings,
  validMoves,
  canChangeRings = false,
  play,
}: LastStackWarningOptions) {
  const isMoving =
    canAct &&
    state?.gameStatus === 'active' &&
    canPickStacks(state.currentPhase) &&
    (!pendingChoice || pendingChoice.type === 'capture_direction');
  const step =
    state && from
      ? [state.id, state.moveHistory.length, state.currentPhase, positionToString(from), ringsAdded]
          .concat(state.currentPlayer)
          .join('|')
      : null;
  const [asked, setAsked] = useState<{ to: Position; loss: LastStackLoss; step: string } | null>(
    null
  );
  const open = isMoving && asked && asked.step === step ? asked : null;

  /** Something else to do than one of these landings. */
  const hasOtherMoves = () =>
    canChangeRings ||
    !!validMoves?.some((move) => move.type === 'place_ring' || move.type === 'skip_capture');

  const press = (to: Position) => {
    if (open) return;
    if (isMoving && state && from && step && landings.some((l) => positionsEqual(l, to))) {
      const lossOf = (landing: Position) => moveCostsLastStack(state, from, landing, ringsAdded);
      const loss = lossOf(to);
      if (loss && (hasOtherMoves() || landings.some((l) => !lossOf(l)))) {
        setAsked({ to, loss, step });
        return;
      }
    }
    play(to);
  };

  return {
    press,
    loss: open?.loss ?? null,
    cancel: () => setAsked(null),
    confirm: () => {
      setAsked(null);
      if (open) play(open.to);
    },
  };
}
