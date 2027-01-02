import { useLayoutEffect, useRef, useState } from 'react';
import {
  positionToString,
  positionsEqual,
  type GameState,
  type Move,
  type PlayerChoice,
  type Position,
} from '../../shared/types/game';
import type { TerritoryRegionOption } from '../components/TerritoryRegionChoiceDialog';
import { moveCostsLastStack, type LastStackLoss } from '../utils/lastStack';
import { canPickStacks } from './useInvalidMoveFeedback';
import { usePressGuard } from './useRematchPress';
import type { Leaving, RingChoice } from './useRingToLeave';

const playNow = (
  play: LastStackWarningOptions['play'],
  to: Position,
  leaving: Leaving | undefined
) => (leaving ? play(to, leaving) : play(to));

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
  /** What the stack would leave behind (useRingToLeave). */
  ringToLeave?: RingChoice | undefined;
  play: (to: Position, leaving?: Leaving) => void;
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
  ringToLeave,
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
          .concat(state.currentPlayer, pendingChoice?.id ?? '')
          .join('|')
      : null;
  const [asked, setAsked] = useState<{
    to: Position;
    loss: LastStackLoss;
    step: string;
    leaving?: Leaving | undefined;
  } | null>(null);
  const open =
    isMoving && asked && asked.step === step && landings.some((l) => positionsEqual(l, asked.to))
      ? asked
      : null;

  // A reconnect can restore exactly the same step. Retire the old question
  // permanently and only accept callbacks for the currently displayed one.
  const active = useRef<{ question: NonNullable<typeof open>; play: typeof play } | null>(null);
  useLayoutEffect(() => {
    if (open) active.current = { question: open, play };
    else if (asked) setAsked(null);
    return () => {
      active.current = null;
    };
  }, [asked, open, play]);

  const finish = (confirmed: boolean) => {
    const current = active.current;
    if (!current || current.question !== open) return;
    active.current = null;
    setAsked(null);
    if (confirmed) playNow(current.play, current.question.to, current.question.leaving);
  };

  /** Something else to do than one of these landings. */
  const hasOtherMoves = () =>
    canChangeRings ||
    ringToLeave?.canChoose ||
    !!validMoves?.some((move) => move.type === 'place_ring' || move.type === 'skip_capture');

  const press = (to: Position) => {
    if (open) return;
    const left = ringToLeave?.canChoose ? ringToLeave.now() : undefined;
    if (isMoving && state && from && step && landings.some((l) => positionsEqual(l, to))) {
      const lossOf = (landing: Position) =>
        moveCostsLastStack(state, from, landing, ringsAdded, left);
      const loss = lossOf(to);
      if (loss && (hasOtherMoves() || landings.some((l) => !lossOf(l)))) {
        setAsked({ to, loss, step, leaving: left });
        return;
      }
    }
    playNow(play, to, left);
  };

  return {
    press,
    loss: open?.loss ?? null,
    cancel: () => finish(false),
    confirm: () => finish(true),
  };
}

/** A repeat on a board cell can land on the last-stack warning or an area choice. */
export function useBoardDialogs(
  table: Pick<ReturnType<typeof usePressGuard>, 'guard' | 'guardDismiss' | 'rememberDismiss'>,
  options: LastStackWarningOptions
) {
  const { press, loss, cancel, confirm } = useLastStackWarning(options);
  const { guard: openingGuard, rememberDismiss: rememberLanding } = usePressGuard();

  const moveChoice = { openingGuard, onDismissPress: table.rememberDismiss };

  // Only filter a repeated landing in the new dialog. Two taps on the board
  // itself can be a legal gesture.
  return {
    press,
    tableGuard: { ...table.guard, onClick: rememberLanding },
    controls: (setOpen: (open: boolean) => void, showValidTargets: boolean) => ({
      open: table.guardDismiss(() => setOpen(true)),
      dialog: {
        showValidTargets,
        openingGuard: table.guard,
        onClose: table.guardDismiss(() => setOpen(false)),
      },
    }),
    moveChoice,
    areas: (prompt: { options: TerritoryRegionOption[] } | null) => ({
      isOpen: !!prompt,
      options: prompt?.options ?? [],
      ...moveChoice,
    }),
    lastStack: {
      state: options.state,
      loss,
      openingGuard,
      onCancel: table.guardDismiss(cancel),
      onConfirm: table.guardDismiss(confirm),
    },
  };
}
