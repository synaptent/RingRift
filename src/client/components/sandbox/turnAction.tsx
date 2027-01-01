import type { MouseEvent, RefObject } from 'react';
import { revealLocalBoard } from '../../hooks/useLineRewardVisibility';
import { preventHeldEnter } from '../../utils/playbackShortcuts';
import type { GameState, Move } from '../../../shared/types/game';
import { recoverySkip, DECLINE_LABEL, type OptionalStep } from '../game/turnGuide';
import { Button } from '../ui/Button';

export function boardSkip(state: GameState, moves: readonly Move[], allowPlacementSkip: boolean) {
  if (state.currentPhase === 'capture') return moves.find((m) => m.type === 'skip_capture');
  if (state.currentPhase === 'movement') return moves.find((m) => m.type === 'skip_recovery');
  return allowPlacementSkip ? recoverySkip(state, moves) : undefined;
}

interface TurnAction {
  step: OptionalStep | null;
  decline: (event: MouseEvent) => Promise<void>;
  table: RefObject<HTMLElement | null>;
  clear: ((event: MouseEvent) => void) | undefined;
}

/** Declining advances the game. Clearing a pick only returns to the board. */
export function turnAction({ step, decline, table, clear }: TurnAction) {
  if (step) {
    return (
      <Button
        variant="outline"
        key={step}
        onKeyDown={preventHeldEnter}
        onClick={(event) => void decline(event)}
        data-optional-step={step}
        data-testid={`sandbox-skip-${step}-button`}
      >
        {DECLINE_LABEL[step]}
      </Button>
    );
  }
  if (!clear) return null;
  return (
    <Button
      variant="outline"
      data-clear-selection=""
      onKeyDown={preventHeldEnter}
      onClick={(event) => {
        // Focus the picked stack before its pressed state and this button disappear.
        table.current
          ?.querySelector<HTMLButtonElement>('button[data-x][data-y][aria-pressed="true"]')
          ?.focus({ preventScroll: true });
        clear(event);
        revealLocalBoard(table);
      }}
    >
      Clear selection
    </Button>
  );
}
