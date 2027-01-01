import type { MouseEvent, RefObject } from 'react';
import { revealLocalBoard } from '../../hooks/useLineRewardVisibility';
import { preventHeldEnter } from '../../utils/playbackShortcuts';
import { DECLINE_LABEL, type OptionalStep } from '../game/turnGuide';
import { Button } from '../ui/Button';

interface TurnAction {
  step: OptionalStep | null;
  decline: (event: MouseEvent) => Promise<void>;
  table: RefObject<HTMLElement | null>;
  clear: ((event: MouseEvent) => void) | undefined;
}

/** Declining advances the game. Clearing a pick only returns to the board. */
export function turnAction(options: TurnAction) {
  const button = turnButton(options);
  // Keep clearing and declining a jump with the landing choices. Recovery and
  // territory have their own instructions before the option to decline.
  return !options.step || options.step === 'capture'
    ? { boardAction: button }
    : { actions: button };
}

function turnButton({ step, decline, table, clear }: TurnAction) {
  if (step) {
    return (
      <Button
        variant="outline"
        onClick={(event) => void decline(event)}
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
