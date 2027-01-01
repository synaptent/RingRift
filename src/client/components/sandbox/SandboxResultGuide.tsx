import { useEffect, useRef, type Ref } from 'react';
import type { GamePhase } from '../../../shared/types/game';
import type { VictoryViewModel } from '../../adapters/gameViewModels';
import { TurnGuidePanel } from '../game/TurnGuidePanel';
import { Button } from '../ui/Button';
import { isInTopDialog } from '../ui/Dialog';

interface Props {
  phase: GamePhase;
  result: VictoryViewModel | null;
  dismissed: boolean;
  launching: boolean;
  rematchRef: Ref<HTMLButtonElement>;
  onReopen: () => void;
  onRematch: React.MouseEventHandler<HTMLButtonElement>;
}

export function SandboxResultGuide({
  phase,
  result,
  dismissed,
  launching,
  rematchRef,
  onReopen,
  onRematch,
}: Props) {
  // Tab can move a held Space between See the result and Play again.
  // Only the button that received the fresh press may act on release.
  const resultSpace = useRef<HTMLButtonElement | null>(null);
  const resultKeys = {
    onKeyDown(event: React.KeyboardEvent<HTMLButtonElement>) {
      if (event.key !== ' ' && event.key !== 'Enter') return;
      if (event.repeat) event.preventDefault();
      else if (event.key === ' ') resultSpace.current = event.currentTarget;
    },
    onKeyUp(event: React.KeyboardEvent<HTMLButtonElement>) {
      if (event.key !== ' ') return;
      if (resultSpace.current !== event.currentTarget) event.preventDefault();
      resultSpace.current = null;
    },
    onBlur() {
      resultSpace.current = null;
    },
  };

  const resultButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    // Let Dialog restore a surviving opener first.
    const button = resultButton.current;
    if (dismissed && button && document.activeElement === document.body && isInTopDialog(button)) {
      button.focus({ preventScroll: true });
    }
  }, [dismissed]);

  return (
    <TurnGuidePanel
      phase={phase}
      guide={{
        title: result?.title ?? 'Game over',
        text: result?.description ?? '',
        topic: null,
      }}
      actions={
        <>
          {dismissed && result && !launching && (
            <Button
              ref={resultButton}
              data-rematch-choice=""
              variant="secondary"
              {...resultKeys}
              onClick={onReopen}
            >
              See the result
            </Button>
          )}
          <Button
            ref={rematchRef}
            {...resultKeys}
            data-rematch-choice=""
            disabled={launching}
            onClick={onRematch}
          >
            Play again
          </Button>
        </>
      }
    />
  );
}
