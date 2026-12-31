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
              onKeyDown={(event) => {
                // Holding Enter on See the board must not reopen the dialog.
                if (event.key === 'Enter' && event.repeat) event.preventDefault();
              }}
              onClick={onReopen}
            >
              See the result
            </Button>
          )}
          <Button ref={rematchRef} data-rematch-choice="" disabled={launching} onClick={onRematch}>
            Play again
          </Button>
        </>
      }
    />
  );
}
