import { useEffect, useRef, type Ref } from 'react';
import type { GamePhase } from '../../../shared/types/game';
import type { VictoryViewModel } from '../../adapters/gameViewModels';
import { revealLocalBoard } from '../../hooks/useLineRewardVisibility';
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

  const showingChoices = dismissed && !!result && !launching;
  useEffect(() => {
    const button = resultButton.current;
    if (!showingChoices || !button) return;

    // Turning upright can leave the guide at the top and the final board
    // entirely above it. Show both together only when the whole pair fits.
    const landscape = window.matchMedia('(35rem <= width < 64rem) and (orientation: landscape)');
    let frame: number | undefined;
    const cancel = () => {
      if (frame !== undefined) cancelAnimationFrame(frame);
    };
    const restore = () => {
      if (!window.matchMedia('(width < 35rem) and (orientation: portrait)').matches) return;
      const guide = button.closest('section');
      const table = guide?.closest<HTMLElement>('.game-table');
      const grid = table?.querySelector('[role="grid"]');
      if (!table || !guide || !grid || !isInTopDialog(button)) return;
      const focus = document.activeElement;
      if (
        focus !== document.body &&
        !table.querySelector('.game-table-board')?.contains(focus) &&
        !guide.contains(focus)
      )
        return;
      const { top, bottom } = guide.getBoundingClientRect();
      if (top >= 0 && bottom - grid.getBoundingClientRect().top <= window.innerHeight) {
        revealLocalBoard({ current: table });
      }
    };
    const rotate = () => {
      cancel();
      if (landscape.matches) return;
      // Wait for the board to resize and the browser to finish anchoring.
      frame = requestAnimationFrame(() => {
        frame = requestAnimationFrame(restore);
      });
    };
    landscape.addEventListener('change', rotate);
    const inputs = ['wheel', 'touchmove', 'keydown', 'pointerdown'];
    inputs.forEach((type) => window.addEventListener(type, cancel, { passive: true }));
    return () => {
      cancel();
      landscape.removeEventListener('change', rotate);
      inputs.forEach((type) => window.removeEventListener(type, cancel));
    };
  }, [showingChoices]);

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
          {showingChoices && (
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
