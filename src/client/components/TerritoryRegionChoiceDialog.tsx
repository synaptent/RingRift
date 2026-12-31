import { useRef } from 'react';
import { preventRepeatedChoice, useMoveChoiceControls } from '../hooks/useChoiceRevision';
import { Dialog, type DialogProps } from './ui/Dialog';
import { Button } from './ui/Button';
import { SpacesPicture, eachSpaceOnce } from './SpacesPicture';
import { formatPosition } from '../../shared/engine/notation';
import type { BoardType, Position } from '../../shared/types/game';

export interface TerritoryRegionOption {
  regionId: string;
  size: number;
  representativePosition: Position;
  moveId: string;
  // RR-FIX-2026-01-13: Include spaces for highlighting successive territories correctly.
  spaces?: Position[];
}

export interface TerritoryRegionChoiceDialogProps {
  isOpen: boolean;
  options: TerritoryRegionOption[];
  boardType?: BoardType | undefined;
  /** Why an area can be claimed, such as "nobody has a stack inside". */
  reasonFor?: ((spaces: Position[] | undefined) => string | null) | undefined;
  openingGuard?: DialogProps['openingGuard'];
  onDismissPress?: (event?: React.MouseEvent) => void;
  onClose: () => void;
  onConfirm: (option: TerritoryRegionOption) => void;
}

/** Asks which area to claim when the space the player pressed is part of several. */
export function TerritoryRegionChoiceDialog({
  isOpen,
  options,
  boardType,
  reasonFor,
  openingGuard,
  onDismissPress,
  onClose,
  onConfirm,
}: TerritoryRegionChoiceDialogProps) {
  // Focusing a claim on open can scroll the question off a short screen.
  const titleRef = useRef<HTMLHeadingElement>(null);
  const { revision, firstRef } = useMoveChoiceControls(isOpen ? options : null);
  const all = eachSpaceOnce(options.map((option) => option.spaces));

  const dismiss = (event?: React.MouseEvent) => {
    onDismissPress?.(event);
    onClose();
  };

  return (
    <Dialog
      openingGuard={openingGuard}
      isOpen={isOpen}
      onClose={dismiss}
      initialFocusRef={titleRef}
      onKeyDown={preventRepeatedChoice}
      labelledBy="territory-region-choice-title"
      describedBy="territory-region-choice-description"
      className="mx-[min(4vw,1rem)] max-h-[92dvh] w-full min-w-0 max-w-sm space-y-4 overflow-y-auto overscroll-contain rounded-2xl bg-raised p-[min(4vw,4dvh,1.5rem)] wrap-anywhere text-ink"
      overlayTestId="territory-region-choice-overlay"
    >
      <div className="space-y-1">
        <h2
          ref={titleRef}
          tabIndex={-1}
          id="territory-region-choice-title"
          className="font-display text-xl font-bold focus:outline-none"
        >
          Which area?
        </h2>
        <p id="territory-region-choice-description" className="text-soft">
          This space is part of more than one area. Pick the one to claim.
        </p>
      </div>

      <div key={revision} className="space-y-2">
        {options.map((option, index) => (
          <button
            key={option.regionId}
            type="button"
            ref={index === 0 ? firstRef : undefined}
            onClick={(event) => {
              onDismissPress?.(event);
              onConfirm(option);
            }}
            className="flex min-h-[44px] w-full flex-wrap items-center gap-[min(3vw,1rem)] rounded-xl border-2 border-line px-[min(3vw,1rem)] py-3 text-left hover:border-accent"
          >
            {option.spaces && <SpacesPicture spaces={option.spaces} all={all} />}
            <span className="min-w-0 flex-[1_1_8rem] font-bold">
              {option.size} {option.size === 1 ? 'space' : 'spaces'}
              {option.spaces && (
                <span className="sr-only">
                  {': '}
                  {option.spaces
                    .map((space) =>
                      formatPosition(space, {
                        boardType: boardType ?? 'square8',
                        squareRankFromBottom: true,
                      })
                    )
                    .join(', ')}
                </span>
              )}
              {reasonFor?.(option.spaces) && (
                <span className="block font-normal text-soft">
                  Claimable because {reasonFor(option.spaces)}.
                </span>
              )}
            </span>
          </button>
        ))}
      </div>

      <Button
        key={'back-' + revision}
        type="button"
        variant="secondary"
        className="min-h-[44px] max-w-full"
        onClick={dismiss}
      >
        Back to the board
      </Button>
    </Dialog>
  );
}
