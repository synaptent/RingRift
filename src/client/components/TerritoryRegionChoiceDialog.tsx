import { preventRepeatedChoice, useMoveChoiceControls } from '../hooks/useChoiceRevision';
import { Dialog } from './ui/Dialog';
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
  onClose: () => void;
  onConfirm: (option: TerritoryRegionOption) => void;
}

/** Asks which area to claim when the space the player pressed is part of several. */
export function TerritoryRegionChoiceDialog({
  isOpen,
  options,
  boardType,
  reasonFor,
  onClose,
  onConfirm,
}: TerritoryRegionChoiceDialogProps) {
  const { revision, firstRef } = useMoveChoiceControls(isOpen ? options : null);
  const all = eachSpaceOnce(options.map((option) => option.spaces));

  return (
    <Dialog
      isOpen={isOpen}
      onClose={onClose}
      initialFocusRef={firstRef}
      onKeyDown={preventRepeatedChoice}
      labelledBy="territory-region-choice-title"
      describedBy="territory-region-choice-description"
      className="mx-4 max-h-[calc(100dvh-2rem)] w-full max-w-sm space-y-4 overflow-y-auto rounded-2xl bg-raised p-6 text-ink"
      overlayTestId="territory-region-choice-overlay"
    >
      <div className="space-y-1">
        <h2 id="territory-region-choice-title" className="font-display text-xl font-bold">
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
            onClick={() => onConfirm(option)}
            className="flex w-full items-center gap-4 rounded-xl border-2 border-line px-4 py-3 text-left hover:border-accent"
          >
            {option.spaces && <SpacesPicture spaces={option.spaces} all={all} />}
            <span className="font-bold">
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

      <Button key={'back-' + revision} type="button" variant="secondary" onClick={onClose}>
        Back to the board
      </Button>
    </Dialog>
  );
}
