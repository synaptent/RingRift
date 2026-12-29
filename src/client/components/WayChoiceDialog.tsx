import { getPathOnBoard } from '../../shared/engine/core';
import { formatPosition } from '../../shared/engine/notation';
import type { BoardType, Move, Position } from '../../shared/types/game';
import { SpacesPicture } from './SpacesPicture';
import { Button } from './ui/Button';
import { preventRepeatedChoice, useMoveChoiceControls } from '../hooks/useChoiceRevision';
import { Dialog } from './ui/Dialog';

const nameOf = ({ x, y }: Position) =>
  [['up', '', 'down'][y + 1], ['left', '', 'right'][x + 1]].filter(Boolean).join(' and ');

const WHOLE_BOARD: Position[] = Array.from({ length: 64 }, (_, i) => ({ x: i % 8, y: i >> 3 }));

/** With joined edges two ways can lead to the same space. The player picks one. */
export function WayChoiceDialog({
  boardType,
  choices,
  onChoose,
}: {
  boardType: BoardType;
  choices: Move[];
  onChoose: (move: Move | null) => void;
}) {
  const { revision, firstRef } = useMoveChoiceControls(choices);
  const [{ from, to }] = choices;
  if (!from) return null;
  // The shortest first: it has the focus, and is what people mostly mean.
  const ways = choices
    .flatMap((move) =>
      move.direction
        ? [{ move, path: getPathOnBoard({ edges: 'joined' }, from, to, move.direction) }]
        : []
    )
    .sort((a, b) => a.path.length - b.path.length);
  const coord = (pos: Position) => formatPosition(pos, { boardType, squareRankFromBottom: true });

  return (
    <Dialog
      isOpen
      onClose={() => onChoose(null)}
      labelledBy="way-choice-title"
      describedBy="way-choice-description"
      initialFocusRef={firstRef}
      onKeyDown={preventRepeatedChoice}
      className="mx-4 max-h-[calc(100dvh-2rem)] w-full max-w-lg space-y-4 overflow-y-auto rounded-2xl bg-raised p-6 text-ink"
      overlayTestId="way-choice-overlay"
    >
      <div className="space-y-1">
        <h2 id="way-choice-title" className="font-display text-xl font-bold">
          Which way?
        </h2>
        <p id="way-choice-description" className="text-soft">
          More than one way leads from {coord(from)} to {coord(to)}, because the edges are joined.
        </p>
      </div>
      <div key={revision} className="grid gap-3">
        {ways.map(({ move, path }, index) => {
          const over = path.some(
            ({ x, y }, i) =>
              i > 0 && Math.max(Math.abs(x - path[i - 1].x), Math.abs(y - path[i - 1].y)) > 1
          );
          const steps = path.length - 1;
          return (
            <button
              key={move.id}
              type="button"
              onClick={() => onChoose(move)}
              ref={index === 0 ? firstRef : undefined}
              className="flex items-center gap-4 rounded-xl border-2 border-line px-4 py-3 text-left hover:border-accent"
            >
              <SpacesPicture spaces={path} all={WHOLE_BOARD} />
              <span>
                <span className="block font-bold">
                  Go {move.direction && nameOf(move.direction)}
                  {over && ', over the edge'}
                </span>
                <span className="mt-1 block text-sm text-soft">
                  {steps} {steps === 1 ? 'space' : 'spaces'}
                  {move.captureTarget && `, jumping ${coord(move.captureTarget)}`}.
                </span>
              </span>
            </button>
          );
        })}
      </div>
      <Button
        key={'back-' + revision}
        type="button"
        variant="secondary"
        onClick={() => onChoose(null)}
      >
        Back to the board
      </Button>
    </Dialog>
  );
}
