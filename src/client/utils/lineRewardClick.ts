import { toast } from 'react-hot-toast';
import { positionsEqual, type LineRewardChoice, type Position } from '../../shared/types/game';

/**
 * A single marker can belong to the paid line and several free segments.
 * RR-CANON-R122 leaves that decision to the player, regardless of move order.
 */
export function lineRewardFromClick(
  choice: LineRewardChoice,
  pos: Position,
  sameCell = positionsEqual
) {
  const matches = choice.segments?.filter((segment) =>
    segment.positions.some((p) => sameCell(p, pos))
  );
  if (!matches?.length) return;
  if (matches.length > 1) {
    toast('These options overlap. Use the buttons to choose which markers to claim.', {
      id: 'line-reward-overlap',
    });
    return;
  }
  // Segmented choices send a move ID so the engine can distinguish free
  // segments that share the same rules option.
  return matches[0].optionId as LineRewardChoice['options'][number];
}
