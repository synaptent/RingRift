import { formatPosition } from '../../shared/engine/notation';
import {
  positionToString,
  type BoardType,
  type PlayerChoice,
  type Position,
} from '../../shared/types/game';
import { lineRange } from './lineRewardDisplay';

// The server owns the default. Only translate a label that exactly names an
// offered action. Never guess from the order or cost of the options.
export function describeChoiceTimeout(choice: PlayerChoice, boardType: BoardType | undefined) {
  const action = choice.timeoutAction;
  if (!action || !boardType) return action;
  const at = (prefix: string, pos: Position) =>
    action === prefix + positionToString(pos)
      ? prefix + formatPosition(pos, { boardType, squareRankFromBottom: true })
      : undefined;

  switch (choice.type) {
    case 'line_reward_option': {
      const prefix = 'keep your rings and collapse ';
      for (const { positions, isCollapseAll } of choice.segments ?? []) {
        if (
          !isCollapseAll &&
          positions.length &&
          action === prefix + positions.map(positionToString).join(' · ')
        ) {
          return prefix + lineRange(positions, boardType);
        }
      }
      break;
    }
    case 'ring_elimination':
      for (const { ringsToEliminate: count, stackPosition } of choice.options) {
        const label = at(
          'remove ' + count + (count === 1 ? ' ring at ' : ' rings at '),
          stackPosition
        );
        if (label) return label;
      }
      break;
    case 'region_order':
      for (const region of choice.options) {
        if (region.regionId === 'skip') continue;
        const label = at('claim the region at ', region.representativePosition);
        if (label) return label;
      }
      break;
    case 'capture_direction':
      for (const { landingPosition } of choice.options) {
        const label = at('capture and land at ', landingPosition);
        if (label) return label;
      }
  }
  return action;
}
