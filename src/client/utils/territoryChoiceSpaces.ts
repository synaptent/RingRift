import {
  positionsEqual,
  type BoardState,
  type Position,
  type RegionOrderChoice,
} from '../../shared/types/game';

type Territories = BoardState['territories'] | undefined;

// Hit testing and highlights must agree. The skip option has a placeholder
// coordinate that is also a playable cell on both square and hex boards.
export function territoryChoiceSpaces(
  option: RegionOrderChoice['options'][number],
  territories: Territories,
  sameCell = positionsEqual
): readonly Position[] {
  const { regionId, size, representativePosition, spaces } = option;
  if (regionId === 'skip' || size <= 0) return [];
  // A second claim can arrive while the board still carries the first map.
  if (spaces?.length) return spaces;
  const mapped = territories?.get(regionId);
  if (mapped?.spaces?.length) return mapped.spaces;
  if (!representativePosition) return [];
  if (territories) {
    for (const area of territories.values()) {
      if (area.spaces?.some((cell) => sameCell(cell, representativePosition))) return area.spaces;
    }
  }
  return [representativePosition];
}

export function territoryChoicesAt(
  choice: RegionOrderChoice,
  position: Position,
  territories: Territories,
  sameCell = positionsEqual
) {
  return choice.options.filter((option) =>
    territoryChoiceSpaces(option, territories, sameCell).some((cell) => sameCell(cell, position))
  );
}
