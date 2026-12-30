import {
  positionsEqual,
  positionToString,
  type GameState,
  type Move,
  type BoardState,
  type BoardType,
  type PlayerChoice,
  type Position,
  type RegionOrderChoice,
} from '../../shared/types/game';
import { territoryChoiceSpaces } from './territoryChoiceSpaces';

// The server can offer an axial pair for a button keyed by a cube triple.
// Expand it only for rendering and hit testing. Replies need the original move or option.
export function onlineBoardCell(pos: Position, board: BoardType): Position {
  if ((board === 'hex8' || board === 'hexagonal') && pos.z === undefined) {
    return { ...pos, z: -pos.x - pos.y };
  }
  return pos;
}

export function onlineCellMatch(board: BoardType) {
  return (a: Position, b: Position) =>
    positionsEqual(onlineBoardCell(a, board), onlineBoardCell(b, board));
}

// Several counts can be offered at one cell. Only mark it once, including
// when the offers mix axial and cube coordinates.
export function onlinePlacementTargets(
  state: GameState,
  moves: readonly Move[] | null | undefined
): Position[] {
  const cells = new Map<string, Position>();
  for (const move of moves ?? []) {
    if (move.type !== 'place_ring' || move.player !== state.currentPlayer || !move.to) continue;
    const cell = onlineBoardCell(move.to, state.boardType);
    cells.set(positionToString(cell), cell);
  }
  return [...cells.values()];
}

export function onlineRegionForDisplay(
  option: RegionOrderChoice['options'][number],
  board: BoardState
) {
  if (board.type !== 'hex8' && board.type !== 'hexagonal') return option;
  const spaces = territoryChoiceSpaces(option, board.territories, onlineCellMatch(board.type));
  return {
    ...option,
    representativePosition: onlineBoardCell(option.representativePosition, board.type),
    spaces: spaces.map((cell) => onlineBoardCell(cell, board.type)),
  };
}

export function onlineChoiceForHighlights(
  choice: PlayerChoice | null | undefined,
  board: BoardState
): PlayerChoice | null | undefined {
  if (board.type !== 'hex8' && board.type !== 'hexagonal') return choice;
  const onBoard = (cell: Position) => onlineBoardCell(cell, board.type);
  if (choice?.type === 'capture_direction') {
    return {
      ...choice,
      options: choice.options.map((option) => ({
        ...option,
        targetPosition: onBoard(option.targetPosition),
        landingPosition: onBoard(option.landingPosition),
      })),
    };
  }
  if (choice?.type === 'line_order') {
    return {
      ...choice,
      options: choice.options.map((option) => ({
        ...option,
        markerPositions: option.markerPositions.map(onBoard),
      })),
    };
  }
  if (choice?.type === 'line_reward_option' && choice.segments?.length) {
    // Group shared cells before assigning outlines and excluding context-only cells.
    return {
      ...choice,
      segments: choice.segments.map((segment) => ({
        ...segment,
        positions: segment.positions.map(onBoard),
      })),
      ...(choice.linePositions && { linePositions: choice.linePositions.map(onBoard) }),
    };
  }
  if (choice?.type === 'region_order') {
    return {
      ...choice,
      options: choice.options.map((option) => onlineRegionForDisplay(option, board)),
    };
  }
  if (choice?.type !== 'ring_elimination') return choice;
  return {
    ...choice,
    options: choice.options.map((option) => ({
      ...option,
      stackPosition: onBoard(option.stackPosition),
    })),
  };
}
