import {
  positionsEqual,
  positionToString,
  type GameState,
  type LineRewardChoice,
  type Move,
  type BoardState,
  type BoardType,
  type PlayerChoice,
  type Position,
  type RegionOrderChoice,
} from '../../shared/types/game';
import { lineCostsRing } from './lineRewardDisplay';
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

// Restoring game_state can bring back legal moves without a region_order
// question. Render and hit-test the same offered cells. Only the move ID is sent.
export function onlineTerritoryMoves(moves: readonly Move[], boardType: BoardType) {
  const options = moves.flatMap((move) => {
    if (move.type !== 'choose_territory_option' || !move.id) return [];
    const region = move.disconnectedRegions?.[0]?.spaces;
    const cells = region?.length ? region : move.to ? [move.to] : [];
    const spaces = cells.map((cell) => onlineBoardCell(cell, boardType));
    const representativePosition = spaces[0];
    if (!representativePosition) return [];
    return [
      {
        moveId: move.id,
        regionId: move.id,
        representativePosition,
        spaces,
        size: spaces.length,
      },
    ];
  });
  if (!options.length) return null;
  return {
    options,
    marks: {
      choiceKind: 'territory_region_order' as const,
      territoryRegions: { regionIdsInDisplayOrder: options.map((option) => option.regionId) },
      highlights: options.flatMap(({ regionId, spaces }) =>
        spaces.map((cell) => ({
          positionKey: positionToString(cell),
          groupId: regionId,
          intensity: 'primary' as const,
        }))
      ),
    },
  };
}

// A marker tap can answer a segmented question directly. The same marker
// can change from a free segment to a full line that costs a ring.
export function lineRewardTouchKey(state: GameState, offer: LineRewardChoice) {
  if (!offer.segments?.length) return null;
  const cells = (positions: Position[]) =>
    positions.map((p) => positionToString(onlineBoardCell(p, state.board.type))).sort();
  const segments = offer.segments.map(({ optionId, isCollapseAll, positions }) =>
    JSON.stringify([optionId, isCollapseAll, cells(positions)])
  );
  return JSON.stringify([
    state.id,
    state.board.type,
    state.currentPlayer,
    state.currentPhase,
    state.gameStatus,
    state.moveHistory.length,
    offer.type,
    offer.gameId,
    offer.playerNumber,
    offer.id,
    cells(offer.linePositions ?? []),
    offer.segments.some((s) => s.isCollapseAll) && lineCostsRing(state, offer.playerNumber),
    segments.sort(),
  ]);
}

// The browser can deliver a tap after the server replaces a region. Compare
// the cells actually offered, allowing reordering and axial/cube equivalents.
export function territoryTouchKey(
  state: GameState,
  offer: RegionOrderChoice | NonNullable<ReturnType<typeof onlineTerritoryMoves>>
) {
  const { board } = state;
  const sameCell = onlineCellMatch(board.type);
  const options = offer.options.map((option) => {
    const spaces = territoryChoiceSpaces(option, board.territories, sameCell);
    const keys = spaces.map((cell) => positionToString(onlineBoardCell(cell, board.type)));
    return JSON.stringify([option.moveId, option.regionId, option.size, keys.sort()]);
  });
  return JSON.stringify([
    state.id,
    board.type,
    state.currentPlayer,
    state.currentPhase,
    state.gameStatus,
    state.moveHistory.length,
    'type' in offer ? [offer.gameId, offer.playerNumber, offer.id] : 'moves',
    options.sort(),
  ]);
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
