import { GameState, ProcessLineAction, ChooseLineRewardAction, ValidationResult } from '../types';
import { positionToString, BoardType, MarkerInfo, Position } from '../../types/game';
import { getEffectiveLineLengthThreshold } from '../rulesConfig';

/**
 * Helper to extract player number from marker value.
 * Markers can be stored as either:
 * - A number (player ID directly)
 * - A MarkerInfo object with a `player` property
 */
function getMarkerPlayer(marker: number | MarkerInfo | undefined): number | undefined {
  if (marker === undefined) {
    return undefined;
  }
  if (typeof marker === 'number') {
    return marker;
  }
  return marker.player;
}

function getMarkerWithHexFallback(
  markers: ReadonlyMap<string, MarkerInfo>,
  pos: Position,
  boardType: string
): number | MarkerInfo | undefined {
  const key = positionToString(pos);
  const direct = markers.get(key);
  if (direct !== undefined) {
    return direct;
  }
  if (boardType === 'hexagonal' || boardType === 'hex8') {
    const altKey =
      typeof pos.z === 'number' ? `${pos.x},${pos.y}` : `${pos.x},${pos.y},${-pos.x - pos.y}`;
    return markers.get(altKey);
  }
  return undefined;
}

function canonicalPosKey(pos: Position, isHex: boolean): string {
  if (isHex) {
    const z = typeof pos.z === 'number' ? pos.z : -pos.x - pos.y;
    return `${pos.x},${pos.y},${z}`;
  }
  return positionToString(pos);
}

export function validateProcessLine(state: GameState, action: ProcessLineAction): ValidationResult {
  // 1. Phase Check
  if (state.currentPhase !== 'line_processing') {
    return { valid: false, reason: 'Not in line processing phase', code: 'INVALID_PHASE' };
  }

  // 2. Turn Check
  if (action.playerId !== state.currentPlayer) {
    return { valid: false, reason: 'Not your turn', code: 'NOT_YOUR_TURN' };
  }

  // 3. Line Existence Check
  if (action.lineIndex < 0 || action.lineIndex >= state.board.formedLines.length) {
    return { valid: false, reason: 'Invalid line index', code: 'INVALID_LINE_INDEX' };
  }

  const line = state.board.formedLines[action.lineIndex];

  // 4. Line Ownership Check
  if (line.player !== action.playerId) {
    return { valid: false, reason: 'Cannot process opponent line', code: 'NOT_YOUR_LINE' };
  }

  // 5. Marker Existence Check (RR-CANON-R120)
  // Per RR-CANON-R120: "Each pi currently contains a marker of P (no stacks, no collapsed spaces)."
  // Verify that markers actually exist at the line positions on the board.
  for (const pos of line.positions) {
    const marker = getMarkerWithHexFallback(state.board.markers, pos, state.board.type);
    const markerPlayer = getMarkerPlayer(marker);
    if (markerPlayer === undefined) {
      return {
        valid: false,
        reason: 'Line position does not have a marker on the board',
        code: 'MISSING_MARKER',
      };
    }
    if (markerPlayer !== action.playerId) {
      return {
        valid: false,
        reason: 'Line position has opponent marker, not yours',
        code: 'WRONG_MARKER_OWNER',
      };
    }
  }

  return { valid: true };
}

export function validateChooseLineReward(
  state: GameState,
  action: ChooseLineRewardAction
): ValidationResult {
  // 1. Phase Check
  if (state.currentPhase !== 'line_processing') {
    return { valid: false, reason: 'Not in line processing phase', code: 'INVALID_PHASE' };
  }

  // 2. Turn Check
  if (action.playerId !== state.currentPlayer) {
    return { valid: false, reason: 'Not your turn', code: 'NOT_YOUR_TURN' };
  }

  // 3. Line Existence Check
  if (action.lineIndex < 0 || action.lineIndex >= state.board.formedLines.length) {
    return { valid: false, reason: 'Invalid line index', code: 'INVALID_LINE_INDEX' };
  }

  const line = state.board.formedLines[action.lineIndex];

  // 4. Line Ownership Check
  if (line.player !== action.playerId) {
    return { valid: false, reason: 'Cannot process opponent line', code: 'NOT_YOUR_LINE' };
  }

  // 5. Marker Existence Check (RR-CANON-R120)
  // Per RR-CANON-R120: "Each pi currently contains a marker of P (no stacks, no collapsed spaces)."
  // Verify that markers actually exist at the line positions on the board.
  for (const pos of line.positions) {
    const marker = getMarkerWithHexFallback(state.board.markers, pos, state.board.type);
    const markerPlayer = getMarkerPlayer(marker);
    if (markerPlayer === undefined) {
      return {
        valid: false,
        reason: 'Line position does not have a marker on the board',
        code: 'MISSING_MARKER',
      };
    }
    if (markerPlayer !== action.playerId) {
      return {
        valid: false,
        reason: 'Line position has opponent marker, not yours',
        code: 'WRONG_MARKER_OWNER',
      };
    }
  }

  // Effective threshold depends on board + player count (and rulesOptions if present).
  const requiredLength = getEffectiveLineLengthThreshold(
    state.board.type as BoardType,
    state.players.length,
    state.rulesOptions
  );

  // 6. Option Validity Check
  if (line.length <= requiredLength) {
    // Exact-length (or non-overlength) lines MUST NOT choose MINIMUM_COLLAPSE.
    if (action.selection === 'MINIMUM_COLLAPSE') {
      return {
        valid: false,
        reason: 'Cannot choose minimum collapse for exact length line',
        code: 'INVALID_SELECTION',
      };
    }
  }

  if (action.selection === 'MINIMUM_COLLAPSE') {
    if (!action.collapsedPositions) {
      return {
        valid: false,
        reason: 'Must provide collapsed positions for minimum collapse',
        code: 'MISSING_POSITIONS',
      };
    }

    if (action.collapsedPositions.length !== requiredLength) {
      return {
        valid: false,
        reason: `Must select exactly ${requiredLength} positions`,
        code: 'INVALID_POSITION_COUNT',
      };
    }

    // Verify all selected positions are actually part of the line and map to indices
    const isHex = state.board.type === 'hexagonal' || state.board.type === 'hex8';
    const lineIndexByKey = new Map<string, number>();
    for (let i = 0; i < line.positions.length; i++) {
      lineIndexByKey.set(canonicalPosKey(line.positions[i], isHex), i);
    }

    const indices: number[] = [];
    for (const pos of action.collapsedPositions) {
      const idx = lineIndexByKey.get(canonicalPosKey(pos, isHex));
      if (idx === undefined) {
        return {
          valid: false,
          reason: 'Selected position is not part of the line',
          code: 'INVALID_POSITION',
        };
      }
      indices.push(idx);
    }

    // Verify selected positions are consecutive (also rejects duplicates)
    indices.sort((a, b) => a - b);

    for (let i = 0; i < indices.length - 1; i++) {
      if (indices[i + 1] !== indices[i] + 1) {
        return {
          valid: false,
          reason: 'Selected positions must be consecutive',
          code: 'NON_CONSECUTIVE',
        };
      }
    }
  }

  return { valid: true };
}
