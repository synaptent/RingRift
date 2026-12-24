import type {
  GamePhase,
  LineInfo,
  Move,
  MoveType,
  PlayerChoiceType,
  Position,
  Territory,
} from '../../shared/types/game';
import type {
  DecisionAutoResolvedMeta,
  DecisionPhaseTimeoutWarningPayload,
} from '../../shared/types/websocket';

/**
 * Internal helper to map a GamePhase to the narrower timeout phase union
 * used by DecisionPhaseTimeoutWarningPayload / DecisionPhaseTimedOutPayload.
 */
export function mapPhaseToTimeoutPhase(
  phase: GamePhase
): DecisionPhaseTimeoutWarningPayload['data']['phase'] | null {
  if (
    phase === 'line_processing' ||
    phase === 'territory_processing' ||
    phase === 'chain_capture'
  ) {
    return phase;
  }
  return null;
}

/**
 * Derive the logical PlayerChoiceType / DecisionChoiceKind and candidate
 * Move types for the current decision surface.
 */
export function classifyDecisionSurface(
  phase: GamePhase,
  moves: readonly Pick<Move, 'type'>[]
): {
  choiceType: PlayerChoiceType;
  choiceKind: DecisionAutoResolvedMeta['choiceKind'];
  candidateTypes: MoveType[];
} | null {
  if (phase === 'line_processing') {
    if (moves.some((m) => m.type === 'process_line')) {
      return {
        choiceType: 'line_order',
        choiceKind: 'line_order',
        candidateTypes: ['process_line'],
      };
    }
    if (moves.some((m) => m.type === 'choose_line_option')) {
      return {
        choiceType: 'line_reward_option',
        choiceKind: 'line_reward',
        candidateTypes: ['choose_line_option'],
      };
    }
  }

  if (phase === 'territory_processing') {
    if (moves.some((m) => m.type === 'choose_territory_option')) {
      return {
        choiceType: 'region_order',
        choiceKind: 'territory_region_order',
        candidateTypes: ['choose_territory_option', 'skip_territory_processing'],
      };
    }
  }

  // A full line and a territory can each leave a separate ring payment due.
  if (phase === 'line_processing' || phase === 'territory_processing') {
    if (moves.some((m) => m.type === 'eliminate_rings_from_stack')) {
      return {
        choiceType: 'ring_elimination',
        choiceKind: 'ring_elimination',
        candidateTypes: ['eliminate_rings_from_stack'],
      };
    }
  }

  if (phase === 'chain_capture') {
    if (moves.some((m) => m.type === 'continue_capture_segment')) {
      return {
        choiceType: 'capture_direction',
        choiceKind: 'capture_direction',
        candidateTypes: ['continue_capture_segment'],
      };
    }
    return null;
  }

  return null;
}

/**
 * Build a stable, geometry-driven sort key for a decision candidate.
 * This relies only on canonical Move fields and is therefore
 * deterministic for a given GameState, independent of host/order.
 */
const positionKey = (pos: Position | undefined | null): string => {
  if (!pos) {
    return '~';
  }
  // Position has x, y required; z is optional. Normalize non-finite values to 0.
  const x = typeof pos.x === 'number' && Number.isFinite(pos.x) ? pos.x : 0;
  const y = typeof pos.y === 'number' && Number.isFinite(pos.y) ? pos.y : 0;
  const z = typeof pos.z === 'number' && Number.isFinite(pos.z) ? pos.z : 0;
  return `${x},${y},${z}`;
};

const positionsKey = (positions: Position[] | undefined | null): string => {
  if (!positions || positions.length === 0) {
    return '~';
  }
  return positions.map((p) => positionKey(p)).join('|');
};

const sortKeyForDecisionMove = (move: Move): string => {
  switch (move.type) {
    case 'process_line':
    case 'choose_line_option': {
      // Move.formedLines is optional LineInfo[] on the Move type
      const formedLines = move.formedLines as LineInfo[] | undefined;
      const primaryLine = formedLines && formedLines.length > 0 ? formedLines[0] : null;
      const lineKey = primaryLine ? positionsKey(primaryLine.positions) : '~';
      return `line:${lineKey}`;
    }
    case 'choose_territory_option': {
      // Move.disconnectedRegions is optional Territory[] on the Move type
      const regions = move.disconnectedRegions as Territory[] | undefined;
      const primaryRegion = regions && regions.length > 0 ? regions[0] : null;
      const regionKey = primaryRegion ? positionsKey(primaryRegion.spaces) : '~';
      return `territory:${regionKey}`;
    }
    case 'eliminate_rings_from_stack': {
      // Move.eliminationFromStack is optional on the Move type
      const eliminationFromStack = move.eliminationFromStack;
      const basePos = move.to || eliminationFromStack?.position;
      const stackKey = positionKey(basePos ?? null);
      return `elim:${stackKey}`;
    }
    case 'continue_capture_segment': {
      const fromKey = positionKey(move.from ?? null);
      // Move.captureTarget is optional Position on the Move type
      const captureTarget = move.captureTarget;
      const targetKey = positionKey(captureTarget ?? null);
      const toKey = positionKey(move.to ?? null);
      return `chain:${fromKey}|${targetKey}|${toKey}`;
    }
    default:
      // Fallback for any future decision types: rely on type + id only.
      return `other:${move.type}:${move.id}`;
  }
};

/** Keep the first minimum by geometry, then canonical ID, without sorting the move list. */
export function selectTimeoutMove(
  moves: readonly Move[],
  candidateTypes: readonly MoveType[]
): Move | undefined {
  let best: Move | undefined;
  let bestKey = '';
  for (const move of moves) {
    if (!candidateTypes.includes(move.type)) continue;
    const key = sortKeyForDecisionMove(move);
    const moveId = typeof move.id === 'string' ? move.id : '';
    const bestId = best && typeof best.id === 'string' ? best.id : '';
    if (!best || key < bestKey || (key === bestKey && moveId < bestId)) {
      best = move;
      bestKey = key;
    }
  }
  return best;
}
