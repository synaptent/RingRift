import { z } from 'zod';
import {
  ZodLineInfoSchema,
  ZodMoveTypeSchema,
  ZodPositionSchema,
  ZodTerritorySchema,
} from '../engine/contracts/validators';
import type { MoveRecord } from '../types/gameRecord';

// Pydantic emits null for absent optional fields. Older placements saved
// the service payload verbatim, including z: null on square boards.
const storedPosition = z.preprocess((value) => {
  if (value && typeof value === 'object' && 'z' in value && value.z === null) {
    const { z: _z, ...xy } = value;
    return xy;
  }
  return value;
}, ZodPositionSchema);
const line = ZodLineInfoSchema.extend({
  positions: z.array(storedPosition),
  direction: storedPosition,
});
const region = ZodTerritorySchema.extend({ spaces: z.array(storedPosition) });

// The coarse database moveType can represent several different actions. The
// payload retains the canonical type and the seat, including AI-owned turns.
const moveData = z.object({
  type: ZodMoveTypeSchema,
  player: z.number().int().positive(),
  moveNumber: z.number().int().positive(),
  from: storedPosition.optional(),
  to: storedPosition.optional(),
  direction: storedPosition.optional(),
  captureTarget: storedPosition.optional(),
  leaves: z.enum(['top', 'bottom']).optional(),
  // Python historically emits a zero placement count on forced eliminations.
  placementCount: z.number().int().min(0).max(3).optional(),
  placedOnStack: z.boolean().optional(),
  eliminationContext: z.enum(['line', 'territory', 'forced', 'recovery']).optional(),
  recoveryOption: z.union([z.literal(1), z.literal(2)]).optional(),
  recoveryMode: z.enum(['line', 'fallback', 'stack_strike']).optional(),
  collapsePositions: z.array(storedPosition).optional(),
  extractionStacks: z.array(z.string()).optional(),
  collapsedMarkers: z.array(storedPosition).optional(),
  formedLines: z.array(line).optional(),
  disconnectedRegions: z.array(region).optional(),
  eliminatedRings: z
    .array(z.object({ player: z.number().int().positive(), count: z.number().int().nonnegative() }))
    .optional(),
});

export function readStoredMove(
  row: { moveNumber: number; moveType: string; moveData: unknown },
  expected: number,
  numPlayers: number,
  legacySeat?: number
): MoveRecord {
  const invalidMove = () =>
    new Error(`Cannot replay move ${expected}. The sequence, action or player is invalid.`);
  // Only a missing payload may use the legacy row in its entirety. Decode
  // older JSON text once so a broken action cannot become a different move.
  let payload: unknown = row.moveData ?? {};
  if (typeof payload === 'string') {
    try {
      payload = JSON.parse(payload);
    } catch {
      throw invalidMove();
    }
  }
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) throw invalidMove();
  const raw = payload as Record<string, unknown>;
  // Keep explicitly invalid required fields. Only absent legacy fields
  // may inherit a seat or sequence number from the database row.
  const fields = Object.fromEntries(
    Object.entries(raw).filter(
      ([key, v]) => v !== null || key === 'player' || key === 'type' || key === 'moveNumber'
    )
  );
  const value = moveData.safeParse({
    type: row.moveType,
    player: legacySeat,
    moveNumber: row.moveNumber,
    ...fields,
  });
  if (
    !value.success ||
    row.moveNumber !== expected ||
    value.data.moveNumber !== expected ||
    (value.data.placementCount === 0 && value.data.type !== 'forced_elimination') ||
    value.data.player > numPlayers
  ) {
    throw invalidMove();
  }
  const data = value.data;
  if (
    !data.to &&
    [
      'place_ring',
      'move_stack',
      'overtaking_capture',
      'continue_capture_segment',
      'forced_elimination',
      'eliminate_rings_from_stack',
      'recovery_slide',
    ].includes(data.type)
  ) {
    throw new Error(`Cannot replay move ${expected}. Missing destination.`);
  }
  const think = raw.thinkTimeMs ?? raw.thinkTime;
  const record = {
    ...data,
    thinkTimeMs: typeof think === 'number' && Number.isFinite(think) ? think : 0,
  } as MoveRecord;
  if (typeof raw.rrn === 'string' && raw.rrn) record.rrn = raw.rrn;
  return record;
}
