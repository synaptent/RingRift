import { hashGameStateSHA256, legacyCheckpointHash } from '../../shared/engine/core';
import type { GameState } from '../../shared/types/game';

export interface CheckpointHash {
  _stateHash?: string;
  _stateHashVersion?: number;
  board?: { stacks?: unknown };
}

/** Require a matching replay. Pre-v2 snapshots lacked a ring-order hash.
 * For these we must compare every saved stack to the replay independently.
 */
export function matchesCheckpoint(saved: CheckpointHash, state: GameState): boolean {
  if (!saved || typeof saved !== 'object') return false;
  if (saved._stateHashVersion !== undefined && saved._stateHashVersion !== 2) return false;
  if (typeof saved._stateHash !== 'string' || saved._stateHash.length === 0) return false;
  if (saved._stateHash === hashGameStateSHA256(state)) return true;
  if (saved._stateHashVersion !== undefined || saved._stateHash !== legacyCheckpointHash(state))
    return false;
  const stacks = saved.board?.stacks;
  if (!Array.isArray(stacks) || stacks.length !== state.board.stacks.size) return false;
  const seen = new Set<string>();
  for (const entry of stacks) {
    if (
      !Array.isArray(entry) ||
      entry.length !== 2 ||
      typeof entry[0] !== 'string' ||
      seen.has(entry[0])
    )
      return false;
    seen.add(entry[0]);
    const stackObj: unknown = entry[1];
    if (
      !stackObj ||
      typeof stackObj !== 'object' ||
      !Object.prototype.hasOwnProperty.call(stackObj, 'rings')
    )
      return false;
    const rings: unknown = (stackObj as { rings?: unknown }).rings;
    const replay = state.board.stacks.get(entry[0]);
    if (
      !replay ||
      !Array.isArray(rings) ||
      replay.rings.length !== rings.length ||
      !replay.rings.every((r, i) => r === rings[i])
    )
      return false;
  }
  return true;
}
