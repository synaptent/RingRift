import type { TurnEvidence } from '../../types/game';

/** Shared by the engine, the save reader and the narrower public contract. */
interface TurnSnapshot {
  turnEvidence?: readonly TurnEvidence[] | undefined;
  rulesOptions?:
    | {
        turnProtocol?: string | undefined;
        departureProtocol?: string | undefined;
        lpsRoundsRequired?: number | undefined;
      }
    | undefined;
  players: readonly unknown[];
  currentPhase: string;
  currentPlayer: number;
  gameStatus: string;
  lpsRoundsRequired?: number | undefined;
  moveHistory: readonly { type: string }[];
}

/** Reject partial or cross-version snapshots. Only replay can certify the
 * historical board positions behind these observations. */
export function checkTurnEvidence(state: TurnSnapshot): void {
  const { turnEvidence: rows, rulesOptions: options, players } = state;
  const protocol = options?.turnProtocol;
  const invalid = () => {
    throw new Error('Invalid turn evidence in saved game');
  };
  const departures = options?.departureProtocol;
  if (
    departures !== undefined &&
    !(departures === 'r185-v1' && protocol === 'explicit-v2') &&
    !(departures === 'play-on-v1' && protocol === undefined && players.length > 2)
  )
    invalid();
  if (protocol === undefined) {
    if (rows != null) invalid();
    return;
  }
  if (protocol !== 'explicit-v2') invalid();
  const required = state.lpsRoundsRequired ?? options?.lpsRoundsRequired ?? 3;
  if (
    !Number.isSafeInteger(required) ||
    required < 1 ||
    (options?.lpsRoundsRequired !== undefined && options.lpsRoundsRequired !== required)
  )
    throw new Error('Invalid LPS round count in saved game');
  if (rows != null && !Array.isArray(rows)) invalid();
  const active = state.gameStatus === 'active';
  const pending = active && state.currentPhase !== 'ring_placement';
  const last = state.moveHistory?.[state.moveHistory.length - 1];
  if (!rows?.length) {
    const departed =
      options?.departureProtocol === 'r185-v1' &&
      (last?.type === 'resign' || last?.type === 'timeout');
    if (pending || (active && last && last.type !== 'swap_sides' && !departed)) invalid();
    return;
  }
  if (rows.length > players.length * required + Number(pending || !active)) invalid();
  const mask = (1 << players.length) - 1;
  rows.forEach((row, i) => {
    if (!Array.isArray(row) || row.length !== 6 || !row.every(Number.isSafeInteger)) invalid();
    const [actor, start, available, acted, end, following] = row;
    if (
      actor < 1 ||
      actor > players.length ||
      start < 1 ||
      start > mask ||
      !(start & (1 << (actor - 1))) ||
      available < 0 ||
      available > mask ||
      available & ~start ||
      (acted !== 0 && acted !== 1)
    )
      invalid();
    if (i && (rows[i - 1][4] !== start || rows[i - 1][5] !== available)) invalid();
    if (end === -1) {
      if (
        following !== -1 ||
        i !== rows.length - 1 ||
        (active && (!pending || actor !== state.currentPlayer))
      )
        invalid();
    } else if (
      end < 0 ||
      end > mask ||
      end & ~start ||
      following < 0 ||
      following > mask ||
      following & ~end
    )
      invalid();
  });
  if (pending && rows[rows.length - 1]?.[4] !== -1) invalid();
}
