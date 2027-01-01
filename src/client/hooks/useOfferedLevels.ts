import { useEffect, useMemo, useState } from 'react';
import { rulesForNewGame, type RulesChoice } from '../../shared/engine/standardRules';
import type { BoardType } from '../../shared/types/game';
import { offeredLevels, readLevels, type OfferedLevel } from '../utils/aiLevels';

/** Boards whose ladder can have another number of levels, with two players. */
export const VARYING: readonly BoardType[] = ['square8', 'hex8'];

/**
 * The computer levels for a new game: the usual ten until the AI service has reported more. `loaded`
 * says whether the list is final, so that a chosen level is not lowered while the answer is on its way.
 */
export function useOfferedLevels(
  board: BoardType,
  players: number,
  choice: RulesChoice | undefined
): { levels: readonly OfferedLevel[]; loaded: boolean } {
  const asks = players === 2 && VARYING.includes(board);
  const [answer, setAnswer] = useState<{ board: BoardType; data: unknown }>();
  useEffect(() => {
    if (!asks) return;
    const controller = new AbortController();
    const keep = (data: unknown) => {
      if (!controller.signal.aborted) setAnswer({ board, data });
    };
    readLevels(board, 2, controller.signal).then(keep, () => keep(null));
    return () => controller.abort();
  }, [asks, board]);
  const loaded = !asks || answer?.board === board;
  const data = asks && loaded ? answer?.data : undefined;
  const levels = useMemo(
    () => offeredLevels(data, board, players, rulesForNewGame(board, players, choice)),
    [data, board, players, choice]
  );
  return { levels, loaded };
}
