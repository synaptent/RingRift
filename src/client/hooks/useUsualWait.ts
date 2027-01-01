import { useEffect, useState } from 'react';
import type { BoardType, RulesOptions } from '../../shared/types/game';
import { offeredLevels, readLevels } from '../utils/aiLevels';
import { VARYING } from './useOfferedLevels';

/** One question for each board while the page is open: the display is mounted for every answer. */
const asked = new Map<BoardType, Promise<unknown>>();

function levelsOn(board: BoardType): Promise<unknown> {
  let answer = asked.get(board);
  if (!answer) {
    answer = readLevels(board, 2, new AbortController().signal);
    // Ask again next time.
    answer.catch(() => asked.delete(board));
    asked.set(board, answer);
  }
  return answer;
}

/** Usual time for one answer in this game, if the new ladder plays it. Its levels are other players than the usual ten. */
export function useUsualWait(
  board: BoardType,
  players: number,
  rules: RulesOptions | undefined,
  level: number
): number | undefined {
  const asks = players === 2 && VARYING.includes(board) && rules?.scoring !== undefined;
  const [answer, setAnswer] = useState<{ board: BoardType; data: unknown }>();
  useEffect(() => {
    if (!asks) return;
    let shown = true;
    levelsOn(board).then(
      (data) => shown && setAnswer({ board, data }),
      () => undefined
    );
    return () => {
      shown = false;
    };
  }, [asks, board]);
  if (!asks || answer?.board !== board) return undefined;
  return offeredLevels(answer.data, board, players, rules).find(({ id }) => id === level)?.usualMs;
}
