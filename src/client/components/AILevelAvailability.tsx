import { useEffect, useId, useState } from 'react';
import type { BoardType } from '../../shared/types/game';
import { BOARD_DISPLAY_NAMES } from '../config/aiQuickPlay';
import { describeLevel, matchingTier, readLevels } from '../utils/aiLevels';
import { DIFFICULTY_DESCRIPTORS, calibrationLevels } from '../utils/difficultyUx';

interface Props {
  board: BoardType;
  players: number;
  calibration?: boolean;
}

export function AILevelAvailability(props: Props) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <div className="text-sm text-slate-200">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        className="min-h-11 text-sky-300 underline underline-offset-4 hover:text-sky-100 focus-visible:ring-2"
        onClick={() => setOpen(!open)}
      >
        {open ? 'Hide AI levels' : 'Check AI levels'}
      </button>
      <div id={id} hidden={!open}>
        {open && <LevelList key={props.board + props.players} {...props} />}
      </div>
    </div>
  );
}

function LevelList({ board, players, calibration }: Props) {
  const [result, setResult] = useState<{ data?: unknown; failed?: boolean }>({});
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      controller.abort();
      setResult({ failed: true });
    }, 12000);
    readLevels(board, players, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted)
          setResult({ data, failed: !Array.isArray((data as { tiers?: unknown } | null)?.tiers) });
      })
      .catch(() => {
        if (!controller.signal.aborted) setResult({ failed: true });
      })
      .finally(() => clearTimeout(timer));
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [board, players, refresh]);
  const title = BOARD_DISPLAY_NAMES[board] + ' · ' + players + ' players';
  const rows = (result.data as { tiers?: { difficulty?: number }[] } | undefined)?.tiers ?? [];
  const most = Math.max(DIFFICULTY_DESCRIPTORS.length, ...rows.map((row) => row?.difficulty ?? 0));
  const levels = Array.from({ length: most }, (_, i) => ({ id: i + 1 })).filter(
    (d) => !calibration || calibrationLevels.includes(d.id)
  );
  return (
    <div className="rounded-xl border border-slate-600 bg-slate-950 p-3 text-xs">
      <p className="mb-2 font-semibold">{title}</p>
      {result.failed ? (
        <p role="status">
          Could not check these levels. Starting a game will check the selected opponent again.
        </p>
      ) : !result.data ? (
        <p role="status">Checking levels…</p>
      ) : (
        <>
          <table className="w-full text-left" aria-label={'AI levels for ' + title}>
            <thead className="text-slate-400">
              <tr>
                <th scope="col">Level</th>
                <th scope="col">Search</th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody>
              {levels.map(({ id }) => {
                const { status, method, time } = describeLevel(
                  matchingTier(result.data, board, players, id)
                );
                return (
                  <tr key={id} className="border-t border-slate-800">
                    <th scope="row" className="py-2 pr-2">
                      D{id}
                    </th>
                    <td className="py-2 pr-2">
                      {method}
                      {time && <span className="block text-slate-400">{time}</span>}
                    </td>
                    <td className={status === 'Available' ? 'text-emerald-300' : 'text-amber-200'}>
                      {status}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="mt-2 leading-5 text-slate-300">
            Times are budgets for one decision. A turn can take several decisions. Starting a game
            checks the selected level again.
          </p>
        </>
      )}
      {(result.failed || !!result.data) && (
        <button
          type="button"
          className="min-h-11 text-sky-300 underline"
          onClick={() => {
            setResult({});
            setRefresh((n) => n + 1);
          }}
        >
          Refresh levels
        </button>
      )}
    </div>
  );
}
