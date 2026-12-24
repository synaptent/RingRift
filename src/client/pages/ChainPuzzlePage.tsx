import { useEffect, useMemo, useRef, useState } from 'react';
import Layout from '../components/Layout';
import { Link, useSearchParams } from 'react-router-dom';
import { Dialog } from '../components/ui/Dialog';
import { BoardView } from '../components/BoardView';
import { getPlayerColors } from '../adapters/gameViewModels';
import { useAccessibility, type ColorVisionMode } from '../contexts/AccessibilityContext';
import { useLook, type Look } from '../contexts/ThemeContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import {
  captures,
  playablePuzzle,
  readPuzzleBank,
  sameCell,
  takeSegment,
  winningMove,
  type ChainPuzzle,
} from '../utils/chainPuzzle';
import type { GameState, Move, Position } from '../../shared/types/game';
import { formatPosition } from '../../shared/engine/notation';

const lookRingNames: Record<Look, readonly [string, string]> = {
  tabletop: ['orange', 'teal'],
  poster: ['blue', 'yellow'],
  chart: ['plum', 'blue'],
  notebook: ['blue', 'rust'],
};

/** Colour-vision palettes replace the look's own piece colours. */
const ringNames: Partial<Record<ColorVisionMode, readonly [string, string]>> = {
  deuteranopia: ['blue', 'orange'],
  protanopia: ['blue', 'orange'],
  tritanopia: ['pink', 'cyan'],
};

const PUZZLE_LOAD_TIMEOUT_MS = 8_000;

const button =
  'min-h-11 rounded-lg border border-slate-600 px-3 py-2 text-sm font-medium hover:bg-slate-700 focus-visible:ring-2 focus-visible:ring-emerald-300';

export default function ChainPuzzlePage() {
  useDocumentTitle('Chain capture puzzles');
  const [bank, setBank] = useState<ChainPuzzle[]>([]);
  const [failed, setFailed] = useState(false);
  const [attempt, retry] = useState(0);
  const [params, setParams] = useSearchParams();
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    // One deadline covers the response and its body. Show Retry even if
    // the reader never rejects after being aborted.
    const deadline = window.setTimeout(() => {
      controller.abort();
      setFailed(true);
    }, PUZZLE_LOAD_TIMEOUT_MS);
    fetch('/puzzles/hex8_2p_chain_capture.json', { signal: controller.signal })
      .then(async (response) => {
        if (controller.signal.aborted) return;
        if (!response.ok) throw Error('Missing puzzle file');
        const data: unknown = await response.json();
        if (!controller.signal.aborted) setBank(readPuzzleBank(data));
      })
      .catch(() => {
        if (!controller.signal.aborted) setFailed(true);
      })
      .finally(() => window.clearTimeout(deadline));
    return () => {
      window.clearTimeout(deadline);
      controller.abort();
    };
  }, [attempt]);
  const id = params.get('id');
  const index = id === null ? 0 : bank.findIndex((p) => p.id === id);
  const puzzle = bank[index];
  const initial = useMemo(() => (puzzle ? playablePuzzle(puzzle) : null), [puzzle]);
  const previous = useRef(id);
  useEffect(() => {
    if (previous.current === id) return;
    previous.current = id;
    heading.current?.focus({ preventScroll: true });
    if (typeof window.scrollTo === 'function') {
      window.scrollTo(0, 0);
    }
  }, [id]);
  const open = (i: number) => {
    const target = bank[i];
    if (target) setParams({ id: target.id });
  };
  const next = () => {
    if (bank.length > 0) open((index + 1) % bank.length);
  };
  return (
    <Layout>
      {puzzle && (
        <p className="text-soft">
          Puzzle {index + 1} of {bank.length}
        </p>
      )}
      <h1
        tabIndex={-1}
        ref={heading}
        className="mb-3 text-4xl leading-none font-extrabold"
        aria-label={
          puzzle ? 'Chain capture, puzzle ' + (index + 1) + ' of ' + bank.length : undefined
        }
      >
        Chain capture
      </h1>
      {failed ? (
        <div role="alert">
          <p className="mb-4">Could not load the puzzles. Check your connection and try again.</p>
          <button
            className={button}
            onClick={() => {
              setFailed(false);
              retry((n) => n + 1);
            }}
          >
            Retry
          </button>
          <Link to="/sandbox" className="ml-4 underline">
            Play a game
          </Link>
        </div>
      ) : !bank.length ? (
        <p role="status">Loading puzzles…</p>
      ) : !puzzle ? (
        <div role="alert">
          <p className="mb-4">This puzzle link does not match a puzzle in this set.</p>
          <button className={button} onClick={() => open(0)}>
            Open first puzzle
          </button>
        </div>
      ) : !initial ? (
        <div role="alert">
          <p className="mb-4">This puzzle has an invalid position or solution.</p>
          {bank.length > 1 && (
            <button className={button} onClick={next}>
              Next puzzle
            </button>
          )}
          <Link to="/sandbox" className="ml-4 underline">
            Play a game
          </Link>
        </div>
      ) : (
        <Challenge key={puzzle.id} initial={initial} puzzle={puzzle} next={next} />
      )}
    </Layout>
  );
}

function Challenge({
  puzzle,
  initial,
  next,
}: {
  puzzle: ChainPuzzle;
  initial: GameState;
  next: () => void;
}) {
  const { colorVisionMode } = useAccessibility();
  const look = useLook();
  const player = initial.currentPlayer;
  const { ring, ringBorder } = getPlayerColors(player, colorVisionMode);
  const name = (ringNames[colorVisionMode] ?? lookRingNames[look])[player - 1];
  const [state, setState] = useState(initial);
  const [help, setHelp] = useState(false);
  const prompt = useRef<HTMLParagraphElement>(null);
  const resultAction = useRef<HTMLButtonElement>(null);
  const focusRafRef = useRef<number | null>(null);
  useEffect(() => {
    return () => {
      if (focusRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(focusRafRef.current);
      }
    };
  }, []);
  const [selected, select] = useState<Position>();
  const [hint, setHint] = useState<Move>();
  const [revealed, reveal] = useState(false);
  const [feedback, say] = useState('Choose your stack, then its landing space.');
  const moves = useMemo(() => captures(state), [state]);
  const taken = state.moveHistory.length;
  const goal = puzzle.solution.score;
  const finished = taken > 0 && state.currentPhase !== 'chain_capture';
  const solved = finished && taken === goal;
  const targets = moves.filter((m) => sameCell(m.from, selected)).map((m) => m.to);
  const pos = (p: Position) => formatPosition(p, { boardType: state.boardType });

  const starts = moves.flatMap((move, i) =>
    move.from && !moves.slice(0, i).some((prev) => sameCell(prev.from, move.from))
      ? [move.from]
      : []
  );
  function clear() {
    if (finished) return;
    setHint(undefined);
    if (taken && selected) {
      say('Continue the chain from ' + pos(selected) + '.');
      return;
    }
    select(undefined);
    say('Choose your stack, then its landing space.');
  }
  function choose(cell: Position) {
    attempt(cell);
    if (focusRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(focusRafRef.current);
    }
    focusRafRef.current = requestAnimationFrame(() => {
      focusRafRef.current = null;
      (prompt.current ?? resultAction.current)?.focus();
    });
  }
  function play(move: Move) {
    const after = takeSegment(state, move);
    setState(after);
    setHint(undefined);
    select(after.currentPhase === 'chain_capture' ? move.to : undefined);
    if (after.currentPhase === 'chain_capture') say('Keep capturing with the same stack.');
    else if (taken + 1 === goal) say('Solved! You found the longest chain.');
    else say('That chain ended early. Try another route.');
  }
  function attempt(p: Position) {
    if (finished) return;
    setHint(undefined);
    const move = moves.find((m) => sameCell(selected, m.from) && sameCell(p, m.to));
    if (move) return play(move);
    if (moves.some((m) => sameCell(p, m.from))) {
      select(p);
      say('Selected ' + pos(p) + '. Choose a highlighted landing space.');
    } else
      say(
        taken
          ? 'Continue from your last landing space.'
          : 'No capture there. Choose a stack that can jump.'
      );
  }
  function reset() {
    setState(initial);
    select(undefined);
    setHint(undefined);
    reveal(false);
    say('Choose your stack, then its landing space.');
  }
  function showHint() {
    const move = winningMove(state, goal - taken);
    setHint(move);
    if (move?.from) {
      select(move.from);
      say('Jump from ' + pos(move.from) + ' to ' + pos(move.to) + '.');
    } else say('The goal is out of reach from here. Restart to try another route.');
  }
  return (
    <div className="grid items-start gap-5 md:grid-cols-[minmax(0,1fr)_18rem]">
      <div className="flex min-w-0 justify-center overflow-clip rounded-2xl border border-slate-700 bg-slate-900/70 p-2">
        <BoardView
          board={state.board}
          boardType={state.boardType}
          onCellClick={attempt}
          stackDrag={
            finished
              ? undefined
              : {
                  player,
                  targets,
                  onMiss: (to) => say('That stack cannot land on ' + pos(to) + '.'),
                }
          }
          onClearSelection={clear}
          onShowKeyboardHelp={() => setHelp(true)}
          selectedPosition={selected}
          validTargets={hint ? [hint.to] : targets}
          showCoordinateLabels={true}
        />
      </div>
      <section className="space-y-4">
        <div>
          <p className="text-base">
            Play as{' '}
            <strong>
              <span
                aria-hidden="true"
                className={`mr-1 inline-block h-3 w-3 rounded-full border ${ring} ${ringBorder}`}
              />
              Player {player} ({name})
            </strong>
            . Capture {goal} rings in one turn.
          </p>
          <p className="mt-2 text-emerald-300 font-semibold" aria-live="polite">
            {taken} of {goal} captured
          </p>
        </div>
        <p role="status" aria-atomic="true" className="text-sm leading-6 text-slate-200">
          {feedback}
        </p>
        {!finished && (
          <details className="rounded-lg border border-slate-700 bg-slate-900">
            <summary className="min-h-11 cursor-pointer rounded-lg px-3 py-3 text-sm font-medium focus-visible:ring-2 focus-visible:ring-emerald-300">
              Play by coordinate
            </summary>
            <div className="px-3 pb-3">
              <p tabIndex={-1} ref={prompt} className="mb-2 text-sm text-slate-300">
                {selected ? 'Land from ' + pos(selected) : 'Choose a stack'}
              </p>
              <div className="flex flex-wrap gap-2">
                {selected
                  ? moves
                      .filter((m) => sameCell(m.from, selected))
                      .map((m) => (
                        <button
                          type="button"
                          key={`${pos(m.to)}-${m.captureTarget ? pos(m.captureTarget) : ''}-${m.id ?? ''}`}
                          aria-label={
                            'Land on ' +
                            pos(m.to) +
                            (m.captureTarget ? ', jumping ' + pos(m.captureTarget) : '')
                          }
                          className={
                            button +
                            ' min-w-11 ' +
                            (sameCell(m.to, hint?.to)
                              ? 'bg-emerald-900 ring-2 ring-emerald-300'
                              : '')
                          }
                          onClick={() => choose(m.to)}
                        >
                          {pos(m.to)}
                        </button>
                      ))
                  : starts.map((p) => (
                      <button
                        className={button + ' min-w-11'}
                        key={pos(p)}
                        aria-label={'Choose stack ' + pos(p)}
                        onClick={() => choose(p)}
                      >
                        {pos(p)}
                      </button>
                    ))}
                {selected && !taken && (
                  <button
                    className={button}
                    onClick={() => {
                      clear();
                      prompt.current?.focus();
                    }}
                  >
                    Change stack
                  </button>
                )}
              </div>
            </div>
          </details>
        )}
        <div className="flex flex-wrap gap-2">
          {!finished && (
            <button className={button} onClick={showHint}>
              Hint
            </button>
          )}
          <button
            ref={finished && !solved ? resultAction : null}
            className={button}
            onClick={reset}
          >
            Restart
          </button>
          <button className={button} aria-expanded={revealed} onClick={() => reveal(!revealed)}>
            {revealed ? 'Hide solution' : 'Show solution'}
          </button>
        </div>
        {revealed && (
          <ol
            aria-label="One longest chain"
            className="list-decimal pl-5 text-sm leading-6 text-slate-200"
          >
            {puzzle.solution.moves.map((move, i) => (
              <li key={i}>
                {move.from && pos(move.from)} → {pos(move.to)}
                {move.captureTarget && ' over ' + pos(move.captureTarget)}
              </li>
            ))}
          </ol>
        )}
        <button
          ref={solved ? resultAction : null}
          onClick={next}
          className="min-h-11 w-full rounded-lg bg-emerald-300 px-4 py-2 font-semibold text-slate-950 hover:bg-emerald-200"
        >
          Next puzzle <span aria-hidden="true">→</span>
        </button>
        <button className="min-h-11 text-sm text-slate-300 underline" onClick={() => setHelp(true)}>
          How to play
        </button>
      </section>
      <Dialog
        isOpen={help}
        labelledBy="capture-help"
        onClose={() => setHelp(false)}
        className="mx-4 max-w-sm space-y-4 rounded-2xl border border-slate-600 bg-slate-900 p-5 text-slate-100"
      >
        <h2 id="capture-help" className="text-xl font-bold">
          Chain captures
        </h2>
        <p>
          Jump over a stack to take its top ring. Each jump counts as one capture. If another jump
          is possible, continue with the same stack.
        </p>
        <p>
          Use the arrow keys on the board, then Enter or Space to choose a stack or landing. Escape
          clears your first selection. You can also choose cells under Play by coordinate.
        </p>
        <button className={button} onClick={() => setHelp(false)}>
          Back to puzzle
        </button>
      </Dialog>
    </div>
  );
}
