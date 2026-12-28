import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Layout from '../components/Layout';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { Dialog } from '../components/ui/Dialog';
import { BoardView } from '../components/BoardView';
import { getPlayerColors, toBoardViewModel } from '../adapters/gameViewModels';
import { useAccessibility, type ColorVisionMode } from '../contexts/AccessibilityContext';
import { useLook, type Look } from '../contexts/ThemeContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import {
  captures,
  matchesCapture,
  playablePuzzle,
  puzzleIndex,
  puzzleRingTarget,
  readPuzzleBank,
  sameCell,
  takeSegment,
  winningMove,
  type ChainPuzzle,
} from '../utils/chainPuzzle';
import {
  buildPuzzleShareUrl,
  getDailyPuzzleIndex,
  getPuzzleDifficulty,
  loadSolvedPuzzleIds,
  readSolvedPuzzleChange,
  saveSolvedPuzzleIds,
  type PuzzleFilter,
} from '../utils/puzzleProgress';
import type { GameState, Move, Position } from '../../shared/types/game';
import { formatPosition } from '../../shared/engine/notation';

const lookRingNames: Record<Look, readonly [string, string]> = {
  tabletop: ['orange', 'teal'],
  approachable: ['red', 'blue'],
  poster: ['blue', 'yellow'],
  chart: ['plum', 'blue'],
  notebook: ['blue', 'rust'],
  lattice: ['black', 'white'],
  original: ['green', 'blue'],
};

/** Colour-vision palettes replace the look's own piece colours. */
const ringNames: Partial<Record<ColorVisionMode, readonly [string, string]>> = {
  deuteranopia: ['blue', 'orange'],
  protanopia: ['blue', 'orange'],
  tritanopia: ['pink', 'cyan'],
};

const PUZZLE_LOAD_TIMEOUT_MS = 8_000;

const button =
  'min-h-11 rounded-xl border-2 border-slate-600 px-3 py-2 font-display font-bold hover:bg-slate-700 focus-visible:ring-2 focus-visible:ring-emerald-300 disabled:cursor-not-allowed disabled:opacity-45';

const chipBase =
  'min-h-9 rounded-full border-2 px-3 py-1 text-sm font-medium transition-colors focus-visible:ring-2 focus-visible:ring-emerald-300';

function puzzlePath(id: string) {
  return '/puzzles/' + encodeURIComponent(id);
}

export default function ChainPuzzlePage() {
  useDocumentTitle('Chain capture puzzles');
  const [bank, setBank] = useState<ChainPuzzle[]>([]);
  const [failed, setFailed] = useState(false);
  const [attempt, retry] = useState(0);
  const [params, setParams] = useSearchParams();
  const { puzzleId: pathId } = useParams();
  const navigate = useNavigate();
  const [solvedIds, setSolvedIds] = useState<Set<string>>(() => loadSolvedPuzzleIds());
  const [filter, setFilter] = useState<PuzzleFilter>('all');
  const [copyStatus, setCopyStatus] = useState<string>('');
  const copyTimerRef = useRef<number | null>(null);
  const copyAttemptRef = useRef(0);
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

  useEffect(() => {
    return () => {
      copyAttemptRef.current += 1;
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const id = pathId ?? params.get('id');
  const index = puzzleIndex(bank, id);
  const puzzle = bank[index];
  const initial = useMemo(() => (puzzle ? playablePuzzle(puzzle) : null), [puzzle]);
  const dailyIndex = useMemo(() => getDailyPuzzleIndex(bank.length), [bank.length]);
  const previous = useRef(id);
  useEffect(() => {
    if (previous.current === id) return;
    previous.current = id;
    copyAttemptRef.current += 1;
    setCopyStatus('');
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = null;
    }
    heading.current?.focus({ preventScroll: true });
    if (typeof window.scrollTo === 'function') {
      window.scrollTo(0, 0);
    }
  }, [id]);

  const open = useCallback(
    (i: number) => {
      const target = bank[i];
      if (!target) return;
      if (pathId !== undefined) navigate(puzzlePath(target.id));
      else setParams({ id: target.id });
    },
    [bank, navigate, pathId, setParams]
  );
  const next = useCallback(() => {
    if (bank.length > 0) open((index + 1) % bank.length);
  }, [bank.length, index, open]);
  const prev = useCallback(() => {
    if (bank.length > 0) open((index - 1 + bank.length) % bank.length);
  }, [bank.length, index, open]);

  const unsaved = useRef(new Set<string>());
  const markSolved = useCallback((puzzleId: string) => {
    // Write only this tab's new solves, never a stale snapshot from page load.
    unsaved.current.add(puzzleId);
    const saved = saveSolvedPuzzleIds(unsaved.current);
    if (saved) {
      unsaved.current.clear();
      setSolvedIds(saved);
    } else {
      setSolvedIds((current) => new Set(current).add(puzzleId));
    }
  }, []);

  useEffect(() => {
    const refresh = (event: StorageEvent) => {
      const saved = readSolvedPuzzleChange(event);
      if (saved) setSolvedIds(new Set([...saved, ...unsaved.current]));
    };
    window.addEventListener('storage', refresh);
    return () => window.removeEventListener('storage', refresh);
  }, []);

  const solvedInBankCount = useMemo(
    () => bank.reduce((acc, p) => acc + (solvedIds.has(p.id) ? 1 : 0), 0),
    [bank, solvedIds]
  );

  const filteredEntries = useMemo(() => {
    return bank
      .map((p, idx) => ({ puzzle: p, idx, target: puzzleRingTarget(p) }))
      .filter(({ puzzle: p, target }) => {
        if (filter === 'all') return true;
        if (filter === 'unsolved') return !solvedIds.has(p.id);
        return target !== null && getPuzzleDifficulty(target) === filter;
      });
  }, [bank, filter, solvedIds]);

  const copyShareLink = useCallback(async () => {
    if (!puzzle) return;
    const attempt = ++copyAttemptRef.current;
    const shareUrl = pathId
      ? window.location.origin + puzzlePath(puzzle.id)
      : buildPuzzleShareUrl(window.location.origin, '/puzzles', puzzle.id);
    let copied = false;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(shareUrl);
        copied = true;
      }
    } catch {
      copied = false;
    }
    if (attempt !== copyAttemptRef.current) return;
    setCopyStatus(copied ? 'Link copied' : shareUrl);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = null;
    }
    if (copied) {
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        setCopyStatus('');
      }, 3000);
    }
  }, [puzzle, pathId]);

  return (
    <Layout>
      {puzzle && (
        <div className="flex flex-wrap items-center gap-3 text-soft">
          <p>
            Puzzle {index + 1} of {bank.length}
          </p>
          <span
            className="rounded-full border border-line px-2.5 py-0.5 text-sm"
            aria-label={`${solvedInBankCount} of ${bank.length} puzzles solved`}
          >
            {solvedInBankCount}/{bank.length} solved
          </span>
        </div>
      )}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h1
            tabIndex={-1}
            ref={heading}
            className="text-4xl leading-none font-extrabold"
            aria-label={
              puzzle ? 'Chain capture, puzzle ' + (index + 1) + ' of ' + bank.length : undefined
            }
          >
            Chain capture
          </h1>
          {puzzle && solvedIds.has(puzzle.id) && (
            <span className="rounded-full border border-emerald-500/40 px-2.5 py-0.5 text-sm font-semibold text-emerald-300">
              Solved
            </span>
          )}
          {puzzle && index === dailyIndex && (
            <span className="rounded-full border border-line px-2.5 py-0.5 text-sm font-semibold">
              Daily
            </span>
          )}
        </div>
        {puzzle && (
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              className={button}
              onClick={() => open(dailyIndex)}
              disabled={index === dailyIndex}
            >
              Today&apos;s puzzle
            </button>
            <button type="button" className={button} onClick={() => void copyShareLink()}>
              {copyStatus === 'Link copied' ? 'Link copied' : 'Copy link'}
            </button>
          </div>
        )}
      </div>
      {copyStatus && copyStatus !== 'Link copied' && (
        <p role="status" className="mb-3 break-all text-sm text-soft">
          Share link: {copyStatus}
        </p>
      )}
      {failed ? (
        <div role="alert">
          <p className="mb-4">Could not load the puzzles. Check your connection and try again.</p>
          <button
            type="button"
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
          <button type="button" className={button} onClick={() => open(0)}>
            Open first puzzle
          </button>
        </div>
      ) : !initial ? (
        <div role="alert">
          <p className="mb-4">This puzzle has an invalid position or solution.</p>
          {bank.length > 1 && (
            <button type="button" className={button} onClick={next}>
              Next puzzle
            </button>
          )}
          <Link to="/sandbox" className="ml-4 underline">
            Play a game
          </Link>
        </div>
      ) : (
        <>
          <Challenge
            key={puzzle.id}
            initial={initial}
            puzzle={puzzle}
            prev={prev}
            next={next}
            onSolved={() => markSolved(puzzle.id)}
          />
          <details className="mt-6 rounded-2xl bg-raised">
            <summary className="min-h-11 cursor-pointer rounded-xl px-4 py-3 font-display font-bold focus-visible:ring-2 focus-visible:ring-emerald-300">
              Browse all {bank.length} puzzles
            </summary>
            <div className="space-y-3 px-4 pb-4">
              <div className="flex flex-wrap gap-2" role="group" aria-label="Filter puzzles">
                {(
                  [
                    ['all', `All (${bank.length})`],
                    ['easy', '3 rings'],
                    ['medium', '4–5 rings'],
                    ['hard', '6+ rings'],
                    ['unsolved', `Unsolved (${bank.length - solvedInBankCount})`],
                  ] as const
                ).map(([value, label]) => (
                  <button
                    key={value}
                    type="button"
                    aria-pressed={filter === value}
                    className={
                      chipBase +
                      (filter === value
                        ? ' border-emerald-400 bg-emerald-950 text-emerald-200'
                        : ' border-slate-600 bg-slate-800/70 text-slate-300 hover:bg-slate-700')
                    }
                    onClick={() => setFilter(value)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {filteredEntries.length === 0 ? (
                <p className="text-soft">No puzzles match this filter.</p>
              ) : (
                <div className="grid grid-cols-4 gap-2 sm:grid-cols-6 md:grid-cols-10">
                  {filteredEntries.map(({ puzzle: p, idx, target }) => {
                    const isCurrent = idx === index;
                    const isSolved = solvedIds.has(p.id);
                    const label = target === null ? 'target unavailable' : target + ' rings';
                    return (
                      <button
                        key={p.id}
                        type="button"
                        aria-current={isCurrent ? 'true' : undefined}
                        aria-label={`Puzzle ${idx + 1}, ${label}${isSolved ? ', solved' : ''}`}
                        onClick={() => open(idx)}
                        className={
                          'flex min-h-11 flex-col items-center justify-center rounded-xl border-2 px-2 py-1.5 text-sm font-medium transition-colors focus-visible:ring-2 focus-visible:ring-emerald-300 ' +
                          (isCurrent
                            ? 'border-emerald-300 bg-emerald-900/70 text-ink'
                            : isSolved
                              ? 'border-emerald-700/70 bg-emerald-950/50 text-emerald-200 hover:bg-emerald-900/50'
                              : 'border-slate-700 bg-slate-800/60 text-slate-200 hover:bg-slate-700')
                        }
                      >
                        <span className="font-semibold">
                          #{idx + 1}
                          {isSolved ? ' ✓' : ''}
                        </span>
                        <span className="text-sm text-soft">
                          {target === null ? '—' : target + 'r'}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </details>
        </>
      )}
    </Layout>
  );
}

function Challenge({
  puzzle,
  initial,
  prev,
  next,
  onSolved,
}: {
  puzzle: ChainPuzzle;
  initial: GameState;
  prev: () => void;
  next: () => void;
  onSolved: () => void;
}) {
  const { colorVisionMode } = useAccessibility();
  const look = useLook();
  const player = initial.currentPlayer;
  const { ring, ringBorder } = getPlayerColors(player, colorVisionMode);
  const name = (ringNames[colorVisionMode] ?? lookRingNames[look])[player - 1];
  const [history, setHistory] = useState<GameState[]>([initial]);
  const state = history[history.length - 1];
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
  const [usedSolutionStep, setUsedSolutionStep] = useState(false);
  const [feedback, say] = useState('Choose your stack, then its landing space.');
  const moves = useMemo(() => captures(state), [state]);
  const taken = state.moveHistory.length;
  const goal = puzzle.solution.score;
  const finished = taken > 0 && state.currentPhase !== 'chain_capture';
  const line = puzzle.solution.moves;
  const opening = line[0];
  const divergence = state.moveHistory.findIndex((move, i) => !matchesCapture(move, line[i]));
  const matchedSteps = divergence < 0 ? taken : divergence;
  const solved = finished && matchedSteps > 0 && taken === goal && !usedSolutionStep;
  const targets = moves.filter((m) => sameCell(m.from, selected)).map((m) => m.to);
  const validTargets = hint ? [hint.to] : targets;
  const viewModel = toBoardViewModel(state.board, {
    selectedPosition: selected,
    validTargets,
    colorVisionMode,
  });
  const solutionPath =
    revealed && opening.from ? [opening.from, ...line.map((m) => m.to)] : undefined;
  const pos = (p: Position) => formatPosition(p, { boardType: state.boardType });

  const starts = moves.flatMap((move, i) =>
    move.from && !moves.slice(0, i).some((prevMove) => sameCell(prevMove.from, move.from))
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
    const correctStart = matchesCapture(state.moveHistory[0] ?? move, opening);
    setHistory((h) => [...h, after]);
    setHint(undefined);
    select(after.currentPhase === 'chain_capture' ? move.to : undefined);
    if (!correctStart) {
      say(
        after.currentPhase === 'chain_capture'
          ? 'That first jump cannot reach the target. Restart or finish this chain.'
          : 'That chain ended early. Try a different first jump.'
      );
    } else if (after.currentPhase === 'chain_capture') {
      say((taken === 0 ? 'Correct first jump! ' : '') + 'Keep capturing with the same stack.');
    } else if (taken + 1 === goal) {
      if (!usedSolutionStep) {
        onSolved();
        say('Solved! You found the longest chain.');
      } else {
        say('Solution complete. Restart to solve it yourself.');
      }
    } else {
      say('That chain ended early. Try another route.');
    }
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
  function undoStep() {
    if (history.length <= 1) return;
    const prevHistory = history.slice(0, -1);
    const prevState = prevHistory[prevHistory.length - 1];
    setHistory(prevHistory);
    setHint(undefined);
    const lastMove = prevState.moveHistory[prevState.moveHistory.length - 1];
    select(prevState.currentPhase === 'chain_capture' ? lastMove?.to : undefined);
    say(
      prevState.moveHistory.length > 0 && lastMove?.to
        ? 'Undid last jump. Continue from ' + pos(lastMove.to) + '.'
        : 'Undid last jump. Choose your stack, then its landing space.'
    );
  }
  function reset() {
    setHistory([initial]);
    select(undefined);
    setHint(undefined);
    reveal(false);
    setUsedSolutionStep(false);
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
  function stepSolution() {
    // If the player diverged off the solution line, reset first then play step 0.
    const matchesSolutionPrefix = matchedSteps === taken;
    const baseState = matchesSolutionPrefix ? state : initial;
    const stepIndex = matchesSolutionPrefix ? taken : 0;
    const targetStep = line[stepIndex];
    if (!targetStep) return;
    const legal = captures(baseState).find((move) => matchesCapture(move, targetStep));
    if (!legal) return;
    setUsedSolutionStep(true);
    const after = takeSegment(baseState, legal);
    setHistory(matchesSolutionPrefix ? (h) => [...h, after] : [initial, after]);
    setHint(undefined);
    select(after.currentPhase === 'chain_capture' ? legal.to : undefined);
    if (after.currentPhase === 'chain_capture') {
      say(
        `Solution step ${stepIndex + 1} of ${goal}: ${legal.from ? pos(legal.from) + ' → ' : ''}${pos(legal.to)}.`
      );
    } else {
      say('Solution complete. Restart to solve it yourself.');
    }
  }

  return (
    <div className="grid items-start gap-5 md:grid-cols-[minmax(0,1fr)_18rem]">
      <div className="flex min-w-0 justify-center overflow-clip rounded-2xl">
        <BoardView
          board={state.board}
          boardType={state.boardType}
          viewModel={viewModel}
          chainCapturePath={solutionPath}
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
          validTargets={validTargets}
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
                className={`mr-1 inline-block h-3 w-3 rounded-full border shadow-[0_0_0_1.5px_var(--color-rim)] ${ring} ${ringBorder}`}
              />
              Player {player} ({name})
            </strong>
            . Capture {goal} rings in one turn.
          </p>
          <p className="mt-2 font-semibold text-emerald-300" aria-live="polite">
            {taken} of {goal} captured
          </p>
        </div>
        <p role="status" aria-atomic="true" className="text-base">
          {feedback}
        </p>
        {!finished && (
          <details className="rounded-xl bg-raised">
            <summary className="min-h-11 cursor-pointer rounded-xl px-3 py-3 font-display font-bold focus-visible:ring-2 focus-visible:ring-emerald-300">
              Play by coordinate
            </summary>
            <div className="px-3 pb-3">
              <p tabIndex={-1} ref={prompt} className="mb-2 text-soft">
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
                        type="button"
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
                    type="button"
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
            <button type="button" className={button} onClick={showHint}>
              Hint
            </button>
          )}
          {taken > 0 && (
            <button type="button" className={button} onClick={undoStep}>
              Undo step
            </button>
          )}
          <button
            type="button"
            ref={finished && !solved ? resultAction : null}
            className={button}
            onClick={reset}
          >
            Restart
          </button>
          <button
            type="button"
            className={button}
            aria-expanded={revealed}
            onClick={() => reveal(!revealed)}
          >
            {revealed ? 'Hide solution' : 'Show solution'}
          </button>
        </div>
        {revealed && (
          <div className="space-y-2 rounded-xl bg-raised p-3">
            <ol aria-label="One longest chain" className="list-decimal pl-5 text-base">
              {line.map((move, i) => (
                <li key={i} className={i < matchedSteps ? 'text-emerald-300' : undefined}>
                  {move.from && pos(move.from)} → {pos(move.to)}
                  {move.captureTarget && ' over ' + pos(move.captureTarget)}
                </li>
              ))}
            </ol>
            <button
              type="button"
              className={button + ' w-full'}
              onClick={stepSolution}
              disabled={taken >= goal && finished}
            >
              Step solution on board
            </button>
          </div>
        )}
        <div className="flex gap-2">
          <button type="button" onClick={prev} className={button}>
            ← Prev
          </button>
          <button
            type="button"
            ref={solved ? resultAction : null}
            onClick={next}
            className="min-h-11 flex-1 rounded-xl bg-accent px-4 py-2 font-display font-bold text-on-accent hover:bg-accent-hover"
          >
            Next puzzle <span aria-hidden="true">→</span>
          </button>
        </div>
        <button
          type="button"
          className="min-h-11 text-soft underline"
          onClick={() => setHelp(true)}
        >
          How to play
        </button>
      </section>
      <Dialog
        isOpen={help}
        labelledBy="capture-help"
        onClose={() => setHelp(false)}
        className="mx-4 max-w-sm space-y-4 rounded-2xl bg-ground p-5 text-ink"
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
        <button type="button" className={button} onClick={() => setHelp(false)}>
          Back to puzzle
        </button>
      </Dialog>
    </div>
  );
}
