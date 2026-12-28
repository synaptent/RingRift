import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import {
  NotationImportButton,
  SAMPLE_HEX8_RGN,
} from '../../../src/client/components/NotationImportDialog';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { MAX_RGN_IMPORT_BYTES, replayGameNotation } from '../../../src/shared/engine/gameNotation';
import { loadSandboxReview, type GameReview } from '../../../src/client/services/gameReview';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { departedSeats } from '../../../src/shared/engine/departures';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

describe('Review exports the opening names even when seats change', () => {
  const opening = [
    '[Board "hex8"]',
    '[Players "2"]',
    '[SwapRule "true"]',
    '[Player1 "Amber"]',
    '[Player2 "Blue"]',
    '',
    '1. P1:R b4x2',
    '2. P1:M b4-b1',
    '3. P1:NL',
    '4. P1:NT',
  ];
  const swapped = [...opening, '5. P2:SWAP', '*'].join('\n');
  type Replay = ReturnType<typeof replayGameNotation>;

  async function download({ moves, states }: Replay, includeStates = true) {
    const review: GameReview = {
      moves,
      boardAt: (step) => states[step]?.board ?? null,
      ...(includeStates && { stateAt: (step: number) => states[step] ?? null }),
    };
    const { unmount } = render(<GameReviewDialog load={async () => review} onBack={jest.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    const text = (screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value;
    unmount();
    return text;
  }

  it('preserves the same people through export, import and export again', async () => {
    const review = replayGameNotation(swapped);
    const names = (game: Replay) => game.finalState.players.map((p) => p.username);
    expect(names(review)).toEqual(['Blue', 'Amber']);
    const saved = await download(review);
    const reopened = replayGameNotation(saved);
    expect(reopened.headers.playerNames).toEqual({ 1: 'Amber', 2: 'Blue' });
    expect(names(reopened)).toEqual(['Blue', 'Amber']);
    expect(names(review)).toEqual(['Blue', 'Amber']);
    expect(await download(reopened)).toBe(saved);
  });

  it('keeps the winning seat and moves even when one display name is missing', async () => {
    const review = replayGameNotation(swapped);
    const last = review.states[review.moves.length];
    review.states[review.moves.length] = {
      ...last,
      gameStatus: 'completed',
      winner: 1,
      players: last.players.map((p) => (p.playerNumber === 2 ? { ...p, username: ' ' } : p)),
    };
    const exported = await download(review);
    expect(exported).toContain('[Winner "1"]');
    expect(exported).toContain('[Result "1-0"]');
    expect(exported).toContain('5. P2:SWAP');
    expect(exported).toContain('[Player2 "Blue"]');
    expect(exported).not.toMatch(/\[Player1 /);
  });

  it('omits names when the review only has boards', async () => {
    const exported = await download(replayGameNotation(swapped), false);
    expect(exported).not.toMatch(/\[Player\d /);
    expect(exported).toContain('5. P2:SWAP');
  });

  it.each([2, 3, 4])('preserves all %i names without a recorded swap', async (count) => {
    const seats = ['Blue', 'Amber', 'Jade', 'Rose'].slice(0, count);
    const text = [
      '[Board "hex8"]',
      `[Players "${count}"]`,
      `[SwapRule "${count === 2}"]`,
      ...seats.map((name, i) => `[Player${i + 1} "${name}"]`),
      '',
      ...opening.slice(6),
      '*',
    ].join('\n');
    const reloaded = replayGameNotation(await download(replayGameNotation(text)));
    expect(reloaded.finalState.players.map((p) => p.username)).toEqual(seats);
  });
});

describe('Issue #107 client Export & Import UI', () => {
  it('exports canonical RGN with finished-game headers and handles clipboard success and blocked fallback', async () => {
    const replayed = replayGameNotation(SAMPLE_HEX8_RGN);
    const finishedFinal = {
      ...replayed.finalState,
      gameStatus: 'completed' as const,
      winner: 1,
      players: replayed.finalState.players.map((p) => ({
        ...p,
        username: p.playerNumber === 1 ? 'Alice' : 'Bob',
      })),
    };
    const states = [...replayed.states.slice(0, -1), finishedFinal];
    const review: GameReview = {
      moves: replayed.moves,
      boardAt: (step) => states[step]?.board ?? null,
      stateAt: (step) => states[step] ?? null,
    };

    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });

    await act(async () => {
      render(<GameReviewDialog load={async () => review} onBack={jest.fn()} offline />);
    });

    fireEvent.click(screen.getByRole('button', { name: 'Export notation' }));
    const textarea = screen.getByTestId('review-notation-text') as HTMLTextAreaElement;
    expect(textarea.value).toContain('[Board "hex8"]');
    expect(textarea.value).toContain('[Result "1-0"]');
    expect(textarea.value).toContain('[Winner "1"]');
    expect(textarea.value).toContain('[Player1 "Alice"]');
    expect(textarea.value).toContain('[Player2 "Bob"]');
    expect(textarea.value).toContain('1. P1:R e5');
    expect(textarea.value).toContain('P1:NL');
    // Compact (lossy) mode toggle must not be offered
    expect(screen.queryByRole('button', { name: 'Compact' })).not.toBeInTheDocument();

    // Copy RGN succeeds
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copy RGN' }));
    });
    expect(writeText).toHaveBeenCalledWith(textarea.value);
    expect(screen.getByRole('button', { name: 'Copied RGN' })).toBeVisible();

    // When clipboard is blocked, render visible fallback instructions
    writeText.mockRejectedValueOnce(new Error('Clipboard blocked'));
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copied RGN' }));
    });
    expect(screen.getByTestId('review-notation-copy-feedback')).toHaveTextContent(
      /Select & copy below/i
    );
  });

  it('imports RGN in NotationImportButton, catches errors, rejects >1MB files, previews, and loads into Sandbox', () => {
    const onImportScenario = jest.fn();
    render(<NotationImportButton onImportScenario={onImportScenario} />);

    fireEvent.click(screen.getByTestId('open-notation-import'));
    const input = screen.getByTestId('notation-import-input');

    // Invalid input shows clear error
    fireEvent.change(input, { target: { value: '[Board "hex8"]\n[Players "2"]\n\n1. P1:R z99' } });
    fireEvent.click(screen.getByRole('button', { name: /Validate/i }));
    expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/out of bounds/i);

    // Oversized file upload is rejected immediately before FileReader loads it
    const fileInput = document.querySelector('input[type="file"]') as HTMLInputElement;
    const hugeFile = new File(['x'], 'huge.rgn', { type: 'text/plain' });
    Object.defineProperty(hugeFile, 'size', { value: MAX_RGN_IMPORT_BYTES + 1024 });
    fireEvent.change(fileInput, { target: { files: [hugeFile] } });
    expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/too large/i);

    // Load sample Hex8 game -> previews & loads into Sandbox
    fireEvent.click(screen.getByRole('button', { name: 'Load sample Hex8 game' }));
    expect(screen.getByTestId('notation-import-preview')).toHaveTextContent(/hex8 · 2 players/i);

    fireEvent.click(screen.getByRole('button', { name: 'Load into Sandbox' }));
    expect(onImportScenario).toHaveBeenCalledTimes(1);
    const loadedScenario = onImportScenario.mock.calls[0][0];
    expect(loadedScenario.boardType).toBe('hex8');
    expect(loadedScenario.playerCount).toBe(2);
    expect(loadedScenario.state.board.type).toBe('hex8');
  });
});

describe('RGN file selection', () => {
  const oneMove = '[Board "hex8"]\n[Players "2"]\n\n1. P1:R e5\n*';

  afterEach(() => {
    jest.restoreAllMocks();
  });

  function openImport() {
    const readers: FileReader[] = [];
    jest.spyOn(FileReader.prototype, 'readAsText').mockImplementation(function (this: FileReader) {
      Object.defineProperty(this, 'readyState', { value: FileReader.LOADING });
      readers.push(this);
    });
    const onImportScenario = jest.fn();
    render(<NotationImportButton onImportScenario={onImportScenario} />);
    const open = () => fireEvent.click(screen.getByTestId('open-notation-import'));
    open();
    const file = screen.getByLabelText(/Upload .rgn file/i);
    const input = screen.getByTestId('notation-import-input');
    const action = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
    const sample = () => action('Load sample Hex8 game');
    const upload = (contents: string) =>
      fireEvent.change(file, { target: { files: [new File([contents], 'same.rgn')] } });
    const complete = (index: number, text?: string) => {
      const reader = readers[index];
      Object.defineProperty(reader, 'result', { value: text ?? null });
      act(() => {
        reader.dispatchEvent(new ProgressEvent(text === undefined ? 'error' : 'load'));
      });
    };
    return { open, input, action, sample, upload, complete, onImportScenario };
  }

  function expectNoTarget() {
    expect(screen.queryByTestId('notation-import-preview')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Review game' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Load into Sandbox' })).not.toBeInTheDocument();
  }

  it('retires a valid preview immediately while another file is pending', () => {
    const { sample, upload } = openImport();
    sample();
    expect(screen.getByTestId('notation-import-preview')).toBeVisible();
    upload(oneMove);
    expectNoTarget();
  });

  it('keeps the draft but no load target after a failed read', () => {
    const { sample, upload, complete, input } = openImport();
    sample();
    upload(oneMove);
    complete(0);
    expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/could not read/i);
    expect(input).toHaveValue(SAMPLE_HEX8_RGN);
    expectNoTarget();
  });

  it.each(['success', 'error'])('ignores an earlier file’s late %s', (result) => {
    const { upload, complete, input, action, onImportScenario } = openImport();
    upload(SAMPLE_HEX8_RGN);
    upload(oneMove);
    complete(1, oneMove);
    complete(0, result === 'success' ? SAMPLE_HEX8_RGN : undefined);
    expect(screen.queryByTestId('notation-import-error')).not.toBeInTheDocument();
    expect(input).toHaveValue(oneMove);
    expect(screen.getByTestId('notation-import-preview')).toHaveTextContent(/1 move ·/);
    action('Load into Sandbox');
    expect(onImportScenario).toHaveBeenCalledTimes(1);
    expect(onImportScenario.mock.calls[0][0].state.moveHistory).toHaveLength(1);
  });

  it('does not replace the size error when the previous file finishes', () => {
    const { upload, complete } = openImport();
    upload(oneMove);
    upload('x'.repeat(MAX_RGN_IMPORT_BYTES + 1));
    complete(0, oneMove);
    expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/too large/i);
    expectNoTarget();
  });

  it('protects an edit from a previous upload', () => {
    const { upload, complete, input } = openImport();
    upload(oneMove);
    fireEvent.change(input, { target: { value: 'unfinished draft' } });
    complete(0, oneMove);
    expect(input).toHaveValue('unfinished draft');
    expectNoTarget();
  });

  it.each(['sample', 'validation'])('keeps a newer %s over a late file', (which) => {
    const { input, upload, complete, sample, action } = openImport();
    if (which === 'validation') fireEvent.change(input, { target: { value: SAMPLE_HEX8_RGN } });
    upload(oneMove);
    if (which === 'sample') sample();
    else action('Validate & Preview');
    complete(0, oneMove);
    expect(input).toHaveValue(SAMPLE_HEX8_RGN);
    expect(screen.getByTestId('notation-import-preview')).toHaveTextContent(/9 moves/);
  });

  it('does not carry a pending read across dialog sessions', () => {
    const { upload, action, complete, open } = openImport();
    upload(oneMove);
    action('Close');
    complete(0, oneMove);
    open();
    expectNoTarget();
  });

  it('ends the previous preview even if reading throws immediately', () => {
    const { sample, upload } = openImport();
    sample();
    jest.mocked(FileReader.prototype.readAsText).mockImplementationOnce(() => {
      throw new DOMException('Read failed');
    });
    upload(oneMove);
    expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/could not read/i);
    expectNoTarget();
  });

  it('accepts a fresh selection with the same name after failure', () => {
    const { upload, complete, input } = openImport();
    upload(SAMPLE_HEX8_RGN);
    complete(0);
    upload(oneMove);
    complete(1, oneMove);
    expect(input).toHaveValue(oneMove);
    expect(screen.queryByTestId('notation-import-error')).not.toBeInTheDocument();
    expect(screen.getByTestId('notation-import-preview')).toHaveTextContent(/1 move ·/);
  });
});

describe('A game played here, exported and imported again', () => {
  const firstOption = {
    requestChoice: async (c: {
      id: string;
      playerNumber: number;
      type: string;
      options: unknown[];
    }) =>
      ({
        choiceId: c.id,
        playerNumber: c.playerNumber,
        choiceType: c.type,
        selectedOption: c.options[0],
      }) as never,
  };
  const people = (n: number) => Array.from({ length: n }, () => 'human' as const);
  const newEngine = (numPlayers: number) =>
    new ClientSandboxEngine({
      config: { boardType: 'hex8', numPlayers, playerKinds: people(numPlayers) },
      interactionHandler: firstOption,
      traceMode: false,
    });

  async function play(engine: ClientSandboxEngine, moves: number) {
    for (let i = 0; i < moves; i++) {
      const [move] = engine.getValidMoves(engine.getGameState().currentPlayer);
      await engine.applyCanonicalMove(move);
    }
  }

  const exportText = async (review: GameReview) => {
    const { unmount } = render(<GameReviewDialog load={async () => review} onBack={jest.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    const text = (screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value;
    unmount();
    return text;
  };

  function preview(text: string, onImportScenario = jest.fn()) {
    render(<NotationImportButton onImportScenario={onImportScenario} />);
    fireEvent.click(screen.getByTestId('open-notation-import'));
    fireEvent.change(screen.getByTestId('notation-import-input'), { target: { value: text } });
    fireEvent.click(screen.getByRole('button', { name: /Validate/ }));
    return onImportScenario;
  }

  it.each([
    ['square8', 2, '0-1', 'The file records a win for Player 2.'],
    ['hex8', 3, 'P3', 'The file records a win for Player 3.'],
    ['hex8', 2, '1/2-1/2', 'The file records a draw.'],
    ['square8', 2, '[Termination "abandoned"]\n*', 'The file marks the game as abandoned.'],
  ] as const)(
    'shows the file result before any %s actions (%s seats, %s)',
    async (board, n, result, label) => {
      const text = `[Board "${board}"]\n[Players "${n}"]\n${result}`;
      const original = replayGameNotation(text);
      preview(text);
      expect(screen.queryByRole('button', { name: 'Load into Sandbox' })).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
      const step = await screen.findByTestId('review-step');
      expect(step).toHaveTextContent(label);
      expect(step).not.toHaveTextContent(/resign|ran out of time|before the first move/i);
      expect(screen.queryByRole('button', { name: 'Step forward' })).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Export notation' }));
      const saved = replayGameNotation(
        (screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value
      );
      expect(saved.finished).toBe(true);
      expect(saved.moves).toHaveLength(0);
      expect(saved.declaredOutcome).toBe(original.declaredOutcome);
      expect(saved.headers.abandoned).toBe(original.headers.abandoned);
      expect(saved.finalState.winner).toBeUndefined();
      expect(saved.finalState.gameStatus).toBe('active');
    }
  );

  it.each([
    [3, 'TIMEOUT', '*', undefined],
    [4, 'RESIGN', 'P3', 3],
  ] as const)(
    'keeps a %i-player departure separate from the file result',
    async (n, action, result, declared) => {
      const text = '[Board "hex8"]\n[Players "' + n + '"]\n1. P1:' + action + ' ' + result;
      preview(text);
      fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
      const step = await screen.findByTestId('review-step');
      expect(step).not.toHaveTextContent(/file records/);
      fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
      if (declared) expect(step).toHaveTextContent('The file records a win for Player 3.');
      else expect(step).not.toHaveTextContent(/file records|draw|won|win for/i);
      fireEvent.click(screen.getByRole('button', { name: 'Export notation' }));
      const replay = replayGameNotation(
        (screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value
      );
      expect(replay.finalState.winner).toBeUndefined();
      expect(replay.declaredOutcome).toBe(declared);
    }
  );

  it('does not announce an outcome for an unfinished file', async () => {
    preview('[Board "square8"]\n[Players "2"]\n*');
    fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
    expect(await screen.findByTestId('review-step')).toHaveTextContent(
      /^The board before the first move\.$/
    );
  });

  it('offers only review after a two-player timeout, and exports the same file again', async () => {
    const engine = newEngine(2);
    await play(engine, 8);
    expect(engine.forfeitOnTime(engine.getGameState().currentPlayer)).toBe(true);
    const ended = engine.getGameState();
    const text = await exportText(
      await loadSandboxReview(ended, (step) => engine.getStateAtMoveIndex(step))
    );
    expect(text).toContain(`[Winner "${ended.winner}"]`);
    expect(text).not.toContain('TIMEOUT');

    preview(text.replace('[Players "2"]', '[Players "2"]\n[Event "Club"]\n[Date "2026-12-24"]'));
    const status = screen.getByTestId('notation-import-preview');
    expect(status).toHaveTextContent(`Finished: Player ${ended.winner} won`);
    expect(status).toHaveTextContent(/result comes from the file/);
    expect(screen.queryByRole('button', { name: 'Load into Sandbox' })).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    const step = screen.getByTestId('review-step');
    expect(step).not.toHaveTextContent(/file records/);
    fireEvent.click(screen.getByRole('button', { name: 'Jump to end' }));
    expect(step).toHaveTextContent('The file records a win for Player ' + ended.winner + '.');
    expect(step).not.toHaveTextContent(/resign|ran out of time/i);
    fireEvent.click(screen.getByRole('button', { name: 'Step back' }));
    expect(step).not.toHaveTextContent(/file records/);
    const again = (screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value;
    expect(again).toContain('[Event "Club"]\n[Date "2026-12-24"]');
    expect(again.replace(/\[(Event|Date) .*\n/g, '')).toBe(text);
  });

  it.each([
    ['1/2-1/2', '[Result "1/2-1/2"]', 'Finished: a draw'],
    ['[Termination "abandoned"]', '[Termination "abandoned"]', 'Finished'],
  ])('keeps a game that ended with %s finished', async (ending, kept, shown) => {
    const move = '1. P1:R e5';
    const body = ending.startsWith('[') ? `${ending}\n${move}` : `${move} ${ending}`;
    preview(`[Board "hex8"]\n[Players "2"]\n${body}`);
    expect(screen.getByTestId('notation-import-preview')).toHaveTextContent(shown);
    expect(screen.queryByRole('button', { name: 'Load into Sandbox' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    expect((screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value).toContain(
      kept
    );
  });

  it('continues a three-player game without the person who ran out of time', async () => {
    const engine = newEngine(3);
    while (engine.getGameState().currentPlayer === 1) await play(engine, 1);
    expect(engine.forfeitOnTime(2)).toBe(true);
    await play(engine, 1);
    const live = engine.getGameState();
    const text = await exportText(
      await loadSandboxReview(live, (step) => engine.getStateAtMoveIndex(step))
    );
    const onImportScenario = preview(text);
    expect(screen.getByTestId('notation-import-preview')).toHaveTextContent('Still being played');
    fireEvent.click(screen.getByRole('button', { name: 'Load into Sandbox' }));

    const scenario = onImportScenario.mock.calls[0][0] as LoadableScenario;
    const loaded = newEngine(3);
    loaded.initFromSerializedState(scenario.state, people(3), firstOption);
    expect(departedSeats(loaded.getGameState())).toEqual([2]);
    const actors = new Set<number>();
    for (let i = 0; i < 20; i++) {
      actors.add(loaded.getGameState().currentPlayer);
      await play(loaded, 1);
    }
    expect([...actors].sort()).toEqual([1, 3]);
  });

  it('says which tags it does not use', () => {
    preview('[Board "hex8"]\n[Players "2"]\n[Setup "e5"]\n[Date "2026-12-24"]\n1. P1:R d5');
    const ignored = screen.getByTestId('notation-import-ignored');
    expect(ignored).toHaveTextContent(
      'Not used by RingRift: Setup. Every game starts from the empty board.'
    );
    fireEvent.click(screen.getByRole('button', { name: 'Load sample Hex8 game' }));
    expect(screen.queryByTestId('notation-import-ignored')).toBeNull();
  });

  it('refuses a zero-action clock ending if the board already has a placement', async () => {
    const position = replayGameNotation(SAMPLE_HEX8_RGN).states[1];
    const final = {
      ...position,
      gameStatus: 'completed' as const,
      currentPhase: 'game_over' as const,
      winner: 2,
    };
    const review: GameReview = {
      moves: [],
      clockEnding: { expiredSeat: 1, winner: 2 },
      boardAt: () => final.board,
      stateAt: () => final,
    };
    render(<GameReviewDialog load={async () => review} onBack={jest.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    expect(screen.getByText(/started from a set-up position/)).toBeVisible();
    expect(screen.queryByTestId('review-notation-text')).toBeNull();
  });

  it('does not write a game that started from a set-up position', async () => {
    const { moves, states } = replayGameNotation(SAMPLE_HEX8_RGN);
    // The same game with its first turn cut off, as when a lesson starts midway.
    const later: GameReview = {
      moves: moves.slice(4),
      boardAt: (step) => states[step + 4]?.board ?? null,
      stateAt: (step) => states[step + 4] ?? null,
    };
    render(<GameReviewDialog load={async () => later} onBack={jest.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    expect(screen.getByText(/started from a set-up position/)).toBeVisible();
    expect(screen.queryByTestId('review-notation-text')).toBeNull();
  });
});
