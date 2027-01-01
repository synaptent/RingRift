import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { Dialog } from '../../../src/client/components/ui/Dialog';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadSandboxReview } from '../../../src/client/services/gameReview';
import type { GameReview } from '../../../src/client/services/gameReview';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import {
  addStack,
  createTestBoard,
  createTestMove,
  createTestGameState,
  createTestPlayer,
} from '../../utils/fixtures';

jest.mock('../../../src/client/components/BoardView', () => ({
  BoardView: (props: { decisionHighlights?: { highlights: { positionKey: string }[] } }) =>
    `Marked: ${props.decisionHighlights?.highlights.map((h) => h.positionKey).join(' ') ?? 'none'}`,
}));

describe('recording review recovery', () => {
  const board = createTestBoard('square8');
  const review: GameReview = {
    moves: [{ ...createTestMove(1, { id: 'test' }), type: 'place_ring' }],
    boardAt: () => board,
  };
  const back = jest.fn();
  function pending() {
    let resolve!: (value: GameReview) => void;
    let reject!: (error: Error) => void;
    const promise = new Promise<GameReview>((ok, fail) => {
      resolve = ok;
      reject = fail;
    });
    return { promise, resolve, reject };
  }

  beforeEach(() => {
    jest.useFakeTimers();
    jest.clearAllMocks();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('requires a fresh Enter for a review retry or a return to the result', () => {
    const retry = jest.fn();
    render(<GameReviewDialog load={null} onRetry={retry} onBack={back} />);
    for (const name of ['Try again', 'Back to result']) {
      const action = screen.getByRole('button', { name });
      expect(fireEvent.keyDown(action, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyDown(action, { key: 'Enter' })).toBe(true);
      fireEvent.click(action);
    }
    expect(retry).toHaveBeenCalledTimes(1);
    expect(back).toHaveBeenCalledTimes(1);
  });

  it.each(['square8', 'hex8'] as const)(
    'shows the %s clock ending only on the last board without adding an action',
    async (boardType) => {
      const engine = new ClientSandboxEngine({
        config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'] },
        interactionHandler: { requestChoice: jest.fn() },
      });
      const at = boardType === 'square8' ? { x: 3, y: 3 } : { x: 0, y: 0, z: 0 };
      expect(await engine.tryPlaceRings(at, 1)).toBe(true);
      expect(engine.forfeitOnTime(1)).toBe(true);
      const review = await loadSandboxReview(
        engine.getGameState(),
        (step) => engine.getStateAtMoveIndex(step),
        engine.getVictoryResult()
      );
      expect(review.moves.map((m) => m.type)).toEqual(['place_ring']);
      await act(async () => {
        render(<GameReviewDialog load={async () => review} onBack={back} />);
      });
      const step = screen.getByTestId('review-step');
      expect(step).not.toHaveTextContent(/ran out of time/);
      fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
      expect(step).toHaveTextContent('Player 1 ran out of time. Player 2 won.');
      fireEvent.click(screen.getByRole('button', { name: 'Step back' }));
      expect(step).not.toHaveTextContent(/ran out of time/);
    }
  );

  it.each([
    [
      'territory_control',
      [29, 30],
      'You won. Nobody could play on, so the most territory wins. You claimed 29 spaces.',
    ],
    [
      'ring_elimination',
      [14, 49],
      'Player 2 won. Player 2 scored 49 points. The first to 48 wins.',
    ],
  ] as const)(
    'explains a local %s result only at the last step',
    async (reason, points, expected) => {
      const end = createTestGameState({
        gameStatus: 'completed',
        currentPhase: 'game_over',
        winner: reason === 'territory_control' ? 1 : 2,
        territoryVictoryMinimum: 33,
        players: [
          createTestPlayer(1, { territorySpaces: 29, ringsInHand: 0 }),
          createTestPlayer(2, { territorySpaces: 21, ringsInHand: 0 }),
        ],
        rulesOptions: { scoring: 'multiplier', pointsTarget: 48 },
        turnPoints: { points: [...points], ringsAtTurnStart: 0 },
      });
      const game: GameReview = {
        localReason: reason,
        moves: [{ ...createTestMove(1), type: 'no_territory_action' }],
        boardAt: () => board,
        stateAt: (step) => (step === 1 ? end : createTestGameState()),
      };
      await act(async () => {
        render(
          <GameReviewDialog
            load={async () => game}
            onBack={back}
            {...(reason === 'territory_control' && {
              nameOf: (seat: number) => (seat === 1 ? 'You' : 'Computer'),
            })}
          />
        );
      });
      const step = screen.getByTestId('review-step');
      expect(step).not.toHaveTextContent(/won/);
      fireEvent.click(screen.getByRole('button', { name: 'Jump to end' }));
      expect(step).toHaveTextContent('had no area to claim.');
      expect(step).toHaveTextContent(expected);
      fireEvent.click(screen.getByRole('button', { name: 'Step back' }));
      expect(step).not.toHaveTextContent(/won/);
    }
  );

  it.each([47, 46])('checks a winning turn against the previous %i points', async (points) => {
    const last = { ...createTestMove(2), type: 'no_territory_action' as const };
    const before = createTestGameState({
      currentPlayer: 2,
      currentPhase: 'territory_processing',
      players: [createTestPlayer(1), createTestPlayer(2, { eliminatedRings: 3 })],
      rulesOptions: { scoring: 'multiplier', pointsTarget: 48 },
      turnPoints: { points: [45, points], ringsAtTurnStart: 2 },
    });
    addStack(before.board, { x: 2, y: 1 }, 2);
    addStack(before.board, { x: 4, y: 3 }, 2);
    const end = createTestGameState({
      ...before,
      gameStatus: 'completed',
      currentPhase: 'game_over',
      moveHistory: [last],
      winner: 2,
      turnPoints: { points: [45, 49], ringsAtTurnStart: 0 },
    });
    const game: GameReview = {
      localReason: 'ring_elimination',
      moves: [last],
      boardAt: () => end.board,
      stateAt: (step) => (step === 1 ? end : before),
    };
    await act(async () => {
      render(<GameReviewDialog load={async () => game} onBack={back} />);
    });
    const step = screen.getByTestId('review-step');
    fireEvent.click(screen.getByRole('button', { name: 'Jump to end' }));
    expect(step).toHaveTextContent('Player 2 scored 49 points. The first to 48 wins.');
    if (points === 47) {
      expect(step).toHaveTextContent('Winning turn: 1 ring out × 2 stacks = 2 points.');
    } else {
      expect(step).not.toHaveTextContent('Winning turn');
    }
    fireEvent.click(screen.getByRole('button', { name: 'Step back' }));
    expect(step).not.toHaveTextContent('Winning turn');
  });

  it.each([
    ['timeout', 'timeout', 'Player 2 ran out of time.'],
    ['resign', 'resignation', 'Player 2 left the game.'],
  ] as const)(
    'names the remaining player only after the final recorded %s',
    async (type, reason, last) => {
      const engine = new ClientSandboxEngine({
        config: { boardType: 'square8', numPlayers: 3, playerKinds: ['human', 'human', 'human'] },
        interactionHandler: { requestChoice: jest.fn() },
      });
      const opening = engine.getGameState();
      expect(engine.forfeitOnTime(1)).toBe(true);
      const active = engine.getGameState();
      const move = { ...createTestMove(2, { moveNumber: 2 }), type };
      const { nextState, victoryResult } = processTurn(active, move);
      expect(victoryResult).toMatchObject({ winner: 3, reason });
      const moves = [...active.moveHistory, move];
      const frames = [opening, active, { ...nextState, moveHistory: moves }];
      const game: GameReview = {
        localReason: reason,
        moves,
        boardAt: (step) => frames[step].board,
        stateAt: (step) => frames[step],
      };
      await act(async () => {
        render(<GameReviewDialog load={async () => game} onBack={back} />);
      });
      const step = screen.getByTestId('review-step');
      const forward = screen.getByRole('button', { name: 'Step forward' });
      fireEvent.click(forward);
      expect(step).toHaveTextContent('Player 1 ran out of time.');
      expect(step).not.toHaveTextContent(/won/);
      fireEvent.click(forward);
      expect(step.textContent).toBe(`${last} Player 3 won.`);
      fireEvent.click(screen.getByRole('button', { name: 'Step back' }));
      expect(step).not.toHaveTextContent(/won/);
    }
  );

  it('explains an opening clock ending on the only board', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'ai'] },
      interactionHandler: { requestChoice: jest.fn() },
    });
    expect(engine.forfeitOnTime(1)).toBe(true);
    const review = await loadSandboxReview(
      engine.getGameState(),
      (step) => engine.getStateAtMoveIndex(step),
      engine.getVictoryResult()
    );
    expect(review.moves).toEqual([]);
    await act(async () => {
      render(<GameReviewDialog load={async () => review} onBack={back} />);
    });
    expect(screen.getByTestId('review-step')).toHaveTextContent(
      'Player 1 ran out of time before the first move. Player 2 won.'
    );
  });

  it.each(['verified', 'wrong gain', 'missing frame', 'wrong move', 'same turn'])(
    'explains a mid-game score only on a verified handoff: %s',
    async (scenario) => {
      const last = { ...createTestMove(1), type: 'no_territory_action' as const };
      const reply = { ...createTestMove(2), type: 'place_ring' as const };
      const before = createTestGameState({
        currentPlayer: 1,
        currentPhase: 'territory_processing',
        players: [createTestPlayer(1, { eliminatedRings: 3 }), createTestPlayer(2)],
        rulesOptions: { scoring: 'multiplier', pointsTarget: 48 },
        turnPoints: { points: [7, 2], ringsAtTurnStart: 2 },
      });
      addStack(before.board, { x: 1, y: 0 }, 1);
      addStack(before.board, { x: 7, y: 7 }, 1);
      const after = createTestGameState({
        ...before,
        currentPhase: 'ring_placement',
        currentPlayer: scenario === 'same turn' ? 1 : 2,
        moveHistory: [scenario === 'wrong move' ? { ...last, type: 'no_line_action' } : last],
        turnPoints: { points: [scenario === 'wrong gain' ? 10 : 9, 2], ringsAtTurnStart: 0 },
      });
      const frames = [scenario === 'missing frame' ? null : before, after];
      const game: GameReview = {
        moves: [last, reply],
        boardAt: () => after.board,
        stateAt: (i) => frames[i] ?? null,
      };
      await act(async () => {
        render(<GameReviewDialog load={async () => game} onBack={back} />);
      });
      const step = screen.getByTestId('review-step');
      fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
      expect(step).toHaveTextContent('Player 1 had no area to claim.');
      if (scenario === 'verified') {
        expect(step).toHaveTextContent('Turn score: 1 ring out × 2 stacks = 2 points.');
      } else {
        expect(step).not.toHaveTextContent('Turn score:');
      }
      fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
      expect(step).not.toHaveTextContent('Turn score:');
    }
  );

  it('holds a selected score gain until Play resumes', async () => {
    const frames = [0, 3, 3].map((eliminatedRings, i) =>
      createTestGameState({
        gameStatus: i === 2 ? 'completed' : 'active',
        players: [createTestPlayer(1, { eliminatedRings }), createTestPlayer(2)],
      })
    );
    const scoreReview: GameReview = {
      moves: [review.moves[0], review.moves[0]],
      boardAt: (i) => frames[i].board,
      stateAt: (i) => frames[i],
    };
    await act(async () => {
      render(<GameReviewDialog load={async () => scoreReview} onBack={back} />);
    });
    fireEvent.click(screen.getByText('Rings eliminated over time'));
    fireEvent.click(screen.getByLabelText('Play'));
    act(() => {
      jest.advanceTimersByTime(900);
    });
    fireEvent.click(screen.getByRole('button', { name: /Step 1.*Colour 1/ }));
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
    act(() => {
      jest.advanceTimersByTime(2000);
    });
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
    fireEvent.click(screen.getByLabelText('Play'));
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('2');
  });

  it.each(['board', 'caption'])(
    'pauses on a tap on the review %s without seeking',
    async (area) => {
      await act(async () => {
        render(<GameReviewDialog load={async () => review} onBack={back} />);
      });
      const target =
        area === 'board' ? screen.getByText('Marked: none') : screen.getByTestId('review-step');
      fireEvent.click(screen.getByLabelText('Play'), { detail: 1 });
      fireEvent.scroll(target);
      fireEvent.click(target, { detail: 0 });
      expect(screen.getByLabelText('Pause')).toBeEnabled();
      fireEvent.click(target, { detail: 1 });
      expect(screen.getByLabelText('Play')).toBeEnabled();
      act(() => jest.advanceTimersByTime(1000));
      expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
      expect(back).not.toHaveBeenCalled();
      fireEvent.click(screen.getByLabelText('Play'));
      act(() => jest.advanceTimersByTime(1000));
      expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
    }
  );

  it('stops playback on an analysis jump even when its board is already shown', async () => {
    const opening = createTestGameState({ currentPlayer: 1 });
    const end = createTestGameState({ gameStatus: 'completed', winner: 2 });
    const [played, preferred] = getValidMoves(opening).filter((m) => m.type === 'place_ring');
    const recording: GameReview = {
      moves: [played],
      boardAt: () => opening.board,
      stateAt: (i) => (i === 0 ? opening : end),
    };
    const text = JSON.stringify({
      rules: 'classic-2p-no-swap',
      board: 'square8',
      moves: [{ ...played, moveNumber: 1 }],
      values: [
        [0.5, -0.5],
        [-1, 1],
      ],
      drops: [{ step: 1, player: 1, drop: 1.5, preferred: { ...preferred, moveNumber: 1 } }],
    });
    await act(async () => {
      render(<GameReviewDialog load={async () => recording} onBack={back} />);
    });
    fireEvent.click(screen.getByText('Import analysis'));
    const file = { text: async () => text, size: text.length };
    fireEvent.change(screen.getByLabelText('Analysis file'), { target: { files: [file] } });
    const seek = await screen.findByRole('button', { name: /Step 1.*Preferred/ });
    fireEvent.click(screen.getByLabelText('Play'));
    act(() => {
      jest.advanceTimersByTime(900);
    });
    fireEvent.click(seek);
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
    expect(screen.getByLabelText('Play')).toBeEnabled();
  });

  it('keeps keyboard focus inside review when a correction removes the focused step control', async () => {
    const view = render(<GameReviewDialog load={async () => review} onBack={back} />);
    const step = await screen.findByRole('button', { name: 'Step forward' });
    step.focus();
    expect(step).toHaveFocus();
    view.rerender(<GameReviewDialog load={null} onBack={back} />);
    expect(screen.queryByTestId('review-step')).toBeNull();
    expect(screen.getByRole('heading', { name: 'Game review' })).toHaveFocus();
  });

  it('keeps focus through a failed read and a keyboard retry without taking it from Back', async () => {
    const first = pending();
    const second = pending();
    const load = jest.fn().mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    render(<GameReviewDialog load={load} onBack={back} backLabel="Back to result" />);
    const leave = screen.getByRole('button', { name: 'Back to result' });
    leave.focus();
    await act(async () => first.reject(new Error('read failed')));
    expect(leave).toHaveFocus();
    const again = screen.getByRole('button', { name: 'Try again' });
    again.focus();
    fireEvent.click(again);
    const title = screen.getByRole('heading', { name: 'Game review' });
    expect(title).toHaveFocus();
    await act(async () => second.resolve(review));
    expect(screen.getByTestId('review-step')).toBeVisible();
    expect(title).toHaveFocus();
    expect(load).toHaveBeenCalledTimes(2);
  });

  it('leaves keyboard handling with a newer dialog during a correction', async () => {
    const load = async () => review;
    const dialogs = (changed: boolean, help: boolean) => (
      <>
        <GameReviewDialog load={changed ? null : load} onBack={back} />
        <Dialog isOpen={help} onClose={jest.fn()} ariaLabel="Controls">
          <button type="button">Close help</button>
        </Dialog>
      </>
    );
    const view = render(dialogs(false, false));
    const step = await screen.findByRole('button', { name: 'Step forward' });
    step.focus();
    view.rerender(dialogs(false, true));
    const close = screen.getByRole('button', { name: 'Close help' });
    expect(close).toHaveFocus();
    // A click on text in Help can put focus on the page.
    close.blur();
    view.rerender(dialogs(true, true));
    expect(screen.getByRole('heading', { name: 'Game review' })).not.toHaveFocus();
    fireEvent.keyDown(document, { key: 'Tab' });
    expect(close).toHaveFocus();
  });

  async function retry() {
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    });
    expect(screen.getByText('The board before the first move.')).toBeVisible();
    expect(back).not.toHaveBeenCalled();
  }

  it('marks where a step happened, but nothing when a player left', async () => {
    const step = (type: 'place_ring' | 'timeout', x: number) => ({
      ...createTestMove(1, { id: type, to: { x, y: x } }),
      type,
    });
    const load = async () => ({ ...review, moves: [step('place_ring', 3), step('timeout', 0)] });
    await act(async () => {
      render(<GameReviewDialog load={load} onBack={back} />);
    });
    fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
    expect(screen.getByRole('dialog')).toHaveTextContent('Marked: 3,3');
    fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
    expect(screen.getByText('Player 1 ran out of time.')).toBeVisible();
    expect(screen.getByRole('dialog')).toHaveTextContent('Marked: none');
  });

  it.each([true, false])(
    'recovers from a synchronous loader error, offline=%s',
    async (offline) => {
      const load = jest
        .fn()
        .mockImplementationOnce(() => {
          throw new Error('private detail');
        })
        .mockResolvedValueOnce(review);
      await act(async () => {
        render(<GameReviewDialog load={load} onBack={back} offline={offline} />);
      });
      expect(screen.getByRole('alert')).toHaveTextContent(
        offline ? /save itself has not changed/i : /check your connection/i
      );
      expect(screen.queryByText(/private detail/)).toBeNull();
      await retry();
      expect(load).toHaveBeenCalledTimes(2);
    }
  );

  it.each(['resolve', 'reject'])(
    'bounds a stalled attempt and ignores its late %s after retry',
    async (outcome) => {
      const old = pending();
      const load = jest.fn().mockReturnValueOnce(old.promise).mockResolvedValueOnce(review);
      render(<GameReviewDialog load={load} onBack={back} />);
      act(() => {
        jest.advanceTimersByTime(29999);
      });
      expect(screen.getByText(/Opening the game/)).toBeVisible();
      await act(async () => {
        jest.advanceTimersByTime(1);
      });
      expect(screen.getByRole('alert')).toHaveTextContent(/too long|timed out/i);
      expect(load).toHaveBeenCalledTimes(1);
      await retry();
      const staleBoard = jest.fn(() => board);
      await act(async () => {
        if (outcome === 'resolve') old.resolve({ ...review, boardAt: staleBoard });
        else old.reject(new Error('Cannot replay move 1.'));
        jest.advanceTimersByTime(30001);
      });
      expect(staleBoard).not.toHaveBeenCalled();
      expect(screen.queryByRole('alert')).toBeNull();
      expect(screen.getByText('The board before the first move.')).toBeVisible();
      expect(load).toHaveBeenCalledTimes(2);
    }
  );

  describe('hosted review cancellation', () => {
    it('cancels before Try again, gives the retry a fresh signal, then cancels on close', async () => {
      const load = jest.fn().mockImplementation(
        (signal?: AbortSignal) =>
          new Promise<never>((_, reject) => {
            signal?.addEventListener('abort', () => reject(new Error('Cancelled read')), {
              once: true,
            });
          })
      );
      const page = render(<GameReviewDialog load={load} onBack={back} />);
      const first = load.mock.calls[0][0] as AbortSignal;
      expect(first?.aborted).toBe(false);
      await act(async () => {
        jest.advanceTimersByTime(30000);
      });
      expect(first.aborted).toBe(true);
      expect(screen.getByRole('alert')).toHaveTextContent(/too long/i);
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      const second = load.mock.calls[1][0] as AbortSignal;
      expect(second?.aborted).toBe(false);
      expect(first === second).toBe(false);
      page.unmount();
      expect(second.aborted).toBe(true);
      expect(back).not.toHaveBeenCalled();
    });

    it('releases reads on a replacement without affecting the new result', async () => {
      const load = jest.fn().mockReturnValue(new Promise(() => {}));
      const page = render(<GameReviewDialog load={load} onBack={back} />);
      await act(async () => {
        page.rerender(<GameReviewDialog load={async () => review} onBack={back} />);
      });
      expect(load.mock.calls[0][0]?.aborted).toBe(true);
      expect(screen.getByText('The board before the first move.')).toBeVisible();
    });
  });

  it('retires the pending check when leaving', async () => {
    const old = pending();
    const page = render(<GameReviewDialog load={() => old.promise} onBack={back} />);
    page.unmount();
    jest.runAllTicks();
    expect(jest.getTimerCount()).toBe(0);
    const staleBoard = jest.fn(() => board);
    await act(async () => {
      old.resolve({ ...review, boardAt: staleBoard });
    });
    expect(staleBoard).not.toHaveBeenCalled();
    expect(back).not.toHaveBeenCalled();
  });

  it('keeps the selected step when only the back button changes', async () => {
    const load = jest.fn().mockResolvedValue(review);
    const view = render(<GameReviewDialog load={load} onBack={back} />);
    const step = await screen.findByTestId('review-step');
    const opening = step.textContent;
    fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
    const last = step.textContent;
    expect(last).not.toBe(opening);
    view.rerender(<GameReviewDialog load={load} onBack={jest.fn()} backLabel="Back to saves" />);
    expect(screen.getByTestId('review-step').textContent).toBe(last);
    expect(load).toHaveBeenCalledTimes(1);
  });

  it.each(['loader', 'offline mode'])(
    'stops reading the previous board immediately when the %s changes',
    async (change) => {
      const next = pending();
      const previousBoard = jest.fn(() => board);
      const load = jest
        .fn()
        .mockResolvedValueOnce({ ...review, boardAt: previousBoard })
        .mockReturnValueOnce(next.promise);
      const view = render(<GameReviewDialog load={load} onBack={back} />);
      await screen.findByTestId('review-step');
      fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
      expect(previousBoard).toHaveBeenLastCalledWith(1);
      previousBoard.mockClear();

      view.rerender(
        <GameReviewDialog
          load={change === 'loader' ? () => next.promise : load}
          offline={change === 'offline mode'}
          onBack={back}
        />
      );
      expect(previousBoard).not.toHaveBeenCalled();
      expect(screen.queryByTestId('review-step')).toBeNull();
      const nextBoard = jest.fn(() => board);
      await act(async () => next.resolve({ ...review, boardAt: nextBoard }));
      expect(nextBoard).toHaveBeenCalledWith(0);
      expect(nextBoard).not.toHaveBeenCalledWith(1);
    }
  );

  it('does not read the unavailable board again when retrying', async () => {
    const previousBoard = jest.fn((step: number) => (step === 0 ? board : null));
    const load = jest
      .fn()
      .mockResolvedValueOnce({ ...review, boardAt: previousBoard })
      .mockResolvedValueOnce(review);
    render(<GameReviewDialog load={load} onBack={back} />);
    await screen.findByTestId('review-step');
    fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
    expect(screen.getByRole('alert')).toBeVisible();
    previousBoard.mockClear();
    await retry();
    expect(previousBoard).not.toHaveBeenCalled();
    expect(load).toHaveBeenCalledTimes(2);
  });

  it.each([
    ['[FSM] Internal diagnostic: private-value', 'This action could not be verified.'],
    [
      'Recorded winner disagrees with the board.\nprivate-value',
      'This action could not be verified.',
    ],
    [
      'Unexpected number, actor or game status.',
      'The move order, player or game status is inconsistent.',
    ],
    ['Inconsistent length.', 'The recorded move count is inconsistent.'],
    ['The stack payment differs from the board.', 'The stack payment differs from the board.'],
    ['Recorded winner disagrees with the board.', 'Recorded winner disagrees with the board.'],
  ])(
    'reports the move in a rejected recording and permits retry (%s)',
    async (reason, expected) => {
      const load = jest
        .fn()
        .mockRejectedValueOnce(new Error('Cannot replay move 3. ' + reason))
        .mockResolvedValueOnce(review);
      render(<GameReviewDialog load={load} onBack={back} />);
      const alert = await screen.findByRole('alert');
      expect(alert).toHaveTextContent('Cannot replay move 3. ' + expected);
      expect(alert).not.toHaveTextContent(/FSM|private-value/);
      await retry();
      expect(load).toHaveBeenCalledTimes(2);
    }
  );

  it('leaves only the replacement attempt active and preserves a specific validation error', async () => {
    const old = pending();
    const page = render(<GameReviewDialog load={() => old.promise} onBack={back} />);
    act(() => {
      jest.advanceTimersByTime(29000);
    });
    const next = pending();
    page.rerender(<GameReviewDialog load={() => next.promise} onBack={back} />);
    await act(async () => {
      old.resolve(review);
      jest.advanceTimersByTime(2000);
    });
    expect(screen.getByText(/Opening the game/)).toBeVisible();
    await act(async () => {
      next.reject(new Error('Cannot replay move 2.'));
    });
    expect(screen.getByRole('alert')).toHaveTextContent('Cannot replay move 2.');
    jest.runAllTicks();
    expect(jest.getTimerCount()).toBe(0);
  });
});
