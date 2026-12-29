import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadSandboxReview } from '../../../src/client/services/gameReview';
import type { GameReview } from '../../../src/client/services/gameReview';
import { createTestBoard, createTestMove } from '../../utils/fixtures';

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
