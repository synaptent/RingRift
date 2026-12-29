import { Profiler } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { SAMPLE_HEX8_RGN } from '../../../src/client/components/NotationImportDialog';
import { replayGameNotation } from '../../../src/shared/engine/gameNotation';

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

function recording(name = 'Gold') {
  const { moves, states, headers } = replayGameNotation(SAMPLE_HEX8_RGN);
  return async () => ({
    moves,
    stateAt: (step: number) => states[step] ?? null,
    boardAt: (step: number) => states[step]?.board ?? null,
    source: { headers: { ...headers, event: name } },
  });
}

function replaceProperty(target: object, key: string, value: unknown) {
  const previous = Object.getOwnPropertyDescriptor(target, key);
  Object.defineProperty(target, key, { configurable: true, value });
  return () => {
    if (previous) Object.defineProperty(target, key, previous);
    else Reflect.deleteProperty(target, key);
  };
}

function pendingCopy() {
  let finish!: () => void;
  const pending = new Promise<void>((resolve) => {
    finish = resolve;
  });
  return { pending, finish };
}

const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
async function openReview() {
  const view = render(<GameReviewDialog load={recording()} onBack={jest.fn()} />);
  fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
  return view;
}

describe('taking notation out of game review', () => {
  const restore: Array<() => void> = [];
  afterEach(() => {
    for (const undo of restore.splice(0)) undo();
    jest.restoreAllMocks();
  });

  it('requires a fresh Enter for notation actions and leaves the text area alone', async () => {
    await openReview();
    const repeat = { key: 'Enter', repeat: true };
    for (const name of ['Hide notation', 'Copy RGN', 'Download .rgn']) {
      const button = screen.getByRole('button', { name });
      expect(fireEvent.keyDown(button, repeat)).toBe(false);
      expect(fireEvent.keyDown(button, { key: 'Enter' })).toBe(true);
      expect(fireEvent.keyDown(button, { key: ' ', repeat: true })).toBe(true);
    }
    expect(fireEvent.keyDown(screen.getByTestId('review-notation-text'), repeat)).toBe(true);
  });

  it('keeps the score and analysis sections open on held Enter', async () => {
    const load = recording();
    const sample = await load();
    const end = {
      ...sample.stateAt(sample.moves.length),
      gameStatus: 'completed' as const,
      winner: 1,
    };
    render(
      <GameReviewDialog
        onBack={jest.fn()}
        load={async () => ({
          ...sample,
          stateAt: (step) => (step === sample.moves.length ? end : sample.stateAt(step)),
        })}
      />
    );
    const score = await screen.findByText(/over time$/);
    for (const summary of [score, screen.getByText('Import analysis')]) {
      expect(fireEvent.keyDown(summary, { key: 'Enter' })).toBe(true);
      expect(fireEvent.keyDown(summary, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyDown(summary, { key: ' ', repeat: true })).toBe(true);
    }
  });

  it('keeps the manual fallback after a late success from the previous attempt', async () => {
    const { pending, finish } = pendingCopy();
    const writeText = jest.fn().mockReturnValueOnce(pending).mockRejectedValueOnce(new Error());
    restore.push(replaceProperty(navigator, 'clipboard', { writeText }));
    await openReview();
    click('Copy RGN');
    click('Copy RGN');
    await screen.findByText(/select & copy below/i);
    await act(async () => finish());
    expect(screen.getByText(/select & copy below/i)).toBeVisible();
  });

  it('retires pending confirmation when notation is hidden and opened again', async () => {
    const { pending, finish } = pendingCopy();
    restore.push(replaceProperty(navigator, 'clipboard', { writeText: () => pending }));
    await openReview();
    click('Copy RGN');
    click('Hide notation');
    click('Export notation');
    await act(async () => finish());
    expect(screen.queryByText('Copied RGN')).toBeNull();
  });

  it('hides the old board and export in the first commit of a replacement', async () => {
    const first = recording('Gold');
    const next = recording('Blue');
    const { pending, finish } = pendingCopy();
    const second = async () => {
      await pending;
      return next();
    };
    const seen: boolean[] = [];
    const dialog = (load: typeof first) => (
      <Profiler
        id="review"
        onRender={() => {
          if (load === second) {
            seen.push(
              !!(
                screen.queryByTestId('review-step') || screen.queryByTestId('review-notation-text')
              )
            );
          }
        }}
      >
        <GameReviewDialog load={load} onBack={jest.fn()} />
      </Profiler>
    );
    const view = render(dialog(first));
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    expect(screen.getByTestId('review-notation-text')).toBeVisible();
    view.rerender(dialog(second));
    expect(seen.length).toBeGreaterThan(0);
    expect(seen).not.toContain(true);
    await act(async () => finish());
    expect(screen.queryByTestId('review-notation-text')).toBeNull();
    click('Export notation');
    const text = (screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value;
    expect(text).toContain('Blue');
    expect(text).not.toContain('Gold');
  });

  it('does not attribute the previous game’s clipboard write to a newly loaded game', async () => {
    const { pending, finish } = pendingCopy();
    restore.push(replaceProperty(navigator, 'clipboard', { writeText: () => pending }));
    const { rerender } = await openReview();
    expect((screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value).toContain(
      'Gold'
    );
    click('Copy RGN');
    await act(async () => {
      rerender(<GameReviewDialog load={recording('Blue')} onBack={jest.fn()} />);
    });
    expect(screen.queryByTestId('review-notation-text')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Copy RGN' })).toBeNull();
    click('Export notation');
    await act(async () => finish());
    expect((screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value).toContain(
      'Blue'
    );
    expect(screen.queryByText('Copied RGN')).toBeNull();
  });

  it('retires the export and pending copy across a failed read and explicit retry', async () => {
    const { pending, finish } = pendingCopy();
    restore.push(replaceProperty(navigator, 'clipboard', { writeText: () => pending }));
    const view = await openReview();
    const copy = screen.getByRole('button', { name: 'Copy RGN' });
    copy.focus();
    fireEvent.click(copy);
    const load = jest
      .fn()
      .mockRejectedValueOnce(new Error('read failed'))
      .mockImplementation(recording('Blue'));
    view.rerender(<GameReviewDialog load={load} onBack={jest.fn()} />);
    const again = await screen.findByRole('button', { name: 'Try again' });
    expect(screen.queryByTestId('review-notation-text')).toBeNull();
    const focusAfterFailure = document.activeElement;
    again.focus();
    fireEvent.click(again);
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    await act(async () => finish());
    const text = (screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value;
    expect(text).toContain('Blue');
    expect(text).not.toContain('Gold');
    expect(screen.queryByText('Copied RGN')).toBeNull();
    expect(load).toHaveBeenCalledTimes(2);
    expect(focusAfterFailure).toBe(screen.getByRole('heading', { name: 'Game review' }));
  });

  it('keeps the exact notation available and revokes a failed download before retry', async () => {
    const revoke = jest.fn();
    restore.push(
      replaceProperty(
        URL,
        'createObjectURL',
        jest.fn().mockReturnValueOnce('blob:first').mockReturnValueOnce('blob:retry')
      )
    );
    restore.push(replaceProperty(URL, 'revokeObjectURL', revoke));
    const download = jest
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementationOnce(() => {
        throw new Error('Downloads disabled');
      })
      .mockImplementation(() => {});
    await openReview();
    const text = (screen.getByTestId('review-notation-text') as HTMLTextAreaElement).value;
    click('Download .rgn');
    expect(revoke).toHaveBeenCalledWith('blob:first');
    expect(screen.getByRole('alert')).toHaveTextContent(/copy/i);
    expect(screen.getByTestId('review-notation-text')).toHaveValue(text);
    click('Download .rgn');
    expect(download).toHaveBeenCalledTimes(2);
    expect(revoke).toHaveBeenCalledWith('blob:retry');
    expect(screen.queryByRole('alert')).toBeNull();
  });
});
