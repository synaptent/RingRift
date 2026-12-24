import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useLinkCopy } from '../../../src/client/hooks/useLinkCopy';

const PATH = '/sandbox?preset=sq8-1h-1ai';

function CopyLink() {
  const { copy, copied, manualLink } = useLinkCopy(PATH, { fallback: legacy });
  return (
    <>
      <button type="button" onClick={copy}>
        Copy
      </button>
      {copied && <p>Link copied</p>}
      {manualLink && (
        <input
          aria-label="Copy this link"
          value={manualLink}
          readOnly
          onFocus={(e) => e.currentTarget.select()}
        />
      )}
    </>
  );
}

const legacy = jest.fn<boolean, [string]>();

describe('link copying', () => {
  const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const write = jest.fn<Promise<void>, [string]>();
  const url = window.location.origin + PATH;
  const copied = () => screen.queryByText(/link copied/i);
  async function copy() {
    await act(async () => {
      fireEvent.click(screen.getByRole('button'));
    });
  }
  function delay() {
    let resolve!: () => void;
    let reject!: (err: Error) => void;
    write.mockReturnValueOnce(
      new Promise<void>((yes, no) => {
        resolve = yes;
        reject = no;
      })
    );
    return { resolve, reject };
  }
  beforeEach(() => {
    jest.useFakeTimers();
    write.mockReset().mockResolvedValue(undefined);
    legacy.mockReset().mockReturnValue(false);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: write },
    });
  });
  afterEach(() => {
    if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard);
    else Reflect.deleteProperty(navigator, 'clipboard');
    jest.useRealTimers();
  });

  it('renews the confirmation for two seconds after every success', async () => {
    render(<CopyLink />);
    await copy();
    expect(write).toHaveBeenCalledWith(url);
    act(() => {
      jest.advanceTimersByTime(1500);
    });
    await copy();
    act(() => {
      jest.advanceTimersByTime(1999);
    });
    expect(copied()).toBeInTheDocument();
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(copied()).toBeNull();
    expect(legacy).not.toHaveBeenCalled();
  });

  it.each(['missing', 'denied'])(
    'honors a successful fallback with %s clipboard access',
    async (reason) => {
      if (reason === 'missing') Reflect.deleteProperty(navigator, 'clipboard');
      else write.mockRejectedValueOnce(new Error('denied'));
      legacy.mockReturnValueOnce(true);
      render(<CopyLink />);
      await copy();
      expect(legacy).toHaveBeenCalledWith(url);
      expect(copied()).toBeInTheDocument();
    }
  );

  it('offers manual copy when the fallback is refused, then allows a retry', async () => {
    write.mockRejectedValueOnce(new Error('denied'));
    render(<CopyLink />);
    await copy();
    expect(copied()).toBeNull();
    const input = screen.getByRole('textbox', { name: /copy.*link/i });
    expect(input).toHaveValue(url);
    expect(input).toHaveAttribute('readonly');
    fireEvent.focus(input);
    expect(input).toHaveProperty('selectionEnd', url.length);
    await copy();
    expect(copied()).toBeInTheDocument();
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('does not attempt fallback for an older rejection', async () => {
    const old = delay();
    render(<CopyLink />);
    await copy();
    await copy();
    await act(async () => old.reject(new Error('late')));
    expect(legacy).not.toHaveBeenCalled();
    expect(copied()).toBeInTheDocument();
  });
  it('does not replace a newer manual link with a late success', async () => {
    const old = delay();
    render(<CopyLink />);
    await copy();
    write.mockRejectedValueOnce(new Error('denied'));
    await copy();
    await act(async () => old.resolve());
    expect(copied()).toBeNull();
    expect(screen.getByRole('textbox')).toHaveValue(url);
  });

  it('clears the timer and ignores outstanding copies after the control is gone', async () => {
    const view = render(<CopyLink />);
    await copy();
    const old = delay();
    await copy();
    view.unmount();
    await act(async () => old.reject(new Error('late')));
    jest.runAllTicks();
    expect(legacy).not.toHaveBeenCalled();
    expect(jest.getTimerCount()).toBe(0);
  });
});
