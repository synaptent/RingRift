import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { CopyInviteLinkButton } from '../../../src/client/components/CopyInviteLinkButton';

describe('invite copy feedback', () => {
  const original = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const writeText = jest.fn<Promise<void>, [string]>();
  const invite = (code = 'a') => <CopyInviteLinkButton inviteCode={code} />;
  const button = () => screen.getByRole('button');
  async function copy() {
    await act(async () => {
      fireEvent.click(button());
    });
  }
  function delayWrite() {
    let accept: () => void;
    let reject: () => void;
    const delayed = new Promise<void>((resolve, fail) => {
      accept = resolve;
      reject = () => fail(new Error('Denied'));
    });
    writeText.mockReturnValueOnce(delayed);
    return { succeed: () => accept(), fail: () => reject() };
  }

  beforeEach(() => {
    jest.useFakeTimers();
    writeText.mockReset().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  });
  afterEach(() => {
    if (original) Object.defineProperty(navigator, 'clipboard', original);
    else Reflect.deleteProperty(navigator, 'clipboard');
    jest.useRealTimers();
  });

  it('keeps the manual link after an older copy succeeds late', async () => {
    render(invite('a/b ?'));
    const old = delayWrite();
    await copy();
    writeText.mockRejectedValueOnce(new Error('Blocked'));
    await copy();
    await act(async () => {
      old.succeed();
    });
    const url = window.location.origin + '/join/a%2Fb%20%3F';
    expect(writeText).toHaveBeenLastCalledWith(url);
    const input = screen.getByRole('textbox');
    expect(input).toHaveValue(url);
    expect(input).toHaveAttribute('readonly');
    fireEvent.focus(input);
    expect(input).toHaveProperty('selectionEnd', url.length);
    expect(button()).toHaveTextContent('Copy Invite Link');
  });

  it('ignores an older failure after successful retry', async () => {
    render(invite());
    const old = delayWrite();
    await copy();
    await copy();
    await act(async () => {
      old.fail();
    });
    expect(button()).toHaveTextContent('Copied!');
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('ignores old results after switching rooms and returning', async () => {
    const { rerender } = render(invite());
    const old = delayWrite();
    await copy();
    rerender(invite('b'));
    await copy();
    await act(async () => {
      old.fail();
    });
    expect(button()).toHaveTextContent('Copied!');
    rerender(invite());
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(button()).toHaveTextContent('Copy Invite Link');
  });

  it('renews the full confirmation time for each successful copy', async () => {
    render(invite());
    await copy();
    act(() => {
      jest.advanceTimersByTime(1600);
    });
    await copy();
    act(() => {
      jest.advanceTimersByTime(1999);
    });
    expect(button()).toHaveTextContent('Copied!');
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(button()).toHaveTextContent('Copy Invite Link');
  });

  it('does not restore a previous manual fallback when a code returns', async () => {
    const { rerender } = render(invite());
    writeText.mockRejectedValueOnce(new Error('Blocked'));
    await copy();
    expect(screen.getByRole('textbox')).toBeVisible();
    rerender(invite('b'));
    rerender(invite());
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('clears confirmation timers on unmount', async () => {
    const { unmount } = render(invite());
    await copy();
    jest.runAllTicks();
    expect(jest.getTimerCount()).toBe(1);
    unmount();
    expect(jest.getTimerCount()).toBe(0);
  });
});
