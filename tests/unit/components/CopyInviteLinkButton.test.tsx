import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { CopyInviteLinkButton } from '../../../src/client/components/CopyInviteLinkButton';

describe('invite copy feedback', () => {
  const original = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const writeText = jest.fn<Promise<void>, [string]>();
  const invite = (code = 'a') => <CopyInviteLinkButton inviteCode={code} hostId="host" />;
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
    localStorage.setItem(
      'token',
      'test.' + btoa(JSON.stringify({ userId: 'host' })) + '.signature'
    );
    writeText.mockReset().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  });
  afterEach(() => {
    if (original) Object.defineProperty(navigator, 'clipboard', original);
    else Reflect.deleteProperty(navigator, 'clipboard');
    localStorage.removeItem('token');
    jest.useRealTimers();
  });

  function advance(ms: number) {
    act(() => {
      jest.advanceTimersByTime(ms);
    });
  }

  it.each(['succeed', 'fail'] as const)(
    'offers the link after a slow copy and keeps focus when permission requests %s late',
    async (finish) => {
      render(invite('a/b ?'));
      const pending = delayWrite();
      button().focus();
      await copy();
      advance(1499);
      expect(screen.queryByRole('textbox')).toBeNull();
      advance(1);
      expect(button()).toHaveFocus();
      const link = screen.getByRole('textbox', { name: /select and copy/i });
      const url = window.location.origin + '/join/a%2Fb%20%3F';
      expect(link).toHaveValue(url);
      expect(link).toHaveAttribute('readonly');
      link.focus();
      expect(link).toHaveProperty('selectionEnd', url.length);
      await act(async () => {
        pending[finish]();
      });
      expect(button()).toHaveTextContent(
        finish === 'succeed' ? 'Link copied' : 'Copy the invite link'
      );
      expect(link).toHaveFocus();
      advance(2000);
      expect(button()).toHaveTextContent('Copy the invite link');
      expect(link).toHaveFocus();
      expect(link).toHaveValue(url);
    }
  );

  it('starts a fresh wait on retry and ignores the first permission reply', async () => {
    render(invite());
    const first = delayWrite();
    await copy();
    advance(1000);
    delayWrite();
    await copy();
    advance(500);
    await act(async () => {
      first.succeed();
    });
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(button()).toHaveTextContent('Copy the invite link');
    advance(1000);
    expect(screen.getByRole('textbox')).toBeVisible();
  });

  it('cancels the pending fallback on a room change or unmount', async () => {
    const { rerender, unmount } = render(invite());
    const first = delayWrite();
    await copy();
    advance(100);
    expect(jest.getTimerCount()).toBe(1);
    rerender(invite('b'));
    expect(jest.getTimerCount()).toBe(0);
    await act(async () => {
      first.fail();
    });
    advance(1500);
    expect(screen.queryByRole('textbox')).toBeNull();
    delayWrite();
    await copy();
    advance(100);
    unmount();
    expect(jest.getTimerCount()).toBe(0);
  });

  it.each(['succeed', 'fail'] as const)(
    'clears the wait timer when quick permission requests %s',
    async (finish) => {
      render(invite());
      const pending = delayWrite();
      await copy();
      advance(100);
      await act(async () => {
        pending[finish]();
      });
      advance(1500);
      if (finish === 'succeed') {
        expect(screen.queryByRole('textbox')).toBeNull();
        expect(button()).toHaveTextContent('Link copied');
      } else {
        expect(screen.getByRole('textbox')).toBeVisible();
      }
      advance(500);
      expect(jest.getTimerCount()).toBe(0);
    }
  );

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
    expect(button()).toHaveTextContent('Copy the invite link');
  });

  it('ignores an older failure after successful retry', async () => {
    render(invite());
    const old = delayWrite();
    await copy();
    await copy();
    await act(async () => {
      old.fail();
    });
    expect(button()).toHaveTextContent('Link copied');
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('drops a previous host’s manual fallback when the same room changes hands', async () => {
    const { rerender } = render(invite());
    writeText.mockRejectedValueOnce(new Error('denied'));
    await copy();
    expect(screen.getByRole('textbox')).toBeVisible();
    localStorage.setItem('token', 'test.' + btoa(JSON.stringify({ userId: 'next' })) + '.sig');
    rerender(<CopyInviteLinkButton inviteCode="a" hostId="next" />);
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(button()).toHaveTextContent('Copy the invite link');
    await copy();
    expect(button()).toHaveTextContent('Link copied');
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
    expect(button()).toHaveTextContent('Link copied');
    rerender(invite());
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(button()).toHaveTextContent('Copy the invite link');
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
    expect(button()).toHaveTextContent('Link copied');
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(button()).toHaveTextContent('Copy the invite link');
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

  describe('manual invite visibility', () => {
    const originalScroll = Object.getOwnPropertyDescriptor(
      HTMLInputElement.prototype,
      'scrollIntoView'
    );
    const reveal = jest.fn();
    beforeEach(() => {
      reveal.mockClear();
      Object.defineProperty(HTMLInputElement.prototype, 'scrollIntoView', {
        configurable: true,
        value: reveal,
      });
    });
    afterEach(() => {
      if (originalScroll)
        Object.defineProperty(HTMLInputElement.prototype, 'scrollIntoView', originalScroll);
      else Reflect.deleteProperty(HTMLInputElement.prototype, 'scrollIntoView');
    });

    it('reveals the manual field once without moving focus or announcing the code', async () => {
      const { container } = render(invite('Old1-a_7'));
      const prompt = container.querySelector('[aria-live="polite"]');
      writeText.mockRejectedValueOnce(new Error('Denied'));
      button().focus();
      await copy();
      expect(reveal).toHaveBeenCalledWith({ block: 'nearest', inline: 'nearest' });
      expect(reveal.mock.contexts[0]).toBe(screen.getByRole('textbox'));
      expect(button()).toHaveFocus();
      expect(prompt).toHaveTextContent(/copy manually/i);
      expect(prompt).not.toHaveTextContent('Old1-a_7');
      await copy();
      advance(2000);
      expect(reveal).toHaveBeenCalledTimes(1);
    });

    it.each(['focus', 'scroll'])(
      'does not pull the player back after they move %s',
      async (action) => {
        render(
          <>
            {invite()}
            <a href="#elsewhere">Other room</a>
          </>
        );
        delayWrite();
        button().focus();
        await copy();
        if (action === 'focus') screen.getByRole('link').focus();
        else
          jest
            .spyOn(button(), 'getBoundingClientRect')
            .mockReturnValue({ ...button().getBoundingClientRect(), top: -200, bottom: -156 });
        advance(1500);
        expect(screen.getByRole('textbox')).toBeVisible();
        expect(reveal).not.toHaveBeenCalled();
      }
    );
  });
});
