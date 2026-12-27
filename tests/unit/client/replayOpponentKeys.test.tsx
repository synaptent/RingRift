/** @jest-environment jsdom */
import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { HistoryPlaybackPanel } from '../../../src/client/components/HistoryPlaybackPanel';
import { chooseLocalAI } from '../../../src/client/utils/aiOpponent';

describe('opponent fallback while browsing history', () => {
  it.each(['ArrowLeft', 'ArrowRight', 'Home', 'End', 'Escape'])(
    'keeps %s inside the in-page choice',
    async (key) => {
      const seek = jest.fn();
      const exit = jest.fn();
      render(
        <HistoryPlaybackPanel
          totalMoves={12}
          currentMoveIndex={8}
          isViewingHistory
          onMoveIndexChange={seek}
          onExitHistoryView={exit}
          onEnterHistoryView={jest.fn()}
        />
      );
      const proto = HTMLDialogElement.prototype;
      const original = Object.getOwnPropertyDescriptor(proto, 'showModal');
      const controller = new AbortController();
      Object.defineProperty(proto, 'showModal', {
        configurable: true,
        value: () => {
          throw new DOMException('Blocked', 'InvalidStateError');
        },
      });
      try {
        const choice = chooseLocalAI('Level unavailable', 'Go back', controller.signal, false);
        const back = screen.getByRole('button', { name: 'Go back' });
        expect(document.activeElement).toBe(back);
        fireEvent.keyDown(back, { key });
        if (key !== 'Escape') {
          expect(back.isConnected).toBe(true);
          fireEvent.click(back);
        }
        expect(back.isConnected).toBe(false);
        await expect(choice).resolves.toBe(false);
        expect(seek).not.toHaveBeenCalled();
        expect(exit).not.toHaveBeenCalled();

        // Only the dialog's event was protected. The next press still works.
        fireEvent.keyDown(window, { key: 'ArrowLeft' });
        expect(seek).toHaveBeenCalledWith(7);
        fireEvent.keyDown(window, { key: 'Escape' });
        expect(exit).toHaveBeenCalledTimes(1);
      } finally {
        controller.abort();
        if (original) Object.defineProperty(proto, 'showModal', original);
        else Reflect.deleteProperty(proto, 'showModal');
      }
    }
  );
});
