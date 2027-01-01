import { fireEvent, render, screen } from '@testing-library/react';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import { GameTable } from '../../../src/client/components/game/GameTable';
import { MorePanel } from '../../../src/client/components/game/MorePanel';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { createTestGameState } from '../../utils/fixtures';

function table() {
  const play = jest.fn();
  const viewModel = toHUDViewModel(createTestGameState(), {
    connectionStatus: 'connected',
    lastHeartbeatAt: null,
    isSpectator: false,
  });
  render(
    <AccessibilityProvider>
      <GameTable
        viewModel={viewModel}
        nearPlayer={1}
        board={
          <button onTouchStart={play} onClick={play}>
            Place
          </button>
        }
        guide={<button onClick={play}>Two rings</button>}
        tools={
          <MorePanel open onToggle={() => {}} testId="tools">
            Help
          </MorePanel>
        }
      />
    </AccessibilityProvider>
  );
  const toggle = screen.getByText('More');
  tap(toggle.querySelector('svg')!, 1000);
  expect(screen.getByTestId('tools').hasAttribute('open')).toBe(false);
  return { play, toggle };
}

function tap(target: Element, time: number, x = 160, hold = 0) {
  for (const type of ['pointerdown', 'touchstart', 'click']) {
    const event = new MouseEvent(type, { bubbles: true, detail: 1, clientX: x, clientY: 110 });
    Object.defineProperty(event, 'timeStamp', { value: type === 'click' ? time + hold : time });
    fireEvent(target, event);
  }
}

it.each(['Place', 'Two rings'])(
  'closing More twice cannot trigger %s after the page shrinks',
  (label) => {
    const { play } = table();
    tap(screen.getByText(label), 1080, 162, 400);
    expect(play).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText(label));
    expect(play).toHaveBeenCalledTimes(1);
  }
);

it.each([
  [1080, 198],
  [1300, 160],
])('allows a distinct choice at %i ms and x=%i', (time, x) => {
  const { play } = table();
  tap(screen.getByText('Two rings'), time, x);
  expect(play).toHaveBeenCalledTimes(1);
});

it('can reopen More immediately when the toggle stays under the finger', () => {
  const { toggle } = table();
  tap(toggle, 1080);
  expect(screen.getByTestId('tools').hasAttribute('open')).toBe(true);
});
