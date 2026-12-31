import { fireEvent, render, screen, within } from '@testing-library/react';
import { TurnGuidePanel } from '../../../src/client/components/game/TurnGuidePanel';

const guide = { title: 'Now move 3 or more spaces', text: 'Press a marked space.', topic: null };
const reason = 'That stack cannot land there. Press a marked space.';

it('keeps the ring count between the heading and changing feedback during a press', () => {
  const onChoose = jest.fn();
  const placement = { counts: [1, 2, 3], current: 3, onChoose };
  const panel = (warning?: string) => (
    <TurnGuidePanel phase="movement" guide={guide} placement={placement} warning={warning} />
  );
  const { rerender } = render(panel());
  const group = screen.getByRole('group', { name: 'Rings to place' });
  const two = within(group).getByRole('button', { name: '2' });
  const heading = screen.getByRole('heading', { name: guide.title });
  const precedes = (first: HTMLElement, second: HTMLElement) =>
    Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING);
  expect(precedes(heading, group)).toBe(true);
  expect(precedes(group, screen.getByText(guide.text))).toBe(true);
  rerender(panel(reason));
  expect(precedes(group, screen.getByText(reason))).toBe(true);
  expect(screen.getByRole('status').contains(screen.getByText(reason))).toBe(true);
  two.focus();
  fireEvent.pointerDown(two, { pointerType: 'touch' });
  rerender(panel());
  expect(screen.queryByText(reason)).toBeNull();
  expect(document.activeElement).toBe(two);
  expect(precedes(group, screen.getByText(guide.text))).toBe(true);
  expect(onChoose).not.toHaveBeenCalled();
  fireEvent.pointerUp(two, { pointerType: 'touch' });
  fireEvent.click(two);
  expect(onChoose).toHaveBeenCalledTimes(1);
  expect(onChoose).toHaveBeenCalledWith(2);
});

it('still reads the ordinary guide as one status when the count is fixed', () => {
  render(
    <TurnGuidePanel
      phase="movement"
      guide={guide}
      placement={{ counts: [1], current: 1, onChoose: jest.fn() }}
    />
  );
  expect(screen.queryByRole('group')).toBeNull();
  const status = screen.getByRole('status');
  expect(status.contains(screen.getByText(guide.title))).toBe(true);
  expect(status.contains(screen.getByText(guide.text))).toBe(true);
});

it('can withdraw a fixed placement before the wrapping move instructions', () => {
  const onCancel = jest.fn();
  render(
    <TurnGuidePanel
      phase="ring_placement"
      guide={guide}
      placement={{ counts: [1], current: 1, onChoose: jest.fn(), onCancel }}
    />
  );
  const cancel = screen.getByRole('button', { name: 'Take it back' });
  expect(screen.queryByRole('group')).toBeNull();
  expect(
    cancel.compareDocumentPosition(screen.getByText(guide.text)) & Node.DOCUMENT_POSITION_FOLLOWING
  ).toBeTruthy();
  fireEvent.click(cancel);
  expect(onCancel).toHaveBeenCalledTimes(1);
});
