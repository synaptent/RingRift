import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { RingPlacementCountDialog } from '../../../src/client/components/RingPlacementCountDialog';

describe('RingPlacementCountDialog', () => {
  it.each([{ repeat: true }, { isComposing: true }, { keyCode: 229 }])(
    'prevents Enter from activating the count form during %j',
    (init) => {
      const onClose = jest.fn();
      const onConfirm = jest.fn();
      render(
        <RingPlacementCountDialog
          isOpen
          maxCount={3}
          legalCounts={[3, 1]}
          onClose={onClose}
          onConfirm={onConfirm}
        />
      );

      const input = screen.getByRole('spinbutton');
      for (const control of [input, ...screen.getAllByRole('button')]) {
        expect(fireEvent.keyDown(control, { key: 'Enter', ...init })).toBe(false);
      }
      expect(fireEvent.keyDown(input, { key: 'ArrowUp', repeat: true })).toBe(true);
      expect(onConfirm).not.toHaveBeenCalled();
      expect(onClose).not.toHaveBeenCalled();
    }
  );

  it('shows the default count and confirms valid input', async () => {
    const onClose = jest.fn();
    const onConfirm = jest.fn();

    render(
      <RingPlacementCountDialog
        isOpen={true}
        maxCount={5}
        defaultCount={2}
        isStackPlacement={false}
        onClose={onClose}
        onConfirm={onConfirm}
      />
    );

    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveTextContent('Place 1–5 rings');

    const input = screen.getByLabelText('Number of rings') as HTMLInputElement;
    expect(input.value).toBe('2');

    await waitFor(() => {
      expect(input).toHaveFocus();
    });

    fireEvent.change(input, { target: { value: '3' } });
    fireEvent.submit(input.closest('form')!);

    expect(onConfirm).toHaveBeenCalledWith(3);
    expect(onClose).not.toHaveBeenCalled();
  });

  it('rejects out-of-range input and renders an error', () => {
    const onClose = jest.fn();
    const onConfirm = jest.fn();

    render(
      <RingPlacementCountDialog
        isOpen={true}
        maxCount={2}
        defaultCount={2}
        isStackPlacement={false}
        onClose={onClose}
        onConfirm={onConfirm}
      />
    );

    const input = screen.getByLabelText('Number of rings') as HTMLInputElement;
    fireEvent.change(input, { target: { value: '3' } });
    fireEvent.submit(input.closest('form')!);

    expect(screen.getByRole('alert')).toHaveTextContent('Enter a number from 1 to 2.');
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it('calls onClose when Cancel is clicked', () => {
    const onClose = jest.fn();
    const onConfirm = jest.fn();

    render(
      <RingPlacementCountDialog
        isOpen={true}
        maxCount={4}
        defaultCount={1}
        isStackPlacement={true}
        onClose={onClose}
        onConfirm={onConfirm}
      />
    );

    fireEvent.click(screen.getByText('Cancel'));
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(onConfirm).not.toHaveBeenCalled();
  });
});

it('does not accept a gap in the permitted counts or a decimal', () => {
  const onConfirm = jest.fn();
  render(
    <RingPlacementCountDialog
      isOpen
      maxCount={3}
      legalCounts={[1, 3]}
      defaultCount={2}
      onConfirm={onConfirm}
      onClose={jest.fn()}
    />
  );
  const input = screen.getByLabelText('Number of rings') as HTMLInputElement;
  expect(input.value).toBe('1');
  for (const value of ['2', '1.5']) {
    fireEvent.change(input, { target: { value } });
    fireEvent.submit(input.closest('form')!);
    expect(onConfirm).not.toHaveBeenCalled();
  }
  fireEvent.change(input, { target: { value: '3' } });
  fireEvent.submit(input.closest('form')!);
  expect(onConfirm).toHaveBeenCalledWith(3);
});

it('submits the smaller legal placement when the server lists the larger one first', () => {
  const onConfirm = jest.fn();
  render(
    <RingPlacementCountDialog
      isOpen
      maxCount={3}
      legalCounts={[3, 1]}
      onClose={jest.fn()}
      onConfirm={onConfirm}
    />
  );
  const input = screen.getByRole('spinbutton');
  fireEvent.change(input, { target: { value: '1' } });
  const place = screen.getByRole('button', { name: 'Place' });
  expect(place).toBeEnabled();
  fireEvent.click(place);
  expect(onConfirm).toHaveBeenCalledWith(1);
  expect(input).toBeValid();
});

it('keeps the selected placement when the same legal placement counts arrive in a new order', () => {
  const show = (legalCounts: number[]) => (
    <RingPlacementCountDialog
      isOpen
      maxCount={3}
      legalCounts={legalCounts}
      onClose={jest.fn()}
      onConfirm={jest.fn()}
    />
  );
  const original = [3, 1, 3];
  const { rerender } = render(show(original));
  const input = screen.getByRole('spinbutton');
  expect(screen.getByText('Place 1 or 3 rings on this cell.')).toBeInTheDocument();
  expect(input).toHaveValue(1);
  expect(input).toHaveAttribute('step', '2');
  expect(original).toEqual([3, 1, 3]);
  fireEvent.change(input, { target: { value: '3' } });
  rerender(show([1, 3]));
  expect(input).toHaveValue(3);
  fireEvent.change(input, { target: { value: '2' } });
  expect(screen.getByRole('button', { name: 'Place' })).toBeDisabled();
});

it('only allows the offered single ring on a stack and never invents a missing count', () => {
  const confirm = jest.fn();
  const show = (legalCounts: number[]) => (
    <RingPlacementCountDialog
      isOpen
      isStackPlacement
      maxCount={3}
      legalCounts={legalCounts}
      onClose={jest.fn()}
      onConfirm={confirm}
    />
  );
  const { rerender } = render(show([3, 1]));
  const input = screen.getByRole('spinbutton');
  expect(input).toHaveValue(1);
  expect(input).toHaveAttribute('max', '1');
  fireEvent.change(input, { target: { value: '3' } });
  const place = screen.getByRole('button', { name: 'Place' });
  expect(place).toBeDisabled();
  fireEvent.click(place);
  expect(confirm).not.toHaveBeenCalled();
  rerender(show([]));
  expect(screen.getByText(/no legal placement/i)).toBeInTheDocument();
  expect(input).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Place' })).toBeDisabled();
});

describe('placing rings with a touch screen', () => {
  const match = window.matchMedia;
  beforeEach(() => {
    window.matchMedia = (query) => ({
      ...match.call(window, query),
      matches: query === '(pointer: coarse)',
    });
  });

  afterEach(() => {
    window.matchMedia = match;
  });

  it.each([
    { offered: [3, 2, 1], initial: 2 },
    { offered: [3, 1, 3], initial: 1 },
  ])('changes $offered without typing or placing until confirmed', ({ offered, initial }) => {
    const confirm = jest.fn();
    const close = jest.fn();
    const show = (counts: number[]) => (
      <RingPlacementCountDialog
        isOpen
        maxCount={3}
        legalCounts={counts}
        onClose={close}
        onConfirm={confirm}
      />
    );
    const { rerender } = render(show(offered));
    // Opening the numeric keyboard can cover the actions in landscape.
    expect(screen.getByRole('heading', { name: 'Place Rings' })).toHaveFocus();
    const input = screen.getByRole('spinbutton');
    const less = screen.getByRole('button', { name: 'Fewer rings' });
    const more = screen.getByRole('button', { name: 'More rings' });
    expect(input).toHaveValue(initial);
    fireEvent.click(more);
    expect(input).toHaveValue(3);
    expect(more).toBeDisabled();
    rerender(show([...offered].reverse()));
    expect(input).toHaveValue(3);
    fireEvent.click(less);
    expect(input).toHaveValue(initial);
    if (initial === 2) fireEvent.click(less);
    expect(input).toHaveValue(1);
    expect(less).toBeDisabled();
    expect(confirm).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Place' }));
    expect(confirm.mock.calls).toEqual([[1]]);
    expect(close).not.toHaveBeenCalled();
  });

  it('keeps typed counts editable and cancels without using a ring', () => {
    const confirm = jest.fn();
    const close = jest.fn();
    render(
      <RingPlacementCountDialog
        isOpen
        maxCount={3}
        legalCounts={[1, 3]}
        onClose={close}
        onConfirm={confirm}
      />
    );
    const input = screen.getByRole('spinbutton');
    fireEvent.change(input, { target: { value: '2' } });
    const form = input.closest('form');
    if (!form) throw new Error('Missing placement form');
    fireEvent.submit(form);
    expect(screen.getByRole('alert')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'More rings' }));
    expect(screen.queryByRole('alert')).toBeNull();
    expect(input).toHaveValue(3);
    expect(screen.getByRole('button', { name: 'Place' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(close).toHaveBeenCalledTimes(1);
    expect(confirm).not.toHaveBeenCalled();
  });
});
