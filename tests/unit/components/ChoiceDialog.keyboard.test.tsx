import userEvent from '@testing-library/user-event';
import { render, screen, fireEvent, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ChoiceDialog } from '../../../src/client/components/ChoiceDialog';
import type { LineOrderChoice } from '../../../src/shared/types/game';

const lineOrderChoice: LineOrderChoice = {
  id: 'choice-line-order',
  gameId: 'g1',
  playerNumber: 1,
  type: 'line_order',
  prompt: 'Choose which line to process first',
  timeoutMs: 12_000,
  options: [
    {
      lineId: 'line-a',
      markerPositions: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
        { x: 2, y: 2 },
      ],
      moveId: 'line-a-move',
    },
    {
      lineId: 'line-b',
      markerPositions: [
        { x: 0, y: 1 },
        { x: 1, y: 2 },
        { x: 2, y: 3 },
      ],
      moveId: 'line-b-move',
    },
  ],
};

describe('ChoiceDialog keyboard + cancel interactions', () => {
  it.each([
    ['reordered', 'choice-line-order'],
    ['renumbered', 'choice-line-order'],
    ['new', 'replacement'],
  ])('does not send a press started before a %s prompt replaced the options', async (kind, id) => {
    const user = userEvent.setup();
    const onSelectOption = jest.fn();
    const show = (choice: LineOrderChoice) => (
      <ChoiceDialog choice={choice} onSelectOption={onSelectOption} />
    );
    const { rerender } = render(show(lineOrderChoice));
    const [pressed] = screen.getAllByRole('option');
    await user.pointer({ target: pressed, keys: '[MouseLeft>]' });

    const options = [...lineOrderChoice.options].reverse();
    if (kind === 'renumbered') {
      options[0] = { ...options[0], lineId: 'line-a' };
      options[1] = { ...options[1], lineId: 'line-b' };
    }
    const replacement = { ...lineOrderChoice, id, options };
    rerender(show(replacement));
    const [first] = screen.getAllByRole('option');
    await user.pointer({ target: first, keys: '[/MouseLeft]' });
    expect(onSelectOption).not.toHaveBeenCalled();
    expect(first).toBeEnabled();

    await user.click(first);
    expect(onSelectOption).toHaveBeenCalledTimes(1);
    expect(onSelectOption).toHaveBeenCalledWith(replacement, replacement.options[0]);
  });

  it('prevents a held Enter from confirming the next prompt but accepts a fresh keypress', async () => {
    const user = userEvent.setup();
    const onSelectOption = jest.fn();
    const { rerender } = render(
      <ChoiceDialog choice={lineOrderChoice} onSelectOption={onSelectOption} />
    );
    await user.keyboard('{Enter>}');
    expect(onSelectOption).toHaveBeenCalledTimes(1);
    const replacement = { ...lineOrderChoice, id: 'next' };
    rerender(<ChoiceDialog choice={replacement} onSelectOption={onSelectOption} />);
    const [first] = screen.getAllByRole('option');
    expect(first).toHaveFocus();
    expect(fireEvent.keyDown(first, { key: 'Enter', repeat: true })).toBe(false);
    await user.keyboard('{/Enter}');
    expect(onSelectOption).toHaveBeenCalledTimes(1);
    await user.keyboard('{Enter}');
    expect(onSelectOption).toHaveBeenLastCalledWith(replacement, replacement.options[0]);
    expect(onSelectOption).toHaveBeenCalledTimes(2);
  });

  it('keeps a press on the same option across a countdown tick', async () => {
    const user = userEvent.setup();
    const onSelectOption = jest.fn();
    const show = (ms: number) => (
      <ChoiceDialog choice={lineOrderChoice} timeRemainingMs={ms} onSelectOption={onSelectOption} />
    );
    const { rerender } = render(show(12000));
    const [, second] = screen.getAllByRole('option');
    await user.pointer({ target: second, keys: '[MouseLeft>]' });
    rerender(show(11750));
    await user.pointer({ target: screen.getAllByRole('option')[1], keys: '[/MouseLeft]' });
    expect(onSelectOption).toHaveBeenCalledTimes(1);
    expect(onSelectOption).toHaveBeenCalledWith(lineOrderChoice, lineOrderChoice.options[1]);
  });

  it('keeps the selected line under the keyboard when the countdown updates', async () => {
    const user = userEvent.setup();
    const onSelectOption = jest.fn();
    const deadline = Date.now() + 12000;
    const choice = (remaining: number) => (
      <ChoiceDialog
        choice={lineOrderChoice}
        deadline={deadline}
        timeRemainingMs={remaining}
        onSelectOption={onSelectOption}
      />
    );
    const { rerender } = render(choice(12000));
    const [, second] = screen.getAllByRole('option');
    await user.keyboard('{ArrowDown}');
    rerender(choice(11750));
    expect(second).toHaveFocus();
    expect(second).toHaveAttribute('aria-selected', 'true');
    await user.keyboard('{Enter}');
    expect(onSelectOption).toHaveBeenCalledTimes(1);
    expect(onSelectOption).toHaveBeenCalledWith(lineOrderChoice, lineOrderChoice.options[1]);
  });

  it('cycles option focus with arrow keys and respects Escape to cancel', async () => {
    const onSelectOption = jest.fn();
    const onCancel = jest.fn();

    render(
      <ChoiceDialog
        choice={lineOrderChoice}
        choiceViewModel={undefined}
        deadline={Date.now() + 12_000}
        timeRemainingMs={12_000}
        isServerCapped={false}
        onSelectOption={onSelectOption}
        onCancel={onCancel}
      />
    );

    const dialog = screen.getByRole('dialog');
    const buttons = screen.getAllByRole('option');

    // Initial focus should be on the first option.
    expect(document.activeElement).toBe(buttons[0]);
    expect(buttons[0]).toHaveAttribute('aria-selected', 'true');

    // Spy on focus to verify navigation (JSDOM doesn't reliably update activeElement)
    const focusSpy = jest.spyOn(buttons[1], 'focus');

    // ArrowDown should move focus/selection to the next option.
    await act(async () => {
      fireEvent.keyDown(dialog, { key: 'ArrowDown' });
    });

    // Verify focus() was called on the next option
    expect(focusSpy).toHaveBeenCalled();
    focusSpy.mockRestore();

    // Escape should trigger onCancel.
    await act(async () => {
      fireEvent.keyDown(dialog, { key: 'Escape' });
    });
    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(onSelectOption).not.toHaveBeenCalled();
  });

  it('wraps focus to last option when pressing ArrowUp at the top', async () => {
    render(
      <ChoiceDialog
        choice={lineOrderChoice}
        choiceViewModel={undefined}
        deadline={Date.now() + 12_000}
        timeRemainingMs={12_000}
        isServerCapped={false}
        onSelectOption={jest.fn()}
        onCancel={jest.fn()}
      />
    );

    const dialog = screen.getByRole('dialog');
    const buttons = screen.getAllByRole('option');

    const lastIndex = buttons.length - 1;
    const lastFocusSpy = jest.spyOn(buttons[lastIndex], 'focus');

    await act(async () => {
      fireEvent.keyDown(dialog, { key: 'ArrowUp' });
    });

    expect(lastFocusSpy).toHaveBeenCalled();
    lastFocusSpy.mockRestore();
  });

  it('invokes onCancel when cancel button is clicked and does not submit options', () => {
    const onSelectOption = jest.fn();
    const onCancel = jest.fn();

    render(
      <ChoiceDialog
        choice={lineOrderChoice}
        choiceViewModel={undefined}
        deadline={Date.now() + 5_000}
        timeRemainingMs={5_000}
        isServerCapped={false}
        onSelectOption={onSelectOption}
        onCancel={onCancel}
      />
    );

    fireEvent.click(screen.getByText(/Cancel/i));
    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(onSelectOption).not.toHaveBeenCalled();
  });

  it('traps focus with Tab from last focusable back to first', async () => {
    render(
      <ChoiceDialog
        choice={lineOrderChoice}
        choiceViewModel={undefined}
        deadline={Date.now() + 12_000}
        timeRemainingMs={12_000}
        isServerCapped={false}
        onSelectOption={jest.fn()}
        onCancel={jest.fn()}
      />
    );

    const dialog = screen.getByRole('dialog');
    const optionButtons = screen.getAllByRole('option');
    const cancelButton = screen.getByText(/Cancel/i);

    // Move focus to the last focusable element (cancel button).
    cancelButton.focus();
    expect(document.activeElement).toBe(cancelButton);

    const firstFocusSpy = jest.spyOn(optionButtons[0], 'focus');

    await act(async () => {
      fireEvent.keyDown(dialog, { key: 'Tab' });
    });

    expect(firstFocusSpy).toHaveBeenCalled();
    firstFocusSpy.mockRestore();
  });

  it('traps focus with Shift+Tab from first focusable back to last', async () => {
    render(
      <ChoiceDialog
        choice={lineOrderChoice}
        choiceViewModel={undefined}
        deadline={Date.now() + 12_000}
        timeRemainingMs={12_000}
        isServerCapped={false}
        onSelectOption={jest.fn()}
        onCancel={jest.fn()}
      />
    );

    const dialog = screen.getByRole('dialog');
    const optionButtons = screen.getAllByRole('option');
    const cancelButton = screen.getByText(/Cancel/i);

    optionButtons[0].focus();
    expect(document.activeElement).toBe(optionButtons[0]);

    const cancelFocusSpy = jest.spyOn(cancelButton, 'focus');

    await act(async () => {
      fireEvent.keyDown(dialog, { key: 'Tab', shiftKey: true });
    });

    expect(cancelFocusSpy).toHaveBeenCalled();
    cancelFocusSpy.mockRestore();
  });

  it('resets focused option when the choice changes', async () => {
    const { rerender } = render(
      <ChoiceDialog
        choice={lineOrderChoice}
        choiceViewModel={undefined}
        deadline={Date.now() + 12_000}
        timeRemainingMs={12_000}
        isServerCapped={false}
        onSelectOption={jest.fn()}
        onCancel={jest.fn()}
      />
    );

    expect(screen.getByRole('dialog')).toBeVisible();
    const options = screen.getAllByRole('option');

    // Move focus to the second option via focus event (invokes onFocus handler).
    await act(async () => {
      fireEvent.focus(options[1]);
    });
    expect(options[1]).toHaveAttribute('aria-selected', 'true');

    // Rerender with a new choice id should reset selection to first option.
    const newChoice = { ...lineOrderChoice, id: 'choice-line-order-2' };
    rerender(
      <ChoiceDialog
        choice={newChoice}
        choiceViewModel={undefined}
        deadline={Date.now() + 12_000}
        timeRemainingMs={12_000}
        isServerCapped={false}
        onSelectOption={jest.fn()}
        onCancel={jest.fn()}
      />
    );

    const newOptions = screen.getAllByRole('option');
    expect(newOptions[0]).toHaveAttribute('aria-selected', 'true');
  });
});
