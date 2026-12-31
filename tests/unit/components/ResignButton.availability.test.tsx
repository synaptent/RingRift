import { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { ResignButton, type ResignButtonProps } from '../../../src/client/components/ResignButton';
import { useGlobalGameShortcuts } from '../../../src/client/hooks/useKeyboardNavigation';

function Controlled(props: ResignButtonProps) {
  const [open, setOpen] = useState(false);
  useGlobalGameShortcuts({ onResign: () => setOpen(true) });

  return (
    <ResignButton
      {...props}
      isConfirmOpen={open}
      onConfirmOpenChange={(next) => {
        props.onConfirmOpenChange?.(next);
        setOpen(next);
      }}
    />
  );
}

const openDialog = () => fireEvent.click(screen.getByTestId('resign-button'));

describe('resignation availability', () => {
  it.each(['disabled', 'isResigning'] as const)(
    'withdraws a controlled confirmation when %s becomes true',
    (reason) => {
      const props = { onResign: jest.fn(), onConfirmOpenChange: jest.fn() };
      const { rerender } = render(<Controlled {...props} />);
      openDialog();
      expect(screen.getByRole('alertdialog')).toBeTruthy();
      rerender(<Controlled {...props} {...{ [reason]: true }} />);
      expect(screen.queryByRole('alertdialog')).toBeNull();
      expect(props.onConfirmOpenChange).toHaveBeenLastCalledWith(false);
      expect(props.onResign).not.toHaveBeenCalled();

      rerender(<Controlled {...props} />);
      expect(screen.queryByRole('alertdialog')).toBeNull();
      openDialog();
      fireEvent.click(screen.getByTestId('resign-confirm-button'));
      expect(props.onResign).toHaveBeenCalledTimes(1);
    }
  );

  it('discards each blocked keyboard request before reconnection', () => {
    const props = { onResign: jest.fn(), onConfirmOpenChange: jest.fn() };
    const { rerender } = render(<Controlled {...props} disabled />);
    for (const key of ['r', 'R']) {
      fireEvent.keyDown(document.body, { key });
      expect(screen.queryByRole('alertdialog')).toBeNull();
    }
    expect(props.onConfirmOpenChange.mock.calls).toEqual([[false], [false]]);
    rerender(<Controlled {...props} />);
    expect(screen.queryByRole('alertdialog')).toBeNull();
    expect(props.onResign).not.toHaveBeenCalled();
    fireEvent.keyDown(document.body, { key: 'r' });
    expect(screen.getByRole('alertdialog')).toBeTruthy();
    fireEvent.click(screen.getByTestId('resign-cancel-button'));
    expect(props.onResign).not.toHaveBeenCalled();
  });

  it.each(['disabled', 'isResigning'] as const)(
    'discards local dialog state when %s becomes true',
    (reason) => {
      const onResign = jest.fn();
      const { rerender } = render(<ResignButton onResign={onResign} />);
      openDialog();
      expect(screen.getByRole('alertdialog')).toBeTruthy();
      rerender(<ResignButton onResign={onResign} {...{ [reason]: true }} />);
      expect(screen.queryByRole('alertdialog')).toBeNull();
      rerender(<ResignButton onResign={onResign} />);
      expect(screen.queryByRole('alertdialog')).toBeNull();
      expect(onResign).not.toHaveBeenCalled();
    }
  );

  it('does not send a close request for an already closed disabled button', () => {
    const onConfirmOpenChange = jest.fn();
    render(<Controlled onResign={jest.fn()} onConfirmOpenChange={onConfirmOpenChange} disabled />);
    openDialog();
    expect(onConfirmOpenChange).not.toHaveBeenCalled();
  });

  it.each(['resign-button', 'resign-cancel-button', 'resign-confirm-button'])(
    'requires a fresh key press when focus reaches %s',
    (id) => {
      render(<Controlled onResign={jest.fn()} />);
      if (id !== 'resign-button') openDialog();
      const button = screen.getByTestId(id);
      button.focus();

      for (const key of ['Enter', ' ']) {
        expect(fireEvent.keyDown(button, { key, repeat: true })).toBe(false);
        expect(fireEvent.keyDown(button, { key })).toBe(true);
      }
    }
  );

  it('still lets a connected player cancel and then confirm a fresh request', () => {
    const onResign = jest.fn();
    render(<Controlled onResign={onResign} />);
    openDialog();
    fireEvent.click(screen.getByTestId('resign-cancel-button'));
    expect(onResign).not.toHaveBeenCalled();
    openDialog();
    fireEvent.click(screen.getByTestId('resign-confirm-button'));
    expect(onResign).toHaveBeenCalledTimes(1);
  });
});
