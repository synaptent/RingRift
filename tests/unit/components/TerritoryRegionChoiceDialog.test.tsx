import userEvent from '@testing-library/user-event';
import { fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { TerritoryRegionChoiceDialog } from '../../../src/client/components/TerritoryRegionChoiceDialog';

const option = (regionId: string, spaces?: { x: number; y: number }[], size = spaces?.length) => ({
  regionId,
  size: size ?? 0,
  representativePosition: { x: 0, y: 0 },
  moveId: `move-${regionId}`,
  ...(spaces && { spaces }),
});

const small = option('small', [{ x: 5, y: 0 }]);
const big = option('big', [
  { x: 5, y: 0 },
  { x: 6, y: 0 },
  { x: 6, y: 1 },
]);

describe('TerritoryRegionChoiceDialog', () => {
  it('shows and names the spaces of each area', () => {
    render(
      <TerritoryRegionChoiceDialog
        isOpen
        options={[small, big]}
        boardType="square8"
        onClose={jest.fn()}
        onConfirm={jest.fn()}
      />
    );

    const first = screen.getByRole('button', { name: /^1 space ?: f8$/ });
    const second = screen.getByRole('button', { name: /^3 spaces ?: f8, g8, g7$/ });
    const marked = (button: HTMLElement) =>
      within(button).getByTestId('spaces-picture').querySelectorAll('[data-marked]').length;
    expect([marked(first), marked(second)]).toEqual([1, 3]);
  });

  it('starts with the question in view and lets the player reach either end', async () => {
    const user = userEvent.setup();
    const confirm = jest.fn();
    render(
      <TerritoryRegionChoiceDialog
        isOpen
        options={[small, big]}
        onClose={jest.fn()}
        onConfirm={confirm}
      />
    );
    expect(screen.getByRole('heading', { name: 'Which area?' })).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(confirm).not.toHaveBeenCalled();
    await user.tab({ shift: true });
    expect(screen.getByRole('button', { name: 'Back to the board' })).toHaveFocus();
    await user.tab();
    expect(screen.getByRole('button', { name: /^1 space/ })).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(confirm).toHaveBeenCalledWith(small);
  });

  it('claims the area that was picked, or goes back to the board', () => {
    const onConfirm = jest.fn();
    const onClose = jest.fn();
    render(
      <TerritoryRegionChoiceDialog
        isOpen
        options={[small, big]}
        onClose={onClose}
        onConfirm={onConfirm}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /^3 spaces/ }));
    expect(onConfirm).toHaveBeenCalledWith(big);
    fireEvent.click(screen.getByRole('button', { name: 'Back to the board' }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('says why each area can be claimed', () => {
    render(
      <TerritoryRegionChoiceDialog
        isOpen
        options={[small, big]}
        reasonFor={(spaces) => (spaces?.length === 1 ? 'nobody has a stack inside' : null)}
        onClose={jest.fn()}
        onConfirm={jest.fn()}
      />
    );

    expect(screen.getByRole('button', { name: /^1 space/ })).toHaveTextContent(
      'Claimable because nobody has a stack inside.'
    );
    expect(screen.getByRole('button', { name: /^3 spaces/ })).not.toHaveTextContent('Claimable');
  });

  it('still offers the areas when their spaces are not known', () => {
    render(
      <TerritoryRegionChoiceDialog
        isOpen
        options={[option('a', undefined, 4), option('b', undefined, 7)]}
        onClose={jest.fn()}
        onConfirm={jest.fn()}
      />
    );

    expect(screen.getByRole('button', { name: '4 spaces' })).toBeInTheDocument();
    expect(screen.queryByTestId('spaces-picture')).not.toBeInTheDocument();
  });
});

it.each(['claim', 'cancel'])(
  'ignores a %s started before an area choice was reissued',
  async (action) => {
    const user = userEvent.setup();
    const confirm = jest.fn();
    const close = jest.fn();
    const options = [small, big];
    const prompt = (offers: typeof options) => (
      <TerritoryRegionChoiceDialog
        isOpen
        options={offers}
        boardType="square8"
        onConfirm={confirm}
        onClose={close}
      />
    );
    const { rerender } = render(prompt(options));
    const buttons = () => screen.getAllByRole('button');
    const target = () => buttons()[action === 'claim' ? 1 : 2];
    const pressed = target();
    await user.pointer({ target: pressed, keys: '[MouseLeft>]' });
    rerender(prompt(options));
    expect(target()).toBe(pressed);
    rerender(prompt(options.slice()));
    await user.pointer({ target: target(), keys: '[/MouseLeft]' });
    expect(confirm).not.toHaveBeenCalled();
    expect(close).not.toHaveBeenCalled();
    expect(buttons()[0]).toHaveFocus();
    expect(fireEvent.keyDown(buttons()[0], { key: 'Enter', repeat: true })).toBe(false);
    await user.click(target());
    if (action === 'claim') expect(confirm).toHaveBeenCalledWith(options[1]);
    else expect(close).toHaveBeenCalledTimes(1);
  }
);
