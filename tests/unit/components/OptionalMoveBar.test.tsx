import React from 'react';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { OptionalMoveBar } from '../../../src/client/components/sandbox';

describe('OptionalMoveBar', () => {
  it.each([
    ['capture', "Don't capture"],
    ['territory', 'Leave it'],
    ['recovery', "Don't recover"],
  ] as const)('lets the player turn down an optional %s', async (step, label) => {
    const onDecline = jest.fn();
    render(<OptionalMoveBar step={step} onDecline={onDecline} />);

    await userEvent.click(screen.getByRole('button', { name: label }));

    expect(onDecline).toHaveBeenCalledTimes(1);
  });

  it('shows nothing when no optional step is on offer', () => {
    render(<OptionalMoveBar step={null} onDecline={jest.fn()} />);

    expect(screen.queryByRole('button')).not.toBeInTheDocument();
  });
});
