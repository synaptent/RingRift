import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { RecoveryLineChoiceDialog } from '../../../src/client/components/RecoveryLineChoiceDialog';
import type { Move } from '../../../src/shared/types/game';

it('focuses a free slide and labels each distinct segment and payment with board coordinates', async () => {
  const onChoose = jest.fn();
  const row = [1, 2, 3, 4, 5].map((x) => ({ x, y: 3 }));
  const choices = [
    { id: 'pay1', recoveryOption: 1, extractionStacks: ['0,0'] },
    { id: 'pay2', recoveryOption: 1, extractionStacks: ['7,7'] },
    { id: 'free1', recoveryOption: 2, collapsePositions: row.slice(0, 4) },
    { id: 'free2', recoveryOption: 2, collapsePositions: row.slice(1) },
  ].map(
    (fields) =>
      ({
        ...fields,
        type: 'recovery_slide',
        player: 1,
        recoveryMode: 'line',
        from: { x: 3, y: 2 },
        to: { x: 3, y: 3 },
      }) as Move
  );
  render(<RecoveryLineChoiceDialog boardType="square8" choices={choices} onChoose={onChoose} />);
  const free = screen.getByRole('button', { name: /b5.*e5 for free/ });
  await waitFor(() => expect(free).toHaveFocus());
  for (const [i, name] of [
    /pay.*a8/i,
    /pay.*h1/i,
    /b5.*e5 for free/,
    /c5.*f5 for free/,
  ].entries()) {
    fireEvent.click(screen.getByRole('button', { name }));
    expect(onChoose).toHaveBeenLastCalledWith(choices[i]);
  }
  fireEvent.click(screen.getByText('Back to the board'));
  expect(onChoose).toHaveBeenLastCalledWith(null);
  expect(onChoose).toHaveBeenCalledTimes(5);
});

it('names each line when the slide completes more than one', () => {
  const onChoose = jest.fn();
  const row = [1, 2, 3, 4].map((x) => ({ x, y: 3 }));
  const column = [1, 2, 3, 4].map((y) => ({ x: 3, y }));
  const choices = [row, column].map(
    (line, i) =>
      ({
        id: `line${i + 1}`,
        type: 'recovery_slide',
        player: 1,
        recoveryMode: 'line',
        recoveryOption: 1,
        extractionStacks: ['7,7'],
        collapsePositions: line,
        from: { x: 2, y: 2 },
        to: { x: 3, y: 3 },
      }) as Move
  );
  render(<RecoveryLineChoiceDialog boardType="square8" choices={choices} onChoose={onChoose} />);
  expect(screen.getByText(/more than one line/i)).toBeInTheDocument();
  // Each picture marks its own line among the squares of both.
  const pictures = screen.getAllByTestId('spaces-picture');
  expect(pictures.map((p) => p.querySelectorAll('rect').length)).toEqual([7, 7]);
  expect(pictures.map((p) => p.querySelectorAll('[data-marked]').length)).toEqual([4, 4]);
  fireEvent.click(screen.getByRole('button', { name: /b5, c5, d5, e5/ }));
  expect(onChoose).toHaveBeenLastCalledWith(choices[0]);
  fireEvent.click(screen.getByRole('button', { name: /d7, d6, d5, d4/ }));
  expect(onChoose).toHaveBeenLastCalledWith(choices[1]);
});
