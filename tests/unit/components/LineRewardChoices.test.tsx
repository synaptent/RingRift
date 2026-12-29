import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { LineRewardChoices } from '../../../src/client/components/game/LineRewardChoices';
import type { LineRewardChoice } from '../../../src/shared/types/game';

import {
  buildLineRewardChoice,
  groupLineDecisionOptions,
} from '../../../src/shared/engine/lineDecisionChoices';
import type { Move, Position } from '../../../src/shared/types/game';

function line(y: number) {
  const positions = Array.from({ length: 5 }, (_, x) => ({ x, y }));
  const move = (id: string, collapsedMarkers: Position[]): Move => ({
    id,
    type: 'choose_line_option',
    player: 1,
    to: positions[0],
    formedLines: [{ positions, player: 1, length: 5, direction: { x: 1, y: 0 } }],
    collapsedMarkers,
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  });
  const [group] = groupLineDecisionOptions([
    move('whole-' + y, positions),
    move('first', positions.slice(0, 4)),
    move('last', positions.slice(1)),
  ]);
  return buildLineRewardChoice(group, { id: 'line-reward', gameId: 'game', playerNumber: 1 });
}

describe('line reward choices during a live update', () => {
  it.each([
    ['Take all 5 spaces for a ring', 'Take all 5 spaces for a ring', 'whole-1'],
    ['Take 4 spaces for free (a8–d8)', 'Take 4 spaces for free (a7–d7)', 'first'],
  ])(
    'requires a new press for %s after a different line is offered',
    async (name, nextName, expected) => {
      const user = userEvent.setup();
      const answer = jest.fn();
      const view = (choice: LineRewardChoice) => (
        <LineRewardChoices
          boardType="square8"
          choice={choice}
          onSelect={(option) => answer(choice, option)}
        />
      );
      const { rerender } = render(view(line(0)));
      const button = (label = name) => screen.getByRole('button', { name: label });
      await user.pointer({ target: button(), keys: '[MouseLeft>]' });
      const replacement = line(1);
      rerender(view(replacement));
      const next = button(nextName);
      await user.pointer({ target: next, keys: '[/MouseLeft]' });
      expect(answer).not.toHaveBeenCalled();

      await user.click(next);
      expect(answer.mock.calls).toEqual([[replacement, expected]]);
    }
  );

  it('keeps the original press when only the parent renders again', async () => {
    const user = userEvent.setup();
    const choice = line(2);
    const answer = jest.fn();
    const view = () => (
      <LineRewardChoices boardType="square8" choice={choice} onSelect={(id) => answer(id)} />
    );
    const { rerender } = render(view());
    const button = () => screen.getByRole('button', { name: /b6–e6/ });
    await user.pointer({ target: button(), keys: '[MouseLeft>]' });
    rerender(view());
    await user.pointer({ target: button(), keys: '[/MouseLeft]' });
    expect(answer.mock.calls).toEqual([['last']]);
  });
});
