import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ChoiceDialog } from '../../../src/client/components/ChoiceDialog';
import type { BoardType, LineRewardChoice, PlayerChoice } from '../../../src/shared/types/game';

function buildLineRewardChoice(): LineRewardChoice {
  return {
    id: 'choice-line-reward',
    gameId: 'g1',
    playerNumber: 1,
    type: 'line_reward_option',
    prompt: 'Choose line reward',
    timeoutMs: 20_000,
    options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
  };
}

describe('ChoiceDialog countdown + server cap styling', () => {
  describe('board names in the announced default', () => {
    function notice(choice: PlayerChoice, boardType: BoardType) {
      render(
        <ChoiceDialog
          boardType={boardType}
          choice={choice}
          deadline={Date.now() + 5000}
          timeRemainingMs={5000}
          onSelectOption={jest.fn()}
        />
      );
      return screen.getByText(/when time runs out/i);
    }

    it('names the announced segment even when another free one comes first', () => {
      const row = [1, 2, 3, 4, 5].map((x) => ({ x, y: 2 }));
      const choice = buildLineRewardChoice();
      choice.segments = [
        { optionId: 'right', positions: row.slice(1), isCollapseAll: false },
        { optionId: 'left', positions: row.slice(0, 4), isCollapseAll: false },
      ];
      const label = 'keep your rings and collapse 1,2 · 2,2 · 3,2 · 4,2';
      choice.timeoutAction = label;
      expect(notice(choice, 'square8')).toHaveTextContent('keep your rings and collapse b6–e6.');
      expect(choice.timeoutAction).toBe(label);
    });

    it('keeps joined line names in their actual order across the edge', () => {
      const positions = [6, 7, 0, 1].map((x) => ({ x, y: 2 }));
      const choice = buildLineRewardChoice();
      choice.segments = [{ optionId: 'wrapped', positions, isCollapseAll: false }];
      choice.timeoutAction = 'keep your rings and collapse 6,2 · 7,2 · 0,2 · 1,2';
      expect(notice(choice, 'square8')).toHaveTextContent('collapse g6, h6, a6, b6.');
    });

    it('matches a hex landing without substituting the jumped stack', () => {
      const choice: PlayerChoice = {
        ...buildLineRewardChoice(),
        type: 'capture_direction',
        timeoutAction: 'capture and land at -2,0,2',
        options: [
          {
            targetPosition: { x: -1, y: 0, z: 1 },
            landingPosition: { x: -2, y: 0, z: 2 },
            capturedCapHeight: 1,
          },
        ],
      };
      expect(notice(choice, 'hex8')).toHaveTextContent('capture and land at e7.');
    });

    it('keeps the announced ring count and uses the size of the board', () => {
      const choice: PlayerChoice = {
        ...buildLineRewardChoice(),
        type: 'ring_elimination',
        timeoutAction: 'remove 2 rings at 1,2',
        options: [
          {
            moveId: 'payment',
            stackPosition: { x: 1, y: 2 },
            totalHeight: 3,
            capHeight: 2,
            ringsToEliminate: 2,
          },
        ],
      };
      expect(notice(choice, 'square19')).toHaveTextContent('remove 2 rings at b17.');
    });

    it.each([
      ['claim the region at 1,2', 'claim the region at b6'],
      ['claim the region at 1,20', 'claim the region at 1,20'],
      ['decline the remaining territory', 'decline the remaining territory'],
      ['new wording at 1,2', 'new wording at 1,2'],
    ])('only translates an exact region announcement (%s)', (timeoutAction, expected) => {
      const choice: PlayerChoice = {
        ...buildLineRewardChoice(),
        type: 'region_order',
        timeoutAction,
        options: [
          {
            moveId: 'region',
            regionId: 'area',
            representativePosition: { x: 1, y: 2 },
            size: 3,
          },
        ],
      };
      expect(notice(choice, 'square8')).toHaveTextContent(expected + '.');
    });
  });

  it('renders countdown with warning severity and server-cap label', () => {
    const choice = buildLineRewardChoice();
    choice.timeoutAction = 'keep your rings';

    render(
      <ChoiceDialog
        choice={choice}
        choiceViewModel={undefined}
        deadline={Date.now() + 4_000}
        timeRemainingMs={4_000}
        isServerCapped={true}
        onSelectOption={jest.fn()}
      />
    );

    const countdown = screen.getByTestId('choice-countdown');
    expect(countdown).toBeInTheDocument();
    expect(screen.getByText(/when time runs out, the game will keep your rings/i)).toBeVisible();
    expect(countdown).toHaveAttribute('data-severity', 'warning');
    expect(countdown).toHaveAttribute('data-server-capped', 'true');
    expect(screen.getByText('Time left')).toBeInTheDocument();
    expect(screen.getByText(/4s/)).toBeInTheDocument();

    // Progress bar width should reflect 4s remaining out of 20s (≈20%).
    const bar = screen.getByTestId('choice-countdown-bar');
    expect(bar).toHaveStyle({ width: '20%' });
  });

  it('renders critical severity when countdown is near expiry', () => {
    const choice = buildLineRewardChoice();

    render(
      <ChoiceDialog
        choice={choice}
        choiceViewModel={undefined}
        deadline={Date.now() + 2_000}
        timeRemainingMs={2_000}
        isServerCapped={false}
        onSelectOption={jest.fn()}
      />
    );

    const countdown = screen.getByTestId('choice-countdown');
    expect(countdown).toHaveAttribute('data-severity', 'critical');
    expect(screen.getByText('Time left')).toBeInTheDocument();
    expect(screen.getByText(/2s/)).toBeInTheDocument();
  });

  it('shows no countdown when the time remaining is unknown', () => {
    const choice = buildLineRewardChoice();

    render(
      <ChoiceDialog
        choice={choice}
        choiceViewModel={undefined}
        deadline={Date.now() + 5_000}
        timeRemainingMs={null}
        isServerCapped={false}
        onSelectOption={jest.fn()}
      />
    );

    expect(screen.queryByTestId('choice-countdown')).not.toBeInTheDocument();
  });

  it('marks normal severity when plenty of time remains', () => {
    const choice = buildLineRewardChoice();

    render(
      <ChoiceDialog
        choice={choice}
        choiceViewModel={undefined}
        deadline={Date.now() + 20_000}
        timeRemainingMs={15_000}
        isServerCapped={false}
        onSelectOption={jest.fn()}
      />
    );

    const countdown = screen.getByTestId('choice-countdown');
    expect(countdown).toHaveAttribute('data-severity', 'normal');
    expect(countdown).toHaveTextContent('15s');
  });

  it('clamps progress bar between 0% and 100%', () => {
    const choice = buildLineRewardChoice();

    const { rerender } = render(
      <ChoiceDialog
        choice={choice}
        choiceViewModel={undefined}
        deadline={Date.now() + 25_000}
        timeRemainingMs={25_000} // greater than total timeout
        isServerCapped={false}
        onSelectOption={jest.fn()}
      />
    );

    let bar = screen.getByTestId('choice-countdown-bar');
    expect(bar).toHaveStyle({ width: '100%' });

    rerender(
      <ChoiceDialog
        choice={choice}
        choiceViewModel={undefined}
        deadline={Date.now() - 1_000}
        timeRemainingMs={-1_000} // negative time -> clamp to 0
        isServerCapped={false}
        onSelectOption={jest.fn()}
      />
    );

    bar = screen.getByTestId('choice-countdown-bar');
    expect(bar).toHaveStyle({ width: '0%' });
  });
});
