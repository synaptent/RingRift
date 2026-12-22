/**
 * Safety & correctness regression tests for:
 * - src/client/components/SpectatorHUD.tsx
 * - src/client/components/LineRewardPanel.tsx
 * - src/client/components/AIDifficultySelector.tsx
 *
 * @jest-environment jsdom
 */

import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { SpectatorHUD } from '../../../src/client/components/SpectatorHUD';
import { LineRewardPanel } from '../../../src/client/components/LineRewardPanel';
import {
  AIDifficultyBadge,
  AIDifficultySelector,
} from '../../../src/client/components/AIDifficultySelector';
import type { GamePhase, LineRewardChoice, Player } from '../../../src/shared/types/game';

const players: Player[] = [
  {
    id: 'p1',
    username: 'Alice',
    type: 'human',
    playerNumber: 1,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  },
];

describe('SpectatorHUD safety regressions', () => {
  it('does not crash on unknown or Object.prototype connectionStatus, phase, or activeChoice.type', () => {
    expect(() =>
      render(
        <SpectatorHUD
          phase={'toString' as unknown as GamePhase}
          players={players}
          currentPlayerNumber={1}
          turnNumber={1}
          moveNumber={1}
          moveHistory={[]}
          evaluationHistory={[]}
          connectionStatus={'toString' as unknown as 'disconnected'}
          activeChoice={{
            type: 'toString',
            playerNumber: 1,
            timeRemaining: 15,
          }}
        />
      )
    ).not.toThrow();

    expect(screen.getByTestId('spectator-hud')).toBeInTheDocument();
    expect(screen.getByTestId('spectator-choice-banner')).toHaveTextContent('Making a decision');
  });

  it('guards NaN/Infinity activeChoice.timeRemaining and clamps negative countdowns to 0s', () => {
    const { container, rerender } = render(
      <SpectatorHUD
        phase="movement"
        players={players}
        currentPlayerNumber={1}
        turnNumber={1}
        moveNumber={1}
        moveHistory={[]}
        evaluationHistory={[]}
        activeChoice={{
          type: 'line_reward',
          playerNumber: 1,
          timeRemaining: Number.NaN,
        }}
      />
    );
    expect(container.textContent).not.toContain('NaNs');

    rerender(
      <SpectatorHUD
        phase="movement"
        players={players}
        currentPlayerNumber={1}
        turnNumber={1}
        moveNumber={1}
        moveHistory={[]}
        evaluationHistory={[]}
        activeChoice={{
          type: 'line_reward',
          playerNumber: 1,
          timeRemaining: -4,
        }}
      />
    );
    expect(screen.getByTestId('spectator-choice-banner')).toHaveTextContent('0s');
    expect(container.textContent).not.toContain('-4s');
  });
});

describe('LineRewardPanel safety regressions', () => {
  it('handles segments with missing positions arrays without throwing TypeError', () => {
    const choice = {
      id: 'c1',
      gameId: 'g1',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'Choose line reward',
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
      segments: [
        {
          optionId: 'option_1_collapse_all_and_eliminate',
          isCollapseAll: true,
          positions: undefined,
        },
        {
          optionId: 'option_2_min_collapse_no_elimination',
          isCollapseAll: false,
          positions: undefined,
        },
      ],
    } as unknown as LineRewardChoice;

    expect(() => render(<LineRewardPanel choice={choice} onSelect={jest.fn()} />)).not.toThrow();
    expect(screen.getByRole('region', { name: /overlength line choice/i })).toBeInTheDocument();
  });
});

describe('AIDifficultySelector safety regressions', () => {
  it('does not call onChange on keyboard navigation when disabled is true', () => {
    const onChange = jest.fn();
    render(<AIDifficultySelector value={5} onChange={onChange} playerNumber={1} disabled={true} />);

    const slider = screen.getByRole('slider');
    fireEvent.keyDown(slider, { key: 'ArrowRight' });
    fireEvent.keyDown(slider, { key: 'ArrowLeft' });
    fireEvent.keyDown(slider, { key: 'Home' });
    fireEvent.keyDown(slider, { key: 'End' });

    expect(onChange).not.toHaveBeenCalled();
  });

  it('clamps out-of-range values to [1, 10] during keyboard navigation', () => {
    const onChange = jest.fn();
    const { rerender } = render(
      <AIDifficultySelector value={15} onChange={onChange} playerNumber={1} />
    );

    const slider = screen.getByRole('slider');
    fireEvent.keyDown(slider, { key: 'ArrowLeft' });
    expect(onChange).toHaveBeenLastCalledWith(9);

    onChange.mockClear();
    rerender(<AIDifficultySelector value={0} onChange={onChange} playerNumber={1} />);
    fireEvent.keyDown(screen.getByRole('slider'), { key: 'ArrowRight' });
    expect(onChange).toHaveBeenLastCalledWith(2);
  });

  it('preserves quick-select button DOM node identity across value updates (no inline component remount)', () => {
    const onChange = jest.fn();
    const { rerender } = render(
      <AIDifficultySelector value={2} onChange={onChange} playerNumber={1} />
    );

    const d4Before = screen.getByRole('button', { name: /^D4$/i });
    rerender(<AIDifficultySelector value={4} onChange={onChange} playerNumber={1} />);
    const d4After = screen.getByRole('button', { name: /^D4$/i });

    expect(d4After).toBe(d4Before);
  });

  it('ignores non-numeric select values in compact selector and AIDifficultyBadge', () => {
    const onChange = jest.fn();
    const { rerender } = render(
      <AIDifficultySelector value={5} onChange={onChange} playerNumber={1} compact={true} />
    );
    fireEvent.change(screen.getByRole('combobox'), { target: { value: '' } });
    expect(onChange).not.toHaveBeenCalled();

    rerender(<AIDifficultyBadge value={5} onChange={onChange} />);
    fireEvent.change(screen.getByRole('combobox'), { target: { value: '' } });
    expect(onChange).not.toHaveBeenCalled();
  });
});
