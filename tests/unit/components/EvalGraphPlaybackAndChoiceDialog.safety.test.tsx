/**
 * Safety & correctness regression tests for:
 * - src/client/components/EvaluationGraph.tsx
 * - src/client/components/HistoryPlaybackPanel.tsx
 * - src/client/components/ChoiceDialog.tsx
 *
 * @jest-environment jsdom
 */

import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { EvaluationGraph } from '../../../src/client/components/EvaluationGraph';
import { HistoryPlaybackPanel } from '../../../src/client/components/HistoryPlaybackPanel';
import { ChoiceDialog } from '../../../src/client/components/ChoiceDialog';
import type { LineRewardChoice, Player } from '../../../src/shared/types/game';
import type { PositionEvaluationPayload } from '../../../src/shared/types/websocket';

const players: Player[] = [
  {
    id: 'p1',
    username: 'Alice',
    type: 'human',
    playerNumber: 1,
    isReady: true,
    timeRemaining: 600,
    ringsInHand: 5,
    eliminatedRings: 0,
    territorySpaces: 0,
  },
  {
    id: 'p2',
    username: 'Bob',
    type: 'human',
    playerNumber: 2,
    isReady: true,
    timeRemaining: 600,
    ringsInHand: 5,
    eliminatedRings: 0,
    territorySpaces: 0,
  },
];

describe('EvaluationGraph safety regressions', () => {
  it('does not crash with a Rules-of-Hooks violation when transitioning between empty and populated history', () => {
    const consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
    const history: PositionEvaluationPayload['data'][] = [
      {
        moveNumber: 1,
        gameId: 'test',
        boardType: 'square8',
        engineProfile: 'test',
        evaluationScale: 'zero_sum_margin',
        perPlayer: {
          1: { totalEval: 1.5, territoryEval: 0.5, ringEval: 1.0 },
          2: { totalEval: -1.5, territoryEval: -0.5, ringEval: -1.0 },
        },
      },
      {
        moveNumber: 2,
        gameId: 'test',
        boardType: 'square8',
        engineProfile: 'test',
        evaluationScale: 'zero_sum_margin',
        perPlayer: {
          1: { totalEval: 2.5, territoryEval: 1.0, ringEval: 1.5 },
          2: { totalEval: -2.5, territoryEval: -1.0, ringEval: -1.5 },
        },
      },
    ];

    const { rerender, container } = render(
      <EvaluationGraph evaluationHistory={[]} players={players} />
    );
    expect(screen.getByText('No evaluation data available yet.')).toBeInTheDocument();

    // Transition [] -> [entry1, entry2] previously crashed React ("Rendered more hooks")
    expect(() =>
      rerender(<EvaluationGraph evaluationHistory={history} players={players} />)
    ).not.toThrow();
    expect(container.querySelectorAll('path[stroke]').length).toBe(2);

    // Transition back to [] must also not crash
    expect(() =>
      rerender(<EvaluationGraph evaluationHistory={[]} players={players} />)
    ).not.toThrow();
    expect(screen.getByText('No evaluation data available yet.')).toBeInTheDocument();

    consoleErrorSpy.mockRestore();
  });

  it('sanitizes non-finite evals, missing perPlayer, and small height without emitting NaN SVG paths', () => {
    const dirtyHistory = [
      null,
      { moveNumber: 0, perPlayer: { 1: null } },
      {
        moveNumber: 1,
        perPlayer: {
          1: { totalEval: Number.NaN, territoryEval: 0, ringEval: 0 },
        },
      },
      {
        moveNumber: 2,
        perPlayer: {
          1: { totalEval: Number.POSITIVE_INFINITY, territoryEval: 0, ringEval: 0 },
        },
      },
      {
        moveNumber: 3,
        perPlayer: undefined,
      },
    ] as unknown as PositionEvaluationPayload['data'][];

    const { container } = render(
      <EvaluationGraph evaluationHistory={dirtyHistory} players={players} height={30} />
    );

    const svg = container.querySelector('svg');
    expect(svg).toBeInTheDocument();
    expect(svg?.getAttribute('viewBox')).not.toContain('-');
    expect(svg?.getAttribute('viewBox')).not.toContain('NaN');
    container.querySelectorAll('path[stroke]').forEach((pathEl) => {
      expect(pathEl.getAttribute('d')).not.toContain('NaN');
    });
  });
});

describe('HistoryPlaybackPanel safety regressions', () => {
  it('renders nothing for non-positive or non-finite totalMoves instead of broken negative/NaN bounds', () => {
    const { container, rerender } = render(
      <HistoryPlaybackPanel
        totalMoves={-2}
        currentMoveIndex={0}
        isViewingHistory={true}
        onMoveIndexChange={jest.fn()}
        onExitHistoryView={jest.fn()}
        onEnterHistoryView={jest.fn()}
      />
    );
    expect(container.firstChild).toBeNull();

    rerender(
      <HistoryPlaybackPanel
        totalMoves={Number.NaN}
        currentMoveIndex={0}
        isViewingHistory={true}
        onMoveIndexChange={jest.fn()}
        onExitHistoryView={jest.fn()}
        onEnterHistoryView={jest.fn()}
      />
    );
    expect(container.firstChild).toBeNull();
  });

  it('does not start playback via Space key when at end of live history (matching disabled Play button)', () => {
    const onMoveIndexChange = jest.fn();
    render(
      <HistoryPlaybackPanel
        totalMoves={5}
        currentMoveIndex={5}
        isViewingHistory={true}
        reviewOnly={false}
        onMoveIndexChange={onMoveIndexChange}
        onExitHistoryView={jest.fn()}
        onEnterHistoryView={jest.fn()}
      />
    );

    expect(screen.getByRole('button', { name: /play/i })).toBeDisabled();
    fireEvent.keyDown(window, { key: ' ' });
    expect(screen.getByRole('button', { name: /play/i })).toBeInTheDocument();
    expect(onMoveIndexChange).not.toHaveBeenCalled();
  });
});

describe('ChoiceDialog safety regressions', () => {
  it('treats NaN/Infinity timeRemainingMs and non-positive timeoutMs as unknown instead of rendering NaNs', () => {
    const choice: LineRewardChoice = {
      id: 'choice-nan',
      gameId: 'g1',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'Choose reward',
      timeoutMs: Number.NaN,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    };

    render(
      <ChoiceDialog
        choice={choice}
        deadline={Date.now() + 5000}
        timeRemainingMs={Number.NaN}
        onSelectOption={jest.fn()}
      />
    );

    const countdown = screen.getByTestId('choice-countdown');
    expect(countdown.textContent).not.toContain('NaN');
    expect(screen.getByText(/Choice timeout active/i)).toBeInTheDocument();
  });
});
