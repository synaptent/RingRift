import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardControlsOverlay } from '../../../src/client/components/BoardControlsOverlay';
import { ChoiceDialog } from '../../../src/client/components/ChoiceDialog';
import { TeachingOverlay } from '../../../src/client/components/TeachingOverlay';
import { logRulesUxEvent, TEACHING_TOPICS_COPY } from '../../../src/client/utils/rulesUxTelemetry';

jest.mock('../../../src/client/utils/rulesUxTelemetry', () => {
  const actual = jest.requireActual('../../../src/client/utils/rulesUxTelemetry');
  return {
    ...actual,
    logRulesUxEvent: jest.fn().mockResolvedValue(undefined),
    newTeachingFlowId: jest.fn(() => 'test-flow-id'),
  };
});

describe('TeachingOverlay basic rendering', () => {
  it('renders when open and calls onClose', () => {
    const onClose = jest.fn();

    render(<TeachingOverlay topic="territory" isOpen={true} onClose={onClose} position="center" />);

    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /territory/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /close/i }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('explains how a marker can return the moving stack to a rival', () => {
    render(<TeachingOverlay topic="stack_movement" isOpen onClose={jest.fn()} />);

    const lesson = screen.getByRole('dialog');
    expect(lesson).toHaveTextContent('Landing on any marker costs the stack its top ring.');
    expect(lesson).toHaveTextContent('If that uncovers a rival’s ring, they get the stack.');
    expect(lesson).toHaveTextContent('You get credit for the ring you lose.');
    expect(lesson).toHaveTextContent('In a points game, no stacks at turn end means zero points.');
  });

  it('distinguishes a normal move from a jump in the movement lesson', () => {
    render(<TeachingOverlay topic="stack_movement" isOpen onClose={jest.fn()} />);

    const lesson = screen.getByRole('dialog');
    expect(lesson).toHaveTextContent('Stacks block a normal move.');
    expect(lesson).toHaveTextContent('A jump lands beyond one stack and takes its top ring.');
    expect(lesson).toHaveTextContent('Territory blocks both moves.');
    expect(lesson).toHaveTextContent('You can pass over markers.');
  });

  it.each(['capturing', 'chain_capture'] as const)(
    'explains how a marker can give the stack away and end the jumps in %s',
    (topic) => {
      render(<TeachingOverlay topic={topic} isOpen onClose={jest.fn()} />);

      const lesson = screen.getByRole('dialog');
      expect(lesson).toHaveTextContent(/landing on a marker costs your top ring/i);
      expect(lesson).toHaveTextContent(
        /if a rival’s ring is now on top, they get the stack and your jumps end/i
      );
      expect(lesson).toHaveTextContent(/the ring you lose counts as one out/i);
      expect(lesson).toHaveTextContent(
        /in a points game, that earns one point for each stack you own at the end of your turn/i
      );
    }
  );

  it('explains which stack can move with and without a placement', () => {
    render(<TeachingOverlay topic="stack_movement" isOpen={true} onClose={jest.fn()} />);

    const lesson = screen.getByRole('dialog');
    expect(lesson).toHaveTextContent(/if you placed a ring this turn, only that stack can move/i);
    expect(lesson).toHaveTextContent(/otherwise, pick one with your ring on top/i);
    expect(lesson).toHaveTextContent('You leave a marker behind.');
    expect(lesson).toHaveTextContent('may leave its top or bottom ring behind');
  });

  it('explains leaving a ring on joined sides, but not with joined corners', () => {
    const card = { topic: 'stack_movement' as const, isOpen: true, onClose: jest.fn() };
    const sides = { leaveRing: 'either', boardEdges: 'joined' } as const;
    const { rerender } = render(<TeachingOverlay {...card} rulesOptions={sides} />);
    expect(screen.getByRole('dialog')).toHaveTextContent('top or bottom ring');
    rerender(<TeachingOverlay {...card} rulesOptions={{ ...sides, territoryJoins: 'corners' }} />);
    expect(screen.getByRole('dialog')).toHaveTextContent('You leave a marker behind.');
    expect(screen.getByRole('dialog')).not.toHaveTextContent('top or bottom ring');
    rerender(<TeachingOverlay {...card} rulesOptions={{ leaveRing: 'jumps' }} />);
    expect(screen.getByRole('dialog')).toHaveTextContent('Only when it jumps');
  });

  it.each(['stack_movement', 'capturing', 'chain_capture'] as const)(
    'explains marker credit in %s and restores the ordinary lesson with joined corners',
    (topic) => {
      const card = { topic, isOpen: true, onClose: jest.fn() };
      const { rerender } = render(
        <TeachingOverlay {...card} rulesOptions={{ leaveRing: 'either' }} />
      );
      const lesson = screen.getByRole('dialog');
      expect(lesson).toHaveTextContent('top or bottom ring');
      expect(lesson).toHaveTextContent('counts for you even if it belongs to a rival');
      expect(lesson).not.toHaveTextContent(/costs your top ring|ring you lose/i);
      rerender(
        <TeachingOverlay
          {...card}
          rulesOptions={{ leaveRing: 'either', boardEdges: 'joined', territoryJoins: 'corners' }}
        />
      );
      const joined = screen.getByRole('dialog');
      expect(joined).not.toHaveTextContent('top or bottom ring');
      expect(joined).toHaveTextContent(
        topic === 'stack_movement' ? 'You leave a marker behind.' : 'costs your top ring'
      );
    }
  );

  it('closes on Escape key', () => {
    const onClose = jest.fn();

    render(<TeachingOverlay topic="territory" isOpen={true} onClose={onClose} position="center" />);

    fireEvent.keyDown(document, { key: 'Escape', code: 'Escape' });

    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('emits weird-state telemetry lifecycle and auto-selects related scenario', async () => {
    const onClose = jest.fn();
    const telemetryMock = logRulesUxEvent as jest.Mock;

    const weirdStateOverlayContext = {
      reasonCode: 'ANM_TERRITORY_NO_ACTIONS',
      rulesContext: 'territory_mini_region',
      boardType: 'square8',
      numPlayers: 2,
      overlaySessionId: 'overlay-session-1',
    } as const;

    const { rerender } = render(
      <TeachingOverlay
        topic="territory"
        isOpen={true}
        onClose={onClose}
        position="center"
        weirdStateOverlayContext={weirdStateOverlayContext}
      />
    );

    await waitFor(() => {
      expect(telemetryMock).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'weird_state_overlay_shown',
          overlaySessionId: 'overlay-session-1',
          reasonCode: 'ANM_TERRITORY_NO_ACTIONS',
          rulesContext: 'territory_mini_region',
        })
      );
    });

    await waitFor(() => {
      expect(telemetryMock).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'teaching_step_started',
          overlaySessionId: 'overlay-session-1',
          teachingFlowId: 'test-flow-id',
          rulesConcept: 'territory_mini_region',
          payload: expect.objectContaining({
            flowId: 'mini_region_intro',
            stepIndex: 1,
            topic: 'territory',
            startedAutomatically: true,
          }),
        })
      );
    });

    telemetryMock.mockClear();

    rerender(
      <TeachingOverlay
        topic="territory"
        isOpen={false}
        onClose={onClose}
        position="center"
        weirdStateOverlayContext={weirdStateOverlayContext}
      />
    );

    await waitFor(() => {
      expect(telemetryMock).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'weird_state_overlay_dismiss',
          overlaySessionId: 'overlay-session-1',
          rulesContext: 'territory_mini_region',
        })
      );
    });
  });
});

describe('teaching card alongside play', () => {
  const lesson = (close: () => void) => (
    <TeachingOverlay topic="line_bonus" isOpen onClose={close} position="bottom-right" />
  );

  it.each(['center', 'card'])(
    'names overlapping lessons after their own headings when the %s disappears first',
    (first) => {
      const close = jest.fn();
      const dismiss = jest.fn();
      const view = (card: boolean, center: boolean) => (
        <>
          <button>Board</button>
          {card && lesson(close)}
          <TeachingOverlay topic="territory" isOpen={center} onClose={dismiss} position="center" />
        </>
      );
      const { rerender } = render(view(true, false));
      const board = screen.getByRole('button', { name: 'Board' });
      const card = screen.getByRole('dialog', { name: /line/i });
      board.focus();
      rerender(view(true, true));
      const center = screen
        .getByRole('heading', { level: 2, name: /territory/i })
        .closest('[role="dialog"]');
      expect(center).toHaveAccessibleName(/territory/i);
      expect(card).toHaveAccessibleName(/line/i);
      const keepCard = first === 'center';
      if (!keepCard) {
        rerender(view(false, true));
        expect(card).not.toBeInTheDocument();
        expect(center).toHaveAccessibleName(/territory/i);
      }
      expect(center).toContainElement(document.activeElement as HTMLElement);
      fireEvent.keyDown(document.activeElement as HTMLElement, { key: 'Escape' });
      expect(dismiss).toHaveBeenCalledTimes(1);
      expect(close).not.toHaveBeenCalled();
      rerender(view(keepCard, false));
      expect(board).toHaveFocus();
      if (keepCard) expect(card).toHaveAccessibleName(/line/i);
    }
  );

  it('leaves focus and Escape with Controls until the player closes it', () => {
    const close = jest.fn();
    const dismiss = jest.fn();
    const view = (controls: boolean) => (
      <>
        <button>Board</button>
        {controls && <BoardControlsOverlay mode="sandbox" onClose={dismiss} />}
        {lesson(close)}
      </>
    );
    const { rerender } = render(view(false));
    const board = screen.getByText('Board');
    board.focus();
    rerender(view(true));
    const back = screen.getByTestId('board-controls-close-button');
    expect(back).toHaveFocus();
    fireEvent.keyDown(back, { key: 'Escape' });
    expect(dismiss).toHaveBeenCalledTimes(1);
    expect(close).not.toHaveBeenCalled();
    rerender(view(false));
    expect(board).toHaveFocus();
    fireEvent.keyDown(board, { key: 'Escape', repeat: true });
    expect(close).not.toHaveBeenCalled();
    fireEvent.keyDown(board, { key: 'Escape' });
    expect(close).toHaveBeenCalledTimes(1);
  });

  function requiredChoice(close: () => void, choose: () => void) {
    render(
      <>
        <ChoiceDialog
          choice={{
            id: 'reward',
            gameId: 'example',
            playerNumber: 1,
            type: 'line_reward_option',
            prompt: 'Choose a line reward',
            timeoutMs: 30000,
            options: [
              'option_1_collapse_all_and_eliminate',
              'option_2_min_collapse_no_elimination',
            ],
          }}
          onSelectOption={choose}
        />
        {lesson(close)}
      </>
    );
    return screen.getAllByRole('option')[0];
  }

  it('leaves a required line choice in front of the lesson', () => {
    // Jest does not load Tailwind. Include both the dialog and teaching layer utilities.
    const styles = document.createElement('style');
    styles.textContent =
      '.z-30 { z-index: 30 } .z-40 { z-index: 40 } [class~="z-[60]"] { z-index: 60 }';
    document.head.appendChild(styles);
    try {
      const option = requiredChoice(jest.fn(), jest.fn());
      const choice = option.closest('[role="presentation"]');
      const card = screen
        .getByRole('dialog', { name: TEACHING_TOPICS_COPY.line_bonus.heading })
        .closest('.fixed');
      if (!choice || !card) throw new Error('Missing choice or teaching overlay');
      expect(parseInt(getComputedStyle(card).zIndex, 10)).toBeLessThan(
        parseInt(getComputedStyle(choice).zIndex, 10)
      );
    } finally {
      styles.remove();
    }
  });

  it('does not dismiss the lesson underneath a mandatory choice', () => {
    const close = jest.fn();
    const choose = jest.fn();
    const option = requiredChoice(close, choose);
    fireEvent.keyDown(option, { key: 'Escape' });
    expect(close).not.toHaveBeenCalled();
    expect(choose).not.toHaveBeenCalled();
    expect(option).toHaveFocus();
    fireEvent.click(option);
    expect(choose).toHaveBeenCalledTimes(1);
  });

  it.each([{ repeat: true }, { isComposing: true }, { keyCode: 229 }, { altKey: true }])(
    'ignores a non-plain Escape (%j)',
    (properties) => {
      const close = jest.fn();
      render(lesson(close));
      fireEvent.keyDown(window, { key: 'Escape', ...properties });
      expect(close).not.toHaveBeenCalled();
    }
  );

  it.each(['bottom-right', 'center'] as const)(
    'keeps one visible Close action at the foot of a long %s lesson',
    (position) => {
      const close = jest.fn();
      render(<TeachingOverlay topic="ring_placement" isOpen onClose={close} position={position} />);
      const card = screen.getByRole('dialog');
      const button = screen.getByRole('button', { name: 'Close' });
      expect(card).toHaveClass('overflow-y-auto', 'overscroll-contain', 'wrap-anywhere');
      expect(button).toHaveTextContent('Close');
      expect(button).toHaveClass('sticky', 'bottom-0', 'min-h-11');
      expect(card.lastElementChild).toBe(button);
      fireEvent.click(button);
      expect(close).toHaveBeenCalledTimes(1);
    }
  );

  it('leaves the board clickable outside the teaching card', () => {
    const close = jest.fn();
    render(lesson(close));
    const card = screen.getByRole('dialog');
    expect(card.parentElement).toHaveClass('pointer-events-none');
    expect(card).toHaveClass('pointer-events-auto');
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(close).toHaveBeenCalledTimes(1);
  });

  it('respects an Escape already used on the board', () => {
    const close = jest.fn();
    render(
      <>
        <button onKeyDown={(e) => e.preventDefault()}>Board</button>
        {lesson(close)}
      </>
    );
    fireEvent.keyDown(screen.getByText('Board'), { key: 'Escape' });
    expect(close).not.toHaveBeenCalled();
  });

  it('leaves Escape to an open native dialog', () => {
    const close = jest.fn();
    render(
      <>
        <dialog open />
        {lesson(close)}
      </>
    );
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(close).not.toHaveBeenCalled();
  });
});
