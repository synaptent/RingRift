import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { RecoveryLineChoiceDialog } from '../../../src/client/components/RecoveryLineChoiceDialog';
import { positionToString, type Move } from '../../../src/shared/types/game';
import {
  applyRecoverySlide,
  enumerateRecoveryMoves,
  validateRecoverySlide,
  type RecoverySlideMove,
} from '../../../src/shared/engine/aggregates/RecoveryAggregate';
import { addMarker, createTestBoard, createTestGameState } from '../../utils/fixtures';

it('focuses a free slide and labels each distinct segment and payment with board coordinates', async () => {
  const onChoose = jest.fn();
  const row = [1, 2, 3, 4, 5].map((x) => ({ x, y: 3 }));
  const options: Pick<Move, 'id' | 'recoveryOption' | 'extractionStacks' | 'collapsePositions'>[] =
    [
      { id: 'pay1', recoveryOption: 1, extractionStacks: ['0,0'] },
      { id: 'pay2', recoveryOption: 1, extractionStacks: ['7,7'] },
      { id: 'free1', recoveryOption: 2, collapsePositions: row.slice(0, 4) },
      { id: 'free2', recoveryOption: 2, collapsePositions: row.slice(1) },
    ];
  const choices = options.map(
    (fields): Move => ({
      ...fields,
      type: 'recovery_slide',
      player: 1,
      recoveryMode: 'line',
      from: { x: 3, y: 2 },
      to: { x: 3, y: 3 },
      moveNumber: 1,
      thinkTime: 0,
      timestamp: new Date(0),
    })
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

it('distinguishes crossing lines with the same payment and a free segment', () => {
  const row = [1, 2, 3, 4].map((x) => ({ x, y: 3 }));
  const column = [1, 2, 3, 4, 5].map((y) => ({ x: 3, y }));
  const choices = [row, column, column.slice(0, 4)].map(
    (collapsePositions, i): Move => ({
      id: String(i),
      type: 'recovery_slide',
      player: 1,
      from: { x: 2, y: 2 },
      to: { x: 3, y: 3 },
      recoveryMode: 'line',
      recoveryOption: i === 2 ? 2 : 1,
      extractionStacks: i === 2 ? [] : ['7,7'],
      collapsePositions,
      moveNumber: 1,
      thinkTime: 0,
      timestamp: new Date(0),
    })
  );
  const onChoose = jest.fn();
  render(<RecoveryLineChoiceDialog boardType="square8" choices={choices} onChoose={onChoose} />);
  for (const [i, name] of [
    /h1.*b5, c5, d5, e5/i,
    /h1.*d7, d6, d5, d4, d3/i,
    /d7, d6, d5, d4.*this line costs no buried ring/i,
  ].entries()) {
    fireEvent.click(screen.getByRole('button', { name }));
    expect(onChoose.mock.lastCall?.[0]).toBe(choices[i]);
  }
  expect(onChoose).toHaveBeenCalledTimes(3);
});

describe('three-player Hex8 recovery costs', () => {
  const flag = 'RINGRIFT_RECOVERY_STACK_STRIKE_V1';
  const previous = process.env[flag];
  beforeAll(() => {
    process.env[flag] = '1';
  });
  afterAll(() => {
    if (previous === undefined) delete process.env[flag];
    else process.env[flag] = previous;
  });

  const hex = (x: number, y: number) => ({ x, y, z: -x - y });
  const from = hex(1, 0);
  const to = hex(0, 1); // f5
  const other = hex(2, 1); // f3

  function show(mode: NonNullable<Move['recoveryMode']>) {
    const board = createTestBoard('hex8');
    addMarker(board, from, 3);
    if (mode === 'line') {
      for (const y of [0, 2, 3]) addMarker(board, hex(0, y), 3);
    }
    const first = mode === 'stack_strike' ? to : hex(-2, 0);
    for (const [index, position] of [first, other].entries()) {
      board.stacks.set(positionToString(position), {
        position,
        rings: [index + 1, 3],
        controllingPlayer: index + 1,
        stackHeight: 2,
        capHeight: 1,
      });
    }
    const state = createTestGameState({
      boardType: 'hex8',
      board,
      numPlayers: 3,
      currentPlayer: 3,
      currentPhase: 'movement',
    });
    const choices = enumerateRecoveryMoves(state, 3).filter(
      (m) =>
        m.type === 'recovery_slide' &&
        m.from &&
        positionToString(m.from) === positionToString(from) &&
        positionToString(m.to) === positionToString(to)
    );
    expect(choices.map((m) => m.recoveryMode)).toEqual(Array(mode === 'line' ? 4 : 2).fill(mode));
    const onChoose = jest.fn();
    render(<RecoveryLineChoiceDialog boardType="hex8" choices={choices} onChoose={onChoose} />);

    expect(screen.getAllByRole('button')).toHaveLength(choices.length + 1);
    const paidLabels = new Map([
      [
        positionToString(first),
        mode === 'stack_strike' ? /pay one buried ring from f5/i : /pay one buried ring from e7/i,
      ],
      [positionToString(other), /pay one buried ring from f3/i],
    ]);
    const outcomes = choices.map((choice) => {
      if (!choice.from || !choice.extractionStacks) throw new Error('Incomplete recovery choice');
      const move: RecoverySlideMove = {
        ...choice,
        type: 'recovery_slide',
        from: choice.from,
        extractionStacks: choice.extractionStacks,
        ...(choice.recoveryOption && { option: choice.recoveryOption }),
      };
      expect(validateRecoverySlide(state, move).valid).toBe(true);
      const outcome = applyRecoverySlide(state, move);
      // The two free segments differ at the ends of the line, e5 and h5.
      const label =
        choice.recoveryOption === 2
          ? choice.collapsePositions?.some((p) => p.y === 0)
            ? /e5.*for free/i
            : /h5.*for free/i
          : paidLabels.get(choice.extractionStacks[0]);
      if (!label) throw new Error('Unknown recovery payment');
      const button = screen.getByRole('button', { name: label });
      fireEvent.click(button);
      expect(onChoose.mock.lastCall?.[0]).toBe(choice);
      return { button, outcome };
    });
    fireEvent.click(screen.getByRole('button', { name: 'Back to the board' }));
    expect(onChoose.mock.lastCall?.[0]).toBeNull();
    expect(onChoose).toHaveBeenCalledTimes(choices.length + 1);
    return outcomes;
  }

  it('shows whether both rings come from the struck stack', () => {
    const choices = show('stack_strike');
    const prompt = screen.getByRole('dialog');
    expect(prompt).toHaveAccessibleDescription(
      /sacrifice your marker on e4.*top ring (?:at|on) f5.*one of your buried rings/i
    );
    expect(prompt).not.toHaveAccessibleDescription(/slid|free|line/i);
    for (const { outcome } of choices) {
      expect(outcome.extractionCount).toBe(1);
      expect(outcome.nextState.board.markers.has(positionToString(from))).toBe(false);
      expect(outcome.nextState.board.markers.has(positionToString(to))).toBe(false);
    }

    const height = (i: number, key: string) =>
      choices[i].outcome.nextState.board.stacks.get(key)?.stackHeight ?? 0;
    const target = positionToString(to);
    const payment = positionToString(other);
    expect([height(0, target), height(0, payment)]).toEqual([0, 2]);
    expect([height(1, target), height(1, payment)]).toEqual([1, 1]);
    expect(choices[0].button).toHaveTextContent(/f5 loses two rings in all/i);
    expect(choices[1].button).toHaveTextContent(/f5 and f3 each lose one ring/i);
    for (const { button } of choices) expect(button).toHaveTextContent(/uses up your marker/i);
  });

  it('separates the free segment from any later territory costs', () => {
    const choices = show('line');
    expect(screen.getByRole('dialog')).toHaveAccessibleDescription(/marker from e4 to f5/i);
    expect(screen.getByRole('dialog')).not.toHaveAccessibleDescription(/sacrifice|top ring/i);
    for (const { button, outcome } of choices) {
      if (outcome.optionUsed === 2) {
        expect(outcome.extractionCount).toBe(0);
        expect(outcome.nextState.board.markers.size).toBe(1);
        expect(button).toHaveTextContent(/this line costs no buried ring/i);
      } else {
        expect(outcome.extractionCount).toBe(1);
        expect(outcome.nextState.board.markers.size).toBe(0);
        expect(button).toHaveTextContent(/whole line becomes your territory/i);
      }
    }
    expect(screen.queryByText(/keep all your buried rings/i)).toBeNull();
    expect(screen.getByRole('dialog')).toHaveAccessibleDescription(
      /seals off an area.*buried ring from outside it/i
    );
  });

  it('keeps the fallback distinct from a line or strike', () => {
    for (const { button, outcome } of show('fallback')) {
      expect(outcome.extractionCount).toBe(1);
      expect(outcome.nextState.board.markers.get(positionToString(to))?.player).toBe(3);
      expect(button).toHaveTextContent(/your marker moves. no line is made/i);
      expect(button).not.toHaveTextContent(/uses up|free|top ring/i);
    }
    expect(screen.getByRole('dialog')).toHaveAccessibleDescription(/marker from e4 to f5/i);
    expect(screen.getByRole('dialog')).not.toHaveAccessibleDescription(/sacrifice|top ring/i);
    expect(screen.getByRole('dialog')).toHaveAccessibleDescription(
      /seals off an area.*buried ring from outside it/i
    );
  });
});
