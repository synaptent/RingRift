import {
  buildLineRewardChoice,
  chooseLineDecisionMove,
  groupLineDecisionOptions,
} from '../../src/shared/engine/lineDecisionChoices';
import type { Move, PlayerChoice } from '../../src/shared/types/game';

const line = (y: number, len: number) => Array.from({ length: len }, (_, x) => ({ x, y }));
const mk = (id: string, y: number, len: number, collapsed: number, type = 'choose_line_option') =>
  ({
    id,
    type,
    player: 1,
    to: { x: 0, y },
    formedLines: [{ positions: line(y, len), player: 1, length: len, direction: { x: 1, y: 0 } }],
    collapsedMarkers: line(y, collapsed),
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  }) as unknown as Move;

const base = { gameId: 'g', playerNumber: 1, makeId: (k: string) => k };

describe('line decision choices', () => {
  const exact = mk('exact', 3, 4, 4, 'process_line');
  const all = mk('all', 0, 5, 5);
  const segA = mk('segA', 0, 5, 4);
  const segB = { ...mk('segB', 0, 5, 4), collapsedMarkers: line(0, 5).slice(1) } as Move;

  it('groups moves by line', () => {
    const groups = groupLineDecisionOptions([exact, all, segA, segB]);
    expect(groups.map((g) => g.moves.map((m) => m.id))).toEqual([
      ['exact'],
      ['all', 'segA', 'segB'],
    ]);
  });

  it('builds one reward option and segment per move', () => {
    const [, over] = groupLineDecisionOptions([exact, all, segA, segB]);
    const c = buildLineRewardChoice(over, { id: 'r', gameId: 'g', playerNumber: 1 });
    expect(c.options).toEqual([
      'option_1_collapse_all_and_eliminate',
      'option_2_min_collapse_no_elimination',
      'option_2_min_collapse_no_elimination',
    ]);
    expect(c.segments!.map((s) => [s.optionId, s.isCollapseAll])).toEqual([
      ['all', true],
      ['segA', false],
      ['segB', false],
    ]);
  });

  it('asks which line, then which reward, and returns the clicked segment', async () => {
    const asked: string[] = [];
    const move = await chooseLineDecisionMove(
      [exact, all, segA, segB],
      async (c: PlayerChoice) => {
        asked.push(c.type);
        const selectedOption = c.type === 'line_order' ? (c as any).options[1] : 'segB';
        return { choiceId: c.id, playerNumber: 1, choiceType: c.type, selectedOption } as any;
      },
      base
    );
    expect(asked).toEqual(['line_order', 'line_reward_option']);
    expect(move.id).toBe('segB');
  });

  it('answers by index (saved-game replay) and by option name', async () => {
    const byIndex = await chooseLineDecisionMove(
      [all, segA, segB],
      async (c) => ({ choiceId: c.id, playerNumber: 1, selectedLineIndex: 2 }) as any,
      base
    );
    expect(byIndex.id).toBe('segB');
    const byName = await chooseLineDecisionMove(
      [all, segA, segB],
      async (c) =>
        ({
          choiceId: c.id,
          playerNumber: 1,
          selectedOption: 'option_2_min_collapse_no_elimination',
        }) as any,
      base
    );
    expect(byName.id).toBe('segA');
  });

  it('does not ask about a single exact-length line', async () => {
    const ask = jest.fn();
    const move = await chooseLineDecisionMove([exact], ask, base);
    expect(move.id).toBe('exact');
    expect(ask).not.toHaveBeenCalled();
  });
});
