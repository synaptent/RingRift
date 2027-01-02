import { getTeachingContent, TEACHING_TOPICS } from '../../src/client/components/TeachingOverlay';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { RULES_LEVELS, rulesForNewGame } from '../../src/shared/engine/standardRules';
import type { BoardType, Player } from '../../src/shared/types/game';
import curated from '../../src/client/public/scenarios/curated.json';

const text = (topic: Parameters<typeof getTeachingContent>[0]) => {
  const { description, tips } = getTeachingContent(topic);
  return [description, ...tips].join(' ');
};

const newGame = (boardType: BoardType) =>
  createInitialGameState(
    'help-cards',
    boardType,
    [1, 2].map((playerNumber) => ({
      id: `p${playerNumber}`,
      username: `P${playerNumber}`,
      type: 'human',
      playerNumber,
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 0,
      eliminatedRings: 0,
      territorySpaces: 0,
    })) as Player[],
    { initialTime: 600, increment: 0, type: 'rapid' },
    false,
    undefined,
    rulesForNewGame(boardType, 2)
  );

/** Facts the help cards must keep right, whatever words they use (RULES_CANONICAL_SPEC.md). */
describe('help cards tell the rules correctly', () => {
  it('says what passing over and landing on markers does (R092)', () => {
    expect(text('stack_movement')).toMatch(/Passing over a rival’s marker turns it into yours/);
    expect(text('stack_movement')).toMatch(/your own marker turns its space into your territory/);
    expect(text('stack_movement')).toMatch(/Landing on any marker costs the stack its top ring/);
  });

  it('explains when a first jump is required and when it can be declined (R090, R093, R103)', () => {
    const lesson = text('chain_capture');
    expect(lesson).toContain('Placing a ring can force the first jump.');
    expect(lesson).toContain('After a normal move, it’s optional.');
    expect(lesson).toContain('Once you jump, you have to keep jumping as long as you can.');
    expect(lesson).not.toMatch(
      /starting (to jump is your choice|(?:the first |a )capture is optional)/i
    );
  });

  it('keeps the optional opening specific to the chain tutorial', () => {
    const example = curated.scenarios.find((card) => card.id === 'learning.chain.capture');
    expect(example?.description).toContain('You can start with a normal move here.');
    expect(example?.rulesSnippet).toContain('Placing a ring can force the first jump.');
    expect(example?.rulesSnippet).toMatch(/keep capturing.*from the same stack/i);
  });

  it('charges one ring for a line and a whole cap for an area (R122, R145)', () => {
    expect(text('line_bonus')).toMatch(/costs you the top ring of any one of your stacks/);
    expect(text('territory')).toMatch(/all the rings of your colour on top of it/);
    expect(text('territory')).toMatch(/one of your stacks outside the area/);
  });

  it('distinguishes the price of each area after a recovery slide (R114, R145)', () => {
    const { tips } = getTeachingContent('territory');
    expect(tips).toContain(
      'After a recovery slide, each area costs you one of your buried rings outside that area instead.'
    );
    expect(tips.some((tip) => tip.startsWith('Normally you pay with one of your stacks'))).toBe(
      true
    );
  });

  it('gives being stuck as the reason for a forced elimination (R100)', () => {
    expect(text('forced_elimination')).toMatch(/cannot place, move or jump/);
    expect(text('forced_elimination')).not.toMatch(/more rings than allowed/);
  });

  it('asks who really plays for the last one moving (R172, R174)', () => {
    expect(text('victory_stalemate')).toMatch(/only player who can place, move or jump/);
    expect(text('victory_stalemate')).toMatch(/You have to do it, not only be able to/);
    expect(text('victory_stalemate')).toMatch(
      /Classic games and games on joined corners go by whether/
    );
    expect(text('victory_stalemate')).toMatch(/because you are stuck does not count/);
  });

  it('does not count jumped rings (R170)', () => {
    expect(text('victory_elimination')).toMatch(/stays in the game inside your stack/);
  });

  it('states the targets the game really uses', () => {
    const square = newGame('square8');
    const hex = newGame('hex8');
    const [simple, skilled, expert] = RULES_LEVELS.map(
      (level) => rulesForNewGame('square8', 2, { level }).pointsTarget
    );
    expect(text('victory_elimination')).toContain(
      `it is ${simple} in a Simple game, ${skilled} in a Skilled one and ${expert} in an Expert one.`
    );
    expect(text('victory_territory')).toContain(
      `${square.territoryVictoryMinimum} spaces on the small square board and ${hex.territoryVictoryMinimum} on the small hex board`
    );
  });

  it.each(TEACHING_TOPICS)('keeps internal terms and shouting out of %s', (topic) => {
    const card = `${getTeachingContent(topic).title} ${text(topic)}`;
    expect(card).not.toMatch(/\b[A-Z]{2,}\b|RR-CANON|FSM|LPS|ANM|1\/N/);
  });
});
