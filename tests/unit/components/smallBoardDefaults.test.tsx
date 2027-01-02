import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import HelpPage from '../../../src/client/pages/HelpPage';
import LandingPage from '../../../src/client/pages/LandingPage';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';

jest.mock('../../../src/client/components/SiteNav', () => ({ SiteNav: () => null }));
jest.mock('../../../src/client/components/LookPicker', () => ({
  LookPicker: () => null,
  BackgroundPicker: () => null,
  StackPicker: () => null,
}));

const text = (page: JSX.Element) => {
  render(<MemoryRouter>{page}</MemoryRouter>);
  return screen.getByRole('main').textContent ?? '';
};

describe('the default games on the small boards', () => {
  it.each([
    ['square8', 72, 48, 'either'],
    ['hex8', 96, 60, 'jumps'],
  ] as const)(
    '%s with two players: 24 rings, %i points (%i for starters), keep a stack',
    (board, pointsTarget, forStarters, leaveRing) => {
      const starter = {
        swapRuleEnabled: false,
        ringsPerPlayer: 24,
        scoring: 'multiplier',
        pointsTarget: forStarters,
        territoryClaim: 'keep-a-stack',
      };
      expect(rulesForNewGame(board, 2, { leaveRing: false })).toEqual(starter);
      expect(rulesForNewGame(board, 2)).toEqual({
        ...starter,
        pointsTarget,
        realMoves: 'played',
        leaveRing,
        leftRings: 'safe',
      });
    }
  );

  it('are what the front page says', () => {
    const page = text(<LandingPage />);
    expect(page).toContain('72points');
    expect(page).toContain('The small hex board needs 96 points');
    expect(page).toContain('simpler rules, and 48 points win it');
    expect(page).not.toContain('18');
  });

  it('are what the rules page says', () => {
    const page = text(<HelpPage />);
    expect(page).toContain('On the small square board 72 points win, on the small hex board 96.');
    expect(page).toContain(
      'Then 48 points win on the small square board and 60 on the small hex board.'
    );
  });
});
