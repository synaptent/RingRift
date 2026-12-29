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
    ['square8', 48],
    ['hex8', 60],
  ] as const)('%s with two players: 24 rings, %i points, keep a stack', (board, pointsTarget) => {
    expect(rulesForNewGame(board, 2)).toEqual({
      swapRuleEnabled: false,
      ringsPerPlayer: 24,
      scoring: 'multiplier',
      pointsTarget,
      territoryClaim: 'keep-a-stack',
    });
  });

  it('are what the front page says', () => {
    const page = text(<LandingPage />);
    expect(page).toContain('48points');
    expect(page).toContain('The small hex board needs 60 points');
    expect(page).not.toContain('18');
  });

  it('are what the rules page says', () => {
    expect(text(<HelpPage />)).toContain(
      'On the small square board 48 points win, on the small hex board 60.'
    );
  });
});
