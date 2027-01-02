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

describe('the numbers of the small boards', () => {
  const points = (board: 'square8' | 'hex8', level: 'simple' | 'skilled') =>
    rulesForNewGame(board, 2, { level }).pointsTarget;

  it('are what the front page says', () => {
    const page = text(<LandingPage />);
    expect(page).toContain(`${points('square8', 'skilled')}points`);
    expect(page).toContain('32of the 64 spaces');
    expect(page).toContain(`The small hex board needs ${points('hex8', 'skilled')} points`);
    expect(page).toContain(`the Simple rules, and ${points('square8', 'simple')} points win it`);
  });

  it('are what the rules page says', () => {
    text(<HelpPage />);
    const rows = (name: string) =>
      [...screen.getByRole('table', { name }).querySelectorAll('tbody tr')].map((row) =>
        [...row.children].map((cell) => cell.textContent).join(' ')
      );
    expect(rows('Small square board')).toEqual([
      'Rings for each player 24 24 24',
      'Points that win, Simple 36 30 24',
      'Points that win, Skilled 60 42 36',
      'Points that win, Expert 72 54 48',
      'Spaces that win 32 24 20',
    ]);
    expect(rows('Small hex board')).toEqual([
      'Rings for each player 24 15 15',
      'Points that win, Simple 60 27 30',
      'Points that win, Skilled 96 48 48',
      'Points that win, Expert 120 60 60',
      'Spaces that win 31 23 19',
    ]);
  });
});
