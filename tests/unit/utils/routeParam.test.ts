import { routeParam } from '../../../src/server/utils/routeParam';

describe('routeParam', () => {
  it('returns a named segment unchanged', () => {
    expect(routeParam({ params: { gameId: 'game-1' } }, 'gameId')).toBe('game-1');
  });

  it('joins a wildcard match back into its path', () => {
    expect(routeParam({ params: { file: ['a', 'b.json'] } }, 'file')).toBe('a/b.json');
  });
});
