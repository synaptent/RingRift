import { authDestination } from '../../src/client/utils/authDestination';
describe('authDestination', () => {
  it.each(['/join/Ab_Cd-12', '/lobby', '/game/test-123'])(
    'carries the local path %s across sign in and registration',
    (from) => {
      expect(authDestination({ from })).toBe(from);
    }
  );
  it.each([
    null,
    {},
    { from: 4 },
    { from: '//other.invalid/room' },
    { from: '/\\other.invalid' },
    { from: 'https://other.invalid' },
    { from: 'login' },
  ])('falls back to the home page for %j', (state) => {
    expect(authDestination(state)).toBe('/');
  });
});
