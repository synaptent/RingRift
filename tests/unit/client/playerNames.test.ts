import { spokenName } from '../../../src/client/components/game/playerNames';
import { createTestPlayer } from '../../utils/fixtures';

const computer = (seat: number, username = 'Best of two') =>
  createTestPlayer(seat, { type: 'ai', username });

describe('spokenName', () => {
  const you = createTestPlayer(1, { username: 'Player 1' });

  it('tells several practice opponents apart', () => {
    const players = [you, computer(2), computer(3), computer(4)];
    expect([1, 2, 3, 4].map((seat) => spokenName(players, seat))).toEqual([
      'Player 1',
      'Computer 2',
      'Computer 3',
      'Computer 4',
    ]);
  });

  it('needs no number for a single practice opponent', () => {
    expect(spokenName([you, computer(2)], 2)).toBe('Computer');
  });

  it('keeps every other name and falls back to the seat', () => {
    expect(spokenName([you, computer(2, 'Player 2')], 2)).toBe('Player 2');
    expect(spokenName([you, computer(2, '')], 2)).toBe('Player 2');
    expect(spokenName(undefined, 3)).toBe('Player 3');
  });
});
