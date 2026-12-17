import { notifyPersonalLobbies } from '../../src/server/websocket/personalLobby';
import type { Server } from 'socket.io';

it('scopes the update to the participants and never sends the game or invitation', () => {
  const emit = jest.fn();
  const to = jest.fn(() => ({ emit }));
  const io = { to } as unknown as Server;
  notifyPersonalLobbies(io, []);
  expect(to).not.toHaveBeenCalled();
  notifyPersonalLobbies(io, ['user1', 'user2', 'user1']);
  expect(to).toHaveBeenCalledWith(['lobby:account:user1', 'lobby:account:user2']);
  expect(emit.mock.calls).toEqual([['lobby:my_games_changed']]);
});

it('a failed lobby notification does not reject an already committed move', () => {
  const io = {
    to: () => {
      throw new Error('socket closed');
    },
  } as unknown as Server;
  expect(() => notifyPersonalLobbies(io, ['user1'])).not.toThrow();
});
