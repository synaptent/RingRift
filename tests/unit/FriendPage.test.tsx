import type { ReactNode } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import FriendPage from '../../src/client/pages/FriendPage';
import { gameApi } from '../../src/client/services/api';

const mockAuth: { user: { id: string } | null } = { user: null };
jest.mock('../../src/client/contexts/AuthContext', () => ({ useAuth: () => mockAuth }));
jest.mock('../../src/client/components/Layout', () => ({
  __esModule: true,
  default: ({ children }: { children: ReactNode }) => children,
}));
jest.mock('../../src/client/services/api', () => ({ gameApi: { createGame: jest.fn() } }));

const create = jest.mocked(gameApi.createGame);
type Created = Awaited<ReturnType<typeof gameApi.createGame>>;

function pending() {
  let resolve!: (value: Created) => void;
  let reject!: (error: Error) => void;
  create.mockReturnValueOnce(
    new Promise<Created>((yes, no) => {
      resolve = yes;
      reject = no;
    })
  );
  return {
    succeed: (id: string) => act(async () => resolve({ id } as Created)),
    fail: () => act(async () => reject(new Error('Previous request failed'))),
  };
}

function Destination() {
  return <p>{useLocation().pathname}</p>;
}

function page(id: string | null) {
  mockAuth.user = id ? { id } : null;
  return (
    <MemoryRouter initialEntries={['/friend']}>
      <Routes>
        <Route path="/friend" element={<FriendPage />} />
        <Route path="/game/:gameId" element={<Destination />} />
      </Routes>
    </MemoryRouter>
  );
}

const submit = () => fireEvent.click(screen.getByRole('button', { name: 'Create the game' }));

beforeEach(() => {
  create.mockReset();
});

it('keeps guest actions available when a signed-out viewer’s creation resolves', async () => {
  const first = pending();
  const { rerender } = render(page('first'));
  submit();
  rerender(page(null));
  await first.succeed('old');
  expect(screen.getByRole('link', { name: 'Sign in' })).toHaveAttribute('href', '/login');
  expect(screen.getByRole('link', { name: /small hex board/ })).toHaveAttribute(
    'href',
    '/sandbox?preset=hex8-2h'
  );
});

it('does not carry a failure across sign-out and re-entry by the same viewer', async () => {
  const first = pending();
  const { rerender } = render(page('first'));
  submit();
  rerender(page(null));
  rerender(page('first'));
  await first.fail();
  expect(screen.queryByText(/Previous request failed/)).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Create the game' })).toBeEnabled();
});

it('lets another viewer create immediately and only follows their result', async () => {
  const first = pending();
  const second = pending();
  const { rerender } = render(page('first'));
  submit();
  rerender(page('second'));
  submit();
  await first.succeed('old');
  expect(screen.getByRole('button', { name: /Creating/ })).toBeDisabled();
  await second.succeed('new');
  expect(screen.getByText('/game/new')).toBeInTheDocument();
});

it('preserves the board, private settings and pending lock for the same viewer', async () => {
  const current = pending();
  const { rerender } = render(page('first'));
  fireEvent.click(screen.getByRole('radio', { name: /Small hex/ }));
  submit();
  rerender(page('first'));
  const button = screen.getByRole('button', { name: /Creating/ });
  expect(button).toBeDisabled();
  fireEvent.click(button);
  expect(create).toHaveBeenCalledTimes(1);
  expect(create).toHaveBeenCalledWith(
    {
      boardType: 'hex8',
      isPrivate: true,
      isRated: false,
      maxPlayers: 2,
      timeControl: { type: 'rapid', initialTime: 900, increment: 10 },
    },
    'first'
  );
  await current.succeed('own');
  expect(screen.getByText('/game/own')).toBeInTheDocument();
});
