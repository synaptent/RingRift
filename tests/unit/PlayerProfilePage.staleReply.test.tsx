import { render, screen, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter, Routes, Route, Link } from 'react-router-dom';
import PlayerProfilePage from '../../src/client/pages/PlayerProfilePage';
import { userApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/hooks/useDocumentTitle', () => ({
  useDocumentTitle: jest.fn(),
}));
jest.mock('../../src/client/components/RatingHistoryChart', () => ({
  RatingHistoryChart: () => null,
}));

const mockUseAuth = jest.fn();
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => mockUseAuth(),
}));

type Profile = Awaited<ReturnType<typeof userApi.getPublicProfile>>;

function makeProfile(id: string, username: string): Profile {
  return {
    user: {
      id,
      username,
      rating: 1500,
      gamesPlayed: 3,
      gamesWon: 2,
      winRate: 67,
      isProvisional: false,
      memberSince: '2026-01-01T00:00:00.000Z',
    },
    recentGames: [],
    ratingHistory: [],
  } as unknown as Profile;
}

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (v: T) => void;
  reject: (e: unknown) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function renderAt(userId: string) {
  return render(
    <MemoryRouter initialEntries={[`/players/${userId}`]}>
      <Link to="/players/B">go-to-B</Link>
      <Routes>
        <Route path="/players/:userId" element={<PlayerProfilePage />} />
      </Routes>
    </MemoryRouter>
  );
}

describe('PlayerProfilePage stale replies', () => {
  let consoleError: jest.SpyInstance;

  beforeEach(() => {
    jest.clearAllMocks();
    mockUseAuth.mockReturnValue({ user: { id: 'me' } });
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  });

  afterEach(() => {
    consoleError.mockRestore();
  });

  function setupAB() {
    const a = deferred<Profile>();
    const b = deferred<Profile>();
    (userApi.getPublicProfile as jest.Mock).mockImplementation((id: string) =>
      id === 'A' ? a.promise : b.promise
    );
    return { a, b };
  }

  it('shows player B when B resolves first and A resolves last', async () => {
    const { a, b } = setupAB();
    renderAt('A');
    act(() => {
      screen.getByText('go-to-B').click();
    });
    expect(userApi.getPublicProfile).toHaveBeenCalledWith('B');

    await act(async () => {
      b.resolve(makeProfile('B', 'Bravo'));
    });
    await act(async () => {
      a.resolve(makeProfile('A', 'Alpha'));
    });

    expect(screen.getByRole('heading', { name: 'Bravo' })).toBeInTheDocument();
    expect(screen.queryByText('Alpha')).not.toBeInTheDocument();
  });

  it('ignores a late rejection for the previous player', async () => {
    const { a, b } = setupAB();
    renderAt('A');
    act(() => {
      screen.getByText('go-to-B').click();
    });

    await act(async () => {
      b.resolve(makeProfile('B', 'Bravo'));
    });
    await act(async () => {
      a.reject(new Error('Alpha exploded'));
    });

    expect(screen.getByRole('heading', { name: 'Bravo' })).toBeInTheDocument();
    expect(screen.queryByText('Alpha exploded')).not.toBeInTheDocument();
  });

  it('keeps loading for B when A resolves while B is still pending', async () => {
    const { a, b } = setupAB();
    renderAt('A');
    act(() => {
      screen.getByText('go-to-B').click();
    });

    await act(async () => {
      a.resolve(makeProfile('A', 'Alpha'));
    });
    expect(screen.getByRole('status')).toBeInTheDocument();
    expect(screen.queryByText('Player not found')).not.toBeInTheDocument();
    expect(screen.queryByText('Alpha')).not.toBeInTheDocument();

    await act(async () => {
      b.resolve(makeProfile('B', 'Bravo'));
    });
    expect(screen.getByRole('heading', { name: 'Bravo' })).toBeInTheDocument();
  });

  it('keeps loading for B when A rejects while B is still pending', async () => {
    const { a, b } = setupAB();
    renderAt('A');
    act(() => {
      screen.getByText('go-to-B').click();
    });

    await act(async () => {
      a.reject(new Error('Alpha exploded'));
    });
    expect(screen.getByRole('status')).toBeInTheDocument();
    expect(screen.queryByText('Player not found')).not.toBeInTheDocument();
    expect(screen.queryByText('Alpha exploded')).not.toBeInTheDocument();

    await act(async () => {
      b.resolve(makeProfile('B', 'Bravo'));
    });
    expect(screen.getByRole('heading', { name: 'Bravo' })).toBeInTheDocument();
  });

  it('does not report React errors when the reply arrives after unmount', async () => {
    const { a } = setupAB();
    const { unmount } = renderAt('A');
    unmount();

    await act(async () => {
      a.resolve(makeProfile('A', 'Alpha'));
    });

    expect(consoleError).not.toHaveBeenCalled();
  });

  it('renders a normal single load', async () => {
    (userApi.getPublicProfile as jest.Mock).mockResolvedValue(makeProfile('A', 'Alpha'));
    renderAt('A');

    expect(await screen.findByRole('heading', { name: 'Alpha' })).toBeInTheDocument();
  });

  it('still shows the page error for a failed single load', async () => {
    (userApi.getPublicProfile as jest.Mock).mockRejectedValue(new Error('Boom'));
    renderAt('A');

    expect(await screen.findByText('Boom')).toBeInTheDocument();
  });
});
