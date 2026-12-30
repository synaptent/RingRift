import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import ProfilePage from '../../src/client/pages/ProfilePage';
import { authApi, gameApi, userApi } from '../../src/client/services/api';

const mockUpdateUser = jest.fn();
const mockInitialUser = {
  id: 'u1',
  username: 'oldname',
  email: 'u1@example.com',
  role: 'USER' as const,
  rating: 1500,
  gamesPlayed: 0,
  gamesWon: 0,
  createdAt: new Date('2025-01-01T00:00:00Z'),
  isActive: true,
};

jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({
    user: mockInitialUser,
    updateUser: mockUpdateUser,
  }),
}));

jest.mock('../../src/client/services/api', () => ({
  __esModule: true,
  authApi: {
    getProfile: jest.fn(),
    updateProfile: jest.fn(),
  },
  userApi: {
    getStats: jest.fn(),
  },
  gameApi: {
    getUserGames: jest.fn(),
  },
}));

describe('ProfilePage username update', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    // A failure before Save must not leave one-time replies for the next test.
    jest.mocked(authApi.updateProfile).mockReset();
    (authApi.getProfile as jest.Mock).mockReset().mockResolvedValue(mockInitialUser);
    (userApi.getStats as jest.Mock).mockResolvedValue({ ratingHistory: [] });
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [],
      pagination: { total: 0, limit: 100, offset: 0, hasMore: false },
    });
  });

  async function renderProfile() {
    // Flush the resolved account read before interacting with the editor.
    await act(async () => {
      render(
        <MemoryRouter>
          <ProfilePage />
        </MemoryRouter>
      );
    });
    expect(screen.getByRole('heading', { name: 'oldname' })).toBeInTheDocument();
  }

  it('syncs updated profile username into AuthContext via updateUser()', async () => {
    const updatedUser = { ...mockInitialUser, username: 'newname' };
    (authApi.updateProfile as jest.Mock).mockResolvedValueOnce(updatedUser);

    await renderProfile();

    fireEvent.click(screen.getByRole('button', { name: 'Edit Profile' }));
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'newname' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    });

    expect(screen.getByText('newname')).toBeInTheDocument();
    expect(mockUpdateUser).toHaveBeenCalledTimes(1);
    expect(mockUpdateUser).toHaveBeenCalledWith(updatedUser);
  });

  it('does not call updateUser when server returns a mismatched user id', async () => {
    (authApi.updateProfile as jest.Mock).mockResolvedValueOnce({
      ...mockInitialUser,
      id: 'other-user',
      username: 'othername',
    });

    await renderProfile();

    fireEvent.click(screen.getByRole('button', { name: 'Edit Profile' }));
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'othername' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    });

    expect(screen.getByText('Failed to update profile')).toBeInTheDocument();
    expect(mockUpdateUser).not.toHaveBeenCalled();
  });

  it('allows no typing and no cancelling until the server has answered', async () => {
    let refuse!: (error: unknown) => void;
    (authApi.updateProfile as jest.Mock).mockReturnValueOnce(
      new Promise((_resolve, reject) => {
        refuse = reject;
      })
    );
    await renderProfile();

    fireEvent.click(screen.getByRole('button', { name: 'Edit Profile' }));
    const input = screen.getByLabelText('Username');
    const cancel = screen.getByRole('button', { name: 'Cancel' });
    input.focus();
    fireEvent.change(input, { target: { value: 'takenname' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    expect(cancel).toBeDisabled();
    expect(input).toHaveAttribute('readonly');

    const message = 'Username already taken';
    await act(async () => refuse({ response: { data: { error: { message } } } }));

    expect(screen.getByText(message)).toBeInTheDocument();
    expect(input).toHaveValue('takenname');
    expect(input).toHaveFocus();
    expect(input).not.toHaveAttribute('readonly');

    fireEvent.click(cancel);
    fireEvent.click(screen.getByRole('button', { name: 'Edit Profile' }));
    expect(screen.getByLabelText('Username')).toHaveValue('oldname');
    expect(screen.queryByText(message)).not.toBeInTheDocument();
  });

  describe('when a save gets no answer', () => {
    const lost = { code: 'ECONNABORTED', message: 'timeout of 30000ms exceeded' };

    async function saveWithoutAnswer(error: unknown = lost) {
      (authApi.updateProfile as jest.Mock).mockRejectedValueOnce(error);
      await renderProfile();
      fireEvent.click(screen.getByRole('button', { name: 'Edit Profile' }));
      fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'newname' } });
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
      });
      expect(authApi.updateProfile).toHaveBeenCalledTimes(1);
      expect(authApi.getProfile).toHaveBeenCalledTimes(2);
      expect(authApi.getProfile).toHaveBeenLastCalledWith(
        expect.any(AbortSignal),
        mockInitialUser.id
      );
    }

    it('shows the new name if the server has saved it', async () => {
      const saved = { ...mockInitialUser, username: 'newname' };
      (authApi.getProfile as jest.Mock)
        .mockResolvedValueOnce(mockInitialUser)
        .mockResolvedValueOnce(saved);
      await saveWithoutAnswer();

      expect(screen.getByRole('heading', { name: 'newname' })).toBeInTheDocument();
      expect(mockUpdateUser).toHaveBeenCalledWith(saved);
    });

    it.each([
      ['no answer', lost],
      ['a gateway timeout', { response: { status: 504, data: '' } }],
    ])('says which name is saved if it is not the new one, after %s', async (_name, error) => {
      await saveWithoutAnswer(error);

      expect(
        screen.getByText('Could not confirm the change. Your saved username is oldname.')
      ).toBeInTheDocument();
      expect(screen.getByLabelText('Username')).toHaveValue('newname');
      expect(screen.getByRole('button', { name: 'Save Changes' })).toBeEnabled();
      expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled();
    });

    it('asks for a reload if the profile cannot be read either', async () => {
      (authApi.getProfile as jest.Mock)
        .mockResolvedValueOnce(mockInitialUser)
        .mockRejectedValueOnce(new Error('Network Error'));
      await saveWithoutAnswer();

      expect(
        screen.getByText(
          'Could not confirm the change. Reload the page to see your saved username.'
        )
      ).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled();
    });
  });
});
