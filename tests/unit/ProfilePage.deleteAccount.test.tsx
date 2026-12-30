import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import toast from 'react-hot-toast';
import ProfilePage from '../../src/client/pages/ProfilePage';
import { authApi, gameApi, userApi } from '../../src/client/services/api';

const mockLogout = jest.fn();
const mockAccount = {
  id: 'u1',
  username: 'Made_Up',
  email: 'made.up@example.test',
  role: 'USER' as const,
  rating: 1200,
  gamesPlayed: 0,
  gamesWon: 0,
  createdAt: new Date('2026-01-01T00:00:00Z'),
  isActive: true,
};

jest.mock('react-hot-toast', () => ({
  __esModule: true,
  default: { success: jest.fn(), error: jest.fn() },
}));

jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: mockAccount, updateUser: jest.fn(), logout: mockLogout }),
}));

jest.mock('../../src/client/services/api', () => ({
  __esModule: true,
  authApi: { getProfile: jest.fn(), updateProfile: jest.fn(), deleteAccount: jest.fn() },
  userApi: { getStats: jest.fn() },
  gameApi: { getUserGames: jest.fn() },
}));

const signInAs = (userId: string) =>
  localStorage.setItem('token', `x.${btoa(JSON.stringify({ userId }))}.x`);
const refusal = (code: string) => ({ response: { status: 401, data: { error: { code } } } });
const NOT_CONFIRMED = expect.stringContaining('could not confirm the deletion');

const deleteAccount = authApi.deleteAccount as jest.Mock;
const getProfile = authApi.getProfile as jest.Mock;

/** Opens the page and the dialog. The page has read the profile once by then. */
async function openDialog() {
  const user = userEvent.setup();
  render(
    <MemoryRouter>
      <ProfilePage />
    </MemoryRouter>
  );
  const opener = await screen.findByRole('button', { name: 'Delete my account' });
  await user.click(opener);
  const dialog = screen.getByRole('alertdialog', { name: 'Delete your account?' });
  return { user, opener, dialog, inDialog: within(dialog) };
}

describe('ProfilePage: deleting the account', () => {
  beforeEach(() => {
    jest.resetAllMocks();
    signInAs('u1');
    getProfile.mockResolvedValue(mockAccount);
    (userApi.getStats as jest.Mock).mockResolvedValue({ stats: { ratingHistory: [] } });
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [],
      pagination: { total: 0, limit: 100, offset: 0, hasMore: false },
    });
  });

  it('explains what happens, starts at the title and gives the focus back', async () => {
    const { user, opener, dialog, inDialog } = await openDialog();

    expect(dialog).toHaveAccessibleDescription(/can’t be undone/);
    expect(dialog).toHaveAccessibleDescription(/signed out on all your devices/);
    expect(dialog).toHaveAccessibleDescription(/“Deleted Player”/);
    expect(dialog).toHaveAccessibleDescription(
      /Unfinished games against other people go on without you/
    );
    expect(dialog).toHaveAccessibleDescription(/After 30 days/);
    expect(inDialog.getByRole('heading', { name: 'Delete your account?' })).toHaveFocus();

    await user.keyboard('{Escape}');
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
    expect(opener).toHaveFocus();
    expect(deleteAccount).not.toHaveBeenCalled();
  });

  it.each(['', 'someone else'])('deletes nothing when the typed name is "%s"', async (name) => {
    const { user, inDialog } = await openDialog();
    const input = inDialog.getByRole('textbox', { name: /type your username: Made_Up/ });
    if (name) await user.type(input, name);
    await user.click(inDialog.getByRole('button', { name: 'Delete my account' }));

    expect(inDialog.getByRole('alert')).toHaveTextContent('This is not your username');
    expect(input).toHaveFocus();
    expect(input).toBeInvalid();
    expect(input).toHaveAccessibleDescription(/This is not your username/);
    expect(deleteAccount).not.toHaveBeenCalled();
  });

  it('deletes once, keeps the dialog open meanwhile, then signs out', async () => {
    let finish!: () => void;
    deleteAccount.mockReturnValue(new Promise<void>((resolve) => (finish = resolve)));
    const { user, inDialog } = await openDialog();

    // By keyboard, and forgiving about capitals and spaces as phones add them.
    await user.type(inDialog.getByRole('textbox'), ' made_up {Enter}{Enter}');
    for (const name of ['Deleting…', 'Keep my account']) {
      expect(inDialog.getByRole('button', { name })).toHaveAttribute('aria-disabled', 'true');
    }
    await user.keyboard('{Escape}');
    await user.click(inDialog.getByRole('button', { name: 'Keep my account' }));
    expect(screen.getByRole('alertdialog')).toBeInTheDocument();
    expect(deleteAccount).toHaveBeenCalledTimes(1);
    expect(deleteAccount).toHaveBeenCalledWith('u1');
    expect(mockLogout).not.toHaveBeenCalled();

    await act(async () => finish());
    expect(mockLogout).toHaveBeenCalledTimes(1);
    expect(toast.success).toHaveBeenCalledWith('Your account has been deleted.', expect.anything());
  });

  async function confirm() {
    const { user, inDialog } = await openDialog();
    await user.type(inDialog.getByRole('textbox'), 'Made_Up{Enter}');
    return inDialog;
  }

  it('says so when the server refuses, and lets the player try again', async () => {
    deleteAccount.mockRejectedValueOnce({ response: { status: 500, data: {} } });
    const inDialog = await confirm();

    expect(await inDialog.findByRole('alert')).toBeInTheDocument();
    expect(getProfile).toHaveBeenCalledTimes(1);
    expect(mockLogout).not.toHaveBeenCalled();

    deleteAccount.mockResolvedValueOnce(undefined);
    await userEvent.click(inDialog.getByRole('button', { name: 'Delete my account' }));
    await waitFor(() => expect(mockLogout).toHaveBeenCalledTimes(1));
  });

  it('sends nothing when another account is signed in by now', async () => {
    const { user, inDialog } = await openDialog();
    signInAs('u2');
    await user.type(inDialog.getByRole('textbox'), 'Made_Up{Enter}');
    expect(inDialog.getByRole('alert')).toHaveTextContent('no longer signed in to this account');
    expect(deleteAccount).not.toHaveBeenCalled();
  });

  it.each(['success', 'deactivated', 'timeout'])(
    'does not sign the replacement account out after a late %s reply',
    async (result) => {
      deleteAccount.mockImplementationOnce(async () => {
        signInAs('u2');
        if (result === 'deactivated') throw refusal('AUTH_ACCOUNT_DEACTIVATED');
        if (result === 'timeout') throw { code: 'ECONNABORTED' };
      });
      await confirm();
      await waitFor(() =>
        expect(toast.error).toHaveBeenCalledWith(
          expect.stringContaining('sign-in changed'),
          expect.anything()
        )
      );
      expect(getProfile).toHaveBeenCalledTimes(1);
      expect(mockLogout).not.toHaveBeenCalled();
      expect(toast.success).not.toHaveBeenCalled();
    }
  );

  // A 401 ends the session before the caller receives the server's reason.
  async function deactivated() {
    localStorage.removeItem('token');
    throw refusal('AUTH_ACCOUNT_DEACTIVATED');
  }

  it('knows from the refusal that an earlier attempt has worked', async () => {
    deleteAccount.mockImplementationOnce(deactivated);
    await confirm();
    await waitFor(() => expect(mockLogout).toHaveBeenCalledTimes(1));
    expect(toast.success).toHaveBeenCalledTimes(1);
  });

  it('claims no deletion when only the sign-in has ended', async () => {
    deleteAccount.mockImplementation(async () => {
      localStorage.removeItem('token');
      throw refusal('AUTH_TOKEN_EXPIRED');
    });
    await confirm();
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(NOT_CONFIRMED, expect.anything()));
    expect(toast.success).not.toHaveBeenCalled();
    expect(mockLogout).not.toHaveBeenCalled();
  });

  describe('when the answer gets lost', () => {
    beforeEach(() => {
      deleteAccount.mockRejectedValue({ code: 'ECONNABORTED' });
    });

    it('counts the account as deleted only if the server says so', async () => {
      getProfile.mockResolvedValueOnce(mockAccount).mockImplementationOnce(deactivated);
      const inDialog = await confirm();
      await waitFor(() => expect(mockLogout).toHaveBeenCalledTimes(1));
      expect(inDialog.queryByText(/Could not confirm/)).not.toBeInTheDocument();
      expect(deleteAccount).toHaveBeenCalledTimes(1);
    });

    it('claims no deletion when the sign-in has ended as well', async () => {
      getProfile.mockResolvedValueOnce(mockAccount).mockImplementationOnce(async () => {
        localStorage.removeItem('token');
        throw refusal('AUTH_TOKEN_EXPIRED');
      });
      await confirm();
      await waitFor(() =>
        expect(toast.error).toHaveBeenCalledWith(NOT_CONFIRMED, expect.anything())
      );
      expect(toast.success).not.toHaveBeenCalled();
      expect(mockLogout).not.toHaveBeenCalled();
    });

    it('does not suggest trying again on evidence from a different account', async () => {
      getProfile
        .mockResolvedValueOnce(mockAccount)
        .mockResolvedValueOnce({ ...mockAccount, id: 'u2' });
      const inDialog = await confirm();
      expect(await inDialog.findByRole('alert')).toHaveTextContent('Reload the page to see');
      expect(getProfile).toHaveBeenLastCalledWith(expect.any(AbortSignal), mockAccount.id);
      expect(mockLogout).not.toHaveBeenCalled();
      expect(deleteAccount).toHaveBeenCalledTimes(1);
    });

    it('says that the account still exists', async () => {
      const inDialog = await confirm();
      expect(await inDialog.findByRole('alert')).toHaveTextContent('Your account still exists');
      expect(mockLogout).not.toHaveBeenCalled();
      expect(deleteAccount).toHaveBeenCalledTimes(1);
    });

    it('claims nothing if it cannot find out', async () => {
      const inDialog = await confirmAfter({ code: 'ERR_NETWORK' });
      expect(await inDialog.findByRole('alert')).toHaveTextContent('Reload the page to see');
      expect(mockLogout).not.toHaveBeenCalled();
    });

    /** The page reads the profile when it opens. The next read, after the lost answer, fails. */
    async function confirmAfter(failure: unknown) {
      getProfile.mockResolvedValueOnce(mockAccount).mockRejectedValueOnce(failure);
      return confirm();
    }
  });
});
