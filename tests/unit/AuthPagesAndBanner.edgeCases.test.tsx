import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { AIServiceStatusBanner } from '../../src/client/components/AIServiceStatusBanner';
import LoginPage from '../../src/client/pages/LoginPage';
import ForgotPasswordPage from '../../src/client/pages/ForgotPasswordPage';
import { useAuth } from '../../src/client/contexts/AuthContext';

jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: jest.fn(),
}));

const mockedUseAuth = useAuth as jest.MockedFunction<typeof useAuth>;

describe('AIServiceStatusBanner, LoginPage, and ForgotPasswordPage edge cases', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.clearAllMocks();
  });

  afterAll(() => {
    global.fetch = originalFetch;
  });

  it('AIServiceStatusBanner hides blank whitespace messages and swallows rejections safely after unmount', async () => {
    const onRetry = jest.fn();
    const { rerender, unmount } = render(
      <AIServiceStatusBanner
        status="fallback"
        message="   "
        isServiceConfigured={true}
        onRetry={onRetry}
        onDismiss={jest.fn()}
      />
    );
    expect(screen.queryByText('AI Service Fallback')).not.toBeInTheDocument();

    let rejectRetry!: (err: Error) => void;
    const rejectingRetry = jest.fn(
      () =>
        new Promise<boolean>((_resolve, reject) => {
          rejectRetry = reject;
        })
    );

    rerender(
      <AIServiceStatusBanner
        status="fallback"
        message="AI service unreachable"
        isServiceConfigured={true}
        onRetry={rejectingRetry}
        onDismiss={jest.fn()}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    unmount();

    // Must not surface an unhandled rejection when retry rejects after unmount
    await act(async () => {
      rejectRetry(new Error('network reset'));
      await Promise.resolve();
    });
    expect(rejectingRetry).toHaveBeenCalledTimes(1);
  });

  it('LoginPage rejects whitespace-only email, trims submitted email, and guards prototype keys in errorMessages', async () => {
    const login = jest.fn().mockRejectedValue({
      code: 'toString',
      message: 'Server fallback message',
    });
    mockedUseAuth.mockReturnValue({ login } as unknown as ReturnType<typeof useAuth>);

    render(
      <MemoryRouter>
        <LoginPage />
      </MemoryRouter>
    );

    const emailInput = screen.getByLabelText('Email');
    const passwordInput = screen.getByLabelText('Password');
    const submitBtn = screen.getByRole('button', { name: 'Sign in' });

    fireEvent.change(emailInput, { target: { value: '   ' } });
    fireEvent.change(passwordInput, { target: { value: 'secret123' } });
    fireEvent.submit(submitBtn.closest('form') as HTMLFormElement);

    expect(login).not.toHaveBeenCalled();
    expect(screen.getByText('Please enter both email and password.')).toBeInTheDocument();

    fireEvent.change(emailInput, { target: { value: '  user@example.com  ' } });
    fireEvent.submit(submitBtn.closest('form') as HTMLFormElement);

    await waitFor(() => expect(login).toHaveBeenCalledWith('user@example.com', 'secret123', false));
    expect(await screen.findByText('Server fallback message')).toBeInTheDocument();
  });

  it('ForgotPasswordPage rejects whitespace-only email, trims email, and handles prototype errorCode or non-JSON 502 responses', async () => {
    const fetchMock = jest.fn().mockResolvedValue({
      ok: false,
      status: 502,
      json: async () => ({ error: { code: 'toString', message: 'Upstream gateway error' } }),
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    render(
      <MemoryRouter>
        <ForgotPasswordPage />
      </MemoryRouter>
    );

    const emailInput = screen.getByLabelText('Email');
    const submitBtn = screen.getByRole('button', { name: 'Send reset link' });

    fireEvent.change(emailInput, { target: { value: '   ' } });
    fireEvent.submit(submitBtn.closest('form') as HTMLFormElement);

    expect(fetchMock).not.toHaveBeenCalled();
    expect(screen.getByText('Please enter your email address.')).toBeInTheDocument();

    fireEvent.change(emailInput, { target: { value: '  reset@example.com  ' } });
    fireEvent.submit(submitBtn.closest('form') as HTMLFormElement);

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ email: 'reset@example.com' });
    expect(await screen.findByText('Upstream gateway error')).toBeInTheDocument();
  });
});
