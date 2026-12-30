import { readWithDeadline } from '../utils/replayRead';
import { apiPath } from '../utils/apiBase';
import { useState, useRef, useEffect, type FormEvent } from 'react';
import { Link, useSearchParams, useNavigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { Input } from '../components/ui/Input';
import { Button } from '../components/ui/Button';
import { InlineAlert } from '../components/ui/InlineAlert';
import { AccountPage, accountLabelClasses, accountLinkClasses } from '../components/AccountPage';

const RESET_UNCONFIRMED =
  'We couldn’t confirm the change. Try signing in with your new password before trying again.';

export default function ResetPasswordPage() {
  const [searchParams] = useSearchParams();
  const token = searchParams.get('token')?.trim();

  if (!token) {
    return (
      <AccountPage title="Reset your password">
        <div className="space-y-4">
          <InlineAlert variant="error">
            Invalid or missing reset token. Please request a new password reset link.
          </InlineAlert>
          <p>
            <Link to="/forgot-password" className={accountLinkClasses}>
              Request new reset link
            </Link>
          </p>
        </div>
      </AccountPage>
    );
  }

  // The router can replace the reset link without leaving this page. Keep the
  // fields, request and delayed redirect specific to the link that started them.
  return <ResetPasswordForm key={token} token={token} />;
}

function ResetPasswordForm({ token }: { token: string }) {
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState(false);
  const redirectTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const pending = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      pending.current?.abort();
      pending.current = null;
      if (redirectTimer.current !== null) clearTimeout(redirectTimer.current);
    },
    []
  );

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (pending.current) return;

    if (!password || !confirmPassword) {
      setError('Please fill in all fields.');
      return;
    }

    // Mirrors ResetPasswordSchema.newPassword.min(8).max(128) in src/shared/validation/schemas.ts;
    // the server would otherwise answer a generic "Invalid request". The installed Zod counts
    // code points, not UTF-16 units, so spread the string to count the same way.
    const codePointLength = [...password].length;
    if (codePointLength < 8) {
      setError('Password must be at least 8 characters long.');
      return;
    }

    if (codePointLength > 128) {
      setError('Password must be at most 128 characters');
      return;
    }

    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }

    const request = new AbortController();
    pending.current = request;
    setIsSubmitting(true);
    setError(null);

    try {
      const { ok, data } = await readWithDeadline(request, RESET_UNCONFIRMED, async (signal) => {
        const response = await fetch(apiPath('/auth/reset-password'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ token, newPassword: password }),
          signal,
        });
        return { ok: response.ok, data: await response.json() };
      });
      if (pending.current !== request) return;

      if (!ok) {
        const errorCode =
          data && typeof data === 'object' && typeof data.error?.code === 'string'
            ? data.error.code
            : undefined;
        const errorMessages: Record<string, string> = {
          AUTH_TOKEN_INVALID:
            'This reset link has expired or is invalid. Please request a new one.',
          AUTH_WEAK_PASSWORD: 'Password must be at least 8 characters long.',
          RATE_LIMIT_EXCEEDED: 'Too many attempts. Please wait before trying again.',
        };
        const mappedMessage =
          errorCode && Object.prototype.hasOwnProperty.call(errorMessages, errorCode)
            ? errorMessages[errorCode]
            : undefined;
        const serverMessage =
          data && typeof data === 'object' && typeof data.error?.message === 'string'
            ? data.error.message
            : undefined;
        setError(mappedMessage || serverMessage || 'Failed to reset password. Please try again.');
        return;
      }

      if (data?.success !== true) {
        setError(RESET_UNCONFIRMED);
        return;
      }

      // The server has ended every session of this account, this one included.
      if (user) logout();
      setSuccess(true);
      redirectTimer.current = setTimeout(() => {
        navigate('/login');
      }, 3000);
    } catch {
      if (pending.current === request) {
        setError(
          request.signal.aborted ? RESET_UNCONFIRMED : 'Failed to reset password. Please try again.'
        );
      }
    } finally {
      if (pending.current === request) {
        pending.current = null;
        setIsSubmitting(false);
      }
    }
  };

  return (
    <AccountPage title="Reset your password" intro="Choose a new password.">
      {success ? (
        <div className="space-y-4">
          <InlineAlert variant="success">
            Password reset successfully! Redirecting to login...
          </InlineAlert>
          <p>
            <Link to="/login" className={accountLinkClasses}>
              Click here if not redirected
            </Link>
          </p>
        </div>
      ) : (
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1">
            <label htmlFor="password" className={accountLabelClasses}>
              New Password
            </label>
            <Input
              id="password"
              type="password"
              autoComplete="new-password"
              readOnly={isSubmitting}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="At least 8 characters"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="confirmPassword" className={accountLabelClasses}>
              Confirm New Password
            </label>
            <Input
              id="confirmPassword"
              type="password"
              autoComplete="new-password"
              readOnly={isSubmitting}
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              placeholder="Confirm your password"
            />
          </div>

          {error && <InlineAlert variant="error">{error}</InlineAlert>}

          <Button type="submit" fullWidth disabled={isSubmitting}>
            {isSubmitting ? 'Resetting...' : 'Reset Password'}
          </Button>

          <div className="pt-2">
            <p>
              Remember your password?{' '}
              <Link to="/login" className={accountLinkClasses}>
                Sign in
              </Link>
            </p>
          </div>
        </form>
      )}
    </AccountPage>
  );
}
