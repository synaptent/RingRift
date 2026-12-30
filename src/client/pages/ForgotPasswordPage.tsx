import { authDestination } from '../utils/authDestination';
import { apiPath } from '../utils/apiBase';
import { readWithDeadline } from '../utils/replayRead';
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { Input } from '../components/ui/Input';
import { Button } from '../components/ui/Button';
import { InlineAlert } from '../components/ui/InlineAlert';
import { AccountPage, accountLabelClasses, accountLinkClasses } from '../components/AccountPage';

const RESET_TIMEOUT = 'We couldn’t confirm the request. Check your inbox before trying again.';

export default function ForgotPasswordPage() {
  const { user } = useAuth();
  const locationState = useLocation().state as { email?: unknown; from?: unknown } | null;
  const signInState = { from: authDestination(locationState) };
  const [email, setEmail] = useState(
    typeof locationState?.email === 'string' ? locationState.email : ''
  );
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState(false);
  const pending = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      pending.current?.abort();
      pending.current = null;
    },
    []
  );

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (pending.current) return;
    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      setError('Please enter your email address.');
      return;
    }

    const request = new AbortController();
    pending.current = request;
    setIsSubmitting(true);
    setError(null);

    try {
      // The response body can stall after headers arrive. Keep both inside one
      // deadline and never resend automatically, since the email may be on its way.
      const { ok, data } = await readWithDeadline(request, RESET_TIMEOUT, async (signal) => {
        const response = await fetch(apiPath('/auth/forgot-password'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email: trimmedEmail }),
          signal,
        });
        const data: { error?: { code?: string; message?: string } } | null = await response.json();
        return { ok: response.ok, data };
      });
      if (pending.current !== request) return;
      if (!ok) {
        const errorCode = data?.error?.code;
        const errorMessages: Record<string, string> = {
          RATE_LIMIT_EXCEEDED: 'Too many requests. Please wait before trying again.',
          SERVER_EMAIL_SEND_FAILED: 'Failed to send reset email. Please try again later.',
        };
        const mappedMessage =
          errorCode && Object.prototype.hasOwnProperty.call(errorMessages, errorCode)
            ? errorMessages[errorCode]
            : undefined;
        setError(
          mappedMessage ||
            (typeof data?.error?.message === 'string' && data.error.message) ||
            'Failed to send reset email. Please try again.'
        );
        return;
      }

      setSuccess(true);
    } catch {
      if (pending.current === request) {
        setError(
          request.signal.aborted ? RESET_TIMEOUT : 'Failed to send reset email. Please try again.'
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
    <AccountPage
      title="Reset your password"
      intro="Enter your email address and we’ll send you a link to set a new one."
    >
      {success ? (
        <div className="space-y-4">
          <InlineAlert variant="success">
            If an account exists with this email, a password reset link has been sent. Please check
            your email.
          </InlineAlert>
          <p>
            <Link
              to={user ? '/' : '/login'}
              state={user ? undefined : signInState}
              className={accountLinkClasses}
            >
              {user ? 'Go to RingRift' : 'Back to sign in'}
            </Link>
          </p>
        </div>
      ) : (
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1">
            <label htmlFor="email" className={accountLabelClasses}>
              Email
            </label>
            <Input
              id="email"
              type="email"
              autoComplete="email"
              readOnly={isSubmitting}
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
            />
          </div>

          {error && <InlineAlert variant="error">{error}</InlineAlert>}

          <Button type="submit" fullWidth disabled={isSubmitting}>
            {isSubmitting ? 'Sending…' : 'Send reset link'}
          </Button>

          {!user && (
            <div className="pt-2">
              <p>
                Remember your password?{' '}
                <Link to="/login" state={signInState} className={accountLinkClasses}>
                  Sign in
                </Link>
              </p>
            </div>
          )}
        </form>
      )}
    </AccountPage>
  );
}
