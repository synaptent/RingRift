import { authDestination } from '../utils/authDestination';
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { Input } from '../components/ui/Input';
import { Button } from '../components/ui/Button';
import { InlineAlert } from '../components/ui/InlineAlert';
import { extractErrorMessage, extractErrorCode } from '../utils/errorReporting';
import { AccountPage, accountLabelClasses, accountLinkClasses } from '../components/AccountPage';

export default function RegisterPage({
  onSubmission,
}: {
  onSubmission?: (pending: boolean) => void;
}) {
  const { register } = useAuth();
  const location = useLocation();
  const redirectTo = authDestination(location.state);
  const locationState = location.state as { email?: unknown } | null;
  const initialEmail = typeof locationState?.email === 'string' ? locationState.email : '';

  const [email, setEmail] = useState(initialEmail);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const cameFromLogin = Boolean(initialEmail);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const submittingRef = useRef(false);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (submittingRef.current) return;

    const trimmedEmail = email.trim();
    const trimmedUsername = username.trim();

    if (!trimmedEmail || !trimmedUsername || !password || !confirmPassword) {
      setError('Please fill in all fields.');
      return;
    }

    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }

    submittingRef.current = true;
    setIsSubmitting(true);
    onSubmission?.(true);
    setError(null);

    try {
      await register(trimmedEmail, trimmedUsername, password, confirmPassword);
    } catch (err: unknown) {
      onSubmission?.(false);
      if (!isMountedRef.current) return;
      const errorCode = extractErrorCode(err);
      const serverMessage = extractErrorMessage(err, '');

      // Map error codes to user-friendly messages. Keys are the codes the server
      // sends on the wire (legacy names are rewritten by ApiError's constructor).
      const errorMessages: Record<string, string> = {
        RESOURCE_USERNAME_EXISTS: 'This username is already taken. Please choose another.',
        RATE_LIMIT_EXCEEDED: 'Too many attempts. Please wait before trying again.',
      };

      const mappedMessage =
        errorCode && Object.prototype.hasOwnProperty.call(errorMessages, errorCode)
          ? errorMessages[errorCode]
          : undefined;

      const displayMessage =
        mappedMessage ||
        serverMessage ||
        'Registration failed. Please check your details and try again.';

      setError(displayMessage);
    } finally {
      submittingRef.current = false;
      if (isMountedRef.current) {
        setIsSubmitting(false);
      }
    }
  };

  return (
    <AccountPage
      title="Create an account"
      intro={
        <>
          <p>It’s free. You need one to play other people, and to keep a rating.</p>
          {cameFromLogin && initialEmail && (
            <p className="mt-2 text-ink">
              There is no account for <b className="break-all">{initialEmail}</b> yet.
            </p>
          )}
        </>
      }
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="space-y-1">
          <label htmlFor="email" className={accountLabelClasses}>
            Email
          </label>
          <Input
            id="email"
            type="email"
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
            aria-describedby="email-hint"
          />
          <p id="email-hint" className="mt-1 text-sm text-soft">
            We’ll send you a link to confirm it. Accounts that stay unconfirmed are removed after 7
            days.
          </p>
        </div>

        <div className="space-y-1">
          <label htmlFor="username" className={accountLabelClasses}>
            Username
          </label>
          <Input
            id="username"
            type="text"
            autoComplete="username"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="ringrift-player"
          />
        </div>

        <div className="space-y-1">
          <label htmlFor="password" className={accountLabelClasses}>
            Password
          </label>
          <Input
            id="password"
            type="password"
            autoComplete="new-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="••••••••"
          />
          <p className="mt-1 text-sm text-soft">
            At least 8 characters with uppercase, lowercase, and a number
          </p>
        </div>

        <div className="space-y-1">
          <label htmlFor="confirmPassword" className={accountLabelClasses}>
            Confirm password
          </label>
          <Input
            id="confirmPassword"
            type="password"
            autoComplete="new-password"
            value={confirmPassword}
            onChange={(e) => setConfirmPassword(e.target.value)}
            placeholder="••••••••"
          />
        </div>

        {error && <InlineAlert variant="error">{error}</InlineAlert>}

        <Button type="submit" fullWidth disabled={isSubmitting}>
          {isSubmitting ? 'Creating account…' : 'Create account'}
        </Button>

        <div className="pt-2">
          <p>
            Already have an account?{' '}
            <Link to="/login" state={{ from: redirectTo }} className={accountLinkClasses}>
              Sign in
            </Link>
          </p>
        </div>
      </form>
    </AccountPage>
  );
}
