import { authDestination } from '../utils/authDestination';
import { useState, useRef, FormEvent } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { Input } from '../components/ui/Input';
import { Button } from '../components/ui/Button';
import { InlineAlert } from '../components/ui/InlineAlert';
import { extractErrorMessage, extractErrorCode } from '../utils/errorReporting';
import { AccountPage, accountLabelClasses, accountLinkClasses } from '../components/AccountPage';

/** Says why a guest was sent here, and what works without an account. */
function signInReason(from: string) {
  if (from.startsWith('/join/')) return 'Sign in to join your friend’s game.';
  if (from.startsWith('/leaderboard') || from.startsWith('/player/'))
    return 'Ratings are for players with an account. Sign in to see them.';
  if (from.startsWith('/lobby')) return 'You need a free account to play people online.';
  if (from.startsWith('/friend')) return 'Sign in to create a private game for a friend.';
  if (from.startsWith('/game/')) return 'Sign in to open this game.';
  return 'You only need an account to play other people. Games against the computer work without one.';
}

export default function LoginPage({ onSubmission }: { onSubmission?: (pending: boolean) => void }) {
  useDocumentTitle('Sign in');
  const { login } = useAuth();
  const location = useLocation();
  const redirectTo = authDestination(location.state);

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [rememberMe, setRememberMe] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const submittingRef = useRef(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (submittingRef.current) {
      return;
    }
    const trimmedEmail = email.trim();
    if (!trimmedEmail || !password) {
      setError('Please enter both email and password.');
      return;
    }

    submittingRef.current = true;
    setIsSubmitting(true);
    onSubmission?.(true);
    setError(null);

    try {
      await login(trimmedEmail, password, rememberMe);
    } catch (error: unknown) {
      onSubmission?.(false);
      const errorCode = extractErrorCode(error);
      const serverMessage = extractErrorMessage(error, '');

      // Map error codes to user-friendly messages. Keys are the codes the server
      // sends on the wire (legacy names are rewritten by ApiError's constructor).
      const errorMessages: Record<string, string> = {
        AUTH_INVALID_CREDENTIALS: 'Invalid email or password. Please try again.',
        AUTH_ACCOUNT_DEACTIVATED: 'Your account has been deactivated. Please contact support.',
        AUTH_LOGIN_LOCKED_OUT:
          'Your account has been temporarily locked due to too many failed login attempts. Please try again later.',
      };

      // Use mapped message if available, otherwise use server message, otherwise use default
      const mappedMessage =
        errorCode && Object.prototype.hasOwnProperty.call(errorMessages, errorCode)
          ? errorMessages[errorCode]
          : undefined;
      const displayMessage =
        mappedMessage ||
        serverMessage ||
        'Could not sign in. Check your email and password, then try again.';

      setError(displayMessage);
    } finally {
      submittingRef.current = false;
      setIsSubmitting(false);
    }
  };

  return (
    <AccountPage title="Sign in" intro={signInReason(redirectTo)}>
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
          />
        </div>

        <div className="space-y-1">
          <label htmlFor="password" className={accountLabelClasses}>
            Password
          </label>
          <Input
            id="password"
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="••••••••"
          />
        </div>

        <label className="flex items-center gap-2 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={rememberMe}
            onChange={(e) => setRememberMe(e.target.checked)}
            className="h-5 w-5 shrink-0"
          />
          <span>Remember me for 30 days</span>
        </label>

        {error && <InlineAlert variant="error">{error}</InlineAlert>}

        <Button type="submit" fullWidth disabled={isSubmitting}>
          {isSubmitting ? 'Signing in…' : 'Sign in'}
        </Button>

        <div className="space-y-2 pt-2">
          <p>
            <Link to="/forgot-password" state={{ from: redirectTo }} className={accountLinkClasses}>
              Forgot your password?
            </Link>
          </p>
          <p>
            New here?{' '}
            <Link to="/register" state={{ from: redirectTo }} className={accountLinkClasses}>
              Create an account
            </Link>
          </p>
        </div>
      </form>
    </AccountPage>
  );
}
