import { useEffect } from 'react';
import { Link } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { authApi } from '../services/api';
import { readWithDeadline } from '../utils/replayRead';
import { accountLinkClasses } from './AccountPage';

/**
 * Shown while the signed-in account has an unconfirmed email address. The link
 * in the email often opens in another tab, so this asks again when the page is
 * opened or gets the focus back, and goes away once the address is confirmed.
 */
export function ConfirmEmailReminder() {
  const { user, updateUser } = useAuth();
  // Only a clear "not confirmed" from the server shows the reminder.
  const userId = user?.emailVerified === false ? user.id : null;
  const email = user?.email;

  useEffect(() => {
    if (!userId || !email) return;
    let pending: AbortController | undefined;
    const check = () => {
      // A new focus can see a different confirmation status. Only the
      // latest check for the address on screen can dismiss the reminder.
      pending?.abort();
      const controller = new AbortController();
      pending = controller;
      void readWithDeadline(controller, 'Profile request timed out.', (signal) =>
        authApi.getProfile(signal, userId)
      )
        .then((profile) => {
          if (
            !controller.signal.aborted &&
            profile.id === userId &&
            profile.email === email &&
            profile.emailVerified === true
          ) {
            updateUser({ emailVerified: true });
          }
        })
        .catch(() => {
          // The reminder stays; the next focus asks again.
        });
    };
    check();
    window.addEventListener('focus', check);
    return () => {
      pending?.abort();
      window.removeEventListener('focus', check);
    };
  }, [userId, email, updateUser]);

  if (!user || !userId) return null;

  return (
    <section
      aria-labelledby="confirm-email-title"
      className="rounded-2xl border-3 border-accent bg-raised px-5 py-4"
    >
      <h2 id="confirm-email-title" className="text-xl font-bold">
        Confirm your email address
      </h2>
      <p className="mt-1 max-w-[68ch]">
        Open the link in the email from RingRift to{' '}
        <b className="[overflow-wrap:anywhere]">{user.email}</b>. New accounts that stay unconfirmed
        are removed after 7 days.
      </p>
      <p className="mt-1 max-w-[68ch] text-soft">
        No email? Look in your spam folder, or{' '}
        <Link to="/forgot-password" state={{ email: user.email }} className={accountLinkClasses}>
          reset your password
        </Link>
        : that confirms your address too.
      </p>
    </section>
  );
}
