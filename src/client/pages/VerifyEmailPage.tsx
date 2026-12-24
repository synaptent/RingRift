import { useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { apiPath } from '../utils/apiBase';
import { AccountPage, accountLinkClasses } from '../components/AccountPage';
import { Button } from '../components/ui/Button';
import { InlineAlert } from '../components/ui/InlineAlert';

const INVALID_LINK_MESSAGE =
  'This confirmation link has expired, was already used or is not valid. You can also confirm your email by resetting your password.';

/**
 * Landing page of the link in the confirmation email. It waits for a click
 * instead of confirming on load, because mail scanners open links by themselves.
 */
export default function VerifyEmailPage() {
  const [searchParams] = useSearchParams();
  const token = searchParams.get('token');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(token ? null : INVALID_LINK_MESSAGE);
  const [success, setSuccess] = useState(false);
  const submittingRef = useRef(false);

  const handleConfirm = async () => {
    if (submittingRef.current) return;
    submittingRef.current = true;
    setIsSubmitting(true);
    setError(null);

    try {
      const response = await fetch(apiPath('/auth/verify-email'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token }),
      });
      if (response.ok) {
        setSuccess(true);
      } else {
        setError(
          response.status === 400
            ? INVALID_LINK_MESSAGE
            : 'Failed to confirm your email. Please try again.'
        );
      }
    } catch {
      setError('Failed to confirm your email. Please try again.');
    } finally {
      submittingRef.current = false;
      setIsSubmitting(false);
    }
  };

  return (
    <AccountPage title="Confirm your email">
      <div className="space-y-4">
        {success ? (
          <InlineAlert variant="success">Your email address is confirmed.</InlineAlert>
        ) : (
          <>
            {token && <p>Confirm that this email address belongs to your RingRift account.</p>}
            {error && <InlineAlert variant="error">{error}</InlineAlert>}
            {token && (
              <Button type="button" fullWidth disabled={isSubmitting} onClick={handleConfirm}>
                {isSubmitting ? 'Confirming...' : 'Confirm my email'}
              </Button>
            )}
          </>
        )}
        <p>
          <Link to="/" className={accountLinkClasses}>
            Go to RingRift
          </Link>
        </p>
      </div>
    </AccountPage>
  );
}
