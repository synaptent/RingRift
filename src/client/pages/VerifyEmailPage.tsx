import { useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { readWithDeadline } from '../utils/replayRead';
import { apiPath } from '../utils/apiBase';
import { AccountPage, accountLinkClasses } from '../components/AccountPage';
import { Button } from '../components/ui/Button';
import { InlineAlert } from '../components/ui/InlineAlert';

type Result = 'confirmed' | 'invalid' | 'unconfirmed' | 'failed';

async function confirmEmail(token: string, signal: AbortSignal): Promise<Result> {
  const response = await fetch(apiPath('/auth/verify-email'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token }),
    signal,
  });
  if (!response.ok) return response.status === 400 ? 'invalid' : 'failed';
  const data = await response.json();
  return data?.success === true ? 'confirmed' : 'unconfirmed';
}

/**
 * Landing page of the link in the confirmation email. It waits for a click
 * instead of confirming on load, because mail scanners open links by themselves.
 */
export default function VerifyEmailPage() {
  const [searchParams] = useSearchParams();
  const token = searchParams.get('token')?.trim() || null;
  // A different link can open on this route without unmounting the page.
  return <Confirmation key={token} token={token} />;
}

function Confirmation({ token }: { token: string | null }) {
  const [status, setStatus] = useState<Result | 'idle' | 'pending'>(token ? 'idle' : 'invalid');
  const pending = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      pending.current?.abort();
      pending.current = null;
    },
    []
  );

  const handleConfirm = async () => {
    if (!token || pending.current) return;
    const request = new AbortController();
    pending.current = request;
    setStatus('pending');

    try {
      const result = await readWithDeadline(request, 'Email confirmation timed out.', (signal) =>
        confirmEmail(token, signal)
      );
      if (pending.current === request) setStatus(result);
    } catch {
      if (pending.current === request) setStatus(request.signal.aborted ? 'unconfirmed' : 'failed');
    } finally {
      if (pending.current === request) pending.current = null;
    }
  };

  return (
    <AccountPage title="Confirm your email">
      <div className="space-y-4">
        {status === 'confirmed' ? (
          <InlineAlert variant="success">Your email address is confirmed.</InlineAlert>
        ) : (
          <>
            {token && <p>Confirm that this email address belongs to your RingRift account.</p>}
            {status === 'invalid' && (
              <InlineAlert variant="error">
                This confirmation link has expired, was already used or is not valid. You can also
                confirm your email by{' '}
                <Link to="/forgot-password" className={accountLinkClasses}>
                  resetting your password
                </Link>
                .
              </InlineAlert>
            )}
            {status === 'unconfirmed' && (
              <InlineAlert variant="error">
                We couldn’t confirm the result.{' '}
                <Link to="/profile" className={accountLinkClasses}>
                  Check your profile
                </Link>{' '}
                before trying again.
              </InlineAlert>
            )}
            {status === 'failed' && (
              <InlineAlert variant="error">
                Failed to confirm your email. Please try again.
              </InlineAlert>
            )}
            {token && (
              <Button
                type="button"
                fullWidth
                disabled={status === 'pending'}
                onClick={handleConfirm}
              >
                {status === 'pending' ? 'Confirming...' : 'Confirm my email'}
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
