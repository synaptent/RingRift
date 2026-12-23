import { useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { apiPath } from '../utils/apiBase';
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
    <div className="min-h-screen bg-slate-950 text-slate-100 app-bg">
      <div className="container mx-auto px-2 sm:px-4 py-4 sm:py-8 space-y-4 sm:space-y-6">
        <header className="flex flex-col gap-2 sm:gap-3">
          <h1 className="text-xl sm:text-2xl lg:text-3xl font-bold mb-1 flex items-center gap-2">
            <img
              src="/ringrift-icon.png"
              alt="RingRift"
              className="w-6 h-6 sm:w-8 sm:h-8 flex-shrink-0"
            />
            <span>RingRift – Confirm Email</span>
          </h1>
        </header>

        <div className="max-w-md">
          <section className="p-5 rounded-2xl bg-slate-800/70 border border-slate-700 shadow-lg space-y-4">
            {success ? (
              <InlineAlert variant="success">Your email address is confirmed.</InlineAlert>
            ) : (
              <>
                {token && (
                  <p className="text-sm text-slate-300">
                    Confirm that this email address belongs to your RingRift account.
                  </p>
                )}
                {error && <InlineAlert variant="error">{error}</InlineAlert>}
                {token && (
                  <Button type="button" fullWidth disabled={isSubmitting} onClick={handleConfirm}>
                    {isSubmitting ? 'Confirming...' : 'Confirm my email'}
                  </Button>
                )}
              </>
            )}
            <p className="text-sm text-slate-300">
              <Link
                to="/"
                className="text-emerald-400 hover:text-emerald-300 underline font-medium"
              >
                Go to RingRift
              </Link>
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
