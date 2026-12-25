import { useState } from 'react';
import { Link } from 'react-router-dom';
import { ButtonLink } from './ui/ButtonLink';

const DISMISSED_KEY = 'ringrift:welcome-dismissed';

export function WelcomeBanner() {
  const [dismissed, setDismissed] = useState(() => {
    try {
      return localStorage.getItem(DISMISSED_KEY) === '1';
    } catch {
      return false;
    }
  });

  if (dismissed) return null;

  const handleDismiss = () => {
    setDismissed(true);
    try {
      localStorage.setItem(DISMISSED_KEY, '1');
    } catch {
      // The banner stays dismissed for this visit even if storage is unavailable.
    }
  };

  return (
    <section className="relative rounded-2xl bg-wood p-5 pr-14 text-on-wood sm:p-6 sm:pr-16">
      <button
        type="button"
        onClick={handleDismiss}
        className="absolute top-2 right-2 inline-flex h-11 w-11 items-center justify-center rounded-lg hover:bg-wood-light"
        aria-label="Dismiss welcome banner"
      >
        <svg
          className="h-6 w-6"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
          strokeWidth={2.5}
          aria-hidden="true"
        >
          <path strokeLinecap="round" d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>
      <h2 className="text-2xl font-bold">First game?</h2>
      <p className="mb-4 max-w-[52ch]">
        In the guided game you play an easy computer, with each step explained as you reach it.
      </p>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <ButtonLink to="/sandbox?preset=learn-basics">Start the guided game</ButtonLink>
        <Link
          to="/help"
          className="inline-flex min-h-11 items-center font-bold underline underline-offset-4"
        >
          Read the rules
        </Link>
      </div>
    </section>
  );
}
