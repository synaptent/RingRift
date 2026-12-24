import { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import clsx from 'clsx';
import { useAuth } from '../contexts/AuthContext';
import { SettingsModal } from './SettingsModal';
import { BrandMark } from './ui/BrandMark';
import { Button } from './ui/Button';
import { ButtonLink } from './ui/ButtonLink';

const PUBLIC_LINKS = [
  { to: '/sandbox', label: 'Play' },
  { to: '/help', label: 'Learn' },
  { to: '/puzzles', label: 'Puzzles' },
  { to: '/leaderboard', label: 'Leaderboard' },
];

const MEMBER_LINKS = [
  { to: '/sandbox', label: 'Play' },
  { to: '/lobby', label: 'Lobby' },
  { to: '/help', label: 'Learn' },
  { to: '/puzzles', label: 'Puzzles' },
  { to: '/leaderboard', label: 'Leaderboard' },
  { to: '/history', label: 'History' },
  { to: '/profile', label: 'Profile' },
];

function SettingsIcon() {
  return (
    <svg className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
      <path strokeLinecap="round" d="M4 7h9m5 0h2M4 17h2m5 0h9" />
      <circle cx="15.5" cy="7" r="2.5" />
      <circle cx="8.5" cy="17" r="2.5" />
    </svg>
  );
}

/** The bar at the top of every page, for guests and signed-in players alike. */
export function SiteNav() {
  const { user, logout } = useAuth();
  const location = useLocation();
  const [menuOpen, setMenuOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const links = user ? MEMBER_LINKS : PUBLIC_LINKS;
  // Come back to this page after signing in, unless it is one of the account forms.
  const onAccountForm = /^\/(login|register|forgot-password|reset-password|verify-email)/.test(
    location.pathname
  );
  const signInState = onAccountForm ? undefined : { from: location.pathname };

  useEffect(() => setMenuOpen(false), [location.pathname]);

  // Ctrl/Cmd + comma opens settings. Escape closes the phone menu.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if ((e.metaKey || e.ctrlKey) && e.key === ',') {
        e.preventDefault();
        setSettingsOpen((open) => !open);
      } else if (e.key === 'Escape' && menuOpen && !settingsOpen) {
        setMenuOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [menuOpen, settingsOpen]);

  const rating = typeof user?.rating === 'number' && Number.isFinite(user.rating) && (
    <span className="text-soft">Rating {user.rating}</span>
  );

  return (
    <>
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:bg-raised focus:px-3 focus:py-2 focus:text-ink"
      >
        Skip to main content
      </a>

      <nav aria-label="Main" className="relative z-20 px-[max(1rem,4vw)] text-ink">
        <div className="flex min-h-16 items-center gap-x-8">
          <Link to="/" className="flex min-h-11 items-center gap-2.5">
            <BrandMark className="h-8 w-8 shrink-0" />
            <span className="font-display text-2xl font-extrabold">RingRift</span>
          </Link>

          <div className="hidden gap-x-6 lg:flex">
            {links.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  clsx(
                    'inline-flex min-h-11 items-center font-medium underline-offset-8 hover:underline',
                    isActive ? 'underline decoration-accent decoration-3' : 'decoration-line'
                  )
                }
              >
                {label}
              </NavLink>
            ))}
          </div>

          <div className="ml-auto flex items-center gap-2 sm:gap-3">
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="inline-flex h-11 w-11 items-center justify-center rounded-lg text-soft hover:bg-raised hover:text-ink"
              aria-label="Open settings"
              title="Settings (Ctrl+,)"
            >
              <SettingsIcon />
            </button>

            {user ? (
              <>
                <Link
                  to="/profile"
                  className="hidden flex-col items-end text-sm leading-tight hover:underline sm:flex"
                >
                  <span className="max-w-36 truncate font-bold" title={user.username}>
                    {user.username}
                  </span>
                  {rating}
                </Link>
                <div className="hidden sm:block">
                  <Button type="button" variant="secondary" size="sm" onClick={logout}>
                    Sign out
                  </Button>
                </div>
              </>
            ) : (
              location.pathname !== '/login' && (
                <ButtonLink to="/login" state={signInState} variant="secondary" size="sm">
                  Sign in
                </ButtonLink>
              )
            )}

            <button
              type="button"
              className="inline-flex h-11 w-11 items-center justify-center rounded-lg text-ink hover:bg-raised lg:hidden"
              aria-expanded={menuOpen}
              aria-controls="mobile-menu"
              onClick={() => setMenuOpen((open) => !open)}
            >
              <span className="sr-only">{menuOpen ? 'Close menu' : 'Open menu'}</span>
              <svg
                className="h-6 w-6"
                fill="none"
                viewBox="0 0 24 24"
                strokeWidth={2.5}
                stroke="currentColor"
                aria-hidden="true"
              >
                <path
                  strokeLinecap="round"
                  d={menuOpen ? 'M6 18L18 6M6 6l12 12' : 'M4 7h16M4 12h16M4 17h16'}
                />
              </svg>
            </button>
          </div>
        </div>

        {menuOpen && (
          <div id="mobile-menu" className="grid gap-1 rounded-2xl bg-raised p-2 lg:hidden">
            {links.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  clsx(
                    'rounded-lg px-4 py-3 text-lg font-medium hover:bg-line/40',
                    isActive && 'bg-line/60'
                  )
                }
              >
                {label}
              </NavLink>
            ))}
            {user && (
              <div className="flex items-center justify-between gap-3 px-4 py-3 sm:hidden">
                <Link to="/profile" className="flex min-w-0 flex-col">
                  <span className="font-bold break-words">{user.username}</span>
                  {rating}
                </Link>
                <Button type="button" variant="secondary" size="sm" onClick={logout}>
                  Sign out
                </Button>
              </div>
            )}
          </div>
        )}
      </nav>

      {settingsOpen && <SettingsModal isOpen onClose={() => setSettingsOpen(false)} />}
    </>
  );
}
