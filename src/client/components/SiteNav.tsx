import { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import clsx from 'clsx';
import { authDestination } from '../utils/authDestination';
import { useAuth } from '../contexts/AuthContext';
import { ThemeButton } from './game/ThemeButton';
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

/** The bar at the top of every page, for guests and signed-in players alike. */
export function SiteNav() {
  const { user, logout } = useAuth();
  const location = useLocation();
  const [menuOpen, setMenuOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const links = user ? MEMBER_LINKS : PUBLIC_LINKS;
  // Switching forms should keep the original destination, never the
  // form itself or an email address passed to password recovery.
  const form = /^\/(login|register|forgot-password|reset-password|verify-email)(?:\/|$)/i
    .exec(location.pathname)?.[1]
    ?.toLowerCase();
  let signInState;
  if (!form) signInState = { from: location.pathname };
  else if (form === 'register' || form === 'forgot-password') {
    signInState = { from: authDestination(location.state) };
  }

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

      <nav aria-label="Main" className="relative z-20 @container px-[max(1rem,4vw)] text-ink">
        <div className="flex min-h-16 flex-wrap items-center gap-x-3 @max-[14rem]:gap-x-[4px] lg:gap-x-8">
          <Link to="/" className="flex min-h-11 shrink-0 items-center gap-2.5">
            <BrandMark className="h-8 w-8 max-w-[44px] shrink-0" />
            <span className="font-display text-2xl font-extrabold max-[374px]:text-xl @max-[20.5rem]:sr-only">
              RingRift
            </span>
          </Link>

          <div className="hidden flex-wrap gap-x-6 lg:flex">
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

          <div className="ml-auto flex flex-wrap items-center justify-end gap-2 sm:gap-3 @max-[14rem]:gap-[4px] @max-[14rem]:[&>button]:w-[44px] @max-[14rem]:[&>button]:min-w-[44px]!">
            <ThemeButton compact onOpen={() => setSettingsOpen(true)} />

            {user ? (
              <>
                <Link
                  to="/profile"
                  className="hidden flex-col items-end text-sm leading-tight hover:underline lg:flex sm:@min-[36rem]:flex"
                >
                  <span className="max-w-36 truncate font-bold" title={user.username}>
                    {user.username}
                  </span>
                  {rating}
                </Link>
                <div className="hidden lg:block sm:@min-[36rem]:block">
                  <Button type="button" variant="secondary" size="sm" onClick={logout}>
                    Sign out
                  </Button>
                </div>
              </>
            ) : (
              form !== 'login' && (
                <ButtonLink
                  to="/login"
                  state={signInState}
                  variant="secondary"
                  size="sm"
                  className="whitespace-nowrap @max-[14rem]:px-1 @max-[14rem]:whitespace-normal"
                >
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
          <div
            id="mobile-menu"
            className="grid grid-cols-1 gap-1 rounded-2xl bg-raised p-2 wrap-anywhere lg:hidden"
          >
            {links.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  clsx(
                    'rounded-lg px-4 py-3 text-lg @max-[14rem]:px-1 font-medium hover:bg-line/40',
                    isActive && 'bg-line/60'
                  )
                }
              >
                {label}
              </NavLink>
            ))}
            {user && (
              <div className="flex items-center justify-between gap-3 px-4 py-3 sm:@min-[36rem]:hidden @max-[18rem]:flex-col @max-[18rem]:items-start @max-[14rem]:px-1">
                <Link to="/profile" className="flex max-w-full min-w-0 flex-col">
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
