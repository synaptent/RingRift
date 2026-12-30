import { authDestination } from './utils/authDestination';
import { Suspense, lazy, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { storedAccount, subscribeToStoredAccount } from './utils/tokenAccount';
import { Routes, Route, Navigate, useParams, useNavigate, useLocation } from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import { useAuth } from './contexts/AuthContext';
import { AccessibilityProvider } from './contexts/AccessibilityContext';
import { SoundProvider } from './contexts/SoundContext';
import { ThemeProvider } from './contexts/ThemeContext';
import Layout from './components/Layout';
import { AccountPage } from './components/AccountPage';
import { ButtonLink } from './components/ui/ButtonLink';
import LoadingSpinner from './components/LoadingSpinner';

// Lazy load pages for code splitting
const LobbyPage = lazy(() => import('./pages/LobbyPage'));
const ProfilePage = lazy(() => import('./pages/ProfilePage'));
const LeaderboardPage = lazy(() => import('./pages/LeaderboardPage'));
const BackendGameHost = lazy(() =>
  import('./pages/BackendGameHost').then((m) => ({ default: m.BackendGameHost }))
);
const SandboxGameHost = lazy(() =>
  import('./pages/SandboxGameHost').then((m) => ({ default: m.SandboxGameHost }))
);
const ChainPuzzlePage = lazy(() => import('./pages/ChainPuzzlePage'));
const HelpPage = lazy(() => import('./pages/HelpPage'));
const FriendPage = lazy(() => import('./pages/FriendPage'));
const JoinByInvitePage = lazy(() => import('./pages/JoinByInvitePage'));
const GameHistoryPage = lazy(() => import('./pages/GameHistoryPage'));
const PlayerProfilePage = lazy(() => import('./pages/PlayerProfilePage'));

// Auth pages are lightweight and frequently first-loaded, keep synchronous
import HomePage from './pages/HomePage';
import LandingPage from './pages/LandingPage';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import ForgotPasswordPage from './pages/ForgotPasswordPage';
import ResetPasswordPage from './pages/ResetPasswordPage';
import VerifyEmailPage from './pages/VerifyEmailPage';
import NotFoundPage from './pages/NotFoundPage';

// Suspense fallback component for lazy-loaded routes
function PageLoader() {
  return (
    <div className="min-h-screen flex items-center justify-center">
      <LoadingSpinner size="lg" />
    </div>
  );
}

type BackendGameHostRouteParams = {
  gameId: string;
};

function BackendGameHostRoute() {
  const { gameId } = useParams<BackendGameHostRouteParams>();
  const location = useLocation();
  const { pathname } = location;
  const viewerId = useAuth().user?.id;
  const account = useSyncExternalStore(subscribeToStoredAccount, storedAccount);

  // GameProvider survives navigation between /game and /spectate. Mount the
  // host after the previous host's cleanup has disconnected and cleared chat,
  // including when a new account opens the same room without navigating.
  const [room, setRoom] = useState<{ gameId: string; viewerId: string } | null>(null);
  useEffect(() => {
    setRoom(gameId && viewerId && account === viewerId ? { gameId, viewerId } : null);
  }, [gameId, viewerId, account]);

  if (!gameId) return <Navigate to="/" replace />;

  // Spectator links are public, but the game socket requires authentication.
  if (!viewerId) {
    return (
      <AccountPage
        title="Watch a game"
        intro="Sign in to watch. If the host allows spectators, you can follow the game without taking a seat."
      >
        <div className="flex flex-wrap gap-3">
          <ButtonLink to="/login" state={{ from: pathname }}>
            Sign in to watch
          </ButtonLink>
          <ButtonLink to="/" variant="secondary">
            Back to home
          </ButtonLink>
        </div>
      </AccountPage>
    );
  }
  // A retired socket alone leaves the previous board, chat and draft mounted.
  if (account !== viewerId) {
    return (
      <main className="min-h-screen flex flex-col items-center justify-center gap-4 p-6 text-center">
        <h1 className="text-3xl font-bold" role="alert">
          Your sign-in changed or could not be verified
        </h1>
        <p>Reload to open this game with your current account.</p>
        <ButtonLink reloadDocument to={location}>
          Reload game
        </ButtonLink>
        <ButtonLink to="/" variant="ghost">
          Back to home
        </ButtonLink>
      </main>
    );
  }
  if (room?.gameId !== gameId || room.viewerId !== viewerId) return <PageLoader />;

  return <BackendGameHost gameId={gameId} />;
}

/**
 * ProtectedRoute wrapper that handles auth transitions gracefully.
 *
 * Instead of immediately switching from Layout to Navigate (which can cause
 * React hooks ordering issues when auth state changes mid-render), this
 * component defers the redirect to a useEffect, ensuring clean unmounting.
 */
function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  // Track whether user was authenticated when component mounted.
  // This prevents redirect loops and handles the transition gracefully.
  const wasAuthenticatedRef = useRef(!!user);

  useEffect(() => {
    if (!user) {
      // User became unauthenticated - redirect after a tick to ensure
      // clean unmounting of child components
      const timer = setTimeout(() => {
        navigate('/login', {
          replace: true,
          state: { from: location.pathname },
        });
      }, 0);
      return () => clearTimeout(timer);
    }
    wasAuthenticatedRef.current = true;
    return; // Explicit return for TypeScript
  }, [user, navigate, location.pathname]);

  // If user just became null, render nothing for one frame to allow
  // clean unmounting before the redirect
  if (!user && wasAuthenticatedRef.current) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <LoadingSpinner size="lg" />
      </div>
    );
  }

  // If never authenticated, don't render protected content
  if (!user) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }

  return <>{children}</>;
}

// Only a submission from this visit to the form accepts an invitation.
// A session restored on reload or a reply from another page still needs confirmation.
function AccountRoute({ form: Form }: { form: typeof LoginPage }) {
  const { user } = useAuth();
  const destination = authDestination(useLocation().state);
  const [submitted, setSubmitted] = useState(false);

  if (!user) return <Form onSubmission={setSubmitted} />;
  const confirm = !submitted && destination.toLowerCase().startsWith('/join/');
  return (
    <Navigate replace to={destination} state={confirm ? { confirmInvitation: true } : undefined} />
  );
}

function App() {
  const { key } = useLocation();
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <LoadingSpinner size="lg" />
      </div>
    );
  }

  return (
    <ThemeProvider>
      <AccessibilityProvider>
        <SoundProvider>
          <Toaster
            position="top-center"
            toastOptions={{
              style: {
                background: 'var(--color-raised)',
                color: 'var(--color-ink)',
                border: '2px solid var(--color-line)',
              },
            }}
          />
          <Suspense fallback={<PageLoader />}>
            <Routes>
              {/* Root route: public landing page for visitors, app shell for signed-in users */}
              <Route path="/" element={user ? <Layout /> : <LandingPage />}>
                {user && <Route index element={<HomePage />} />}
              </Route>

              {/* Public routes */}
              <Route path="/login" element={<AccountRoute key={key} form={LoginPage} />} />
              <Route path="/register" element={<AccountRoute key={key} form={RegisterPage} />} />
              {/* Also for signed-in people: a reset confirms the address when the
                  confirmation email never arrived. Both links come from emails. */}
              <Route path="/forgot-password" element={<ForgotPasswordPage />} />
              <Route path="/reset-password" element={<ResetPasswordPage />} />
              <Route path="/verify-email" element={<VerifyEmailPage />} />
              {/* Public sandbox route (no auth required) */}
              <Route path="/sandbox" element={<SandboxGameHost />} />
              <Route path="/friend" element={<FriendPage />} />
              <Route path="/puzzles" element={<ChainPuzzlePage />} />
              <Route path="/puzzles/:puzzleId" element={<ChainPuzzlePage />} />
              <Route path="/help" element={<HelpPage />} />
              <Route path="/help/:topic" element={<HelpPage />} />
              {/* Public invite link - resolves code and joins game */}
              <Route path="/join/:inviteCode" element={<JoinByInvitePage />} />
              {/* Public spectator route (read-only, backend host) */}
              <Route path="/spectate/:gameId" element={<BackendGameHostRoute />} />

              {/* A game has its own page frame, so that the board keeps the room */}
              <Route
                path="/game/:gameId"
                element={
                  <ProtectedRoute>
                    <BackendGameHostRoute />
                  </ProtectedRoute>
                }
              />

              {/* Protected routes - wrapped in ProtectedRoute for graceful auth transition */}
              <Route
                element={
                  <ProtectedRoute>
                    <Layout />
                  </ProtectedRoute>
                }
              >
                <Route path="lobby" element={<LobbyPage />} />
                <Route path="profile" element={<ProfilePage />} />
                <Route path="history" element={<GameHistoryPage />} />
                <Route path="leaderboard" element={<LeaderboardPage />} />
                <Route path="player/:userId" element={<PlayerProfilePage />} />
              </Route>

              {/* Catch all route */}
              <Route path="*" element={<NotFoundPage />} />
            </Routes>
          </Suspense>
        </SoundProvider>
      </AccessibilityProvider>
    </ThemeProvider>
  );
}

export default App;
