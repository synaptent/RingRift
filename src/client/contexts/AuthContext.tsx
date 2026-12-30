import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { User } from '../../shared/types/user';
import { authApi } from '../services/api';
import { AUTH_UNAUTHORIZED_EVENT } from '../utils/authEvents';
import { readWithDeadline } from '../utils/replayRead';
import { tokenAccount } from '../utils/tokenAccount';

interface AuthContextType {
  user: User | null;
  isLoading: boolean;
  login: (email: string, password: string, rememberMe?: boolean) => Promise<void>;
  register: (
    email: string,
    username: string,
    password: string,
    confirmPassword: string
  ) => Promise<void>;
  logout: () => void;
  updateUser: (userData: Partial<User>) => void;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

interface AuthProviderProps {
  children: ReactNode;
}

/** The server answers 401 for expired, invalid, revoked, unknown-user and deactivated-user tokens. */
function isRejectedCredentials(error: unknown): boolean {
  if (typeof error !== 'object' || error === null) return false;
  const response = (error as { response?: unknown }).response;
  if (typeof response !== 'object' || response === null) return false;
  return (response as { status?: unknown }).status === 401;
}

function writeStoredToken(token: string): void {
  // Requests read the token from storage, so a failed write must fail the sign-in.
  localStorage.setItem('token', token);
}

// Storage can become unavailable after startup. A pending profile response
// must not replace the viewer if the tab can no longer check its owner.
function currentStoredToken(): string | null {
  try {
    return localStorage.getItem('token');
  } catch {
    return null;
  }
}

function clearStoredToken(): void {
  try {
    localStorage.removeItem('token');
  } catch {
    // Ignore storage errors on clear
  }
}

export function AuthProvider({ children }: AuthProviderProps) {
  const [user, setUser] = useState<User | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  // A newer account lookup or local auth action supersedes earlier profile reads.
  const sessionVersionRef = useRef(0);
  const pendingProfile = useRef<AbortController | null>(null);
  const retireProfile = useCallback(() => {
    pendingProfile.current?.abort();
    pendingProfile.current = null;
    return ++sessionVersionRef.current;
  }, []);

  // Separate generation for explicit auth actions (login/register/logout) so
  // a late prior-session 401 event does not discard an in-flight sign-in.
  const authActionVersionRef = useRef(0);
  const mountedRef = useRef(true);

  // Keep following the shared session while a replacement profile is pending.
  // Null means signed out. An opaque token has no known account until the read succeeds.
  const observedAccount = useRef<string | null | undefined>(null);

  useEffect(() => {
    let active = true;
    mountedRef.current = true;
    const loadStoredProfile = async (token: string | null) => {
      const version = retireProfile();
      setUser(null);
      if (!token) {
        observedAccount.current = null;
        setIsLoading(false);
        return;
      }

      const account = tokenAccount(token);
      observedAccount.current = account;
      // App waits for this lookup even on public routes. On timeout follow
      // the transient failure path and keep the credential for a reload.
      const controller = new AbortController();
      pendingProfile.current = controller;
      let profile: User | undefined;
      let rejected = false;
      try {
        profile = await readWithDeadline(controller, 'Profile request timed out.', (signal) =>
          authApi.getProfile(signal)
        );
      } catch (error) {
        rejected = isRejectedCredentials(error);
      } finally {
        if (pendingProfile.current === controller) pendingProfile.current = null;
      }
      if (!active || sessionVersionRef.current !== version) return;
      setIsLoading(false);

      // Storage can change before its event arrives. A different account still
      // needs that event, while a renewal can keep this viewer's response.
      const stored = currentStoredToken();
      if (stored && stored !== token && (!account || tokenAccount(stored) !== account)) {
        // No lookup or profile remains for this account. Re-read on the next
        // event even if storage has switched back in the meantime.
        observedAccount.current = undefined;
        return;
      }

      if (!stored || !profile || (account && profile.id !== account)) {
        // A finished, unsuccessful lookup leaves this tab on the guest page.
        // Keep transient failures available for a retry on reload.
        observedAccount.current = null;
        if (rejected && stored === token) clearStoredToken();
        return;
      }
      observedAccount.current = profile.id;
      setUser(profile);
    };

    const handleStorage = (event: StorageEvent) => {
      // clear() reports a null key. Guest tabs do not adopt a new sign-in.
      if (event.key !== 'token' && event.key !== null) return;
      if (observedAccount.current === null) return;
      const token = currentStoredToken();
      const account = token && tokenAccount(token);
      if (account && account === observedAccount.current) return;
      void loadStoredProfile(token);
    };

    // Keep the existing startup error boundary for browsers that deny storage.
    void loadStoredProfile(localStorage.getItem('token'));
    window.addEventListener('storage', handleStorage);
    return () => {
      active = false;
      mountedRef.current = false;
      retireProfile();
      window.removeEventListener('storage', handleStorage);
    };
  }, [retireProfile]);

  const clearSession = useCallback(() => {
    retireProfile();
    observedAccount.current = null;
    clearStoredToken();
    setUser(null);
    setIsLoading(false);
  }, [retireProfile]);

  useEffect(() => {
    window.addEventListener(AUTH_UNAUTHORIZED_EVENT, clearSession);
    return () => window.removeEventListener(AUTH_UNAUTHORIZED_EVENT, clearSession);
  }, [clearSession]);

  const signIn = async (request: () => Promise<{ user: User; token: string }>) => {
    retireProfile();
    // Retiring a pending profile leaves no shared session in a guest tab.
    if (!user) observedAccount.current = null;
    const actionVersion = ++authActionVersionRef.current;
    const current = () => mountedRef.current && authActionVersionRef.current === actionVersion;
    try {
      const { user: userData, token } = await request();
      if (!current()) return;
      writeStoredToken(token);
      // Another tab may have started a profile lookup while the form was submitting.
      retireProfile();
      observedAccount.current = userData.id;
      setUser(userData);
    } finally {
      if (current()) setIsLoading(false);
    }
  };

  const login: AuthContextType['login'] = (email, password, rememberMe) =>
    signIn(() => authApi.login(email, password, rememberMe));

  const register: AuthContextType['register'] = (email, username, password, confirmPassword) =>
    signIn(() => authApi.register(email, username, password, confirmPassword));

  const logout = () => {
    // Explicit logout also cancels pending sign-in forms. Passive expiry does not.
    authActionVersionRef.current += 1;
    clearSession();
    void authApi.logout();
  };

  const updateUser = useCallback((userData: Partial<User>) => {
    setUser((prev) => (prev ? { ...prev, ...userData } : null));
  }, []);

  const value = {
    user,
    isLoading,
    login,
    register,
    logout,
    updateUser,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}
