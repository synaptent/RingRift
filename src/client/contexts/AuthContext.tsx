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
  // Monotonic session generation prevents stale startup getProfile() responses
  // from overwriting a newer login/register/logout/401 transition.
  const sessionVersionRef = useRef(0);
  // Separate generation for explicit auth actions (login/register/logout) so
  // a late prior-session 401 event does not discard an in-flight sign-in.
  const authActionVersionRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    let active = true;
    mountedRef.current = true;
    const version = sessionVersionRef.current;
    // Check if user is already logged in (let denied storage propagate to root ErrorBoundary)
    const token = localStorage.getItem('token');
    if (token) {
      authApi
        .getProfile()
        .then((userData) => {
          if (!active || sessionVersionRef.current !== version) return;
          setUser(userData);
        })
        .catch((error: unknown) => {
          if (!active || sessionVersionRef.current !== version) return;
          // Only a rejection of the credentials ends the stored session. A
          // network error, timeout, 5xx or 429 says nothing about the token,
          // so it is kept and the next load can restore the session.
          if (isRejectedCredentials(error)) {
            clearStoredToken();
          }
        })
        .finally(() => {
          if (!active || sessionVersionRef.current !== version) return;
          setIsLoading(false);
        });
    } else {
      setIsLoading(false);
    }
    return () => {
      active = false;
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined') {
      return;
    }

    const handleUnauthorized = () => {
      sessionVersionRef.current += 1;
      clearStoredToken();
      setUser(null);
      setIsLoading(false);
    };

    window.addEventListener(AUTH_UNAUTHORIZED_EVENT, handleUnauthorized);
    return () => window.removeEventListener(AUTH_UNAUTHORIZED_EVENT, handleUnauthorized);
  }, []);

  // All tabs share one stored sign-in. When another tab ends or replaces it,
  // this one must not go on showing the old account.
  const shownUserId = user?.id;
  useEffect(() => {
    if (!shownUserId) return;

    const handleStorage = (event: StorageEvent) => {
      // clear() reports a null key.
      if (event.key !== 'token' && event.key !== null) return;
      const token = localStorage.getItem('token');
      if (token && tokenAccount(token) === shownUserId) return;
      const version = ++sessionVersionRef.current;
      setUser(null);
      if (!token) return;
      authApi
        .getProfile()
        .then((userData) => {
          if (sessionVersionRef.current === version) setUser(userData);
        })
        .catch(() => {
          // Refused credentials are handled above. Otherwise a reload tries again.
        });
    };

    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, [shownUserId]);

  const login = async (email: string, password: string, rememberMe?: boolean) => {
    sessionVersionRef.current += 1;
    const actionVersion = ++authActionVersionRef.current;
    try {
      const { user: userData, token } = await authApi.login(email, password, rememberMe);
      if (!mountedRef.current || authActionVersionRef.current !== actionVersion) {
        return;
      }
      writeStoredToken(token);
      setUser(userData);
    } finally {
      if (mountedRef.current && authActionVersionRef.current === actionVersion) {
        setIsLoading(false);
      }
    }
  };

  const register = async (
    email: string,
    username: string,
    password: string,
    confirmPassword: string
  ) => {
    sessionVersionRef.current += 1;
    const actionVersion = ++authActionVersionRef.current;
    try {
      const { user: userData, token } = await authApi.register(
        email,
        username,
        password,
        confirmPassword
      );
      if (!mountedRef.current || authActionVersionRef.current !== actionVersion) {
        return;
      }
      writeStoredToken(token);
      setUser(userData);
    } finally {
      if (mountedRef.current && authActionVersionRef.current === actionVersion) {
        setIsLoading(false);
      }
    }
  };

  const logout = () => {
    sessionVersionRef.current += 1;
    authActionVersionRef.current += 1;
    clearStoredToken();
    setUser(null);
    setIsLoading(false);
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
