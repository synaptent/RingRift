import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react';
import { User } from '../../shared/types/user';
import { authApi } from '../services/api';
import { AUTH_UNAUTHORIZED_EVENT } from '../utils/authEvents';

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

function readStoredToken(): string | null {
  try {
    return localStorage.getItem('token');
  } catch {
    return null;
  }
}

function writeStoredToken(token: string): void {
  try {
    localStorage.setItem('token', token);
  } catch {
    // Allow in-memory auth when storage is unavailable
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
  // Monotonic session generation prevents stale startup getProfile() responses
  // from overwriting a newer login/register/logout/401 transition.
  const sessionVersionRef = useRef(0);

  useEffect(() => {
    let active = true;
    const version = sessionVersionRef.current;
    // Check if user is already logged in
    const token = readStoredToken();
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

  const login = async (email: string, password: string, rememberMe?: boolean) => {
    const version = ++sessionVersionRef.current;
    const { user: userData, token } = await authApi.login(email, password, rememberMe);
    if (sessionVersionRef.current !== version) return;
    writeStoredToken(token);
    setUser(userData);
    setIsLoading(false);
  };

  const register = async (
    email: string,
    username: string,
    password: string,
    confirmPassword: string
  ) => {
    const version = ++sessionVersionRef.current;
    const { user: userData, token } = await authApi.register(
      email,
      username,
      password,
      confirmPassword
    );
    if (sessionVersionRef.current !== version) return;
    writeStoredToken(token);
    setUser(userData);
    setIsLoading(false);
  };

  const logout = () => {
    sessionVersionRef.current += 1;
    clearStoredToken();
    setUser(null);
    setIsLoading(false);
  };

  const updateUser = (userData: Partial<User>) => {
    setUser((prev) => (prev ? { ...prev, ...userData } : null));
  };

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
