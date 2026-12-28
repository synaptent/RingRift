import { BrowserRouter, useLocation } from 'react-router-dom';
import { type QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ReactQueryDevtools } from '@tanstack/react-query-devtools';
import App from './App';
import { AuthProvider, useAuth } from './contexts/AuthContext';
import { GameProvider } from './contexts/GameContext';
import { SandboxProvider } from './contexts/SandboxContext';
import ErrorBoundary from './components/ErrorBoundary';

function PageBoundary() {
  const { key } = useLocation();
  const { user } = useAuth();
  return (
    <GameProvider viewerId={user?.id ?? null}>
      <ErrorBoundary resetKey={key}>
        <App />
      </ErrorBoundary>
    </GameProvider>
  );
}

export default function AppRoot({ queryClient }: { queryClient: QueryClient }) {
  return (
    // Provider failures need a recovery screen that works outside all providers.
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <AuthProvider>
            <SandboxProvider>
              <PageBoundary />
            </SandboxProvider>
          </AuthProvider>
        </BrowserRouter>
        <ReactQueryDevtools initialIsOpen={false} />
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
