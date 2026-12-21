import { BrowserRouter, useLocation } from 'react-router-dom';
import { type QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ReactQueryDevtools } from '@tanstack/react-query-devtools';
import App from './App';
import { AuthProvider } from './contexts/AuthContext';
import { GameProvider } from './contexts/GameContext';
import { SandboxProvider } from './contexts/SandboxContext';
import ErrorBoundary from './components/ErrorBoundary';

function PageBoundary() {
  const { key } = useLocation();
  return (
    <ErrorBoundary resetKey={key}>
      <App />
    </ErrorBoundary>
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
              <GameProvider>
                <PageBoundary />
              </GameProvider>
            </SandboxProvider>
          </AuthProvider>
        </BrowserRouter>
        <ReactQueryDevtools initialIsOpen={false} />
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
