import { StrictMode, type ReactNode, useState, useEffect } from 'react';
import { useLocation, Link } from 'react-router-dom';
import { QueryClient } from '@tanstack/react-query';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import AppRoot from '../../../src/client/AppRoot';
import { reportClientError } from '../../../src/client/utils/errorReporting';

jest.mock('../../../src/client/services/api', () => ({ authApi: { getProfile: jest.fn() } }));
jest.mock('../../../src/client/utils/errorReporting', () => ({ reportClientError: jest.fn() }));
jest.mock('@tanstack/react-query-devtools', () => ({ ReactQueryDevtools: () => null }));

let mockFailure: 'provider' | 'page' | undefined;
function mockSandbox({ children }: { children: ReactNode }) {
  return <div data-testid="sandbox">{children}</div>;
}

function mockGame({ children }: { children: ReactNode }) {
  if (mockFailure === 'provider') throw new Error('Game provider failed');
  return <div data-testid="game">{children}</div>;
}

const mockMount = jest.fn();
function MockApp() {
  const { pathname } = useLocation();
  const [count, setCount] = useState(0);
  useEffect(() => {
    mockMount();
  }, []);
  if (mockFailure === 'page' || pathname.startsWith('/broken')) throw new Error('Page failed');
  return (
    <>
      <main>Ready to play</main>
      <span>{pathname}</span>
      <Link to="/broken">Broken page</Link>
      <Link to="/help">Help</Link>
      <button onClick={() => setCount(count + 1)}>Count {count}</button>
    </>
  );
}

jest.mock('../../../src/client/contexts/SandboxContext', () => ({ SandboxProvider: mockSandbox }));
jest.mock('../../../src/client/contexts/GameContext', () => ({ GameProvider: mockGame }));
jest.mock('../../../src/client/App', () => ({ __esModule: true, default: MockApp }));

function start(strict = true) {
  const app = <AppRoot queryClient={new QueryClient()} />;
  render(strict ? <StrictMode>{app}</StrictMode> : app);
}

function expectRecovery() {
  expect(screen.getByRole('heading', { name: 'Something went wrong' })).toBeVisible();
  expect(screen.getByRole('button', { name: 'Reload page' })).toBeEnabled();
  expect(screen.queryByText('Ready to play')).not.toBeInTheDocument();
}

describe('application startup', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
    mockFailure = undefined;
    jest.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    window.history.replaceState(null, '', '/');
    jest.restoreAllMocks();
    jest.clearAllMocks();
  });

  it.each([false, true])(
    'offers recovery when storage is denied during provider setup (strict mode %s)',
    (strict) => {
      const denied = new DOMException('Storage blocked', 'SecurityError');
      jest.spyOn(Storage.prototype, 'getItem').mockImplementation((key) => {
        if (key === 'token') throw denied;
        return null;
      });
      start(strict);
      expectRecovery();
      expect(reportClientError).toHaveBeenCalledWith(
        denied,
        expect.objectContaining({ type: 'react_render_error' })
      );
      expect(screen.queryByTestId('sandbox')).not.toBeInTheDocument();
    }
  );

  it('offers recovery outside the provider tree if a provider fails to render', () => {
    mockFailure = 'provider';
    start();
    expectRecovery();
    expect(screen.queryByTestId('sandbox')).not.toBeInTheDocument();
  });

  it('keeps providers mounted when only the page crashes', () => {
    mockFailure = 'page';
    start();
    expectRecovery();
    expect(screen.getByTestId('game')).toContainElement(screen.getByRole('button'));
  });

  it('recovers the prior page on browser Back without restarting the providers', async () => {
    start(false);
    const game = screen.getByTestId('game');
    const sandbox = screen.getByTestId('sandbox');
    fireEvent.click(screen.getByRole('link', { name: 'Broken page' }));
    expect(await screen.findByRole('heading')).toHaveTextContent('Something went wrong');
    expect(window.location.pathname).toBe('/broken');
    expect(reportClientError).toHaveBeenCalledTimes(1);

    window.history.back();
    expect(await screen.findByText('Ready to play')).toBeVisible();
    expect(window.location.pathname).toBe('/');
    expect(screen.queryByText('Something went wrong')).not.toBeInTheDocument();
    expect(screen.getByTestId('game')).toBe(game);
    expect(screen.getByTestId('sandbox')).toBe(sandbox);
    expect(reportClientError).toHaveBeenCalledTimes(1);
  });

  it('reports a direct crash once and handles a different broken page once', async () => {
    window.history.replaceState(null, '', '/broken');
    start(false);
    expectRecovery();
    expect(reportClientError).toHaveBeenCalledTimes(1);
    window.history.pushState({ key: 'second' }, '', '/broken-again');
    fireEvent.popState(window, { state: window.history.state });
    await waitFor(() => expect(reportClientError).toHaveBeenCalledTimes(2));
    expectRecovery();
  });

  it('retains app state across healthy navigation', async () => {
    start(false);
    const button = screen.getByRole('button', { name: 'Count 0' });
    fireEvent.click(button);
    fireEvent.click(screen.getByRole('link', { name: 'Help' }));
    expect(await screen.findByText('/help')).toBeVisible();
    expect(screen.getByRole('button', { name: 'Count 1' })).toBe(button);
    expect(mockMount).toHaveBeenCalledTimes(1);
  });

  it.each(['provider', 'page'] as const)(
    'offers a direct route home after a %s crash',
    (failure) => {
      mockFailure = failure;
      start(false);
      expect(screen.getByRole('link', { name: 'Go home' })).toHaveAttribute('href', '/');
    }
  );

  it('renders the normal app without recovery controls', () => {
    start();
    expect(screen.getByText('Ready to play')).toBeVisible();
    expect(screen.queryByText('Something went wrong')).not.toBeInTheDocument();
    expect(reportClientError).not.toHaveBeenCalled();
  });
});
