import { StrictMode, type ReactNode } from 'react';
import { QueryClient } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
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

function mockApp() {
  if (mockFailure === 'page') throw new Error('Page failed');
  return <main>Ready to play</main>;
}

jest.mock('../../../src/client/contexts/SandboxContext', () => ({ SandboxProvider: mockSandbox }));
jest.mock('../../../src/client/contexts/GameContext', () => ({ GameProvider: mockGame }));
jest.mock('../../../src/client/App', () => ({ __esModule: true, default: mockApp }));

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
    mockFailure = undefined;
    jest.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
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

  it('renders the normal app without recovery controls', () => {
    start();
    expect(screen.getByText('Ready to play')).toBeVisible();
    expect(screen.queryByText('Something went wrong')).not.toBeInTheDocument();
    expect(reportClientError).not.toHaveBeenCalled();
  });
});
