import '@testing-library/jest-dom';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { SandboxProvider } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import * as local from '../../../src/client/services/LocalGameStorage';

const mockProfile = { id: 'person-1', username: 'Player' };
let mockSignedIn = false;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: mockSignedIn ? mockProfile : null, isLoading: false }),
}));

const savedFetch = global.fetch;
afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
});

it.each([false, true])(
  'keeps board help distinct from hosted status (signedIn=%s)',
  async (signedIn) => {
    mockSignedIn = signedIn;
    global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
    jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
    render(
      <MemoryRouter initialEntries={['/sandbox?preset=hex8-2h']}>
        <SandboxProvider>
          <SandboxGameHost />
        </SandboxProvider>
      </MemoryRouter>
    );
    await screen.findByTestId('board-view');
    const hud = screen.getByTestId('game-hud');
    expect(hud).not.toHaveTextContent(
      /Connection:|●\s*(disconnected|connected|connecting|reconnecting)/i
    );
    fireEvent.click(within(hud).getByText('More'));
    await within(hud).findByRole('heading', { name: 'About this game' });
    expect(within(hud).getByText(/Guest recordings stay in this browser/i)).toBeVisible();
    expect(Boolean(within(hud).queryByText(/recordings can sync to the replay server/i))).toBe(
      signedIn
    );
    const header = screen.getByTestId('board-controls-button');
    expect(header).toHaveAccessibleName('Show board controls');
    expect(hud).not.toContainElement(header);
    fireEvent.click(header);
    expect(screen.getByTestId('board-controls-overlay')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('board-controls-close-button'));
    expect(screen.queryByTestId('board-controls-overlay')).not.toBeInTheDocument();
  }
);
