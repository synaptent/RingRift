import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom';
import { AuthProvider } from '../../../src/client/contexts/AuthContext';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import * as local from '../../../src/client/services/LocalGameStorage';
import { getReplayService } from '../../../src/client/services/ReplayService';

const savedFetch = global.fetch;
afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
});

async function recording() {
  const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
  if (!panel.hasAttribute('open')) fireEvent.click(within(panel).getByText(/Advanced panels/));
  return within(panel).findByTitle(/Click to (?:enable|disable) recording/);
}

it.each([true, false])(
  'retains the guest recording setting on return at move zero (off=%s)',
  async (off) => {
    global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
    const save = jest
      .spyOn(local, 'storeGameLocally')
      .mockResolvedValue({ success: true, id: 'saved' });
    jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
    const upload = jest
      .spyOn(getReplayService(), 'storeGame')
      .mockResolvedValue({ success: false, message: 'offline' });
    let sandbox!: ReturnType<typeof useSandbox>;
    function Board() {
      sandbox = useSandbox();
      return (
        <>
          <Link to="/help">Leave sandbox</Link>
          <SandboxGameHost />
        </>
      );
    }
    render(
      <MemoryRouter initialEntries={['/sandbox?preset=hex8-2h']}>
        <AuthProvider>
          <SandboxProvider>
            <Routes>
              <Route path="/sandbox" element={<Board />} />
              <Route path="/help" element={<Link to="/sandbox">Return to board</Link>} />
            </Routes>
          </SandboxProvider>
        </AuthProvider>
      </MemoryRouter>
    );
    await screen.findByTestId('board-view');
    const engine = sandbox.sandboxEngine;
    if (!engine) throw new Error('The two-human preset did not start');
    expect(engine.getGameState().moveHistory).toHaveLength(0);
    expect(screen.getByTestId('sandbox-advanced-sidebar-panels')).not.toHaveAttribute('open');
    const toggle = await recording();
    expect(toggle).toHaveTextContent('ON');
    if (off) {
      fireEvent.click(toggle);
      expect(toggle).toHaveTextContent('OFF');
    }
    fireEvent.click(screen.getByRole('link', { name: 'Leave sandbox' }));
    expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('link', { name: 'Return to board' }));
    await screen.findByTestId('board-view');
    expect(sandbox.sandboxEngine).toBe(engine);
    expect(engine.getGameState().moveHistory).toHaveLength(0);
    expect(await recording()).toHaveTextContent(off ? 'OFF' : 'ON');
    await act(async () => {
      expect(engine.forfeitOnTime(1)).toBe(true);
      sandbox.setSandboxStateVersion((v) => v + 1);
    });
    expect(engine.getGameState().gameStatus).toEqual('completed');
    if (off) expect(save).not.toHaveBeenCalled();
    else {
      await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
      expect(save.mock.calls[0][3]).toMatchObject({ syncPolicy: 'local_only' });
    }
    expect(upload).not.toHaveBeenCalled();
  }
);
