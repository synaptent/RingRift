/**
 * Safety & correctness regression tests for:
 * - src/client/components/ui/Dialog.tsx
 * - src/client/components/SandboxDevTools.tsx
 *
 * @jest-environment jsdom
 */

import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { Dialog } from '../../../src/client/components/ui/Dialog';
import { SandboxDevTools } from '../../../src/client/components/SandboxDevTools';
import * as sandboxAiDiagnostics from '../../../src/client/sandbox/sandboxAiDiagnostics';
import type { GameState } from '../../../src/shared/types/game';

describe('Dialog safety regressions', () => {
  it('skips disabled input/select/textarea elements when focusing the first focusable element on open', () => {
    render(
      <Dialog isOpen={true} onClose={jest.fn()} ariaLabel="Settings">
        <input disabled aria-label="Disabled field" />
        <select disabled aria-label="Disabled select">
          <option value="a">A</option>
        </select>
        <button type="button">Enabled action</button>
      </Dialog>
    );

    expect(screen.getByRole('button', { name: 'Enabled action' })).toHaveFocus();
  });
});

describe('SandboxDevTools safety regressions', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('guards non-finite diagnostic timestamps, difficulty values, and ladder tier difficulty instead of rendering Invalid Date or NaN', () => {
    jest.spyOn(sandboxAiDiagnostics, 'getSandboxAiDiagnostics').mockReturnValue({
      1: {
        source: 'ai_service',
        timestamp: Number.NaN,
        aiType: 'mcts',
        useNeuralNet: true,
      } as never,
    });

    const gameState = {
      id: 'g1',
      players: [
        {
          id: 'p1',
          username: 'AI-1',
          playerNumber: 1,
          type: 'ai',
          isReady: true,
          timeRemaining: 600000,
          ringsInHand: 18,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    } as unknown as GameState;

    const { container } = render(
      <SandboxDevTools
        aiLadderHealth={{
          summary: {},
          tiers: [{ difficulty: Number.NaN, ai_type: 'mcts' }],
        }}
        aiLadderHealthError={null}
        aiLadderHealthLoading={false}
        onRefreshLadderHealth={jest.fn()}
        onCopyLadderHealth={jest.fn()}
        onCopyAiTrace={jest.fn()}
        onCopyAiMeta={jest.fn()}
        onExportScenario={jest.fn()}
        onCopyTestFixture={jest.fn()}
        evaluationHistory={[]}
        evaluationError={null}
        isEvaluating={false}
        onRequestEvaluation={jest.fn()}
        gameState={gameState}
        sandboxEngine={null}
        aiDifficulties={[Number.NaN]}
      />
    );

    expect(container.textContent).not.toContain('Invalid Date');
    expect(container.textContent).not.toContain('NaN');
  });
});
