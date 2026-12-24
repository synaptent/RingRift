/**
 * The colour-vision setting reaches the board.
 *
 * BoardView kept its own fixed palette and toBoardViewModel ignored the
 * mode it was given, so rings, markers and territory always used the
 * default colours whatever the player chose.
 */
import React from 'react';
import { render } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardView } from '../../../src/client/components/BoardView';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { toBoardViewModel } from '../../../src/client/adapters/gameViewModels';
import { PLAYER_THEMES } from '../../../src/client/utils/playerTheme';
import type { BoardState } from '../../../src/shared/types/game';

function board(): BoardState {
  const stackPos = { x: 0, y: 0 };
  const markerPos = { x: 1, y: 1 };
  return {
    stacks: new Map([
      [
        '0,0',
        { position: stackPos, rings: [1], stackHeight: 1, capHeight: 1, controllingPlayer: 1 },
      ],
    ]),
    markers: new Map([['1,1', { player: 2, position: markerPos, type: 'regular' as const }]]),
    collapsedSpaces: new Map([['2,2', 3]]),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8',
  };
}

const deut = PLAYER_THEMES.deuteranopia;

describe('colour-vision mode on the board', () => {
  afterEach(() => localStorage.clear());

  it('toBoardViewModel uses the chosen palette for rings, markers and territory', () => {
    const vm = toBoardViewModel(board(), { colorVisionMode: 'deuteranopia' });
    const cells = new Map(vm.cells.map((c) => [c.positionKey, c]));
    expect(cells.get('0,0')?.stack?.rings[0].colorClass).toBe(deut[1].ring);
    expect(cells.get('1,1')?.marker?.colorClass).toBe(deut[2].marker);
    expect(cells.get('2,2')?.collapsedSpace?.territoryColorClass).toBe(deut[3].territory);
  });

  it('BoardView draws with the chosen palette', () => {
    localStorage.setItem(
      'ringrift-accessibility-preferences',
      JSON.stringify({ colorVisionMode: 'deuteranopia' })
    );
    const { container } = render(
      <AccessibilityProvider>
        <BoardView boardType="square8" board={board()} />
      </AccessibilityProvider>
    );
    const html = container.innerHTML;
    // Player 1 has a stack, player 2 a marker and player 3 a claimed space.
    expect(html).toContain(deut[1].hex);
    expect(html).toContain(deut[2].hex);
    expect(html).toContain(deut[3].hex);
    expect(html).not.toMatch(/var\(--color-p[1-4]\)/);
  });

  it('normal vision keeps the default palette', () => {
    const { container } = render(<BoardView boardType="square8" board={board()} />);
    expect(container.innerHTML).toContain('var(--color-p1)');
    expect(container.innerHTML).not.toContain(deut[1].hex);
  });
});
